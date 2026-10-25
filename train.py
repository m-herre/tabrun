"""EDITABLE. Train a tabular in-context classifier from scratch on the on-the-fly prior (``prior.py``).

    torchrun --standalone --nproc_per_node=2 train.py --out runs/x      # what run.sh does (timed)

The eval harness only uses ``load_model(path)`` and ``Model.predict(...)``; everything else may change.

Model: the NVIDIA Kumo Tabular "small" architecture (structured-data-models @ f20f287, Apache-2.0, see NOTICE),
reduced to its training path: Fourier cell embedding -> interleaved column (induced attention over rows) and
row (attention over features + readout tokens) blocks -> ICL transformer over rows. Numerical cells only, no
KV cache, no ECOC (the head covers MAX_CLASSES directly). ``tools/check_port.py`` checks it against upstream.
Optimizer, schedule and data stream: TabICLv2 stage 1 as in nanotabiclv2-mainref (Muon, warmup-cosine).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import threading
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

MAX_CLASSES = 20
# ===== research-only inference knobs (env vars; defaults reproduce the historical evaluation) =====
_CAP_ALL = int(os.environ.get("TABRUN_LOGCAP", "0") or 0)      # length-scale cap for every LogScale
_CAP_ICL = int(os.environ.get("TABRUN_LOGCAP_ICL", "0") or 0)  # overrides the cap inside the ICL stack
_CAP_ROW = int(os.environ.get("TABRUN_LOGCAP_ROW", "0") or 0)  # row blocks (K + C keys)
_IMPUTE = os.environ.get("TABRUN_IMPUTE", "1") != "0"
_FP32 = os.environ.get("TABRUN_FP32", "0") == "1"
_MASK = os.environ.get("TABRUN_MASK", "0") == "1"
_EMA_BLEND = float(os.environ.get("TABRUN_EMA_BLEND", "1") or 1)  # 1 = pure EMA, 0 = raw weights
_LS_FACTOR = float(os.environ.get("TABRUN_LS_FACTOR", "1") or 1)
_LS_FACTOR_ICL = float(os.environ.get("TABRUN_LS_FACTOR_ICL", "0") or 0)
_LS_FACTOR_COL = float(os.environ.get("TABRUN_LS_FACTOR_COL", "0") or 0)
_LS_FACTOR_ROW = float(os.environ.get("TABRUN_LS_FACTOR_ROW", "0") or 0)
_SEQ_MIN = int(os.environ.get("TABRUN_SEQ_MIN", "512") or 0)
_SEQ_MAX = int(os.environ.get("TABRUN_SEQ_MAX", "4096") or 0)
_SEQ_LOG = os.environ.get("TABRUN_SEQ_LOG", "1") == "1"
_FEATURE_BUDGET = int(os.environ.get("TABRUN_FEATURE_BUDGET", "105000") or 0)
_PRIOR_SWITCH = int(os.environ.get("TABRUN_PRIOR_SWITCH", "2000") or 0)
_PRIOR_SWITCH_END = int(os.environ.get("TABRUN_PRIOR_SWITCH_END", "3500") or 0)
_TF_MIN = float(os.environ.get("TABRUN_TRAIN_FRAC_MIN", "0") or 0)
_TF_MAX = float(os.environ.get("TABRUN_TRAIN_FRAC_MAX", "0") or 0)
# Predict-side winsorisation threshold. The old value (4 sigma, statistics from the train rows only) removed real
# signal on the frozen eval: a paired sweep on four checkpoints of the parent run measured r -1.0..-1.6 % when the
# winsorisation is replaced by plain train-row standardisation (threshold -> inf). See proposal.md.
_CLAMP = float(os.environ.get("TABRUN_CLAMP", "1e6") or 1e6)
CONFIG = dict(num_classes=MAX_CLASSES, cell_dim=128, embed_layers=3, embed_heads=4, inducing_points=128,
              group_size=3, frequencies=32, readout_tokens=4, icl_dim=512, icl_layers=12, icl_heads=8)
TINY = dict(cell_dim=16, embed_layers=1, inducing_points=8, frequencies=4, icl_dim=64, icl_layers=1, icl_heads=2)

# ============================================================================================ model


class LogScale(nn.Module):
    """q * a_h * log(n_keys): length-aware attention temperature, one learned coefficient per head."""

    def __init__(self, heads: int, head_dim: int = 0, gate_hidden: int = 0, cap: int = 0, factor: float = 1.0):
        super().__init__()
        self.cap = cap
        self.factor = factor
        self.head_scale = nn.Parameter(torch.rand(heads))
        self.gate = None
        if gate_hidden:  # GatedLogScale: extra factor 1 + tanh(g(q)), initialised to 1
            self.gate = nn.Sequential(nn.Linear(head_dim, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, head_dim))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, q: Tensor, n_keys: int) -> Tensor:  # q [..., S, H, hd]
        # Python math.log specializes symbolic sequence lengths under Dynamo.
        # Keep the length as a tensor in compiled graphs so one graph handles
        # different feature counts and context sizes.
        cap = self.cap or _CAP_ALL
        n_eff = min(n_keys, cap) if cap > 0 else n_keys
        factor = self.factor
        log_n = (torch.scalar_tensor(n_eff, dtype=torch.float64, device=q.device).clamp_min(1).log()
                 if torch.compiler.is_compiling() else math.log(max(n_eff, 1)))
        if factor != 1.0:
            log_n = log_n * factor
        out = q * (log_n * self.head_scale.to(q.dtype)).view(-1, 1)
        return out if self.gate is None else out * (1 + self.gate(q).tanh())


def rope(x: Tensor, theta: float = 100_000.0) -> Tensor:
    """Rotary embedding over dim -3 (positions), split-half layout. x [..., S, H, hd]."""
    hd = x.size(-1)
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
    freq = torch.arange(x.size(-3), device=x.device, dtype=torch.float32)[:, None] * inv_freq
    sin, cos = freq.sin()[:, None].to(x.dtype), freq.cos()[:, None].to(x.dtype)
    x1, x2 = x.chunk(2, -1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1)


def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """SDPA over [..., S, H, hd] with broadcast leading dims."""
    batch = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3])
    q, k, v = (t.expand(*batch, *t.shape[-3:]).reshape(-1, *t.shape[-3:]).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    return o.reshape(*batch, *o.shape[-3:])


class Block(nn.Module):
    """Pre-norm cross-attention block: x = q + attn(norm(q), norm(kv)); x = x + mlp(x). QK RMS-normed per head."""

    def __init__(self, dim: int, heads: int, scale: LogScale | None = None, use_rope: bool = False):
        super().__init__()
        self.heads, self.use_rope, self.scale = heads, use_rope, scale
        self.q_norm, self.kv_norm = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        for lin in (self.out, self.mlp[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:  # q [..., Q, D], kv [..., KV, D]
        D, H = q.size(-1), self.heads
        w_q, w_kv = self.qkv.weight.split([D, 2 * D])
        b_q, b_kv = self.qkv.bias.split([D, 2 * D])
        query = F.linear(self.q_norm(q), w_q, b_q).unflatten(-1, (H, D // H))
        key, value = F.linear(self.kv_norm(kv), w_kv, b_kv).unflatten(-1, (2 * H, D // H)).chunk(2, -2)
        if self.use_rope:
            query, key = rope(query), rope(key)
        query = F.rms_norm(query, (D // H,), eps=1e-6)
        key = F.rms_norm(key, (D // H,), eps=1e-6)
        if self.scale is not None:
            query = self.scale(query, kv.size(-2))
        x = q + self.out(attend(query, key, value).flatten(-2))
        return x + self.mlp(x)


class InducedBlock(nn.Module):
    """Set-transformer ISAB: M learned points attend to the context, then the queries attend to the points."""

    def __init__(self, dim: int, heads: int, points: int):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.empty(points, dim))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing = Block(dim, heads, scale=LogScale(heads, factor=_LS_FACTOR_COL or _LS_FACTOR))
        self.output = Block(dim, heads)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        return self.output(q, self.inducing(self.inducing_points, kv))


class CellEmbedding(nn.Module):
    """Each cell plus the cells at column offsets 1, 3, ... (group) -> Fourier features -> D; train-mean imputation
    with a learned missingness projection."""

    def __init__(self, dim: int, group_size: int, frequencies: int):
        super().__init__()
        self.group_size = group_size
        self.num_freq = nn.Parameter(torch.randn(group_size, frequencies))
        self.num_lin = nn.Linear(2 * frequencies, dim)
        self.nan_lin = nn.Linear(group_size, dim, bias=False)

    def forward(self, x: Tensor, n_train: int) -> Tensor:  # x [B, R, C] -> [B, R, C, D]
        C, G = x.size(-1), self.group_size
        missing = x.isnan()
        mean = x[:, :n_train].nanmean(1, keepdim=True).nan_to_num(0.0)
        x = torch.where(missing, mean, x)
        idx = (torch.arange(C, device=x.device)[:, None] + 2 ** torch.arange(G, device=x.device) - 1) % C
        phase = x[..., idx].float().unsqueeze(-1) * self.num_freq  # [B, R, C, G, F]
        fourier = torch.cat([phase.sin(), phase.cos()], -1).sum(-2)  # one projection per group member, summed
        out = F.linear(fourier, self.num_lin.weight, G * self.num_lin.bias)
        return out + self.nan_lin(missing[..., idx].to(out.dtype))


class RowEmbedding(nn.Module):
    def __init__(self, num_classes, cell_dim, embed_layers, embed_heads, inducing_points, group_size, frequencies,
                 readout_tokens, **_):
        super().__init__()
        self.cell = CellEmbedding(cell_dim, group_size, frequencies)
        self.y_emb = nn.Embedding(num_classes, cell_dim)
        self.readout = nn.Parameter(torch.empty(readout_tokens, cell_dim))
        nn.init.trunc_normal_(self.readout, std=0.02)
        hd = cell_dim // embed_heads
        self.col_blocks = nn.ModuleList(InducedBlock(cell_dim, embed_heads, inducing_points)
                                        for _ in range(embed_layers))
        self.row_blocks = nn.ModuleList(Block(cell_dim, embed_heads,
                                              LogScale(embed_heads, hd, 64, cap=_CAP_ROW,
                                                       factor=_LS_FACTOR_ROW or _LS_FACTOR),
                                              use_rope=True) for _ in range(embed_layers))
        self.norm = nn.RMSNorm(cell_dim)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:  # x [B, R, C], y [B, n_train] -> [B, R, K * D]
        B, R, _ = x.shape
        n, K = y.size(1), self.readout.size(0)
        x = self.cell(x, n)
        x = torch.cat([x[:, :n] + self.y_emb(y)[:, :, None], x[:, n:]], 1)
        readout = self.readout.expand(B, R, K, -1)
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            xc = x.transpose(1, 2)  # [B, C, R, D]: columns attend over rows (through inducing points)
            xc = col(xc, xc[:, :, :n])
            x = torch.cat([readout, xc.transpose(1, 2)], 2)  # [B, R, K + C, D]: rows attend over their cells
            last = i == len(self.row_blocks) - 1
            x = row(x[:, :, :K] if last else x, x)
            readout, x = x[:, :, :K], x[:, :, K:]
        return self.norm(readout).flatten(-2)


class ICL(nn.Module):
    def __init__(self, num_classes, icl_dim, icl_layers, icl_heads, **_):
        super().__init__()
        self.y_emb = nn.Embedding(num_classes, icl_dim)
        self.layers = nn.ModuleList(Block(icl_dim, icl_heads,
                                          LogScale(icl_heads, cap=_CAP_ICL, factor=_LS_FACTOR_ICL or _LS_FACTOR))
                                    for _ in range(icl_layers))
        self.norm = nn.RMSNorm(icl_dim)
        self.head = nn.Sequential(nn.Linear(icl_dim, 2 * icl_dim), nn.GELU(), nn.Linear(2 * icl_dim, num_classes))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:  # x [B, R, D] -> logits [B, R - n_train, num_classes]
        n = y.size(1)
        x = torch.cat([x[:, :n] + self.y_emb(y), x[:, n:]], 1)
        for i, layer in enumerate(self.layers):
            x = layer(x[:, n:] if i == len(self.layers) - 1 else x, x[:, :n])
        return self.head(self.norm(x))


class Model(nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.config = config
        self.row = RowEmbedding(**config)
        row_dim = config["cell_dim"] * config["readout_tokens"]
        self.row_project = nn.Identity() if row_dim == config["icl_dim"] else nn.Linear(row_dim, config["icl_dim"])
        self.icl = ICL(**config)

    def forward(self, x: Tensor, y_train: Tensor) -> Tensor:  # x [B, R, C] (train rows first), y_train [B, n]
        return self.icl(self.row_project(self.row(x, y_train)), y_train)

    @torch.inference_mode()
    def predict(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, col_types: np.ndarray,
                n_classes: int) -> Tensor:
        """The only call the eval harness makes: one forward pass, returns logits [n_test, n_classes]."""
        dev = next(self.parameters()).device
        x = torch.from_numpy(np.concatenate([X_train, X_test])).to(dev, torch.float32)
        x = normalize(x, len(X_train), threshold=_CLAMP, impute=_IMPUTE)[None]
        y = torch.from_numpy(y_train).to(dev).long()[None]
        with nullcontext() if _FP32 else torch.autocast(dev.type, dtype=torch.bfloat16,
                                                        enabled=dev.type == "cuda"):
            logits = self(x, y)[0, :, :n_classes].float()
        if _MASK:
            present = torch.zeros(n_classes, dtype=torch.bool, device=logits.device)
            present[torch.from_numpy(y_train).to(logits.device).long().unique()] = True
            logits = logits.masked_fill(~present[None], -1e4)
        return logits


def normalize(x: Tensor, n_train: int, threshold: float = 4.0, clip: float = 100.0,
              impute: bool = False) -> Tensor:
    """The prior's per-column standardisation, with statistics from the train rows only.

    ``threshold`` winsorises the train rows at ``threshold`` robust standard deviations. Training (in prior.py)
    applies that clamp with *global* (train+test) statistics; at prediction only the train rows are available and
    the same 4-sigma clamp was measured to destroy real signal on the frozen eval (the eval tables have much
    heavier tails than the synthetic prior). ``predict`` therefore calls this with a very large threshold, i.e.
    plain standardisation. ``impute`` fills missing cells with the train column mean before the model. The synthetic prior never emits
    NaN, so the model's learned missingness projection (``nan_lin``) is untrained and adds a random term to every
    missing cell; the harness data does contain missing cells (49/98 tasks). This is exactly the imputation
    ``CellEmbedding`` performs internally, so the forward pass is unchanged in every other respect (n002 measured
    ~2 % on the most-missing eval tasks for imputing instead of feeding raw NaNs)."""
    def stats(t):
        mean = t.nanmean(0)
        std = (t - mean).pow(2).nansum(0).div((~t.isnan()).sum(0).sub(1).clamp(min=1)).sqrt().clamp(min=1e-6)
        return mean, std

    tr = x[:n_train]
    mean, std = stats(tr)
    inlier = (tr - mean).abs() <= threshold * std
    m2, s2 = stats(torch.where(inlier, tr, torch.nan))
    m2, s2 = m2.nan_to_num(0.0), s2.nan_to_num(0.0)
    x = x.clamp(m2 - threshold * s2, m2 + threshold * s2)
    mean, std = stats(x[:n_train])
    x = ((x - mean.nan_to_num(0.0)) / std.nan_to_num(1.0)).clamp(-clip, clip)
    x = torch.where(std.nan_to_num(0.0) > 1e-6, x, x * 0)  # constant on train -> 0 (missing stays NaN)
    if impute:
        x = torch.where(x.isnan(), x[:n_train].nanmean(0).nan_to_num(0.0)[None], x)
    return x


def load_model(path: str, device: str = "cuda") -> Model:
    """The eval harness entry point. A snapshot carries the raw training weights (``state_dict``, used by
    ``--resume``) and their exponential moving average (``ema_state_dict``); evaluation uses the EMA weights, a
    single model run in one forward pass."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(**ck["config"])
    if ck.get("ema_state_dict") and _EMA_BLEND < 1.0:  # one model: a blend of the two weight sets (no ensembling)
        blend = {n: _EMA_BLEND * e + (1 - _EMA_BLEND) * ck["state_dict"][n]
                 for n, e in ck["ema_state_dict"].items()}
        model.load_state_dict(blend)
    else:
        model.load_state_dict(ck.get("ema_state_dict") or ck["state_dict"])
    return model.to(device).eval()

# ============================================================================================ optimizer


def newton_schulz5(G: Tensor, steps: int = 5) -> Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.T if G.size(0) > G.size(1) else G
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if G.size(0) > G.size(1) else X


class Muon(torch.optim.Optimizer):
    """Muon on every parameter (reshaped to 2D), nesterov momentum, decoupled weight decay, lr scaled to match
    AdamW's update RMS (Moonlight). As TabICLv2 / nanotabiclv2-mainref."""

    def __init__(self, params, lr, weight_decay=0.01, momentum=0.9, matched_adamw_rms=0.2,
                 bf16=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, rms=matched_adamw_rms))
        self.bf16 = bf16

    @torch.no_grad()
    def step(self):
        # Batch equally shaped matrices: each matrix retains its own Frobenius norm.
        # Keep FP32 arithmetic and the original momentum/state format.
        for group in self.param_groups:
            buckets = {}
            for p in group["params"]:
                if p.grad is not None:
                    buckets.setdefault((tuple(p.shape), p.dtype, p.device), []).append(p)
            for params in buckets.values():
                grads = [p.grad for p in params]
                buffers = []
                for p in params:
                    if "momentum_buffer" not in self.state[p]:
                        self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                    buffers.append(self.state[p]["momentum_buffer"])
                torch._foreach_mul_(buffers, group["momentum"])
                torch._foreach_add_(buffers, grads)
                gs = torch._foreach_add(grads, buffers, alpha=group["momentum"])
                g = torch.stack(gs).reshape(len(params), len(params[0]), -1)
                transposed = g.size(-2) > g.size(-1)
                x = g.transpose(-2, -1) if transposed else g
                x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
                if self.bf16:
                    x = x.bfloat16()
                for _ in range(5):
                    a = x @ x.transpose(-2, -1)
                    x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
                if transposed:
                    x = x.transpose(-2, -1)
                updates = list(x.to(params[0].dtype).reshape(len(params), *params[0].shape).unbind())
                lr = group["lr"] * math.sqrt(max(g.shape[-2:])) * group["rms"]
                torch._foreach_mul_(params, 1 - group["lr"] * group["weight_decay"])
                torch._foreach_add_(params, updates, alpha=-lr)


def lr_factor(step: int, total: int, warmup: float, lr: float, lr_end: float = 1e-7) -> float:
    if step < warmup:
        return step / max(1.0, warmup)
    progress = (step - warmup) / max(1.0, total - warmup)
    if progress >= 1.0:
        return lr_end / lr
    return (lr_end + (lr - lr_end) * 0.5 * (1 + math.cos(math.pi * progress))) / lr

# ============================================================================================ training

SCHEDULE_ARGS = ("steps", "batch_size", "micro_batch_size", "lr", "clip", "seed", "tiny", "muon_bf16")


class StepBatches(torch.utils.data.IterableDataset):
    """Prior batches in step order; the batch of step s is seeded from (seed, rank, s) alone, so the stream is the
    same for any worker count and a resume at step s continues it exactly. Worker w makes steps s0 + w + k * W, and
    the DataLoader returns workers round-robin, i.e. in step order."""

    def __init__(self, batch_size: int, seed: int, rank: int, start: int, group: int = 4):
        super().__init__()
        self.batch_size, self.seed, self.rank, self.start, self.group = batch_size, seed, rank, start, group

    def __iter__(self):
        from prior import STAGE_CONFIG, STAGES, PriorDataset

        info = torch.utils.data.get_worker_info()
        w, W = (info.id, info.num_workers) if info else (0, 1)
        # Phase 1 is the record's stage-1 prior (fixed seq_len 1024, skewed feature counts). Phase 2 (from
        # ``_PRIOR_SWITCH``) keeps the expected row-embedding work T * C roughly constant while trading features
        # for rows: seq_len is log-uniform 512..4096 and the per-group feature cap is budget / seq_len. This
        # exposes the ICL to the long contexts most of the eval tasks use, at the same average step cost. The
        # feature budget caps T * C so activation memory is bounded as well.
        base = dict(STAGES["stage1"])
        long = dict(base)
        long.update(min_seq_len=_SEQ_MIN or None, max_seq_len=_SEQ_MAX, log_seq_len=_SEQ_LOG)
        if _TF_MAX:
            long.update(min_train_size=_TF_MIN, max_train_size=_TF_MAX)
        for step in range(self.start + w, 2**62, W):
            s = int(np.random.SeedSequence([self.seed, self.rank, step]).generate_state(1)[0])
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            long_phase = (_SEQ_MAX > 0 and (_PRIOR_SWITCH <= 0 or step >= _PRIOR_SWITCH)
                          and (_PRIOR_SWITCH_END <= 0 or step < _PRIOR_SWITCH_END))
            stage = long if long_phase else base
            dataset = PriorDataset(**dict(stage, batch_size=self.batch_size, max_classes=MAX_CLASSES,
                                          regression=False, config=STAGE_CONFIG, batch_size_per_gp=self.group,
                                          feature_budget=_FEATURE_BUDGET if long_phase else 0))
            yield dataset.get_batch()


def make_stream(batch_size: int, seed: int, rank: int, start: int, workers: int, group: int = 4,
                prefetch: int = 8):
    data = StepBatches(batch_size, seed, rank, start, group)
    if workers == 0:
        return iter(data)
    return iter(torch.utils.data.DataLoader(data, batch_size=None, num_workers=workers, prefetch_factor=prefetch,
                                            pin_memory=True, persistent_workers=True, multiprocessing_context="spawn"))


class Saver:
    """Copies state to CPU (inside the clock) and writes it in a background thread (overlaps training)."""

    def __init__(self):
        self.thread, self.error = None, None

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
        if self.error is not None:
            raise RuntimeError("snapshot write failed") from self.error

    def __call__(self, state: dict, path: str, background: bool = True) -> None:
        self.wait()
        state = torch.utils._pytree.tree_map(lambda t: t.detach().cpu() if isinstance(t, Tensor) else t, state)

        def write():
            try:
                torch.save(state, path + ".tmp")
                os.replace(path + ".tmp", path)
            except Exception as e:  # raised by the next wait()
                self.error = e

        self.thread = threading.Thread(target=write) if background else None
        self.thread.start() if background else write()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=12_000, help="length of the cosine schedule")
    p.add_argument("--batch-size", type=int, default=64, help="global, split across ranks")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=44, help="prior worker processes per rank (does not change the data)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snap-every", type=int, default=250, help="full-state snapshot period in steps (record grid: 250)")
    p.add_argument("--resume", default=None, help="snapshot to continue from exactly (schedule args come from it)")
    p.add_argument("--tiny", action="store_true", help="smoke tests")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile the model inside the timed run")
    p.add_argument("--muon-bf16", action=argparse.BooleanOptionalAction, default=True, help="BF16 Newton-Schulz products; FP32 momentum and weights")
    p.add_argument("--limit-steps", type=int, default=None, help="research canary only; preserve the LR schedule")
    args = p.parse_args()
    ck = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if ck is not None:
        for k in SCHEDULE_ARGS:
            setattr(args, k, ck["args"].get(k, False) if k == "muon_bf16" else ck["args"][k])

    ddp = "RANK" in os.environ
    if ddp:
        torch.distributed.init_process_group("nccl")
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{os.environ['LOCAL_RANK']}"
        torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = float(os.environ.get("TABRUN_T0", time.time()))  # run.sh's clock start

    torch.manual_seed(args.seed)
    model = Model(**dict(CONFIG, **(TINY if args.tiny else {}))).to(device)
    raw = model
    opt = Muon(raw.parameters(), lr=args.lr, bf16=args.muon_bf16)
    start = 0
    if ck is not None:
        assert ck["world"] == world, f"resume needs world size {ck['world']}: the data stream depends on it"
        raw.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optim"])
        start = ck["step"]
    # Exponential moving average of the weights. The eval sees the EMA weights (a single model, one forward
    # pass); the raw weights and the Muon moments are still what training continues from and what a resume uses.
    EMA_DECAY = 0.995
    # A second, slower EMA stored next to the first one (research: paired comparison of the averaging horizon on
    # identical weights; it does not affect training and `load_model` keeps using `ema_state_dict`).
    EMA2_DECAY = 0.998
    ema = [p.detach().clone() for p in raw.parameters()]
    ema2 = [p.detach().clone() for p in raw.parameters()]
    ema_names = [n for n, _ in raw.named_parameters()]
    if ck is not None and "ema_state_dict" in ck:
        for e, n in zip(ema, ema_names):
            e.copy_(ck["ema_state_dict"][n])
    if ck is not None and "ema2_state_dict" in ck:
        for e, n in zip(ema2, ema_names):
            e.copy_(ck["ema2_state_dict"][n])
    elif ck is not None:
        for e, n in zip(ema2, ema_names):
            e.copy_(ck["ema_state_dict"][n])
    if args.compile:
        # A cold per-run cache keeps compilation inside the record clock. It lives on local disk (/tmp): the
        # workspace is NFS, where writing the thousands of small Triton cache files is slow and sometimes fails.
        try:
            cache_root = tempfile.mkdtemp(prefix=f"tabrun-compile-r{rank}-",
                                          dir=os.environ.get("TABRUN_CACHE_ROOT", "/tmp"))
        except OSError:  # no local scratch: fall back to the run directory
            cache_root = os.path.join(os.path.abspath(args.out), f"compile-rank{rank}")
            os.makedirs(cache_root, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_root, "inductor")
        os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_root, "triton")
        torch._dynamo.config.optimize_ddp = False
        model = torch.compile(model, dynamic=True, options={"shape_padding": False})
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[device], bucket_cap_mb=200,
                                                    gradient_as_bucket_view=True)
    if master:
        print(f"phase: model+opt ready {time.time() - t0:.1f}s", flush=True)
    stream = make_stream(args.batch_size // world, args.seed, rank, start, args.workers, args.micro_batch_size)
    if master:
        print(f"phase: prior stream spawned {time.time() - t0:.1f}s", flush=True)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if "cuda" in device else nullcontext()
    saver = Saver()
    stop_file = os.path.join(args.out, "STOP")  # written by eval/watch.py once r <= target
    if master:
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, "log.jsonl"), "a" if ck is not None else "w")
        print(f"params {sum(p.numel() for p in raw.parameters()) / 1e6:.1f}M  world {world}  batch {args.batch_size}"
              f"  steps {start}->{args.steps}" + (f"  resumed from {args.resume}" if ck else ""), flush=True)

    def state(step: int, elapsed: float) -> dict:
        return {"config": raw.config, "state_dict": raw.state_dict(),
                "ema_state_dict": {n: e for n, e in zip(ema_names, ema)},
                "ema2_state_dict": {n: e for n, e in zip(ema_names, ema2)},
                "optim": opt.state_dict(), "step": step,
                "args": vars(args), "world": world, "time_s": None if ck is not None else round(elapsed, 2)}

    done = start
    for step in range(start, min(args.steps, args.limit_steps) if args.limit_steps else args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, args.steps, 0.01 * args.steps, args.lr)
        model.train()
        t_batch = time.time()
        X, y, d, seq_lens, train_sizes = (t.to_padded_tensor(0.0) if t.is_nested else t for t in next(stream))
        if master and step == start:
            print(f"phase: first prior batch {time.time() - t0:.1f}s (waited {time.time() - t_batch:.1f}s)"
                  f" d={d.tolist()}", flush=True)
        micro = list(zip(*(t.split(args.micro_batch_size) for t in (X, y, d, seq_lens, train_sizes))))
        loss_sum = 0.0
        for i, (X, y, d, T, n) in enumerate(micro):
            assert (T == T[0]).all() and (n == n[0]).all(), "a micro-batch must not span prior groups"
            T, n = T[0].item(), n[0].item()  # a micro-batch shares sequence length and train size
            # Clamp the feature count to >= 2: a size-1 dimension triggers dynamo's 0/1 specialisation,
            # and the first micro-batch with one active feature would force a full recompile mid-run.
            X = X[:, :T, : max(2, d.max().item())].to(device, non_blocking=True)
            y = y[:, :T].to(device, non_blocking=True).long()
            sync = model.no_sync() if ddp and i < len(micro) - 1 else nullcontext()
            with sync:
                with amp:
                    logits = model(X, y[:, :n])
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), y[:, n:].flatten()) / len(micro)
                loss.backward()
            loss_sum = loss_sum + loss.detach()
        loss_sum = float(loss_sum)
        if not math.isfinite(loss_sum):
            raise FloatingPointError(f"loss {loss_sum} at step {step + 1}")
        if args.clip > 0:
            nn.utils.clip_grad_norm_(raw.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch._foreach_mul_(ema, EMA_DECAY)
        torch._foreach_add_(ema, [p.detach() for p in raw.parameters()], alpha=1 - EMA_DECAY)
        torch._foreach_mul_(ema2, EMA2_DECAY)
        torch._foreach_add_(ema2, [p.detach() for p in raw.parameters()], alpha=1 - EMA2_DECAY)
        done = step + 1
        elapsed = time.time() - t0
        if master:
            log.write(json.dumps({"step": done, "loss": loss_sum, "time_s": round(elapsed, 2)}) + "\n")
            if done % args.log_every == 0:
                log.flush()
                print(f"step {done}/{args.steps} loss {loss_sum:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"elapsed {elapsed:.0f}s", flush=True)
        if args.snap_every and done % args.snap_every == 0:
            if master:
                saver(state(done, elapsed), os.path.join(args.out, f"snap-step{done:06d}.pt"))
            stop = torch.tensor(float(os.path.exists(stop_file)), device=device)
            if ddp:
                torch.distributed.all_reduce(stop)  # every rank leaves the loop at the same step
            if stop.item() > 0:
                break
    if master:
        saver.wait()
        saver(state(done, time.time() - t0), os.path.join(args.out, "final.pt"), background=False)
        log.close()
        print(f"saved {os.path.join(args.out, 'final.pt')} at step {done}", flush=True)
    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
