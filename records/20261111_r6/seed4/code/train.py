"""EDITABLE. Train a tabular in-context classifier from scratch on the on-the-fly prior (``prior.py``).

    torchrun --standalone --nproc_per_node=2 train.py --out runs/x      # what run.sh does (timed)

The eval harness only uses ``load_model(path)`` and ``Model.predict(...)``; everything else may change.

Model: the NVIDIA Kumo Tabular "small" architecture (structured-data-models @ f20f287, Apache-2.0, see NOTICE),
reduced to its training path: Fourier cell embedding -> interleaved column (induced attention over rows) and
row (attention over features + readout tokens) blocks -> ICL transformer over rows. Numerical cells only, no
KV cache, no ECOC (the head covers MAX_CLASSES directly). ``tools/check_port.py`` checks it against upstream.
Optimizer, schedule and data stream: TabICLv2 stage 1 as in nanotabiclv2-mainref (Muon, warmup-cosine).

Record 5 (see README): ``predict`` applies deterministic column rules first (``preprocess``: target encoding of
high-cardinality categoricals, robust asinh, missingness indicators, no date columns); training is faster through
rank-balanced prior shapes, regional + warm-up compilation, a cached RoPE table, memory-efficient attention in the
cell blocks and asynchronous micro-batch copies.

Record 6 (see README): progressive column resolution. In the first half of the cosine a wide table gets one cell
token per 2-3 columns (``stride_bounds``, ``--stride-until``), which makes those steps ~1.5x cheaper; the second
half and every prediction use one token per column. Batch 32 (twice the updates per dataset), the long-context
prior phase from a quarter of the schedule to its end, half of every step's datasets are replayed views, and a
run that has not crossed by the end of the 8000-step cosine continues with restart cycles (``lr_factor``).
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
from torch.nn.attention import SDPBackend, sdpa_kernel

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
_PRIOR_SWITCH_END = int(os.environ.get("TABRUN_PRIOR_SWITCH_END", "0") or 0)
_TF_MIN = float(os.environ.get("TABRUN_TRAIN_FRAC_MIN", "0") or 0)
_TF_MAX = float(os.environ.get("TABRUN_TRAIN_FRAC_MAX", "0") or 0)
_WORKER_NICE = int(os.environ.get("TABRUN_WORKER_NICE", "0") or 0)
_RESERVED_CORES = int(os.environ.get("TABRUN_RESERVED_CORES", "2") or 0)  # physical cores kept free of workers
# Predict-side winsorisation threshold. The old value (4 sigma, statistics from the train rows only) removed real
# signal on the frozen eval: a paired sweep on four checkpoints of the parent run measured r -1.0..-1.6 % when the
# winsorisation is replaced by plain train-row standardisation (threshold -> inf). See proposal.md.
_CLAMP = float(os.environ.get("TABRUN_CLAMP", "1e6") or 1e6)
# Prediction-time column preprocessing (record 5), applied by ``predict`` before ``normalize``. Deterministic rules
# for every task, from the train rows (and train labels) and ``col_types`` only:
TE_MIN_LEVELS = 50  # binary tasks: categorical columns with >= this many train levels -> target encoding
TE_SMOOTH = 10.0  # pseudo-count towards the train positive rate
TE_FOLDS = 5  # train rows get out-of-fold encodings (row index mod TE_FOLDS); test rows use all train rows
MISS_IND_MAX = 10  # missingness indicator columns: at most this many ...
MISS_IND_MIN = 0.01  # ... of the columns whose train missing rate is within [MISS_IND_MIN, 1 - MISS_IND_MIN]
ASINH_CATEGORICAL = False  # also apply the robust asinh to (not target-encoded) categorical code columns
CONFIG = dict(num_classes=MAX_CLASSES, cell_dim=128, embed_layers=3, embed_heads=4, inducing_points=128,
              group_size=3, frequencies=32, raw_features=True, readout_tokens=4, icl_dim=512, icl_layers=12, icl_heads=8,
              stride_bounds=(16, 48))  # training-only token stride of wide tables, see RowEmbedding.forward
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


def rope_table(n: int, hd: int, device, theta: float = 100_000.0) -> tuple[Tensor, Tensor]:
    """sin, cos [n, 1, hd / 2] for positions 0..n-1 (fp32)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    freq = torch.arange(n, device=device, dtype=torch.float32)[:, None] * inv_freq
    return freq.sin()[:, None], freq.cos()[:, None]


def rope(x: Tensor, table: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """Rotary embedding over dim -3 (positions), split-half layout. x [..., S, H, hd]. ``table`` (from
    ``rope_table``, at least S positions) is computed once per forward instead of once per block: inside the
    compiled blocks sin/cos were otherwise recomputed for every element of q and k."""
    sin, cos = table if table is not None else rope_table(x.size(-3), x.size(-1), x.device)
    sin, cos = sin[: x.size(-3)].to(x.dtype), cos[: x.size(-3)].to(x.dtype)
    x1, x2 = x.chunk(2, -1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1)


def attend(q: Tensor, k: Tensor, v: Tensor, efficient: bool = False) -> Tensor:
    """SDPA over [..., S, H, hd] with broadcast leading dims. ``efficient``: the memory-efficient kernel, which is
    faster than flash attention for the head size 32 of the cell blocks (same exact attention)."""
    batch = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3])
    q, k, v = (t.expand(*batch, *t.shape[-3:]).reshape(-1, *t.shape[-3:]).transpose(1, 2) for t in (q, k, v))
    if efficient and q.is_cuda:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    else:
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    return o.reshape(*batch, *o.shape[-3:])


class Block(nn.Module):
    """Pre-norm cross-attention block: x = q + attn(norm(q), norm(kv)); x = x + mlp(x). QK RMS-normed per head."""

    def __init__(self, dim: int, heads: int, scale: LogScale | None = None, use_rope: bool = False,
                 efficient_attention: bool = False):
        super().__init__()
        self.heads, self.use_rope, self.scale, self.efficient = heads, use_rope, scale, efficient_attention
        self.q_norm, self.kv_norm = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        for lin in (self.out, self.mlp[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, q: Tensor, kv: Tensor, table: tuple[Tensor, Tensor] | None = None) -> Tensor:
        D, H = q.size(-1), self.heads  # q [..., Q, D], kv [..., KV, D]
        w_q, w_kv = self.qkv.weight.split([D, 2 * D])
        b_q, b_kv = self.qkv.bias.split([D, 2 * D])
        query = F.linear(self.q_norm(q), w_q, b_q).unflatten(-1, (H, D // H))
        key, value = F.linear(self.kv_norm(kv), w_kv, b_kv).unflatten(-1, (2 * H, D // H)).chunk(2, -2)
        if self.use_rope:
            query, key = rope(query, table), rope(key, table)
        query = F.rms_norm(query, (D // H,), eps=1e-6)
        key = F.rms_norm(key, (D // H,), eps=1e-6)
        if self.scale is not None:
            query = self.scale(query, kv.size(-2))
        x = q + self.out(attend(query, key, value, self.efficient).flatten(-2))
        return x + self.mlp(x)


class InducedBlock(nn.Module):
    """Set-transformer ISAB: M learned points attend to the context, then the queries attend to the points."""

    def __init__(self, dim: int, heads: int, points: int, efficient_attention: bool = False):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.empty(points, dim))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing = Block(dim, heads, scale=LogScale(heads, factor=_LS_FACTOR_COL or _LS_FACTOR),
                              efficient_attention=efficient_attention)
        self.output = Block(dim, heads, efficient_attention=efficient_attention)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        return self.output(q, self.inducing(self.inducing_points, kv))


class CellEmbedding(nn.Module):
    """Each cell plus the cells at column offsets 1, 3, ... (group) -> Fourier features -> D; train-mean imputation
    with a learned missingness projection."""

    def __init__(self, dim: int, group_size: int, frequencies: int, raw_features: bool = False):
        super().__init__()
        self.group_size = group_size
        self.num_freq = nn.Parameter(torch.randn(group_size, frequencies))
        self.num_lin = nn.Linear(2 * frequencies, dim)
        self.nan_lin = nn.Linear(group_size, dim, bias=False)
        # Start exactly at the Fourier-only model without consuming initialization RNG.
        self.raw_weight = nn.Parameter(torch.zeros(dim, 2 * group_size)) if raw_features else None

    def forward(self, x: Tensor, n_train: int, idx: Tensor) -> Tensor:
        """x [B, R, C] -> [B, R, C', D]; ``idx`` [C', G] (``group_index``) are the columns of every token."""
        G = self.group_size
        missing = x.isnan()
        mean = x[:, :n_train].nanmean(1, keepdim=True).nan_to_num(0.0)
        x = torch.where(missing, mean, x)
        grouped = x[..., idx].float()
        phase = grouped.unsqueeze(-1) * self.num_freq  # [B, R, C, G, F]
        fourier = torch.cat([phase.sin(), phase.cos()], -1).sum(-2)  # one projection per group member, summed
        out = F.linear(fourier, self.num_lin.weight, G * self.num_lin.bias)
        if self.raw_weight is not None:
            raw = torch.cat([grouped.clamp(-10, 10), grouped.sign() * grouped.abs().log1p()], -1)
            out = out + F.linear(raw.to(out.dtype), self.raw_weight)
        return out + self.nan_lin(missing[..., idx].to(out.dtype))


def group_index(C: int, G: int, bounds, device) -> Tensor:
    """Columns of every cell token, [C', G]. Stride 1 (one token per column, grouped with the columns at offsets
    1, 3, ...) up to ``bounds[0]`` columns; wider tables get one token per 2 columns (up to ``bounds[1]``) or per 3
    columns (offsets 0, 1, 2: a partition), which divides the cost of the row embedding by the stride. An empty
    ``bounds`` is one token per column for every width (the layout of records 0-5, and of every prediction)."""
    stride = 1 + sum(C > b for b in bounds) if bounds else 1
    offs = torch.arange(G, device=device) if stride >= 3 else 2 ** torch.arange(G, device=device) - 1
    return (torch.arange(0, C, stride, device=device)[:, None] + offs) % C


class RowEmbedding(nn.Module):
    def __init__(self, num_classes, cell_dim, embed_layers, embed_heads, inducing_points, group_size, frequencies,
                 readout_tokens, raw_features=False, stride_bounds=(), **_):
        super().__init__()
        self.stride_bounds = tuple(stride_bounds or ())
        self.cell = CellEmbedding(cell_dim, group_size, frequencies, raw_features=raw_features)
        self.y_emb = nn.Embedding(num_classes, cell_dim)
        self.readout = nn.Parameter(torch.empty(readout_tokens, cell_dim))
        nn.init.trunc_normal_(self.readout, std=0.02)
        hd = cell_dim // embed_heads
        self.col_blocks = nn.ModuleList(InducedBlock(cell_dim, embed_heads, inducing_points, efficient_attention=True)
                                        for _ in range(embed_layers))
        self.row_blocks = nn.ModuleList(Block(cell_dim, embed_heads,
                                              LogScale(embed_heads, hd, 64, cap=_CAP_ROW,
                                                       factor=_LS_FACTOR_ROW or _LS_FACTOR),
                                              use_rope=True, efficient_attention=True)
                                        for _ in range(embed_layers))
        self.norm = nn.RMSNorm(cell_dim)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:  # x [B, R, C], y [B, n_train] -> [B, R, K * D]
        B, R, _ = x.shape
        n, K = y.size(1), self.readout.size(0)
        # Training-only token stride: a wide table gets one cell token per 2-3 columns while training (each token
        # still embeds its group of columns, and the prior and the replay views shuffle the columns), which makes
        # the column and row attention of such a step ~1.5x cheaper. Prediction always gives every column its
        # token: a model trained on the coarse tokens scores 1.5-4 % better with all of them than with the
        # stride, and after ``--stride-until`` training uses all of them as well (main sets stride_bounds = ()).
        idx = group_index(x.size(2), self.cell.group_size, self.stride_bounds if self.training else (), x.device)
        x = self.cell(x, n, idx)
        x = torch.cat([x[:, :n] + self.y_emb(y)[:, :, None], x[:, n:]], 1)
        readout = self.readout.expand(B, R, K, -1)
        table = rope_table(K + x.size(2), self.readout.size(1) // self.row_blocks[0].heads, x.device)
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            xc = x.transpose(1, 2)  # [B, C, R, D]: columns attend over rows (through inducing points)
            xc = col(xc, xc[:, :, :n])
            x = torch.cat([readout, xc.transpose(1, 2)], 2)  # [B, R, K + C, D]: rows attend over their cells
            last = i == len(self.row_blocks) - 1
            x = row(x[:, :, :K] if last else x, x, table)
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
        X_train, X_test = preprocess(X_train, y_train, X_test, col_types, n_classes)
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


def _target_encode(key_tr: np.ndarray, y_tr: np.ndarray, key: np.ndarray, prior: float) -> np.ndarray:
    """Smoothed positive rate of each key's level among (key_tr, y_tr); unseen levels get ``prior``."""
    u, inv = np.unique(key_tr, return_inverse=True)
    pos_sum = np.bincount(inv, weights=y_tr, minlength=len(u))
    count = np.bincount(inv, minlength=len(u))
    pos = np.clip(np.searchsorted(u, key), 0, len(u) - 1)
    hit = u[pos] == key
    return (np.where(hit, pos_sum[pos], 0.0) + TE_SMOOTH * prior) / (np.where(hit, count[pos], 0.0) + TE_SMOOTH)


def preprocess(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, col_types: np.ndarray,
               n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Column rules that close the largest gaps between the frozen eval tables and the synthetic prior:

    * high-cardinality categoricals (binary tasks): out-of-fold target encoding. The prior has <= 9 levels, and an
      ordinal code of thousands of levels (amazon, kickstarter, emscad, ...) is noise to the model;
    * numeric columns: asinh((x - median) / (IQR / 1.349)). The prior clamps every column at 4 sigma, while the
      eval has tails up to 100 sigma (bankruptcy ratios, counts) that squash the rest of a standardised column;
    * missingness indicators for up to ``MISS_IND_MAX`` columns: the prior never emits NaN and ``normalize``
      imputes the train mean, which erases informative missingness (e.g. homeq);
    * date columns are dropped: in temporal splits the test dates lie outside the train range.

    Uses only the train rows, the train labels and ``col_types``; test rows stay independent of each other."""
    X = np.concatenate([X_train, X_test]).astype(np.float64)
    n, ct = len(X_train), np.asarray(col_types)
    y = np.asarray(y_train).astype(np.float64)
    keep = ct != 2
    extra = []
    for j in range(X.shape[1]):
        col = X[:, j]
        valid = col[:n][~np.isnan(col[:n])]
        if ct[j] == 1 and n_classes == 2 and len(np.unique(valid)) >= TE_MIN_LEVELS:
            key = np.where(np.isnan(col), -1e30, col)  # missing is a level of its own
            prior = float(y.mean())
            te = np.empty(len(col))
            te[n:] = _target_encode(key[:n], y, key[n:], prior)
            fold = np.arange(n) % TE_FOLDS
            for f in range(TE_FOLDS):
                m = fold == f
                te[:n][m] = _target_encode(key[:n][~m], y[~m], key[:n][m], prior)
            X[:, j] = te
        elif (ct[j] != 1 or ASINH_CATEGORICAL) and len(valid) > 2:
            med = np.median(valid)
            q75, q25 = np.percentile(valid, [75, 25])
            scale = (q75 - q25) / 1.349
            if scale <= 0:
                scale = np.mean(np.abs(valid - med)) * 1.2533 or 1.0
            X[:, j] = np.arcsinh((col - med) / scale)
    miss = np.isnan(X[:n]).mean(0)
    cand = np.where((miss >= MISS_IND_MIN) & (miss <= 1 - MISS_IND_MIN))[0]
    cand = cand[np.argsort(np.abs(miss[cand] - 0.5), kind="stable")][:MISS_IND_MAX]
    extra = [np.isnan(X[:, j]).astype(np.float64) for j in np.sort(cand)]
    if extra:
        X = np.concatenate([X, np.stack(extra, 1)], 1)
        keep = np.concatenate([keep, np.ones(len(extra), dtype=bool)])
    if keep.any():
        X = X[:, keep]
    return X[:n].astype(np.float32), X[n:].astype(np.float32)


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
                if isinstance(lr, Tensor):
                    # A device LR stays mutable across CUDA-graph replays. foreach's alpha
                    # overload takes a Python scalar, so scale before the parameter add.
                    torch._foreach_mul_(updates, -lr)
                    torch._foreach_add_(params, updates)
                else:
                    torch._foreach_add_(params, updates, alpha=-lr)


class CapturedMuon(Muon):
    """Issue the static local optimizer update as one CUDA graph.

    FP32 master weights/momentum and BF16 Newton-Schulz products are unchanged.
    Gradients are copied into stable buffers; a device scalar carries the current LR.
    Two eager updates initialize the optimizer and CUDA libraries before capture.
    Graph objects are transient and rebuilt after loading a snapshot.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph = None
        self.graph_warmup = 0
        self.graph_grads = None
        self.graph_lrs = None

    @torch.no_grad()
    def step(self):
        params = [p for group in self.param_groups for p in group['params']]
        if not params[0].is_cuda or self.graph_warmup < 2:
            self.graph_warmup += 1
            return super().step()
        grads = [p.grad for p in params]
        assert all(g is not None for g in grads)
        if self.graph is None:
            self.graph_grads = [g.clone() for g in grads]
            float_lrs = [group['lr'] for group in self.param_groups]
            self.graph_lrs = [torch.tensor(lr,device=params[0].device) for lr in float_lrs]
            for p,g in zip(params,self.graph_grads):
                p.grad = g
            for group,lr in zip(self.param_groups,self.graph_lrs):
                group['lr'] = lr
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            # thread_local: the DataLoader's pin-memory thread keeps allocating pinned host memory meanwhile, which
            # would invalidate a capture in the default global mode.
            with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                super().step()
            for p,g in zip(params,grads):
                p.grad = g
            for group,lr in zip(self.param_groups,float_lrs):
                group['lr'] = lr
        else:
            torch._foreach_copy_(self.graph_grads, grads)
            for lr,group in zip(self.graph_lrs,self.param_groups):
                lr.fill_(group['lr'])
        self.graph.replay()


def lr_factor(step: int, total: int, warmup: float, lr: float, lr_end: float = 1e-7, restart: int = 0,
              restart_lr: float = 0.0) -> float:
    """Warm-up and cosine over ``total`` steps. A run that is still going after them (it has not crossed the
    target: the watcher stops a run at its crossing) gets further cosine cycles of ``restart`` steps each from
    ``restart_lr * lr``, entered over 100 steps: more data at a useful learning rate and another annealing. On
    a run that had settled at r = 0.999 after 8000 steps, one such cycle of 3000 steps ended at r = 0.985."""
    if restart and step >= total:
        s = (step - total) % restart
        peak = restart_lr * lr * min(1.0, (s + 1) / 100)
        return (lr_end + max(peak - lr_end, 0.0) * 0.5 * (1 + math.cos(math.pi * min(s / restart, 1.0)))) / lr
    if step < warmup:
        return step / max(1.0, warmup)
    progress = (step - warmup) / max(1.0, total - warmup)
    if progress >= 1.0:
        return lr_end / lr
    return (lr_end + (lr - lr_end) * 0.5 * (1 + math.cos(math.pi * progress))) / lr

# ============================================================================================ training

SCHEDULE_ARGS = ("steps", "batch_size", "micro_batch_size", "lr", "clip", "seed", "tiny", "muon_bf16", "train_query_cap", "muon_graph", "stride_until", "restart_steps", "restart_lr", "restart_cycles")


def is_long_phase(step: int) -> bool:
    return (_SEQ_MAX > 0 and (_PRIOR_SWITCH <= 0 or step >= _PRIOR_SWITCH)
            and (_PRIOR_SWITCH_END <= 0 or step < _PRIOR_SWITCH_END))


class StepBatches(torch.utils.data.IterableDataset):
    """Prior batches in step order; the batch of step s is seeded from (seed, rank, s) alone, so the stream is the
    same for any worker count and a resume at step s continues it exactly. Worker w makes steps s0 + w + k * W, and
    the DataLoader returns workers round-robin, i.e. in step order.

    ``fresh`` = (stage-1, long-phase) prior groups per step that the CPU prior generates; it may be fractional
    (0.5 = a group every second step). The training loop fills the rest of the step with GPU-side views of recent
    fresh micro-batches (``augment``).

    The group shapes (rows, train rows, features) of step s come from (seed, s) alone, so every rank gets the same
    shapes and the same work in a step: with per-rank shapes, the rank with the smaller tables waited for the other
    one in the gradient all-reduce. The datasets themselves stay per rank. Each item is the step's list of
    micro-batches, made contiguous here so that the pinned host-to-device copies run asynchronously."""

    def __init__(self, batch_size: int, seed: int, rank: int, start: int, group: int = 4, fresh=(1.0, 1.0),
                 micro: int = 8):
        super().__init__()
        self.batch_size, self.seed, self.rank, self.start, self.group = batch_size, seed, rank, start, group
        self.fresh, self.micro = fresh, micro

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
            long_phase = is_long_phase(step)
            stage = long if long_phase else base
            f = self.fresh[long_phase]
            k = math.ceil((step + 1) * f - 1e-9) - math.ceil(step * f - 1e-9)
            n_fresh = self.group * (max(k, 1) if step == self.start else k)  # a run never starts empty
            if n_fresh == 0:
                yield []
                continue
            dataset = PriorDataset(**dict(stage, batch_size=n_fresh,
                                          max_classes=MAX_CLASSES, regression=False, config=STAGE_CONFIG,
                                          batch_size_per_gp=self.group,
                                          feature_budget=_FEATURE_BUDGET if long_phase else 0))
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 7_777_777, step]))
            n_groups = math.ceil(dataset.batch_size / min(dataset.batch_size_per_gp, dataset.batch_size))
            yield to_micro(dataset.get_batch(shapes=dataset.sample_group_shapes(rng, n_groups)), self.micro)


def to_micro(batch, micro: int) -> list:
    """The step's prior batch as contiguous micro-batches (X [m, T, max(2, d_max)], y [m, T], d [m], T, n). Clamp
    the feature count to >= 2: a size-1 dimension triggers dynamo's 0/1 specialisation, and the first micro-batch
    with one active feature would force a full recompile mid-run."""
    X, y, d, seq_lens, train_sizes = (t.to_padded_tensor(0.0) if t.is_nested else t for t in batch)
    m = micro if int(seq_lens.max()) == 1024 else min(micro, 8)
    out = []
    for Xm, ym, dm, Tm, nm in zip(*(t.split(m) for t in (X, y, d, seq_lens, train_sizes))):
        assert (Tm == Tm[0]).all() and (nm == nm[0]).all(), "a micro-batch must not span prior groups"
        T, n = int(Tm[0]), int(nm[0])  # a micro-batch shares sequence length and train size
        out.append((Xm[:, :T, : max(2, int(dm.max()))].contiguous(), ym[:, :T].contiguous(), dm.clone(), T, n))
    return out


@torch.no_grad()
def augment(X: Tensor, y: Tensor, d: Tensor, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """A fresh view of a prior micro-batch, on the GPU: new random order of the active columns (this also changes
    the CellEmbedding's column groups), new class relabelling, and a new random train/test split of the rows. The
    prior already applies random feature and label permutations, so the view stays in its distribution. Test rows
    whose class is absent from the new train part get the ignore label -100."""
    B, T, C = X.shape
    dev = X.device
    keys = torch.rand(B, C, device=dev, generator=gen) + 2 * (torch.arange(C, device=dev) >= d[:, None])
    X = X.gather(2, keys.argsort(1)[:, None, :].expand(B, T, C))  # padded columns stay at the end
    k = y.max(1, keepdim=True).values + 1
    keys = torch.rand(B, MAX_CLASSES, device=dev, generator=gen) + 2 * (torch.arange(MAX_CLASSES, device=dev) >= k)
    y = keys.argsort(1).gather(1, y)  # a bijection on [0, k)
    rows = torch.rand(B, T, device=dev, generator=gen).argsort(1)
    X = X.gather(1, rows[:, :, None].expand(B, T, C))
    y = y.gather(1, rows)
    present = torch.zeros(B, MAX_CLASSES, device=dev).scatter_(1, y[:, :n], 1.0)
    y_test = torch.where(present.gather(1, y[:, n:]) > 0, y[:, n:], -100)
    return X, torch.cat([y[:, :n], y_test], 1)


@torch.no_grad()
def thin_queries(X: Tensor, y: Tensor, n: int, cap: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """Keep all context rows and a uniform subset of independent training queries.

    The full synthetic table remains in the replay buffer; each replay draws new queries.
    Query rows never serve as attention keys, so retained outputs have unchanged context.
    """
    if cap <= 0 or X.size(1) - n <= cap:
        return X, y
    rows = torch.cat([torch.arange(n, device=X.device),
                      n + torch.randperm(X.size(1) - n, device=X.device, generator=gen)[:cap]])
    return X.index_select(1, rows), y.index_select(1, rows)


def _reserved_cpus(n_cores: int) -> set[int]:
    """The hardware threads of the last ``n_cores`` physical cores of this job's CPU set (with their HT siblings),
    or an empty set if the set is too small. Linux numbers the second hyperthread of core c as c + n_cpus / 2
    (on the H200 nodes: 0-17,98-111 and 128-145,226-239); no files are read."""
    try:
        allowed, half = os.sched_getaffinity(0), (os.cpu_count() or 0) // 2
    except AttributeError:
        return set()
    groups = [{c, c + half} for c in sorted(allowed) if c < half and c + half in allowed]
    if n_cores <= 0 or len(groups) < 4 * n_cores:
        return set()
    return set().union(*groups[-n_cores:])


def _lower_priority(_worker_id: int) -> None:
    """Prior workers yield the CPU to the training processes: 88 workers share 64 hardware threads with them, and
    a descheduled (or HT-sharing) training process leaves its GPU idle (it launches the kernels and runs DDP).
    Workers run at a lower priority and stay off ``_RESERVED_CORES`` physical cores (both hyperthreads), which
    the scheduler then gives to the training processes."""
    if _WORKER_NICE:
        os.nice(_WORKER_NICE)
    reserved = _reserved_cpus(_RESERVED_CORES)
    if reserved:
        os.sched_setaffinity(0, os.sched_getaffinity(0) - reserved)


def make_stream(batch_size: int, seed: int, rank: int, start: int, workers: int, group: int = 4,
                prefetch: int = 2, fresh=(1.0, 1.0), micro: int = 8):
    data = StepBatches(batch_size, seed, rank, start, group, fresh, micro)
    if workers == 0:
        return iter(data)
    return iter(torch.utils.data.DataLoader(data, batch_size=None, num_workers=workers, prefetch_factor=prefetch,
                                            pin_memory=True, persistent_workers=True, multiprocessing_context="spawn",
                                            worker_init_fn=_lower_priority))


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
    p.add_argument("--steps", type=int, default=8_000, help="length of the cosine schedule")
    p.add_argument("--batch-size", type=int, default=32, help="global, split across ranks")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8,
                   help="prior datasets sharing seq_len/train_size/features (>= and a multiple of micro batch)")
    p.add_argument("--fresh", type=float, default=1.0,
                   help="fresh prior micro-batches per rank and step (may be fractional); the rest of the step's "
                        "micro-batches are GPU-made views of recent fresh ones")
    p.add_argument("--fresh-long", type=float, default=None,
                   help="--fresh for the long-context prior phase (default: the same)")
    p.add_argument("--replay-buffer", type=int, default=4, help="fresh micro-batches kept for replay")
    p.add_argument("--prefetch", type=int, default=2,
                   help="batches prefetched per prior worker; 8 makes 88 workers generate 8 batches each during "
                        "the startup compile")
    p.add_argument("--train-query-cap", type=int, default=0,
                   help="uniformly subsample training queries per task; all context rows are retained; 0 disables")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--stride-until", type=int, default=4_000,
                   help="progressive resolution: the config's stride_bounds (one cell token per 2-3 columns of a "
                        "wide table) apply to the training steps before this one; from it on every column has "
                        "its token. 0: the stride for the whole run. Prediction never uses the stride")
    p.add_argument("--restart-steps", type=int, default=3_000,
                   help="length of each further cosine cycle after --steps, for runs that have not crossed by then")
    p.add_argument("--restart-lr", type=float, default=0.4, help="start of a further cycle as a fraction of --lr")
    p.add_argument("--restart-cycles", type=int, default=2, help="number of further cycles before the run gives up")
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=44, help="prior worker processes per rank (does not change the data)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snap-every", type=int, default=250, help="full-state snapshot period in steps (record grid: 250)")
    p.add_argument("--resume", default=None, help="snapshot to continue from exactly (schedule args come from it)")
    p.add_argument("--tiny", action="store_true", help="smoke tests")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile the model inside the timed run")
    p.add_argument("--muon-graph", action=argparse.BooleanOptionalAction, default=True,
                   help="capture the static Muon update in a CUDA graph; CPU remains eager")
    p.add_argument("--muon-bf16", action=argparse.BooleanOptionalAction, default=True, help="BF16 Newton-Schulz products; FP32 momentum and weights")
    p.add_argument("--limit-steps", type=int, default=None, help="research canary only; preserve the LR schedule")
    p.add_argument("--ddp-bucket-mb", type=float, default=8.0,
                   help="gradient all-reduce bucket size; smaller buckets overlap the collectives with the last "
                        "micro-batch's backward (NCCL P2P is disabled on this cluster, so the reduce is slow)")
    p.add_argument("--ddp-compress", choices=("bf16", "fp16", "none"), default="bf16",
                   help="compress the all-reduced gradient buckets (NCCL does not use P2P here, so the reduce "
                        "traffic is on the critical path; bf16 keeps the fp32 range)")
    p.add_argument("--ddp-static", action="store_true", help="DDP static_graph (same parameter set every step)")
    args = p.parse_args()
    ck = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if ck is not None:
        for k in SCHEDULE_ARGS:
            setattr(args, k, ck["args"].get(k, getattr(args, k) if k.startswith("restart_") else
                                         0 if k in ("train_query_cap", "stride_until") else False))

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
    model = Model(**(ck["config"] if ck is not None else dict(CONFIG, **(TINY if args.tiny else {})))).to(device)
    raw = model
    opt = (CapturedMuon if args.muon_graph else Muon)(raw.parameters(), lr=args.lr, bf16=args.muon_bf16)
    start = 0
    if ck is not None:
        assert ck["world"] == world, f"resume needs world size {ck['world']}: the data stream depends on it"
        raw.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optim"])
        start = ck["step"]
    # Exponential moving average of the weights. The eval sees the EMA weights (a single model, one forward
    # pass); the raw weights and the Muon moments are still what training continues from and what a resume uses.
    EMA_DECAY = 0.995
    ema = [p.detach().clone() for p in raw.parameters()]
    ema_names = [n for n, _ in raw.named_parameters()]
    if ck is not None and "ema_state_dict" in ck:
        for e, n in zip(ema, ema_names):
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
        # Regional compilation: every attention block and the cell embedding is compiled on its own (blocks of the
        # same structure share the compiled code). It compiles in about half the time of the whole model and its
        # steps are faster; the glue between the blocks stays eager.
        for m in raw.modules():
            if isinstance(m, (Block, CellEmbedding)):
                m.compile(dynamic=True, options={"shape_padding": False})
    if master:
        print(f"phase: model+opt ready {time.time() - t0:.1f}s", flush=True)
    # Data plan: of the rank's micro-batches of a step, ``--fresh`` come from the CPU prior and the rest are
    # GPU-augmented views (``augment``) of recent fresh micro-batches. With batch 32 that is one fresh and one
    # replayed micro-batch per rank and step; a replayed view trains as well as a fresh dataset (measured) and
    # halves the CPU load, which the cheaper stride steps would otherwise saturate.
    per_rank = args.batch_size // world
    n_micro = per_rank // args.micro_batch_size  # micro-batches per rank and step
    assert args.group_size == args.micro_batch_size, "--fresh counts groups of one micro-batch"
    fresh_plan = (args.fresh, args.fresh if args.fresh_long is None else args.fresh_long)
    stream = make_stream(per_rank, args.seed, rank, start, args.workers, args.group_size, args.prefetch, fresh_plan,
                         args.micro_batch_size)
    replay_buf = []  # [micro-batch, last use] of the newest fresh micro-batches, oldest first
    if master:
        print(f"phase: prior stream spawned {time.time() - t0:.1f}s", flush=True)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if "cuda" in device else nullcontext()
    if args.compile and "cuda" in device:
        # Compile (forward and backward) on a synthetic micro-batch while the prior workers start and fill their
        # queues: the regions are shape-generic (dynamic=True), so the real batches reuse them. Parameters,
        # optimizer state and the global RNG are untouched, and the gradients are dropped before DDP is attached.
        gen = torch.Generator(device=device)
        gen.manual_seed(1234567)
        Xw = torch.randn(args.micro_batch_size, 1000, 37, device=device, generator=gen)
        yw = torch.randint(0, 2, (args.micro_batch_size, 1000), device=device, generator=gen)
        with amp:
            lw = F.cross_entropy(raw(Xw, yw[:, :601]).flatten(0, 1).float(), yw[:, 601:].flatten())
        lw.backward()
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if master:
            print(f"phase: warmup compile done {time.time() - t0:.1f}s", flush=True)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[device],
                                                    bucket_cap_mb=args.ddp_bucket_mb,
                                                    gradient_as_bucket_view=True,
                                                    static_graph=args.ddp_static)
        if args.ddp_compress != "none":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks
            hook = ddp_hooks.bf16_compress_hook if args.ddp_compress == "bf16" else ddp_hooks.fp16_compress_hook
            model.register_comm_hook(state=None, hook=hook)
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
                "optim": opt.state_dict(), "step": step,
                "args": vars(args), "world": world, "time_s": None if ck is not None else round(elapsed, 2)}

    stride_bounds = raw.row.stride_bounds
    done, wait_sum = start, 0.0
    total_steps = args.steps + args.restart_steps * args.restart_cycles
    for step in range(start, min(total_steps, args.limit_steps) if args.limit_steps else total_steps):
        # Progressive resolution: the token stride of wide tables (``stride_bounds``) applies to the steps before
        # ``--stride-until``; from then on training sees every column's token, as prediction always does.
        raw.row.stride_bounds = () if args.stride_until and step >= args.stride_until else stride_bounds
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, args.steps, 0.01 * args.steps, args.lr, restart=args.restart_steps,
                                          restart_lr=args.restart_lr)
        model.train()
        t_batch = time.time()
        batch = next(stream)  # the step's micro-batches, pinned
        wait = time.time() - t_batch
        t_prof = [wait, 0.0, 0.0, 0.0, 0.0, 0.0]
        if master and step == start:
            print(f"phase: first prior batch {time.time() - t0:.1f}s (waited {time.time() - t_batch:.1f}s)"
                  f" d={torch.cat([m[2] for m in batch]).tolist()}", flush=True)
        tt = time.time()
        fresh = [(X.to(device, non_blocking=True), y.to(device, non_blocking=True).long(),
                  d.to(device, non_blocking=True), n) for X, y, d, _, n in batch]
        t_prof[2] = time.time() - tt
        # The step's fresh micro-batches enter the replay buffer (marked as just used); the rest of the step are
        # views of the least recently used buffer entries, so the uses of a dataset are spread over many steps.
        # Both ranks follow the same plan (the fresh counts and shapes of a step depend on (seed, step) only).
        for k, f in enumerate(fresh):
            replay_buf.append([f, step + k * 1e-3])
        del replay_buf[:max(0, len(replay_buf) - max(args.replay_buffer, len(fresh)))]
        views = []
        if len(fresh) < n_micro:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(np.random.SeedSequence([args.seed, rank, step, 1]).generate_state(1)[0]))
            for j in range(n_micro - len(fresh)):
                entry = min(replay_buf, key=lambda e: e[1])
                entry[1] = step + 0.5 + j * 1e-3
                views.append((*augment(*entry[0], gen=gen), entry[0][3]))
        micro = [(X, y, n) for X, y, _, n in fresh] + views
        query_gen = torch.Generator(device=device)
        query_gen.manual_seed(int(np.random.SeedSequence([args.seed, rank, step, 2]).generate_state(1)[0]))
        loss_sum = 0.0
        for i, (X, y, n) in enumerate(micro):
            X, y = thin_queries(X, y, n, args.train_query_cap, query_gen)
            sync = model.no_sync() if ddp and i < len(micro) - 1 else nullcontext()
            with sync:
                with amp:
                    logits = model(X, y[:, :n])
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), y[:, n:].flatten(),
                                           ignore_index=-100) / len(micro)
                loss.backward()
            loss_sum = loss_sum + loss.detach()
        t_prof[3] = time.time() - t_batch - wait - t_prof[1] - t_prof[2]
        # NOTE: no host sync per step. ``loss_sum`` stays a GPU scalar and is read only for the periodic log
        # line: a ``.item()``/``float()`` here would serialize the host behind the backward pass and expose the
        # optimizer/EMA launch time on the critical path (the GPU could not run ahead).
        tt = time.time()
        if args.clip > 0:
            nn.utils.clip_grad_norm_(raw.parameters(), args.clip)
        t_prof[4] = time.time() - tt
        tt = time.time()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t_prof[5] = time.time() - tt
        tt = time.time()
        torch._foreach_mul_(ema, EMA_DECAY)
        torch._foreach_add_(ema, [p.detach() for p in raw.parameters()], alpha=1 - EMA_DECAY)
        t_prof[5] += time.time() - tt
        done = step + 1
        elapsed = time.time() - t0
        wait_sum += wait
        if not master and done % args.log_every == 0:
            print(f"rank {rank} step {done}: data wait {wait_sum / args.log_every:.4f} s/step", flush=True)
            wait_sum = 0.0
        if master:
            entry = {"step": done, "time_s": round(elapsed, 2), "wait_s": round(wait, 4),
                     "prof": [round(x, 3) for x in t_prof]}
            if done % args.log_every == 0:
                loss_val = float(loss_sum)
                if not math.isfinite(loss_val):
                    raise FloatingPointError(f"loss {loss_val} at step {done}")
                entry["loss"] = loss_val
            log.write(json.dumps(entry) + "\n")
            if done % args.log_every == 0:
                log.flush()
                print(f"step {done}/{args.steps} loss {entry['loss']:.4f} lr {opt.param_groups[0]['lr']:.2e} "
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
