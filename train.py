"""EDITABLE. Train a tabular in-context classifier from scratch on the on-the-fly prior (``prior.py``).

    torchrun --standalone --nproc_per_node=2 train.py --out runs/x      # what run.sh does (timed)

The eval harness only uses ``load_model(path)`` and ``Model.predict(...)``; everything else may change.

Model: the NVIDIA Kumo Tabular "small" architecture (structured-data-models @ f20f287, Apache-2.0, see NOTICE),
reduced to its training path: Fourier cell embedding -> interleaved column (induced attention over rows) and
row (attention over features + readout tokens) blocks -> ICL transformer over rows. Numerical cells only, no
KV cache, no ECOC (the head covers MAX_CLASSES directly). ``tools/check_port.py`` checks it against upstream.
Optimizer, schedule and data stream: TabICLv2 stage 1 (Muon, warmup-cosine).

The README ("How the current record trains") describes the current recipe. The leaderboard and the record
commits say what each record changed. In short:

Record 5: ``predict`` applies deterministic column rules first (``preprocess``: target encoding of
high-cardinality categoricals, robust asinh, missingness indicators, no date columns); training is faster through
rank-balanced prior shapes, regional + warm-up compilation, a cached RoPE table, memory-efficient attention in the
cell blocks and asynchronous micro-batch copies.

Record 6: progressive column resolution. In the first half of the cosine a wide table gets one cell token per 2-3
columns (``stride_bounds``, ``--stride-until``), which makes those steps ~1.5x cheaper; the second half and every
prediction use one token per column. Batch 32 (twice the updates per dataset), the long-context prior phase from a
quarter of the schedule to its end, half of every step's datasets are replayed views, and a run that has not
crossed by the end of the cosine continues with restart cycles (``lr_factor``).

Record 7 (found by an automated LLM-agent search, built on record 6):
  * a monotone-invariant view of every cell, its centred rank among the train cells of its column
    (``train_quantiles``, ``CellEmbedding.q_freq`` / ``q_lin``). It makes the model learn faster early (seed 0:
    r -3..-5 % at steps 1000-1500), and with it a 6000-step cosine moves the final anneal, which is what carries a
    run over r = 1, about 1500 steps earlier;
  * a label-derived local class evidence per cell: the smoothed departure of its column's class frequencies in a
    16-bin quantile neighbourhood from the column marginal (``local_class_evidence``,
    ``CellEmbedding.evidence_weight``), with each context cell's own label left out;
  * 16 learned unlabelled context rows in the ICL stack (``think_tokens``): extra keys every ICL layer may read,
    never queries, no label; still one model and one forward pass;
  * 8 ICL layers instead of 12 (``icl_layers``; they learn as fast per step and the steps are ~8 % cheaper);
    the last four refine the query rows against the fixed context of layer four (``icl_context_layers``);
  * flash attention in the column blocks (``COL_BACKENDS``), one memory layout for all column blocks
    (``UNIFY_COL_LAYOUT``) and a short Inductor autotune (``_short_autotune``), ~17 s off the warm-up compile;
  * systems for the 2-GPU step, which is bound by the host rather than by the GPUs (the Python thread that
    launches the GPU work shares cores with the prior workers, which run near their capacity):
      - phase 1 runs a rank's 16 tables in one forward/backward pass instead of two passes of 8
        (``--micro-batch-size``; one prior group, one table shape per step); the long-context phase keeps two
        passes of 8 tables with different shapes;
      - the trainer's threads are pinned to physical cores of their own (``--pin``, two cores per rank);
      - a quarter of the tables come fresh from the CPU prior instead of half (``--fresh-frac``), the rest are
        GPU-made views drawn from the last 16 groups (``--replay-buffer``);
      - the cell stack is half as wide (``cell_dim`` 64 with 2 heads);
      - no gradient clip (it never binds).

Record 8: start with 768 rows and switch to longer tables at step 1500. Both phases use one pass
of 16 tables per GPU, with at most 384 training queries per table. Overlap compilation of independent
blocks inside the timed run. Prediction adds shifted three-column and selected two-column histograms
to the existing evidence projection. Each prediction still uses a single forward pass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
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
_PRIOR_SWITCH = int(os.environ.get("TABRUN_PRIOR_SWITCH", "1500") or 0)
_PRIOR_SWITCH_END = int(os.environ.get("TABRUN_PRIOR_SWITCH_END", "0") or 0)
_TF_MIN = float(os.environ.get("TABRUN_TRAIN_FRAC_MIN", "0") or 0)
_TF_MAX = float(os.environ.get("TABRUN_TRAIN_FRAC_MAX", "0") or 0)
_WORKER_NICE = int(os.environ.get("TABRUN_WORKER_NICE", "0") or 0)
_RESERVED_CORES = int(os.environ.get("TABRUN_RESERVED_CORES", "2") or 0)  # physical cores kept free of workers
# Learned, unlabelled context rows in the ICL stack ("thinking rows"). The ICL transformer may read them as extra
# keys (they attend to the labelled context themselves) but not use them as queries; they carry no label and are
# part of the single model, so predict stays one forward pass and test rows stay independent.
_THINK = int(os.environ.get("TABRUN_THINK", "16") or 0)
# SDPA backends of the column blocks: 128 inducing points attend over the train rows of every
# column and every row over the points, i.e. hundreds to thousands of keys or queries, where the memory-efficient
# kernel's backward is slow; flash first (memory-efficient where flash cannot run). The row blocks (K + C' <~ 60
# keys per row) stay on the memory-efficient kernel. TABRUN_COL_FLASH=0: memory-efficient only (record 6).
COL_BACKENDS = ((SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)
                if os.environ.get("TABRUN_COL_FLASH", "1") == "1" else True)
UNIFY_COL_LAYOUT = os.environ.get("TABRUN_UNIFY", "1") == "1"  # see RowEmbedding.forward
# Predict-side winsorisation threshold. The old value (4 sigma, statistics from the train rows only) removed real
# signal on the frozen eval: a paired sweep on four checkpoints of the parent run measured r -1.0..-1.6 % when the
# winsorisation is replaced by plain train-row standardisation (threshold -> inf).
_CLAMP = float(os.environ.get("TABRUN_CLAMP", "1e6") or 1e6)
# Prediction-time column preprocessing (record 5), applied by ``predict`` before ``normalize``. Deterministic rules
# for every task, from the train rows (and train labels) and ``col_types`` only:
TE_MIN_LEVELS = 50  # binary tasks: categorical columns with >= this many train levels -> target encoding
TE_SMOOTH = 10.0  # pseudo-count towards the train positive rate
TE_FOLDS = 5  # train rows get out-of-fold encodings (row index mod TE_FOLDS); test rows use all train rows
MISS_IND_MAX = 10  # missingness indicator columns: at most this many ...
MISS_IND_MIN = 0.01  # ... of the columns whose train missing rate is within [MISS_IND_MIN, 1 - MISS_IND_MIN]
ASINH_CATEGORICAL = False  # also apply the robust asinh to (not target-encoded) categorical code columns
# icl_layers 8 (was 12). Seeds 0-3 (1 GPU): r at equal steps unchanged within noise.
# cell_dim 64 with 2 heads (was 128 with 4; the head stays 32 wide). See the module docstring.
CONFIG = dict(num_classes=MAX_CLASSES, cell_dim=64, embed_layers=3, embed_heads=2, inducing_points=128,
              group_size=3, frequencies=32, raw_features=True, readout_tokens=4, icl_dim=512, icl_layers=8, icl_heads=8,
              stride_bounds=(16, 48),  # training-only token stride of wide tables, see RowEmbedding.forward
              quantile_features=os.environ.get("TABRUN_QUANT", "1") == "1",  # train-rank view, see CellEmbedding
              class_evidence_bins=16, icl_context_layers=4,
              predict_bins=128, predict_evidence_gain=1.4, predict_row_scale=0.9, predict_interaction_gain=0.7,
              think_tokens=_THINK,  # learned unlabelled ICL context rows, see ICL.forward
              # labels in the column context only (early gain, merged with the default by step 1250; off)
              context_labels=os.environ.get("TABRUN_CTXLAB", "0") == "1",
              # column blocks (induced attention over the rows) only in the first ``col_layers`` cell layers
              # (None = every layer). Measured: 1 of 3 is 17 % cheaper per step but 6-7 % worse in log r (off).
              col_layers=int(os.environ.get("TABRUN_COL_LAYERS", "0")) or None)
TINY = dict(cell_dim=16, embed_layers=1, inducing_points=8, frequencies=4, icl_dim=64, icl_layers=1, icl_heads=2)

# ============================================================================================ model


class LogScale(nn.Module):
    """q * a_h * log(n_keys): length-aware attention temperature, one learned coefficient per head."""

    def __init__(self, heads: int, head_dim: int = 0, gate_hidden: int = 0, cap: int = 0, factor: float = 1.0):
        super().__init__()
        self.cap = cap
        self.factor = factor
        self.eval_factor = 1.0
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
        factor = self.factor if self.training else self.factor * self.eval_factor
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


def attend(q: Tensor, k: Tensor, v: Tensor, efficient=False) -> Tensor:
    """SDPA over [..., S, H, hd] with broadcast leading dims. ``efficient``: True = the memory-efficient kernel,
    which is faster than flash attention for the row blocks (head size 32, few keys); a tuple = these backends in
    order (the column blocks: flash first, see ``COL_BACKENDS``). Same exact attention either way."""
    batch = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3])
    q, k, v = (t.expand(*batch, *t.shape[-3:]).reshape(-1, *t.shape[-3:]).transpose(1, 2) for t in (q, k, v))
    if efficient is not False and q.is_cuda:
        with sdpa_kernel(list(efficient) if isinstance(efficient, tuple) else SDPBackend.EFFICIENT_ATTENTION):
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


@torch.no_grad()
def train_quantiles(x: Tensor, n_train: int) -> Tensor:
    """Centred mid-rank of every cell among the train cells of its column: x [B, R, C] -> [B, R, C] in
    [-sqrt(3), sqrt(3)] (unit variance for a column without ties). Missing cells take the train mean first (as in
    ``CellEmbedding``). A train cell's rank counts itself, a test cell is ranked against the train cells only, so a
    test cell equal to a train cell gets that train cell's value and test rows stay independent of each other.
    Ties (categorical codes, constant or padded columns) get the mid-rank, i.e. 0 for a constant column."""
    x = x.float()
    mean = x[:, :n_train].nanmean(1, keepdim=True).nan_to_num(0.0)
    x = torch.where(x.isnan(), mean, x).transpose(1, 2).contiguous()  # [B, C, R]
    s = x[:, :, :n_train].sort(-1).values.contiguous()
    rank2 = torch.searchsorted(s, x, side="left") + torch.searchsorted(s, x, side="right")
    return ((rank2.float() / n_train - 1.0) * math.sqrt(3.0)).transpose(1, 2)


@torch.no_grad()
def local_class_evidence(q: Tensor, y: Tensor, classes: int, bins: int) -> Tensor:
    """Smoothed local class frequencies minus marginal frequencies, in quantile bins.

    Quantiles use context values only. For a context cell, both frequencies omit its
    own label. Query cells read the whole context histogram and never update it.
    """
    ids = ((q * (0.5 / math.sqrt(3.0)) + 0.5) * bins).long().clamp_(0, bins - 1)
    return binned_evidence(ids, y, classes, bins)


@torch.no_grad()
def binned_evidence(ids: Tensor, y: Tensor, classes: int, bins: int) -> Tensor:
    """Local class evidence for integer bin IDs, including packed pairs and triples."""
    B, R, C = ids.shape
    n = y.size(1)
    joint_ids = ids[:, :n].transpose(1, 2) * classes + y[:, None]
    ones = torch.ones_like(joint_ids, dtype=torch.float32)
    hist = ones.new_zeros(B, C, bins * classes).scatter_add_(2, joint_ids, ones)
    hist = hist.unflatten(-1, (bins, classes))
    marginal_counts = hist[:, 0].sum(1)
    counts = hist[
        torch.arange(B, device=ids.device)[:, None, None],
        torch.arange(C, device=ids.device)[None, None, :],
        ids,
    ]
    own = F.one_hot(y, classes).to(counts.dtype)
    counts[:, :n] -= own[:, :, None]
    marginal = torch.cat([
        (marginal_counts[:, None] - own) / max(1, n - 1),
        (marginal_counts[:, None] / max(1, n)).expand(-1, R - n, -1),
    ], 1)[:, :, None]
    mass = counts.sum(-1, keepdim=True)
    # Shrink towards the marginal by eight pseudo-observations, and scale down
    # departures from the marginal when context evidence is sparse.
    return (counts - mass * marginal) / ((mass + 8) * (marginal + 0.01).sqrt())


@torch.no_grad()
def triple_evidence(q: Tensor, idx: Tensor, y: Tensor, classes: int) -> Tensor:
    """Use two rank grids for each three-column group, offset by half a bin.

    The shifted grid has two half-width edge bins on each axis. Both grids
    contribute input features to the same learned projection.
    """
    u = q[..., idx[:, :3]] * (0.5 / math.sqrt(3.0)) + 0.5
    total = 0.
    for offset, size in ((0., 8), (0.5, 9)):
        i, j, k = (u * 8 + offset).long().clamp_(0, size - 1).unbind(-1)
        total = total + binned_evidence((i * size + j) * size + k, y, classes, size**3)
    return total / 2


@torch.no_grad()
def interaction_scores(rank: Tensor, y: Tensor, bins: int) -> Tensor:
    """Score each column pair by its joint association with the context labels.

    Center rank-bin and class indicators and sum squared third moments.
    Subtract the diagonal of the squared sum to discount chance interactions
    in sparsely occupied bins. The diagonal also sets the normalization scale.
    """
    rows, cols = rank.shape
    ids = ((rank * (0.5 / math.sqrt(3.0)) + 0.5) * bins).long().clamp_(0, bins - 1)
    feat = rank.new_zeros(rows, cols, bins).scatter_(2, ids.unsqueeze(-1), 1.)
    feat -= feat.mean(0)
    labels = F.one_hot(y).float()
    labels -= labels.mean(0)
    energy = feat.square().sum(-1)
    diagonal = (energy.T @ (energy * labels.square().sum(-1, keepdim=True))).float()
    basis = feat.flatten(1)
    strength = rank.new_zeros(cols, cols)
    for label in labels.unbind(1):
        joint = basis.T @ (basis * label[:, None])
        strength += joint.view(cols, bins, cols, bins).float().square().sum((1, 3))
    return ((strength - diagonal) / (diagonal + 4.)).fill_diagonal_(-1.e4)


@torch.no_grad()
def selected_evidence(q: Tensor, y: Tensor, classes: int) -> Tensor:
    """One partner per column, chosen from labelled rows of the opposite parity.

    Test queries use the same partners as odd context rows. Each histogram
    uses all labelled rows and removes a context row's own contribution.
    """
    batch, rows, cols = q.shape
    n = y.size(1)
    if n < 8 or cols < 2:
        return q.new_zeros(batch, rows, cols, classes)
    if batch != 1:
        return torch.cat([selected_evidence(x[None], t[None], classes) for x, t in zip(q, y)])
    sample = min(8192, n // 2)
    bins = max(4, min(32, 2048 // cols, int(math.sqrt(sample / 4.))))
    resolution = max(8, min(64, 2 ** math.ceil(math.log2(math.sqrt(n / 16.)))))
    columns = torch.arange(cols, device=q.device)
    even = torch.arange(sample, device=q.device) * (n // 2) // sample * 2

    def evidence(chosen, stop):
        scores = interaction_scores(q[0, chosen], y[0, chosen], bins)
        confidence, partner = scores.max(1)
        weight = (confidence - 0.15).clamp_min(0.) / (confidence.clamp_min(0.) + 2.)
        idx = torch.stack((columns, partner), 1)
        u = q[:, :stop, idx] * (0.5 / math.sqrt(3.0)) + 0.5
        i, j = (u * resolution).long().clamp_(0, resolution - 1).unbind(-1)
        value = binned_evidence(i * resolution + j, y, classes, resolution**2)
        return value.mul_(weight[None, None, :, None])

    out = evidence(even, rows)
    out[:, :n:2] = evidence(even + 1, n)[:, :n:2]
    return out


class CellEmbedding(nn.Module):
    """Each cell plus the cells at column offsets 1, 3, ... (group) -> Fourier features -> D; train-mean imputation
    with a learned missingness projection.

    ``quantile_features``: a second, monotone-invariant view of every cell, its centred rank among the train cells
    of its column (``train_quantiles``), with Fourier features of its own (frequencies ``q_freq``) and a raw term,
    projected by ``q_lin``. A tree (the CatBoost reference) only sees the order of a column's values; the Fourier
    view of the standardised value has to learn every column's marginal shape (skew, heavy tails, discrete
    levels) through the column attention. ``q_lin`` starts at zero, so the model starts as the single-view one."""

    def __init__(self, dim: int, group_size: int, frequencies: int, raw_features: bool = False,
                 quantile_features: bool = False, evidence_classes: int = 0):
        super().__init__()
        self.group_size = group_size
        self.num_freq = nn.Parameter(torch.randn(group_size, frequencies))
        self.num_lin = nn.Linear(2 * frequencies, dim)
        self.nan_lin = nn.Linear(group_size, dim, bias=False)
        # Start exactly at the Fourier-only model without consuming initialization RNG.
        self.raw_weight = nn.Parameter(torch.zeros(dim, 2 * group_size)) if raw_features else None
        self.q_freq = self.q_lin = None
        if quantile_features:  # own generator (from the run's seed): the other parameters keep their init
            gen = torch.Generator().manual_seed(torch.initial_seed() + 7919)
            self.q_freq = nn.Parameter(torch.randn(group_size, frequencies, generator=gen))
            self.q_lin = nn.Linear(2 * frequencies + group_size, dim, bias=False)
            nn.init.zeros_(self.q_lin.weight)
        self.evidence_weight = nn.Parameter(torch.zeros(dim, evidence_classes)) if evidence_classes else None

    def forward(self, x: Tensor, n_train: int, idx: Tensor, q: Tensor | None = None,
                evidence: Tensor | None = None) -> Tensor:
        """x [B, R, C] -> [B, R, C', D]; ``idx`` [C', G] (``group_index``) are the columns of every token; ``q``
        [B, R, C] the cells' train ranks (``train_quantiles``, required with ``quantile_features``)."""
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
        if self.q_lin is not None:
            gq = q[..., idx].float()
            phase = gq.unsqueeze(-1) * self.q_freq
            feats = torch.cat([phase.sin(), phase.cos()], -1).sum(-2)
            out = out + F.linear(torch.cat([feats, gq], -1).to(out.dtype), self.q_lin.weight)
        if self.evidence_weight is not None:
            out = out + F.linear(evidence.to(out.dtype), self.evidence_weight)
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
                 readout_tokens, raw_features=False, stride_bounds=(), quantile_features=False,
                 context_labels=False, class_evidence_bins=0, col_layers=None, predict_bins=None,
                 predict_evidence_gain=1., predict_row_scale=1., predict_interaction_gain=0., **_):
        super().__init__()
        # ``col_layers``: the first ``col_layers`` of the ``embed_layers`` interleaved layers have a column block
        # (induced attention over the rows); the others are row blocks only. None (configs of records 0-6) = all.
        col_layers = embed_layers if col_layers is None else min(col_layers, embed_layers)
        self.stride_bounds = tuple(stride_bounds or ())
        self.cell = CellEmbedding(cell_dim, group_size, frequencies, raw_features=raw_features,
                                  quantile_features=quantile_features,
                                  evidence_classes=num_classes if class_evidence_bins else 0)
        self.class_evidence_bins = class_evidence_bins
        self.predict_bins = predict_bins or class_evidence_bins
        self.predict_evidence_gain = predict_evidence_gain
        self.predict_interaction_gain = predict_interaction_gain
        self.quantile_features = quantile_features
        self.y_emb = nn.Embedding(num_classes, cell_dim)
        # ``context_labels``: the label enters only the column-attention context (the train cells the inducing
        # points read), re-added in every layer, and not the cells that are embedded: a train row and a test row
        # with the same values get the same row embedding, and the ICL adds the label itself.
        self.ctx_y_emb = None
        if context_labels:
            gen = torch.Generator().manual_seed(torch.initial_seed() + 104729)
            self.ctx_y_emb = nn.Parameter(torch.randn(embed_layers - 1, num_classes, cell_dim, generator=gen))
        self.readout = nn.Parameter(torch.empty(readout_tokens, cell_dim))
        nn.init.trunc_normal_(self.readout, std=0.02)
        hd = cell_dim // embed_heads
        self.col_blocks = nn.ModuleList(InducedBlock(cell_dim, embed_heads, inducing_points,
                                                     efficient_attention=COL_BACKENDS)
                                        for _ in range(col_layers))
        self.row_blocks = nn.ModuleList(Block(cell_dim, embed_heads,
                                              LogScale(embed_heads, hd, 64, cap=_CAP_ROW,
                                                       factor=_LS_FACTOR_ROW or _LS_FACTOR),
                                              use_rope=True, efficient_attention=True)
                                        for _ in range(embed_layers))
        for block in self.row_blocks:
            block.scale.eval_factor = predict_row_scale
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
        q = train_quantiles(x, n) if self.quantile_features or self.class_evidence_bins else None
        evidence = None
        if self.class_evidence_bins:
            classes = self.y_emb.num_embeddings
            bins = self.class_evidence_bins if self.training else self.predict_bins
            evidence = local_class_evidence(q[..., idx[:, 0]], y, classes, bins)
            if not self.training:
                gain = self.predict_interaction_gain
                if gain:
                    if idx.size(1) >= 3:
                        evidence = evidence + gain * triple_evidence(q, idx, y, classes)
                    evidence = evidence + gain * selected_evidence(q, y, classes)
                evidence = evidence * self.predict_evidence_gain
        x = self.cell(x, n, idx, q, evidence)
        if self.ctx_y_emb is None:
            x = torch.cat([x[:, :n] + self.y_emb(y)[:, :, None], x[:, n:]], 1)
        readout = self.readout.expand(B, R, K, -1)
        # A spare position keeps both rotary slices shorter than the table
        # in every training layer, so their compiled shape guards agree.
        table = rope_table(K + x.size(2) + int(self.training), self.readout.size(1) // self.row_blocks[0].heads, x.device)
        if UNIFY_COL_LAYOUT and len(self.col_blocks) > 1:
            # give the first column block the memory layout of the later ones (the cell part of a
            # [B, R, K + C, D] row tensor). The compiled Block guards on input strides, so the first layer's column
            # blocks were two extra compiled variants (forward and backward) in the timed warm-up; values unchanged.
            x = torch.cat([readout.detach(), x], 2)[:, :, K:]
        for i, row in enumerate(self.row_blocks):
            if i < len(self.col_blocks):
                col = self.col_blocks[i]
                xc = x.transpose(1, 2)  # [B, C, R, D]: columns attend over rows (through inducing points)
                if self.ctx_y_emb is None:
                    xc = col(xc, xc[:, :, :n])
                else:
                    ye = self.y_emb(y) if i == 0 else F.embedding(y, self.ctx_y_emb[i - 1])
                    xc = col(xc, xc[:, :, :n] + ye[:, None])
                x = xc.transpose(1, 2)
            x = torch.cat([readout, x], 2)  # [B, R, K + C, D]: rows attend over their cells
            last = i == len(self.row_blocks) - 1
            # Give every row block a distinct contiguous query view. Only
            # the last layer's short slice requires a copy.
            length = K if last else x.size(2)
            query = x[:, :, :length].contiguous() if self.training else (x[:, :, :K] if last else x)
            x = row(query, x, table)
            readout, x = x[:, :, :K], x[:, :, K:]
        return self.norm(readout).flatten(-2)


class ICL(nn.Module):
    def __init__(self, num_classes, icl_dim, icl_layers, icl_heads, think_tokens: int = 0,
                 icl_context_layers: int | None = None, **_):
        super().__init__()
        full_layers = icl_layers - 1 if icl_context_layers is None else icl_context_layers
        self.context_layers = min(full_layers, icl_layers - 1)
        self.y_emb = nn.Embedding(num_classes, icl_dim)
        self.layers = nn.ModuleList(Block(icl_dim, icl_heads,
                                          LogScale(icl_heads, cap=_CAP_ICL, factor=_LS_FACTOR_ICL or _LS_FACTOR))
                                    for _ in range(icl_layers))
        self.norm = nn.RMSNorm(icl_dim)
        self.head = nn.Sequential(nn.Linear(icl_dim, 2 * icl_dim), nn.GELU(), nn.Linear(2 * icl_dim, num_classes))
        # ``think_tokens`` learned, unlabelled context rows: extra keys every ICL layer can read (they carry no
        # label). They are a single model, not an ensemble; the test rows still do not attend to each other.
        self.think = nn.Parameter(torch.empty(think_tokens, icl_dim)) if think_tokens else None
        if self.think is not None:
            nn.init.trunc_normal_(self.think, std=0.02)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:  # x [B, R, D] -> logits [B, R - n_train, num_classes]
        n = y.size(1)
        ctx = x[:, :n] + self.y_emb(y)
        if self.think is not None:
            ctx = torch.cat([ctx, self.think.expand(x.size(0), -1, -1)], 1)
        nk = ctx.size(1)
        x = torch.cat([ctx, x[:, n:]], 1)
        for i in range(self.context_layers):
            x = self.layers[i](x, x[:, :nk])
        # Refine each query against a shared contextual memory. The later layers each have their own
        # projections of this memory, and no query ever contributes a key.
        ctx, query = x[:, :nk], x[:, nk:]
        if self.context_layers < len(self.layers) - 1:
            query = query.contiguous()  # share the later layers' compiled query layout
        for i in range(self.context_layers, len(self.layers)):
            query = self.layers[i](query, ctx)
        return self.head(self.norm(query))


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
    ``CellEmbedding`` performs internally, so the forward pass is unchanged in every other respect (imputing instead of
    feeding raw NaNs measured ~2 % on the most-missing eval tasks)."""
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
    AdamW's update RMS (Moonlight). As in TabICLv2."""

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

    def __init__(self, batch_size: int, seed: int, rank: int, start: int, group=(8, 8), fresh=(1.0, 1.0),
                 micro=(8, 8)):
        super().__init__()
        self.batch_size, self.seed, self.rank, self.start, self.group = batch_size, seed, rank, start, group
        self.fresh, self.micro = fresh, micro  # (phase 1, long-context phase), as ``group``

    def __iter__(self):
        from prior import STAGE_CONFIG, STAGES, PriorDataset

        info = torch.utils.data.get_worker_info()
        w, W = (info.id, info.num_workers) if info else (0, 1)
        # Phase 1 uses a fixed length of 768 and skewed feature counts. Phase 2 (from
        # ``_PRIOR_SWITCH``) keeps the expected row-embedding work T * C roughly constant while trading features
        # for rows: seq_len is log-uniform 512..4096 and the per-group feature cap is budget / seq_len. This
        # exposes the ICL to the long contexts most of the eval tasks use, at the same average step cost. The
        # feature budget caps T * C so activation memory is bounded as well.
        base = dict(STAGES["stage1"], max_seq_len=768)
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
            f, group, micro = self.fresh[long_phase], self.group[long_phase], self.micro[long_phase]
            k = math.ceil((step + 1) * f - 1e-9) - math.ceil(step * f - 1e-9)
            n_fresh = group * (max(k, 1) if step == self.start else k)  # a run never starts empty
            if n_fresh == 0:
                yield []
                continue
            dataset = PriorDataset(**dict(stage, batch_size=n_fresh,
                                          max_classes=MAX_CLASSES, regression=False, config=STAGE_CONFIG,
                                          batch_size_per_gp=group,
                                          feature_budget=_FEATURE_BUDGET if long_phase else 0))
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 7_777_777, step]))
            n_groups = math.ceil(dataset.batch_size / min(dataset.batch_size_per_gp, dataset.batch_size))
            yield to_micro(dataset.get_batch(shapes=dataset.sample_group_shapes(rng, n_groups)), micro)


def to_micro(batch, micro: int) -> list:
    """The step's prior batch as contiguous micro-batches (X [m, T, max(2, d_max)], y [m, T], d [m], T, n). Clamp
    the feature count to >= 2: a size-1 dimension triggers dynamo's 0/1 specialisation, and the first micro-batch
    with one active feature would force a full recompile mid-run."""
    X, y, d, seq_lens, train_sizes = (t.to_padded_tensor(0.0) if t.is_nested else t for t in batch)
    # The stream already chooses a group size for each phase. Row count
    # alone cannot tell us which phase generated this group.
    out = []
    for Xm, ym, dm, Tm, nm in zip(*(t.split(micro) for t in (X, y, d, seq_lens, train_sizes))):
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
    or an empty set if the set is too small. Assumes the second thread of core c is c + n_cpus / 2."""
    try:
        allowed, half = os.sched_getaffinity(0), (os.cpu_count() or 0) // 2
    except AttributeError:
        return set()
    groups = [{c, c + half} for c in sorted(allowed) if c < half and c + half in allowed]
    if n_cores <= 0 or len(groups) < 4 * n_cores:
        return set()
    return set().union(*groups[-n_cores:])


def _reserved_cores() -> int:
    """Physical cores kept free of prior workers: ``_RESERVED_CORES`` for every rank (torchrun sets WORLD_SIZE,
    and the spawned workers inherit it)."""
    return _RESERVED_CORES * int(os.environ.get("WORLD_SIZE", "1") or 1)


def _trainer_cpus(rank: int, world: int) -> set[int]:
    """This rank's share of the reserved physical cores (both hyperthreads of each), or an empty set."""
    reserved = sorted(_reserved_cpus(_reserved_cores()))
    n = len(reserved) // 2  # physical core i is (reserved[i], reserved[i + n])
    per = n // max(world, 1)
    cores = range(rank * per, (rank + 1) * per)
    return {reserved[i] for i in cores} | {reserved[i + n] for i in cores}


def _lower_priority(_worker_id: int) -> None:
    """Prior workers yield the CPU to the training processes: 88 workers share 64 hardware threads with them, and
    a descheduled (or HT-sharing) training process leaves its GPU idle (it launches the kernels and runs DDP).
    Workers run at a lower priority and stay off ``_RESERVED_CORES`` physical cores (both hyperthreads), which
    the scheduler then gives to the training processes."""
    if _WORKER_NICE:
        os.nice(_WORKER_NICE)
    reserved = _reserved_cpus(_reserved_cores())
    if reserved:
        os.sched_setaffinity(0, os.sched_getaffinity(0) - reserved)


def make_stream(batch_size: int, seed: int, rank: int, start: int, workers: int, group=(8, 8),
                prefetch: int = 2, fresh=(1.0, 1.0), micro=(8, 8)):
    data = StepBatches(batch_size, seed, rank, start, group, fresh, micro)
    if workers == 0:
        return iter(data)
    return iter(torch.utils.data.DataLoader(data, batch_size=None, num_workers=workers, prefetch_factor=prefetch,
                                            pin_memory=True, persistent_workers=True, multiprocessing_context="spawn",
                                            worker_init_fn=_lower_priority))


def _short_autotune(memory_warmup_iters: int = 10, benchmark_iters: int = 20, max_benchmark_ms: int = 5) -> None:
    """Shorter GPU benchmarks for Inductor's kernel autotuning (startup only; the compiled code is the same kind).

    Inductor emits every Triton kernel with several launch configurations and, at the kernel's first call, times
    each of them on the GPU and keeps the fastest. That choice matters (with one fixed configuration per kernel
    the steps are 36 % slower), but the stock benchmark is long: per configuration it zeroes an L2-cache-sized
    buffer 100 times as a warm-up and then measures for up to 25 ms. For the ~141 autotuned kernels of this model
    that is 12.6 s of the 54 s warm-up compile, with the GPU otherwise idle. A 10-iteration warm-up and a 5 ms
    measurement pick configurations that run the training step at the same speed (measured: 41.1 / 54.7 /
    117.3 ms against 41.0 / 54.5 / 116.7 ms per micro-batch for three table shapes) in 2-3 s, i.e. ~10 s off the
    clock of every seed. If this torch build has a different benchmarking interface, the stock autotuning stays."""
    try:
        from torch._inductor.runtime import benchmarking

        stock = benchmarking.InductorBenchmarker.benchmark_gpu

        def benchmark_gpu(self, _callable, *args, **kwargs):
            kwargs.setdefault("memory_warmup_iters", memory_warmup_iters)
            kwargs.setdefault("benchmark_iters", benchmark_iters)
            kwargs.setdefault("max_benchmark_duration", max_benchmark_ms)
            return stock(self, _callable, *args, **kwargs)

        benchmarking.InductorBenchmarker.benchmark_gpu = benchmark_gpu
    except Exception:  # noqa: BLE001
        pass


class Saver:
    """Copies state to CPU (inside the clock) and writes it in a background thread (overlaps training)."""

    def __init__(self):
        self.thread, self.error = None, None
        self.cpus = None  # CPU set of the writer thread (the trainer's own cores stay free for the trainer)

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
                if self.cpus and background:
                    try:
                        os.sched_setaffinity(0, self.cpus)  # this thread only
                    except OSError:
                        pass
                torch.save(state, path + ".tmp")
                os.replace(path + ".tmp", path)
            except Exception as e:  # raised by the next wait()
                self.error = e

        self.thread = threading.Thread(target=write) if background else None
        self.thread.start() if background else write()


def warm_shared_row(row, device, generator):
    """Trace unequal query and key lengths first, assigning independent shape symbols."""
    layer = row.row_blocks[0]
    dim = row.readout.size(1)
    kv = torch.randn(8, 193, 23, dim, device=device, generator=generator, requires_grad=True)
    table = rope_table(kv.size(2) + 1, dim // layer.heads, device)
    layer(kv[:, :, :4].contiguous(), kv, table).float().sum().backward()
    row.zero_grad(set_to_none=True)


def compiler_helper(device, config, seed):
    """Compile the column and ICL blocks concurrently with the rank's cell and row blocks.

    The helper uses this rank's GPU and its fresh, timed compiler cache. It
    creates a separate model and synthetic inputs. Only compiled code is shared.
    """
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.optimize_ddp = False
    _short_autotune()
    torch.manual_seed(seed)
    model = Model(**config).to(device)
    for module in (*model.row.col_blocks.modules(), *model.icl.layers):
        if isinstance(module, Block):
            module.compile(dynamic=True, options={"shape_padding": False})
    x = torch.randn(8, 1000, 37, device=device)
    y = torch.randint(0, 2, (8, 1000), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x, y[:, :601])
        objective = F.cross_entropy(logits.flatten(0, 1).float(), y[:, 601:].flatten())
    objective.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(objective):
        raise ValueError("Nonfinite compiler test objective")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6_000,
                   help="length of the cosine schedule (6000: the train-rank view front-loads the learning, "
                        "and the final anneal below ~0.2 of the peak LR is what carries a run over r = 1)")
    p.add_argument("--batch-size", type=int, default=32, help="global, split across ranks")
    p.add_argument("--micro-batch-size", type=int, default=None,
                   help="tables per forward/backward pass in phase 1 (768-row tables). A prior group (tables "
                        "sharing rows, train rows and features) is one micro-batch. Default: the rank's whole "
                        "batch in one pass (the host time of a pass does not depend on its size, "
                        "and the host is what bounds the step)")
    p.add_argument("--micro-batch-size-long", type=int, default=16,
                   help="tables per pass (and per prior group) in the long-context phase")
    p.add_argument("--group-size", type=int, default=None, help="unused (kept for old command lines)")
    p.add_argument("--fresh", type=float, default=None,
                   help="fresh prior groups per rank and step (may be fractional); the rest of the step's "
                        "tables are GPU-made views of recent fresh ones. Default: from --fresh-frac")
    p.add_argument("--fresh-frac", type=float, default=0.25,
                   help="share of a rank's tables that come fresh from the CPU prior when --fresh "
                        "is not given. 0.25 on 2 GPUs: one fresh group of 16 tables every fourth step per rank "
                        "in both phases. At half of the "
                        "tables fresh (record 6) the prior workers ran near their capacity and competed with "
                        "the trainer for the CPU (see the module docstring)")
    p.add_argument("--fresh-long", type=float, default=None,
                   help="--fresh for the long-context prior phase (default: the same)")
    p.add_argument("--replay-buffer", type=int, default=16,
                   help="fresh micro-batches kept for replay (views of a group spaced out over "
                        "more updates train better; with a quarter of the tables fresh every group is viewed "
                        "three more times)")
    p.add_argument("--prefetch", type=int, default=6,
                   help="steps prefetched per prior worker. A worker makes a fresh group of 16 tables "
                        "(~7 s of work) about every 180 steps; 6 steps per worker put it 270 steps ahead of the "
                        "trainer (with 2 it was late: 8-10 ms of data wait per step)")
    p.add_argument("--train-query-cap", type=int, default=384,
                   help="uniformly subsample training queries per task; all context rows are retained; 0 disables")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--stride-until", type=int, default=4_000,
                   help="progressive resolution: the config's stride_bounds (one cell token per 2-3 columns of a "
                        "wide table) apply to the training steps before this one; from it on every column has "
                        "its token. 0: the stride for the whole run. Prediction never uses the stride")
    p.add_argument("--restart-steps", type=int, default=3_000,
                   help="length of each further cosine cycle after --steps, for runs that have not crossed by then")
    p.add_argument("--restart-lr", type=float, default=0.4, help="start of a further cycle as a fraction of --lr")
    p.add_argument("--restart-cycles", type=int, default=0, help="number of further cycles before the run gives up")
    p.add_argument("--clip", type=float, default=0.0,
                   help="global gradient-norm clip; 0 = off (the norm stays below 4, a clip at 10 "
                        "never binds and its norm reduction costs ~2 ms of every step)")
    p.add_argument("--workers", type=int, default=45,
                   help="prior worker processes per rank (does not change the data). Odd, so that the worker of "
                        "step s (s mod workers) is not tied to the parity of s: with a fresh group every second "
                        "step, an even count would leave half of the workers without work")
    p.add_argument("--pin", action=argparse.BooleanOptionalAction, default=True,
                   help="pin the trainer's threads to this rank's share of the reserved physical cores")
    p.add_argument("--worker-nice", type=int, default=0, help="niceness of the prior workers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snap-every", type=int, default=250, help="full-state snapshot period in steps (record grid: 250)")
    p.add_argument("--resume", default=None, help="snapshot to continue from exactly (schedule args come from it)")
    p.add_argument("--tiny", action="store_true", help="smoke tests")
    p.add_argument("--model", default="", help="research only: CONFIG overrides, e.g. 'embed_layers=4,icl_layers=8'")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile the model inside the timed run")
    p.add_argument("--overlap-compile", action=argparse.BooleanOptionalAction, default=True,
                   help="compile independent CUDA regions concurrently in the fresh per-rank cache")
    p.add_argument("--muon-graph", action=argparse.BooleanOptionalAction, default=True,
                   help="capture the static Muon update in a CUDA graph; CPU remains eager")
    p.add_argument("--muon-bf16", action=argparse.BooleanOptionalAction, default=True, help="BF16 Newton-Schulz products; FP32 momentum and weights")
    p.add_argument("--limit-steps", type=int, default=None, help="research canary only; preserve the LR schedule")
    p.add_argument("--ddp-bucket-mb", type=float, default=8.0,
                   help="gradient all-reduce bucket size in MB. Smaller buckets allow overlap with the backward "
                        "pass of the last micro-batch when NCCL P2P is disabled")
    p.add_argument("--ddp-compress", choices=("bf16", "fp16", "none"), default="bf16",
                   help="compress the all-reduced gradient buckets. BF16 keeps the FP32 range")
    p.add_argument("--ddp-static", action="store_true", help="DDP static_graph (same parameter set every step)")
    args = p.parse_args()
    ck = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if ck is not None:
        for k in SCHEDULE_ARGS:
            setattr(args, k, ck["args"].get(k, getattr(args, k) if k.startswith("restart_") else
                                         0 if k in ("train_query_cap", "stride_until") else False))
        if os.environ.get("TABRUN_RESUME_STEPS"):  # research only: branch a run onto another cosine length
            args.steps = int(os.environ["TABRUN_RESUME_STEPS"])

    ddp = "RANK" in os.environ
    if ddp:
        torch.distributed.init_process_group("nccl")
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{os.environ['LOCAL_RANK']}"
        torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, "cuda" if torch.cuda.is_available() else "cpu"
    master = rank == 0
    # Trainer pinning: the Python thread that launches the GPU work and the autograd engine's device thread get
    # this rank's reserved physical cores to themselves (the prior workers stay off them, ``_lower_priority``).
    # The device thread is created by the first backward and inherits the CPU set of its creator, so a dummy
    # backward runs while this thread is pinned; the thread itself is pinned after the warm-up compile.
    pin = _trainer_cpus(rank, world) if args.pin and "cuda" in device else set()
    full_cpus = os.sched_getaffinity(0) if pin else None
    if pin:
        try:
            os.sched_setaffinity(0, pin)
            torch.ones(1, device=device, requires_grad=True).sum().backward()
            os.sched_setaffinity(0, full_cpus)
        except OSError:  # CPU set not available to this process: run unpinned
            pin = set()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = float(os.environ.get("TABRUN_T0", time.time()))  # run.sh's clock start

    torch.manual_seed(args.seed)
    overrides = {k: int(v) for k, v in (kv.split("=") for kv in args.model.split(",") if kv)}
    model = Model(**(ck["config"] if ck is not None else {**CONFIG, **(TINY if args.tiny else {}), **overrides}))
    model = model.to(device)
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
    helper = None
    if args.compile:
        # A fresh per-rank cache keeps compilation inside the record clock.
        # Use the system temporary directory or the configured scratch disk.
        try:
            cache_root = tempfile.mkdtemp(prefix=f"tabrun-compile-r{rank}-",
                                          dir=os.environ.get("TABRUN_CACHE_ROOT"))
        except OSError:  # no local scratch: fall back to the run directory
            cache_root = os.path.join(os.path.abspath(args.out), f"compile-rank{rank}")
            os.makedirs(cache_root, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_root, "inductor")
        os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_root, "triton")
        if args.overlap_compile and "cuda" in device:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
            torch._inductor.config.compile_threads = 4
            helper = subprocess.Popen([sys.executable, "-B", __file__, "--compiler-helper", device,
                                       json.dumps(raw.config), str(args.seed)])
        torch._dynamo.config.optimize_ddp = False
        _short_autotune()
        # Regional compilation: every attention block and the cell embedding is compiled on its own (blocks of the
        # same structure share the compiled code). It compiles in about half the time of the whole model and its
        # steps are faster; the glue between the blocks stays eager.
        for m in raw.modules():
            if isinstance(m, (Block, CellEmbedding)):
                m.compile(dynamic=True, options={"shape_padding": False})
    if master:
        print(f"phase: model+opt ready {time.time() - t0:.1f}s", flush=True)
    # Data plan: of the rank's micro-batches of a step, ``--fresh`` come from the CPU prior and the rest are
    # GPU-augmented views (``augment``) of recent fresh micro-batches. With the default two ranks,
    # each rank generates a fresh group of 16 tables every fourth step and replays on the other steps.
    per_rank = args.batch_size // world
    micro = (min(args.micro_batch_size or per_rank, per_rank), min(args.micro_batch_size_long, per_rank))
    if args.fresh is None:  # groups per rank and step that carry ``--fresh-frac`` of the rank's tables
        fresh_plan = tuple(args.fresh_frac * per_rank / m for m in micro)
    else:
        fresh_plan = (args.fresh, args.fresh if args.fresh_long is None else args.fresh_long)
    if args.worker_nice:
        os.environ["TABRUN_WORKER_NICE"] = str(args.worker_nice)  # read by the spawned workers
    stream = make_stream(per_rank, args.seed, rank, start, args.workers, micro, args.prefetch, fresh_plan, micro)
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
        # Distinct sizes in the first trace get independent symbolic dimensions.
        Xw = torch.randn(8, 1000, 37, device=device, generator=gen)
        yw = torch.randint(0, 2, (8, 1000), device=device, generator=gen)
        with amp:
            warm_shared_row(raw.row, device, gen)
            lw = F.cross_entropy(raw(Xw, yw[:, :601]).flatten(0, 1).float(), yw[:, 601:].flatten())
        lw.backward()
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if helper is not None:
            try:
                if helper.wait(timeout=120):
                    raise RuntimeError("The compiler helper failed")
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()
                raise
            counters = torch._dynamo.utils.counters["inductor"]
            print(f"rank {rank} in-run graph hits {counters['fxgraph_cache_hit']} "
                  f"misses {counters['fxgraph_cache_miss']}", flush=True)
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
    if pin:
        try:
            os.sched_setaffinity(0, pin)
            saver.cpus = full_cpus - pin
            print(f"phase: rank {rank} trainer pinned to cpus {sorted(pin)}", flush=True)
        except OSError:
            pass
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
        n_tables = sum(f[0].size(0) for f in fresh)
        if n_tables < per_rank:
            # Views fill the step up to the rank's table count. One buffer entry is one micro-batch.
            gen = torch.Generator(device=device)
            gen.manual_seed(int(np.random.SeedSequence([args.seed, rank, step, 1]).generate_state(1)[0]))
            j = 0
            while n_tables < per_rank:
                entry = min(replay_buf, key=lambda e: e[1])
                entry[1] = step + 0.5 + j * 1e-3
                views.append((*augment(*entry[0], gen=gen), entry[0][3]))
                n_tables += entry[0][0].size(0)
                j += 1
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
    if len(sys.argv) == 5 and sys.argv[1] == "--compiler-helper":
        compiler_helper(sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
