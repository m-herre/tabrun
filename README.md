<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="tabrun: a speedrun for tabular foundation models" src="assets/logo-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <img alt="Record of 2.3 minutes" src="https://img.shields.io/badge/record-2.3%20min-eb6834">
  <img alt="from 3.06 h, 79× faster" src="https://img.shields.io/badge/record%200-3.06%20h-2a78d6">
  <img alt="target: CatBoost-default" src="https://img.shields.io/badge/target-CatBoost--default-52514e">
  <img alt="hardware: 2x RTX PRO 6000" src="https://img.shields.io/badge/hardware-2%C3%97%20RTX%20PRO%206000-52514e">
  <a href="https://arxiv.org/abs/2612.48398"><img alt="arXiv: 2612.48398" src="https://img.shields.io/badge/arXiv-2612.48398-b31b1b"></a>
  <a href="LICENSE"><img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-52514e"></a>
</p>

**How fast can you train a tabular foundation model from nothing?** tabrun trains a tabular in-context classifier
from a random init, only on synthetic tables generated during the run, until it matches default CatBoost on 98
real classification tasks from TabArena. The clock runs from just before `torchrun` to the first passing snapshot.
The current record is **139.39 seconds** (2.3 minutes averaged over 8 seeds) on 2× RTX PRO 6000.
The first record took 3.06 hours.
The [technical report](https://arxiv.org/abs/2612.48398) ([PDF in this repository](report/main.pdf)) describes the rules, the records and what made them faster in four pages.

The format follows [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and the
[nanoTabPFN speedrun](https://github.com/borawhocodess/modded-nanotabpfn), which grew out of
[nanoTabPFN](https://github.com/automl/nanoTabPFN) (Pfefferle, Hog, Purucker and Hutter, 2025). tabrun changes
three things: a larger model family and prior (Kumo Tabular + the TabICLv2 prior), a harder target (CatBoost
instead of Random Forest, on the BeyondArena-lite tasks with their own grouped and temporal splits), and a
statistical record rule (8 seeds, one-sided Welch test). See [Credits](#credits-and-lineage).

> [!NOTE]
> tabrun is a hobby project and an open challenge, not a scientific contribution. The protocol has not been
> peer-reviewed, and the records are engineering results on one cluster. A model at r <= 1 here is not shown to be
> as good as CatBoost on tabular data in general. Read the [caveats](#caveats) before you draw conclusions from the
> numbers. New records are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/records-dark.svg">
    <img alt="Mean time fell from 3.06 h for record 0 to 4.9 min for record 7 and 2.3 min for record 8" src="assets/records-light.svg" width="860">
  </picture>
</p>

## Contents

- [What the records show](#what-the-records-show)
- [Leaderboard](#leaderboard)
- [Target](#target) and [rules](#rules)
- [Run it](#run-it): [setup](#setup), [eval data](#eval-data), [with Slurm](#with-slurm),
  [without Slurm](#without-slurm)
- [How the current record trains](#how-the-current-record-trains)
- [Caveats](#caveats)
- [Repository layout](#repository-layout)
- [Credits and lineage](#credits-and-lineage)
- [Citation](#citation) and [license](#license)

## What the records show

### 1. Time to reach the CatBoost target

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/curves-dark.svg">
    <img alt="Error ratio r over time for records 0 through 8, with both axes on a log scale" src="assets/curves-light.svg" width="860">
  </picture>
</p>

Both axes are logarithmic. Each curve starts at the run's first snapshot (step 250), after imports, compilation
and the first training steps. The curves fall steeply at first and then approach r = 1 slowly: most of a run is
spent on the last few percent of r, so small gains in quality per step save a lot of time.

### 2. How results vary across datasets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/slices-dark.svg">
    <img alt="Record 8 mean r at crossing on multiclass (0.896), binary (1.032), tiny (0.923) and large (1.058) tasks" src="assets/slices-light.svg" width="860">
  </picture>
</p>

Record 8 had lower error than CatBoost on **46 of 98 tasks** after averaging each task's error
across the eight seeds at their first passing checkpoints. The speedrun combines all 98 tasks using
the geometric mean of smoothed error ratios. A model can reach the target while losing on individual datasets.

- On the 25 multiclass tasks, the mean of the eight slice scores was **0.896**. On the 73 binary tasks it was **1.032**.
- The mean was 0.923 on tiny tables and 1.058 on large tables, grouped by the original training row count.
- Across seeds, the first passing time ranged from 120.16 to 164.13 seconds.

The figures are generated from the record folders by `tools/readme_figures.py` (`tools/readme_logo.py` writes the
logo).

## Leaderboard

Times are the mean crossing time over all launched seeds. Every record is checked against the previous one with a
one-sided Welch t-test (p < 0.05).

| # | time (mean of seeds) | seeds: crossing time / step | description | date | folder |
|---|------|------|-------------|------|--------|
| 0 | **3.06 h** (11,025 s) | 3.64 h / 13,750; 2.43 h / 9,250; 3.12 h / 11,750 | Kumo Tabular small architecture, TabICLv2 graph_scm prior (stage 1), Muon, `--steps 20000` | 2026-10-17 | `records/20261017_r0` |
| 1 | **1.87 h** (6,729 s) | 2.01 h / 11,750; 1.91 h / 10,750; 1.68 h / 9,750 | Batched FP32 Muon, direct constant-column detection, one loss sync per step, dynamic compiled training; same model/prior/schedule; 39% less time, Welch p = 0.0336 | 2026-10-17 | `records/20261017_r1` |
| 2 | **1.42 h** (5,117 s) | 1.23 h / 7,000; 1.73 h / 9,750; 1.31 h / 7,500 | Binary-enriched graph_scm prior, 12k cosine schedule at LR 0.0012, BF16 Muon products with FP32 weights/momentum; 24% less time, Welch p = 0.04275 | 2026-10-17 | `records/20261017_r2` |
| 3 | **0.94 h** (3,376 s) | 0.97 h / 7,000; 0.84 h / 6,250; 1.00 h / 7,250 | Found by an automated LLM-agent search: three-layer embedding, feature-count power 2, long-context prior for steps 2000..3499 (log-uniform 512..4096 rows, row-feature budget 105k), micro-batch 8, 44 workers/rank, 200 MB DDP bucket, train-column imputation; 34% less time, Welch p = 0.0405 | 2026-10-19 | `records/20261019_r3` |
| 4 | **0.65 h** (2,330 s) | 0.54 h / 4,750; 0.71 h / 6,250; 0.68 h / 6,000 | Found by an automated LLM-agent search: raw-value cell shortcut (clipped + signed-log1p values next to the Fourier embedding), CUDA-graph Muon, long-context phase extended to steps 2000..6499, less sklearn overhead in the prior filter, BF16 8 MB DDP buckets, no per-step host sync, replay; 31% less time, Welch p = 0.0075 | 2026-10-30 | `records/20261030_r4` |
| 5 | **0.34 h** (1,211 s) | 0.26 h / 3,000; 0.36 h / 4,250; 0.39 h / 4,500 | Prediction-time column rules (out-of-fold target encoding of high-cardinality categoricals on binary tasks, robust asinh of numeric columns, up to 10 missingness indicators, no date columns), 5k cosine schedule, rank-balanced prior shapes, regional + warm-up compilation, RoPE table once per forward, memory-efficient attention in the cell blocks, asynchronous pinned micro-batches; 48% less time, Welch p = 0.0055 | 2026-11-11 | `records/20261111_r5` |
| 5 (8 seeds) | **0.33 h** (1,189 s) | 0.28 h / 3,250; 0.30 h / 3,500; 0.28 h / 3,250; 0.37 h / 4,250; 0.34 h / 4,000; 0.43 h / 5,000; 0.34 h / 4,000; 0.30 h / 3,500 | Record-5 code re-measured under the 8-seed rule with `--steps 6000` (at 5,000 steps seed 5 would most likely not have crossed); the Welch reference for record 6 | 2026-11-11 | `records/20261111_r5x8` |
| 6 | **0.18 h** (653 s) | 0.18 h / 5,000; 0.13 h / 3,750; 0.18 h / 5,000; 0.22 h / 6,000; 0.17 h / 4,750; 0.17 h / 4,750; 0.20 h / 5,500; 0.22 h / 6,000 | Progressive column resolution: for the first 4,000 steps tables wider than 16/48 columns get one cell token per 2/3 columns (training only; prediction and later steps use every column), batch 32 with an 8k cosine, long-context prior phase from step 2,000 to the end, one fresh and one replayed micro-batch per rank and step, restart cosine cycles for runs that have not crossed after 8k steps (none needed); prior unchanged; 45% less time than record 5 (8 seeds), Welch p = 1.2e-5 | 2026-11-11 | `records/20261111_r6` |
| 7 | **0.08 h** (297 s) | 0.07 h / 3,500; 0.06 h / 3,000; 0.09 h / 4,500; 0.14 h / 6,750; 0.07 h / 4,000; 0.07 h / 3,500; 0.09 h / 4,750; 0.08 h / 4,250 | Found by an automated LLM-agent search: train-rank view of every cell and leave-one-out local class evidence per column bin as inputs, 16 learned unlabelled context rows in the ICL stack, 6k cosine, 8 ICL layers of which the last 4 refine the queries against a fixed context, flash attention in the column blocks, short Inductor autotune; for the host-bound 2-GPU step: one forward/backward pass of 16 tables per rank in phase 1, pinned trainer threads, a quarter fresh tables (replay of the last 16 groups), half-width cell stack, no gradient clip; prior unchanged; 55% less time than record 6, Welch p = 5.2e-6. Seeds 0-3 were evaluated after training (the first watcher could not find the eval data, the second no free GPU); the crossing clocks come from the snapshots as always | 2026-11-23 | `records/20261123_r7` |
| 8 | **0.04 h** (139.39 s) | 120.16 s / 2,000 · 131.51 s / 2,500 · 136.51 s / 2,500 · 144.79 s / 2,750 · 161.19 s / 3,000 · 164.13 s / 3,000 · 135.51 s / 2,500 · 121.34 s / 2,250 | **Shift-pair** starts with 768 rows and uses a single pass of 16 tables per GPU with at most 384 training queries per table. It overlaps compilation and adds pair and shifted triple histograms at prediction. Mean time fell 53.0% from record 7 (one-sided Welch p = 0.001174). | 2026-12-23 | [records/20261223_r8](records/20261223_r8) |

## Target

- **Eval:** the 98 classification tasks of BeyondArena `core2k & lite` (73 binary, 25 multiclass, up to 20 classes),
  split 0 of each task's own protocol (iid, grouped or temporal). Train and test are each capped at 10k rows
  (stratified), and features are capped at 500. Group columns are dropped and dates become numeric parts, as in
  TabArena's preprocessing. See `tools/export_ba.py` for the exact rules.
- **Error per task:** the TabArena `metric_error`: 1 - ROC AUC (binary), log-loss (multiclass).
- **Score:** `r = exp(mean_t log((err_t + 0.01) / (err_catboost_t + 0.01)))`. The reference is
  `CatBoostClassifier()` with default parameters, one fit per seed (no bagging), 3 seeds averaged, on exactly the
  frozen data; it has r = 1. A single fit is a little weaker than TabArena's bagged CatBoost-default.
- **Target:** r <= 1.0.

## Rules

1. Training data is synthetic and is generated inside the timed run. No real tables, no network, no files
   from `eval/`, `data/` or `$TABRUN_DATA` in `train.py` or `prior.py`.
2. No pretrained weights. Every record starts from a random init.
3. Inference is fixed. The harness calls `model.predict(X_train, y_train, X_test, col_types, n_classes)` once per
   task, in a worker process that never gets the test labels. `col_types` marks each column: 0 numeric, 1
   categorical (ordinal codes of the sorted train values; unseen in train = m; missing = NaN), 2 date (days since
   1970). How to use the types is up to the model. That call is one forward pass: no ensembling, no
   fine-tuning, no per-task tuning, no task-specific code paths. Test rows do not attend to each other.
4. The frozen files do not change: `run.sh`, `eval/*`, `tools/export_ba.py`, `tools/catboost_ref.py`,
   `slurm/record.sh`, `pyproject.toml`, `uv.lock`. Everything else may change: architecture, prior, optimizer,
   systems. `meta.json` of every run holds hashes of the code and the environment.
5. **Clock:** starts in `run.sh` just before `torchrun`. A run's time is the clock at its **first snapshot on the
   250-step grid with r <= 1**: the later of the time `train.py` writes into the snapshot and the time `run.sh`
   first sees the file on disk. This includes imports, compilation, prior generation, all training steps and the
   snapshot writes. Environment setup and eval are outside: `eval/watch.py` evaluates the snapshots on another GPU
   with the code copied at the start of the run, writes `crossing.json` and then `STOP`, and `train.py` stops at
   its next snapshot.
6. **Snapshot contract** for `train.py`: every 250 steps, write `snap-step<NNNNNN>.pt` with `config`, `state_dict`,
   `step`, `args` (with `seed`, `steps`) and `time_s` (seconds since `$TABRUN_T0`, at the end of that step), and
   stop when `STOP` exists. `load_model` must accept these files.
7. **Hardware:** `slurm/run.sbatch`: 2x RTX PRO 6000, 64 CPU cores, 256 GB RAM (watcher: 1 extra GPU).
8. **Record:** launch with `slurm/record.sh`, which logs every seed in `runs/NAME/launched.txt`. Every launched
   seed counts: seeds 0..k-1 with k >= 8, all must cross. The record time is the mean crossing time. To replace a
   record, the new times must also be lower than the previous record's in a one-sided Welch t-test with p < 0.05,
   on the same GPU type. `python eval/metrics.py runs/NAME --prev records/OLD` does the check. Records 0-5 were
   set under an earlier k >= 3 rule. The 8-seed rule (2026-11-11, `MIN_SEEDS` in `eval/metrics.py`) is a
   protocol decision: with 3 seeds and a seed-to-seed spread of 10-20% of the mean, the test only detected
   speed-ups of about 30% or more. The first 8-seed reference is the 8-seed re-measurement of the record-5 code
   (`records/20261111_r5x8`, row "5 (8 seeds)"). Check record 6 with `--prev records/20261111_r5x8`,
   record 7 with `--prev records/20261111_r6` and record 8 with `--prev records/20261123_r7`.
9. Not enforced by code (review): training reads no files besides the repo code, and `--seed` drives all
   randomness. A full sandbox (no data, no network) is planned.

## Run it

### Setup

You need Linux, [uv](https://docs.astral.sh/uv/), an NVIDIA driver for CUDA 12.8 and, for the record setup, two
GPUs for training plus one for the live evaluation. The step time depends on the CPU too: the record machine has 64
cores, and the prior is generated on the CPU during the run.

```bash
git clone https://github.com/m-herre/tabrun && cd tabrun
uv sync                                  # Python env in .venv: torch 2.9.1 + cu128, numpy, scipy, scikit-learn
```

### Eval data

The 98 eval tasks (about 110 MB of `.npz`) are not in this repository. Build them once with TabArena.
`tools/export_ba.py` downloads the BeyondArena tasks from Hugging Face, applies the frozen rules in its docstring,
writes one file per task and rewrites `eval/MANIFEST.json` with the sha256 of every file. Build in an environment of
its own, not in tabrun's `.venv`:

```bash
git clone https://github.com/autogluon/tabarena /path/to/tabarena && cd /path/to/tabarena
git checkout 590b351e                    # the TabArena version the data was exported with
uv venv --seed --python 3.12 && uv pip install --prerelease=allow -e "./packages/tabarena[benchmark]"
cd -                                     # back to tabrun
/path/to/tabarena/.venv/bin/python tools/export_ba.py --out data      # or: sbatch slurm/export.sbatch
git diff --exit-code eval/MANIFEST.json  # no output: your data is bit-identical to the frozen benchmark
```

If `git diff` shows changes, your export differs from the frozen data, for example through a different TabArena or
pandas version. Restore the frozen manifest with `git checkout eval/MANIFEST.json`. The harness then refuses the
differing files, so you can't use them for a record by mistake; please open an issue. The export needs a lot of
memory for the largest tasks (`slurm/export.sbatch` asks for 300 GB). The harness reads the data from `data/` in
the repository, or from `$TABRUN_DATA` if set.

### With Slurm

Set the partition and GPU type in `slurm/*.sbatch` for your cluster (they are hardware settings, not rules). Then:

```bash
slurm/record.sh NAME "0 1 2 3 4 5 6 7"            # one training job (2 GPUs) per seed + one watcher job (1 GPU)
uv run python tools/curve.py runs/NAME/seed0      # r against step and clock, live
uv run python eval/metrics.py runs/NAME --prev records/20261123_r7   # verify the record 8 improvement
sbatch slurm/eval.sbatch CKPT                     # eval any checkpoint
```

The default settings in `train.py` reproduce the record 8 recipe. To check the saved result without retraining,
run `uv run python eval/metrics.py records/20261223_r8 --prev records/20261123_r7`.
Use `--prev records/20261223_r8` for new attempts against record 8.

### Without Slurm

`slurm/record.sh` only launches `run.sh` once per seed and `eval/watch.py` once per run. On a single machine with
three GPUs, do the same by hand. Write every seed you start to `launched.txt`, because the record check counts them
all:

```bash
mkdir -p runs/NAME && echo 0 >> runs/NAME/launched.txt
CUDA_VISIBLE_DEVICES=0,1 ./run.sh runs/NAME/seed0 --seed 0 &       # timed training on 2 GPUs
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u eval/watch.py runs/NAME/seed0   # live eval on a third GPU
```

With only two GPUs, train first and evaluate afterwards. The crossing time comes from the clock stored in each
snapshot, so the watcher can also run after training: `.venv/bin/python eval/watch.py runs/NAME/seed0`. Without
the live watcher the run does not stop at its crossing. It trains to the end of its schedule and keeps every
snapshot (a few hundred MB each, with the optimizer state) until the watcher cleans up.

### Notes

- `--steps` sets the length of the cosine schedule. With a live watcher, training can stop early.
- Snapshots hold the model, EMA weights, Muon state, step, arguments and world size. For each crossing the watcher
  keeps the first passing snapshot and its predecessor. The record archive omits the snapshot files.
- The prior uses a separate seed for each `(seed, rank, step)`, independent of the worker count. A research run
  can resume with `--resume SNAPSHOT --out NEW_DIR`. The replay buffer starts empty on resume, so the subsequent
  updates can differ from an uninterrupted run. All record 8 seeds trained from scratch without resuming.
- `eval/run_eval.py` writes `eval-<ckpt>.json` with r, the win rate against CatBoost, r per slice and the error
  of every task. `run.sh` writes `train.log` and `train_time.json` (wall time of the whole run).
- `run.sh` disables NCCL peer-to-peer transfers (`NCCL_P2P_DISABLE=1`), because 2-rank P2P returned wrong data on
  the record cluster. That rule is part of the frozen clock setup. It may cost a little speed on machines where P2P
  works.

## How the current record trains

Record 8 keeps the 17.9M parameters and eight distinct in-context transformer blocks of record 7.
It reduces the work per training step and uses the labelled context to identify useful feature pairs at prediction time.

**Run and clock.** `run.sh` starts the timer before `torchrun`. Each of the two ranks starts 45 prior workers
and pins its training and autograd threads. Compilation starts from an empty cache per rank. While the rank
compiles the cell and row blocks, a helper compiles the column and in-context blocks on the same GPU
using synthetic tensors. The helper exits before the first update. The row blocks use a common compiled
graph and keep separate parameters. The timer includes all this work.

**Training data (`prior.py`, unchanged since record 6).** The tables are synthetic: TabICLv2's graph_scm prior
(random causal graphs with random functions, Kumaraswamy warping and random categorical and label converters),
generated on the CPU during the run. At step s, both ranks use the same table shapes from `(seed, s)`.
They generate distinct values using `(seed, rank, s)`.
- The first 1,500 steps use 768-row tables with 1–100 features. The labelled context takes 30–90% of the rows.
- After that, new tables draw 512–4,096 rows on a log-uniform scale, with a 105k-cell feature budget.
- Each rank generates a fresh group of 16 tables every fourth step. In between, it replays views of the
  last 16 groups with new column orders, class codes and context splits.
- Each training pass keeps all context rows and samples up to 384 query rows uniformly. Prediction uses all queries.

**Model (17.9M parameters, from the Kumo Tabular "small" architecture).**
1. *Cell embedding.* Each cell gets a Fourier embedding of its standardised value and the raw value (clipped and
   signed-log1p). It also gets two views computed from the labelled context of its column:
   - its centred rank among the context cells, which is invariant to monotone transformations, the way a tree's
     split thresholds are;
   - during training, a 16-bin histogram of class counts around that rank. The model uses the difference
     between local and overall class frequencies, shrunk towards zero. Both counts exclude a context cell's own label.
2. *Cell layers (3, width 64).* Column blocks are induced attention over the rows: 128 inducing points summarise
   the context rows of a column, and every cell of the column reads them. Row blocks attend across the features
   of a row and write 4 readout tokens. For the first 4,000 steps a wide table gets one cell token per 2-3 columns
   (training only; prediction uses every column).
3. *In-context transformer (8 layers, width 512).* One token per row; context rows carry their label embedding,
   and 16 learned unlabelled rows act as extra memory. The first 4 layers update context and query rows. The last
   4 refine only the queries against the fixed context from layer 4. Query rows never attend to each other.

**Optimisation.**
- Global batch 32, with one pass of 16 tables per rank in both phases.
- Muon with matched AdamW RMS and weight decay 0.01. FP32 weights and momentum, BF16 Newton-Schulz products, the
  whole update as one CUDA graph. No gradient clipping.
- LR 1.2e-3, 1% warm-up and a 6,000-step cosine schedule with no restart by default.
- Snapshots hold both raw weights and their exponential moving average (decay 0.995). Evaluation uses the latter.
- DDP with BF16-compressed 8 MB buckets, no per-step host synchronisation.

**Prediction (`Model.predict`).** One forward pass of the EMA model per task. Before it, deterministic column rules
that use only the train rows, the train labels and `col_types`:
- for binary tasks, out-of-fold target encoding of categoricals with at least 50 levels;
- a robust asinh of numeric columns;
- up to 10 missingness indicator columns;
- date columns are dropped;
- per-column standardisation from the train rows, then mean imputation of missing cells.

At prediction time the model computes class evidence in 128 rank bins per feature. It adds two
interaction features before the same learned projection.

1. For the three columns of a cell token, compute local class evidence on an 8 × 8 × 8 rank grid.
   Average it with the evidence on a second grid shifted by half a bin along every axis.
2. Select a partner for each column by scoring how the two columns' rank bins interact with class labels.
   Even context rows use partners chosen on odd rows and vice versa. All queries share the choice
   made on even rows. Stronger associations get more weight.

Only the labelled context supplies the bin counts and partner choices. When computing evidence for
a context row, each histogram subtracts that row's own label from its counts. The earlier categorical
target encoding can still carry information about that label through the encodings of other context rows.
Test rows never supply labels or affect one another.

Each interaction term has a coefficient of 0.7. The combined evidence is scaled by 1.4 and the attention
scale for the row blocks by 0.9. These constants apply to every task. Run
`uv run python -m tools.check_shift_pair` for the CPU checks.

**Where the time goes.** All seeds in both records reached step 2,000. At that step, record 8 took
25.1 seconds less on average and was closer to the target of r ≤ 1.

| Mean over eight seeds | Record 7 | Record 8 |
|---|---:|---:|
| Time through the first step | 44.4 s | 30.8 s |
| Time through step 2,000 | 136.0 s | 110.9 s |
| Score r at step 2,000 | 1.050 | 1.018 |
| First passing step | 4,281.25 | 2,562.50 |
| Time to first passing snapshot | 296.51 s | 139.39 s |

These comparisons combine several changes and include differences in machine load. For record 8, the
watcher evaluated snapshots after training. Each seed completed all 6,000 steps in 360.48–372.40 seconds.
The benchmark uses the clock at the first passing snapshot, as it does with a live watcher.

## Repository layout

| file | status | content |
|---|---|---|
| `train.py` | editable | model, Muon, training loop, `load_model` / `Model.predict` |
| `prior.py` | editable | on-the-fly synthetic prior (TabICLv2 graph_scm, CPU workers) |
| `run.sh` | frozen | clock start + `torchrun` |
| `eval/run_eval.py`, `eval/metrics.py` | frozen | harness, score, record check |
| `eval/watch.py` | frozen | evaluates grid snapshots, finds the crossing, stops the run |
| `eval/MANIFEST.json` | frozen | task list, shapes, sha256 of every task file |
| `eval/catboost_ref.json` | frozen | CatBoost-default error per task (mean of seeds 0-2); raw runs in `.jsonl` |
| `tools/export_ba.py` | frozen | one-time export of the eval data from TabArena |
| `tools/catboost_ref.py` | frozen | one-time CatBoost reference |
| `tools/check_port.py` | check | `train.Model` equals upstream Kumo Tabular on the released weights |
| `tools/check_shift_pair.py` | check | batch sizes, query cap, histograms, label exclusion and independent test queries |
| `tools/baselines.py` | check | sanity models for the harness (class prior, released Kumo weights) |
| `tools/curve.py` | tool | r against step and clock for a run |
| `tools/readme_figures.py`, `tools/readme_logo.py` | tool | the README figures and logo in `assets/` |
| `slurm/record.sh` | frozen | launches the seeds and one watcher, launch ledger |
| `slurm/*.sbatch` | hardware | Slurm jobs for training, the watcher, eval, export and the CatBoost reference |
| `report/` | docs | the technical report ([arXiv:2612.48398](https://arxiv.org/abs/2612.48398), `main.pdf`), its LaTeX source and `figures.py` |
| `records/` | results | one folder per record: launch ledger, crossing, logs, eval JSONs and the exact code of every seed |

The eval data is not in git (see [Eval data](#eval-data)).

**Provenance.** Every seed folder in `records/` holds the exact `train.py` and `prior.py` that ran, and `meta.json`
holds their hash (`code_sha256`) and the hash of `pyproject.toml` + `uv.lock` (`env_sha256`).
The root `train.py` and `prior.py` match the code saved for every seed of
[record 8](records/20261223_r8). The launch used the standard eight-seed command. After training, a separate watcher
evaluated the saved checkpoints. The archive retains the launch ledger, both timing sources, per-step logs,
training events, per-task scores and source hashes. Machine names are anonymised. Training logs omit system
diagnostics and machine-specific details. Evaluation files refer to the code and snapshots relative to
the record folder. Earlier records refer to commits from the original development history.

## Caveats

tabrun is a fun experiment with honest bookkeeping, not a validated benchmark. Things to keep in mind:

- **The test set is also the stopping rule.** A run stops at the first snapshot with r <= 1 on the same 98 tasks
  that define the target. There is no held-out task set, and every change, including those found by the automated
  search, was judged by r on these tasks. Later records may be partly fitted to this benchmark. Reaching r <= 1 here
  does not show that the model matches CatBoost on other data.
- **First passage of a noisy score.** r fluctuates from snapshot to snapshot, and the time to the *first* r <= 1
  rewards noise as well as progress. The 8-seed rule and the Welch test control the spread between seeds, not this
  effect.
- **A narrow benchmark.** Classification only, one split per task, train and test capped at 10k rows and 500
  features. The reference is a single default CatBoost fit (no bagging, no tuning), which is weaker than TabArena's
  bagged CatBoost-default. The score adds 0.01 to every error, which shrinks the ratios of near-perfect tasks.
- **Hardware-bound times.** All records ran on one cluster (2× RTX PRO 6000, 64 CPU cores). The step is bound by the
  host, so the CPU matters as much as the GPU. Times are not comparable across machines.
- **Fewer seeds early on.** Records 0-5 were set with 3 seeds; the 8-seed rule applies from record 6 on.
- **Rules checked by review.** Rules 1 and 9 (synthetic data only, no network, no other files, all randomness from
  `--seed`) are not enforced by a sandbox.
- **AI-assisted.** Much of the code was written with AI coding assistants. Records 3, 4 and 7 were found by an
  automated LLM-agent search over `train.py` and `prior.py`, then measured under the same rules as every other
  record. Record 8 was also developed with an AI coding assistant.

## Credits and lineage

tabrun builds on the work of others:

- **[nanoTabPFN](https://github.com/automl/nanoTabPFN)** by Alexander Pfefferle, Johannes Hog, Lennart Purucker and
  Frank Hutter showed that a TabPFN-style model can be trained from scratch with a short, readable script.
  **[modded-nanoTabPFN](https://github.com/borawhocodess/modded-nanotabpfn)** by Salih Bora Ozturk and contributors
  turned it into a speedrun (*Speedrunning Tabular Foundation Model Pretraining*, Ozturk, Pfefferle and Hutter,
  2026). tabrun's format comes from these two projects.
- **[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)** by Keller Jordan and contributors
  introduced the speedrun format and the [Muon](https://kellerjordan.github.io/posts/muon/) optimizer.
- **Model architecture:** [NVIDIA Kumo Tabular](https://arxiv.org/abs/2611.23001) (Qu, Hudovernik, Jurkovič et al.,
  2026), the "small" model (`NVIDIA/structured-data-models` @ f20f287, Apache-2.0). See `NOTICE`.
- **Prior, Muon setup and schedule:** [TabICLv2](https://github.com/soda-inria/tabicl) by Jingang Qu, David
  Holzmüller, Gaël Varoquaux and Marine Le Morvan (tabicl 2.2.0, BSD-3, see `LICENSE-tabicl`).
- **Benchmark:** the tasks and preprocessing come from [TabArena](https://github.com/autogluon/tabarena) (Erickson
  et al., 2025). The reference model is [CatBoost](https://catboost.ai) with default parameters.

## Citation

If you use tabrun, please cite the [technical report](https://arxiv.org/abs/2612.48398). GitHub's "Cite this repository" button reads the same entry from
`CITATION.cff`.

```bibtex
@misc{herre2026tabrun,
  title         = {{tabrun}: A Speedrun for Tabular Foundation Models},
  author        = {Markus Herre},
  year          = {2026},
  eprint        = {2612.48398},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.48398}
}
```

Please also cite the work tabrun builds on:

```bibtex
@misc{pfefferle2025nanotabpfn,
  title         = {nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN},
  author        = {Alexander Pfefferle and Johannes Hog and Lennart Purucker and Frank Hutter},
  year          = {2025},
  eprint        = {2511.03634},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2511.03634}
}

@misc{ozturk2026speedrunningtabularfoundationmodel,
  title         = {Speedrunning Tabular Foundation Model Pretraining},
  author        = {Salih Bora Ozturk and Alexander Pfefferle and Frank Hutter},
  year          = {2026},
  eprint        = {2606.03681},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.03681}
}

@inproceedings{qu2026tabiclv2,
  title     = {{TabICLv2}: A Better, Faster, Scalable, and Open Tabular Foundation Model},
  author    = {Qu, Jingang and Holzm{\"u}ller, David and Varoquaux, Ga{\"e}l and Le Morvan, Marine},
  booktitle = {International Conference on Machine Learning},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.11139}
}

@misc{erickson2025tabarena,
  title         = {TabArena: A Living Benchmark for Machine Learning on Tabular Data},
  author        = {Nick Erickson and others},
  year          = {2025},
  eprint        = {2506.16791},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2506.16791}
}

@misc{qu2026kumotabular,
  title         = {{NVIDIA Kumo Tabular}: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction},
  author        = {Jingang Qu and Valter Hudovernik and Martin Jurkovi{\v{c}} and Cedric Lorenz and David Holzm{\"u}ller and Federico Lopez and Dmitry Gordeev and Akihiro Nitta and Ramona Bendias and Ardrian Wong and Vedaant Jain and Vignesh Kothapalli and Gilberto Titericz Junior and Jure Leskovec and Matthias Fey},
  year          = {2026},
  eprint        = {2611.23001},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.23001}
}
}
```

## License

tabrun's own code is released under the [Apache License 2.0](LICENSE). `train.py` contains code adapted from NVIDIA
structured-data-models (Apache-2.0), and `prior.py` and the optimizer are adapted from tabicl (BSD-3-Clause, see
`LICENSE-tabicl`); see [`NOTICE`](NOTICE). The eval tasks are not distributed here: `tools/export_ba.py` builds
them from TabArena, and each dataset keeps its own license.
