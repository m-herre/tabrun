<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="tabrun: a speedrun for tabular foundation models" src="assets/logo-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <img alt="record: 4.9 min" src="https://img.shields.io/badge/record-4.9%20min-eb6834">
  <img alt="from 3.06 h, 17x faster" src="https://img.shields.io/badge/record%200-3.06%20h-2a78d6">
  <img alt="target: CatBoost-default" src="https://img.shields.io/badge/target-CatBoost--default-52514e">
  <img alt="hardware: 2x RTX PRO 6000" src="https://img.shields.io/badge/hardware-2%C3%97%20RTX%20PRO%206000-52514e">
  <a href="LICENSE"><img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-52514e"></a>
</p>

**How fast can you train a tabular foundation model from nothing?** tabrun trains a tabular in-context classifier
from a random init, only on synthetic tables generated during the run, until it matches default CatBoost on 98
real classification tasks from TabArena. The clock counts everything from imports to the last snapshot. The
current record is **4.9 minutes** (mean over 8 seeds) on 2× RTX PRO 6000. The first record took 3.06 hours.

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
    <img alt="Mean crossing time per record: 3.06 h, 1.87 h, 1.42 h, 56 min, 39 min, 20 min, 11 min, 5 min" src="assets/records-light.svg" width="860">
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

### 1. Each record moves the whole learning curve to the left

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/curves-dark.svg">
    <img alt="r against wall-clock time for each record, log axes; each record reaches r = 1 earlier" src="assets/curves-light.svg" width="860">
  </picture>
</p>

Both axes are logarithmic. Each curve starts at the run's first snapshot (step 250), after imports, compilation
and the first training steps. The curves fall steeply at first and then approach r = 1 slowly: most of a run is
spent on the last few percent of r, so small gains in quality per step save a lot of time.

### 2. Equal to CatBoost on average, but not task by task

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/slices-dark.svg">
    <img alt="r per slice for record 6 at the crossing: multiclass 0.884, tiny 0.935, temporal 0.975, grouped 0.983, iid 1.003, binary 1.040, large 1.060" src="assets/slices-light.svg" width="860">
  </picture>
</p>

r = 1 is an average over very different tasks. At its crossing snapshot (error per task averaged over the 8 seeds),
record 6 has a lower error than CatBoost on 45 of the 98 tasks:

- **It is better on small and multiclass tasks.** These are the tasks where in-context learning on a prior has an
  advantage over boosting. Its best ratios are on `ghanas_indigenous_intel` (temporal split, multiclass, 0.43×
  CatBoost's error), `lung_cancer` (131 train rows, 500 features, 0.50×) and `audiology_diagnosis` (132 rows,
  61 categorical columns, 0.53×).
- **It is worse on binary tasks that are almost solved.** On `homeq_default_prediction`,
  `early_stage_diabetes_risk_prediction`, `thyroid_discordant` and `polish_companies_bankruptcy`, CatBoost has a
  1 − AUC between 0.007 and 0.036, and the model's error is 1.4 to 1.7 times higher. It is also worse on the
  widest and largest table, `santander_customer_transaction_prediction` (10k rows, 500 features).
- **Seeds vary.** Record 6's 8 seeds cross between 7.5 and 13.3 minutes. With 3 seeds, the Welch test only detected
  speed-ups of about 30% or more, which is why records now need 8 seeds.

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
   (`records/20261111_r5x8`, row "5 (8 seeds)"); record 6 is checked with `--prev records/20261111_r5x8`, record 7 with `--prev records/20261111_r6`.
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
uv run python eval/metrics.py runs/NAME --prev records/20261123_r7   # record check against record 7
sbatch slurm/eval.sbatch CKPT                     # eval any checkpoint
```

The record settings are the defaults in `train.py`, so the first command reproduces record 7 under a new run name.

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

- `--steps` sets the length of the cosine schedule; the run usually stops earlier, at its crossing.
- Snapshots hold the full state (weights, Muon momentum, step, args, world size). The watcher keeps only the
  bracket: the last snapshot above the target and the crossing one. A record folder is a copy of `runs/NAME`
  without the snapshots: `launched.txt`, `seed*/crossing.json`, `seed*/meta.json`, `seed*/code/`, logs.
- The prior stream is seeded per step from `(seed, rank, step)`, so it is the same for any `--workers` and
  `--resume SNAPSHOT --out NEW_DIR` continues a run exactly. To find the exact crossing step (research, not
  timed): resume from the `below` snapshot with `--snap-every 25` and run `eval/watch.py NEW_DIR --grid 25`.
  The time at that step is in the original run's `log.jsonl`.
- `eval/run_eval.py` writes `eval-<ckpt>.json` with r, the win rate against CatBoost, r per slice and the error
  of every task. `run.sh` writes `train.log` and `train_time.json` (wall time of the whole run).
- `run.sh` disables NCCL peer-to-peer transfers (`NCCL_P2P_DISABLE=1`), because 2-rank P2P returned wrong data on
  the record cluster. That rule is part of the frozen clock setup. It may cost a little speed on machines where P2P
  works.

## How the current record trains

This is the pipeline of record 7 (`train.py` and `prior.py` at the repository root). Each record's commit and
leaderboard row describe what it changed; this section describes the whole result.

**Run and clock.** `run.sh` starts the clock and launches two ranks with `torchrun`, one per GPU. Each rank starts 45
prior worker processes. Its training thread and autograd thread each get two CPU cores of their own (`--pin`), so the
workers cannot slow down the step. While the workers start, a forward/backward pass on a synthetic micro-batch
compiles the model. Each attention block and the cell embedding are compiled on their own with dynamic shapes, and
the Inductor autotune is kept short.

**Training data (`prior.py`, unchanged since record 6).** The tables are synthetic: TabICLv2's graph_scm prior
(random causal graphs with random functions, Kumaraswamy warping and random categorical and label converters),
generated on the CPU during the run. The tables of step s are seeded from `(seed, rank, s)`, so the stream does not
depend on the number of workers and a resume continues it exactly. The table shapes of a step depend only on
`(seed, s)`, so both ranks get the same amount of work.
- Steps 0-1,999: tables of up to 1,024 rows and 1-100 features, with 30-90% of the rows as the labelled context.
- From step 2,000 on (long-context phase): log-uniform 512-4,096 rows, at most 105k cells per table.
- Only a quarter of each step's tables are freshly generated. The others are views of the last 16 groups, made on
  the GPU: new column order, new class codes and a new context/query split of the rows. This halves the load on
  the prior workers, which would otherwise compete with the training threads for the CPU.

**Model (17.9M parameters, from the Kumo Tabular "small" architecture).**
1. *Cell embedding.* Each cell gets a Fourier embedding of its standardised value and the raw value (clipped and
   signed-log1p). It also gets two views computed from the labelled context of its column:
   - its centred rank among the context cells, which is invariant to monotone transformations, the way a tree's
     split thresholds are;
   - the local class evidence of its 16-bin rank neighbourhood: how much the class frequencies there differ from
     the column's marginal, shrunk towards zero. A context cell's own label is left out of its count, so it sees
     exactly what a query cell of the same value sees.
2. *Cell layers (3, width 64).* Column blocks are induced attention over the rows: 128 inducing points summarise
   the context rows of a column, and every cell of the column reads them. Row blocks attend across the features
   of a row and write 4 readout tokens. For the first 4,000 steps a wide table gets one cell token per 2-3 columns
   (training only; prediction uses every column).
3. *In-context transformer (8 layers, width 512).* One token per row; context rows carry their label embedding,
   and 16 learned unlabelled rows act as extra memory. The first 4 layers update context and query rows. The last
   4 refine only the queries against the fixed context from layer 4. Query rows never attend to each other.

**Optimisation.**
- Global batch 32: one pass of 16 tables per rank in the first phase, two passes of 8 in the long-context phase.
- Muon with matched AdamW RMS and weight decay 0.01. FP32 weights and momentum, BF16 Newton-Schulz products, the
  whole update as one CUDA graph. No gradient clipping.
- LR 1.2e-3, 1% warm-up, a 6,000-step cosine. A run that has not crossed by then continues with up to two restart
  cycles of 3,000 steps from 0.4× the LR.
- EMA of the weights (decay 0.995); snapshots hold both, evaluation and prediction use the EMA weights.
- DDP with BF16-compressed 8 MB buckets, no per-step host synchronisation.

**Prediction (`Model.predict`).** One forward pass of the EMA model per task. Before it, deterministic column rules
that use only the train rows, the train labels and `col_types`:
- for binary tasks, out-of-fold target encoding of categoricals with at least 50 levels;
- a robust asinh of numeric columns;
- up to 10 missingness indicator columns;
- date columns are dropped;
- per-column standardisation from the train rows, then mean imputation of missing cells.

**Where the time goes.** In the record-7 runs the first step comes at about 45 s (imports, worker start-up and
compilation). A step then takes about 45 ms until step 2,000, about 65 ms in the long-context phase while wide tables
are still strided, and about 85 ms after step 4,000. Seven of the 8 record seeds cross r = 1 between steps 3,000
and 4,750. One seed plateaued just above r = 1 and crossed only at step 6,750. Such stalls cost the most time and are the
main risk of the current recipe.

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
| `tools/baselines.py` | check | sanity models for the harness (class prior, released Kumo weights) |
| `tools/curve.py` | tool | r against step and clock for a run |
| `tools/readme_figures.py`, `tools/readme_logo.py` | tool | the README figures and logo in `assets/` |
| `slurm/record.sh` | frozen | launches the seeds and one watcher, launch ledger |
| `slurm/*.sbatch` | hardware | Slurm jobs for training, the watcher, eval, export and the CatBoost reference |
| `records/` | results | one folder per record: launch ledger, crossing, logs, eval JSONs and the exact code of every seed |

The eval data is not in git (see [Eval data](#eval-data)).

**Provenance.** Every seed folder in `records/` holds the exact `train.py` and `prior.py` that ran, and `meta.json`
holds their hash (`code_sha256`) and the hash of `pyproject.toml` + `uv.lock` (`env_sha256`). The root `train.py`
and `prior.py` are the record-7 code with comments and docstrings rewritten for this public release. The program
is the same (equal syntax trees without docstrings and help texts), but a new run's `code_sha256` will not match
`records/20261123_r7`. The `commit` field in the record files refers to the development history before the public
release, which was rewritten for this repository. Host names in the record files were replaced by `node-1` and
`node-2`, and local paths in the logs by relative ones.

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
  record.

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

If you use tabrun, please cite it. GitHub's "Cite this repository" button reads the same entry from
`CITATION.cff`.

```bibtex
@software{herre2026tabrun,
  author  = {Herre, Markus},
  title   = {{tabrun}: A Speedrun for Tabular Foundation Models},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/m-herre/tabrun},
  license = {Apache-2.0}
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
