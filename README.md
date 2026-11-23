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
- [Run it](#run-it)
- [Notes on records 3 to 5](#notes-on-records-3-to-5)
- [Repository layout](#repository-layout)
- [Credits and lineage](#credits-and-lineage)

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
   from `eval/` or `$TABRUN_DATA` in `train.py` or `prior.py`.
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

```bash
uv sync                                             # torch 2.9.1 + cu128
slurm/record.sh NAME "0 1 2 3 4 5 6 7" --steps N    # a training job (2 GPUs) per seed + one watcher job (1 GPU)
python tools/curve.py runs/NAME/seed0               # r against step and clock, live
python eval/metrics.py runs/NAME [--prev records/OLD]  # record check
sbatch slurm/eval.sbatch CKPT                       # eval any checkpoint
```

To reproduce record 5 (set under the 3-seed rule) with a fresh run name (the record settings are the defaults in
`train.py`; the watcher reads the eval data from `$TABRUN_DATA`):

```bash
bash slurm/record.sh NAME "0 1 2" --steps 5000
```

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

## Notes on records 3 to 5

<details>
<summary><b>Record 5</b>: prediction-time column rules, a 5k schedule and 25% faster steps</summary>

- **Prediction-time column rules.** `Model.predict` runs `preprocess` before the prior's standardisation. The
  rules are deterministic, the same for every task, and use only the train rows, the train labels and
  `col_types`; test rows stay independent of each other.
  - Binary tasks: a categorical column with at least 50 train levels becomes an out-of-fold smoothed target
    encoding (pseudo-count 10 towards the train positive rate; train rows are encoded from the other folds of a
    5-fold split by row index, test rows from all train rows; missing is a level of its own). The prior emits
    at most 9 levels, so ordinal codes over thousands of levels (amazon, kickstarter, ...) were noise.
  - Numeric columns: `asinh((x - median) / (IQR / 1.349))`, with a MAD fallback. The eval has tails of up to
    ~100 standard deviations; the prior (clamped at 4 sigma) never shows them, and after standardisation they
    squash the rest of the column.
  - Indicator columns for up to 10 columns with a train missing rate in [1%, 99%], most balanced first. The prior
    never emits NaN, and the train-mean imputation erased informative missingness.
  - Date columns are dropped: in temporal splits the test dates lie outside the train range.

  On the six record-4 bracket checkpoints, these rules alone lower r from 0.999 to 0.975 (paired, -2.4%).
- **Schedule.** A 5,000-step cosine instead of 12,000 steps. Record 4 crossed with the LR still at 47-67% of its
  peak; the shorter schedule anneals before the crossing. In dry runs of this code (same seed, same data
  stream), seed 1 crossed at step 5,250 with 12,000 steps and at 4,000 with 6,000; seed 0 at 3,750 with 12,000
  and 3,500 with 5,000.
- **Throughput.** The model, its numerics and the prior distribution are unchanged. Steps take 0.27 s before the
  long-context phase and 0.31 s in it (record 4: 0.36 s and 0.41 s), and the first step comes at ~70 s (record
  4: ~115 s).
  - Rank-balanced prior shapes: the group shapes (rows, train rows, features) of step s are drawn from
    `(seed, s)` alone, so both ranks get the same work in each step; their datasets stay different. Before, the
    rank with the smaller tables waited in the gradient all-reduce (about -18% step time).
  - Regional compilation: each attention `Block` and the `CellEmbedding` are compiled on their own
    (`dynamic=True`), and a forward/backward pass on a synthetic micro-batch compiles them while the prior
    workers start.
  - The RoPE table is computed once per forward instead of in every row block (-3.7% step time).
  - Memory-efficient SDPA in the cell blocks (head dim 32), where it beats flash attention (-1.4%).
  - The workers yield contiguous micro-batches, copied asynchronously from pinned memory (-0.7%).
  - The CUDA-graph Muon capture uses `capture_error_mode="thread_local"`, because the pin-memory thread
    allocates while the graph is captured.

The model (27.0M parameters), the prior, global batch 64, micro-batch 8, LR 0.0012, EMA 0.995 and one forward pass
of the EMA model at prediction are unchanged. Tried and dropped: weightless RMSNorm in the cell blocks (2.4% faster
steps but 1-3% worse r per step), a 256..1024-row first phase, asinh in the training prior, one-hot categoricals,
feature selection, a logit temperature and a context cap at prediction. The three-seed Welch p-value against
record 4 is 0.0055. The H200 dry runs are proxies only; the record times are from the official 2x RTX PRO 6000
run `runs/r5` (commit `62247c6`, `code_sha256` 564567722fbd2fa6, identical to the root `train.py` and `prior.py`).
The watcher of that run got a GPU only after training, so every seed trained the full 5,000 steps; the crossing
times come from the snapshot clock and do not depend on when the watcher ran.

</details>

<details>
<summary><b>Records 3 and 4</b>: found by an automated LLM-agent search</summary>

Record 4 (found by an automated LLM-agent search) added a raw-value cell shortcut (clipped and signed-log1p values next
to the Fourier embedding), CUDA-graph Muon, the long-context phase for steps 2000..6499, a cheaper prior filter,
BF16 8 MB DDP buckets, no per-step host synchronisation and batch replay, with a 12,000-step cosine; see its
commit.

Record 3 (found by an automated LLM-agent search) added a three-layer cell embedding, feature-count power 2, the long-context
phase for steps 2000..3499, micro-batch 8, 44 workers/rank and train-column imputation; see its commit.

</details>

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

The eval data (about 110 MB of `.npz`) is outside git, at `$TABRUN_DATA` (default
`/path/to/tabrun-data`). `run_eval.py` checks every file against the hashes in `MANIFEST.json`.
To rebuild the data: `sbatch slurm/export.sbatch` (needs the tabarena-latest environment and its data caches).

## Credits and lineage

tabrun builds on the work of others:

- **[nanoTabPFN](https://github.com/automl/nanoTabPFN)** by Alexander Pfefferle, Johannes Hog, Lennart Purucker and
  Frank Hutter showed that a TabPFN-style model can be trained from scratch with a short, readable script.
  **[modded-nanoTabPFN](https://github.com/borawhocodess/modded-nanotabpfn)** by Salih Bora Ozturk and contributors
  turned it into a speedrun (*Speedrunning Tabular Foundation Model Pretraining*, Ozturk, Pfefferle and Hutter,
  2026). tabrun's format comes from these two projects.
- **[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)** by Keller Jordan and contributors
  introduced the speedrun format and the [Muon](https://kellerjordan.github.io/posts/muon/) optimizer.
- **Model architecture:** NVIDIA Kumo Tabular "small" (`NVIDIA/structured-data-models` @ f20f287, Apache-2.0). See
  `NOTICE`.
- **Prior, Muon setup and schedule:** [TabICLv2](https://github.com/soda-inria/tabicl) by Jingang Qu, David
  Holzmüller, Gaël Varoquaux and Marine Le Morvan (tabicl 2.2.0, BSD-3, see `LICENSE-tabicl`), through
  nanotabiclv2-mainref.
- **Benchmark:** the tasks and preprocessing come from [TabArena](https://github.com/autogluon/tabarena) (Erickson
  et al., 2025). The reference model is [CatBoost](https://catboost.ai) with default parameters.

If you use tabrun, please also cite the work it builds on:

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

@misc{jordan2024muon,
  title  = {Muon: An optimizer for hidden layers in neural networks},
  author = {Keller Jordan and others},
  year   = {2024},
  url    = {https://kellerjordan.github.io/posts/muon/}
}
```
