# tabrun

A speedrun for tabular foundation models. Train a tabular in-context classifier from scratch, only on synthetic
data that is generated during the run. Reach CatBoost-default level on a frozen BeyondArena-lite classification
eval in the shortest end-to-end time on 2x RTX PRO 6000.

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
   seed counts: seeds 0..k-1 with k >= 3, all must cross. The record time is the mean crossing time. To replace a
   record, the new times must also be lower than the previous record's in a one-sided Welch t-test with p < 0.05,
   on the same GPU type. `python eval/metrics.py runs/NAME --prev records/OLD` does the check.
9. Not enforced by code (review): training reads no files besides the repo code, and `--seed` drives all
   randomness. A full sandbox (no data, no network) is planned.

## Records

| # | time (mean of seeds) | seeds: crossing time / step | description | date | folder |
|---|------|------|-------------|------|--------|
| 0 | **3.06 h** (11,025 s) | 3.64 h / 13,750; 2.43 h / 9,250; 3.12 h / 11,750 | Kumo Tabular small architecture, TabICLv2 graph_scm prior (stage 1), Muon, `--steps 20000` | 2026-10-17 | `records/20261017_r0` |
| 1 | **1.87 h** (6,729 s) | 2.01 h / 11,750; 1.91 h / 10,750; 1.68 h / 9,750 | Batched FP32 Muon, direct constant-column detection, one loss sync per step, dynamic compiled training; same model/prior/schedule; 39% less time, Welch p = 0.0336 | 2026-10-17 | `records/20261017_r1` |
| 2 | **1.42 h** (5,117 s) | 1.23 h / 7,000; 1.73 h / 9,750; 1.31 h / 7,500 | Binary-enriched graph_scm prior, 12k cosine schedule at LR 0.0012, BF16 Muon products with FP32 weights/momentum; 24% less time, Welch p = 0.04275 | 2026-10-17 | `records/20261017_r2` |
| 3 | **0.94 h** (3,376 s) | 0.97 h / 7,000; 0.84 h / 6,250; 1.00 h / 7,250 | Found by an automated LLM-agent search: three-layer embedding, feature-count power 2, long-context prior for steps 2000..3499 (log-uniform 512..4096 rows, row-feature budget 105k), micro-batch 8, 44 workers/rank, 200 MB DDP bucket, train-column imputation; 34% less time, Welch p = 0.0405 | 2026-10-19 | `records/20261019_r3` |
| 4 | **0.65 h** (2,330 s) | 0.54 h / 4,750; 0.71 h / 6,250; 0.68 h / 6,000 | Found by an automated LLM-agent search: raw-value cell shortcut (clipped + signed-log1p values next to the Fourier embedding), CUDA-graph Muon, long-context phase extended to steps 2000..6499, less sklearn overhead in the prior filter, BF16 8 MB DDP buckets, no per-step host sync, replay; 31% less time, Welch p = 0.0075 | 2026-10-30 | `records/20261030_r4` |

## Run

```bash
uv sync                                             # torch 2.9.1 + cu128
slurm/record.sh NAME "0 1 2" --steps N              # a training job (2 GPUs) per seed + one watcher job (1 GPU)
python tools/curve.py runs/NAME/seed0               # r against step and clock, live
python eval/metrics.py runs/NAME [--prev records/OLD]  # record check
sbatch slurm/eval.sbatch CKPT                       # eval any checkpoint
```

To reproduce record 4 with a fresh run name (the record settings are the defaults in `train.py`):

```bash
bash slurm/record.sh NAME "0 1 2" --steps 12000
```

Record 4 comes from an automated LLM-agent search, seeded from record 3
via the round's systems base (round 2 node n001). Changes against record 3:

- Model: a non-periodic raw-value shortcut. For the cells the Fourier embedding groups, values clipped to
  [-10, 10] and signed `log1p` values are projected into the cell representation by a zero-initialised 128x6
  matrix (768 parameters, no extra init RNG).
- Optimizer: the local Muon update is captured in a CUDA graph after two eager steps (LR is a device scalar).
  FP32 weights/momentum and BF16 Newton-Schulz products stay.
- Prior: the long-context phase (log-uniform 512..4096 rows, 105k row-feature budget) runs for steps 2000..6499
  instead of 2000..3499. The prior's CPU cost drops without changing its distribution: sklearn parameter
  validation is skipped and constructor signatures are cached in the predictability filter.
- Systems: two physical cores kept free of prior workers, BF16 8 MB DDP buckets, no per-step host
  synchronisation, no unused second EMA, prefetch 2, batch replay.

Global batch 64, micro-batch 8, LR 0.0012, 12,000-step cosine, EMA 0.995 and one forward pass of the EMA model at
prediction are unchanged. The three-seed Welch p-value against record 3 is 0.0075. The root `train.py` and
`prior.py` are byte-identical to every seed's archived `code/` copies (`code_sha256` 9120b92fb9b8e498); launch
metadata names commit `750bb2a` with these files uncommitted on top. The H200 search scores are proxies only;
the record times are from the official 2x RTX PRO 6000 run `runs/mix2_n003`.

Record 3 (found by an automated LLM-agent search) added a three-layer cell embedding, feature-count power 2, the long-context
phase for steps 2000..3499, micro-batch 8, 44 workers/rank and train-column imputation; see its commit.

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

## Layout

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
| `slurm/record.sh` | frozen | launches the seeds and one watcher, launch ledger |

The eval data (about 110 MB of `.npz`) is outside git, at `$TABRUN_DATA` (default
`/path/to/tabrun-data`). `run_eval.py` checks every file against the hashes in `MANIFEST.json`.
To rebuild the data: `sbatch slurm/export.sbatch` (needs the tabarena-latest environment and its data caches).

## Credits

- The model architecture is NVIDIA Kumo Tabular "small" (`NVIDIA/structured-data-models` @ f20f287, Apache-2.0).
  See `NOTICE`.
- The prior, Muon and the schedule come from TabICLv2 (tabicl 2.2.0, BSD-3, see `LICENSE-tabicl`), through
  nanotabiclv2-mainref.
