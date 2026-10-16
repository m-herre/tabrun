# tabrun

A speedrun for tabular foundation models. Train a tabular in-context classifier from scratch, only on synthetic
data that is generated during the run. Reach CatBoost-default level on a frozen BeyondArena-lite classification
eval in the shortest end-to-end time on 2x RTX PRO 6000.

## Target

- **Eval:** the 98 classification tasks of BeyondArena `core2k & lite` (73 binary, 25 multiclass, up to 20 classes),
  split 0 of each task's own protocol (iid, grouped or temporal). Train and test are each capped at 10k rows
  (stratified), and features are capped at 500. See `tools/export_ba.py` for the exact rules.
- **Error per task:** the TabArena `metric_error`: 1 - ROC AUC (binary), log-loss (multiclass).
- **Score:** `r = exp(mean_t log((err_t + 1e-3) / (err_catboost_t + 1e-3)))`. CatBoost-default
  (`CatBoostClassifier()`, 3 seeds, on exactly the frozen data) has r = 1.
- **Target:** r <= 1.0.

## Rules

1. Training data is synthetic and is generated inside the timed run. No real tables, no network, no files
   from `eval/` or `$TABRUN_DATA` in `train.py` or `prior.py`.
2. No pretrained weights. Every record starts from a random init.
3. Inference is fixed. The harness calls `model.predict(X_train, y_train, X_test, cat_mask, n_classes)` once per
   task. That call is one forward pass: no ensembling, no fine-tuning, no per-task tuning.
4. The frozen files do not change: `run.sh`, `eval/*`, `tools/export_ba.py`, `tools/catboost_ref.py`.
   Everything else may change: architecture, prior, optimizer, systems.
5. **Clock:** `run.sh` measures from just before `torchrun` until `final.pt` is on disk. This includes imports,
   compilation, prior generation and all training steps. It does not include environment setup or eval.
6. **Hardware:** `slurm/run.sbatch`: 2x RTX PRO 6000, 64 CPU cores, 256 GB RAM.
7. **Record:** at least 3 seeds; every run has r <= 1; a one-sided t-test of log r < 0 gives p < 0.05;
   the record time is the mean `train_time_s`. A new record must be faster than the current record, with both
   rerun on the same node type. `python eval/metrics.py runs/*/eval-final.json` does the check.

## Records

| # | time | r (mean of seeds) | description | date | folder |
|---|------|-------------------|-------------|------|--------|
| 0 | tbd | tbd | Kumo Tabular small architecture, TabICLv2 graph_scm prior, Muon (stage 1) | | `records/` |

## Run

```bash
uv sync                                         # torch 2.9.1 + cu128
sbatch slurm/run.sbatch runs/my-run --steps N   # timed training, then eval
sbatch slurm/eval.sbatch runs/my-run/final.pt   # eval only
python eval/metrics.py runs/seed*/eval-final.json   # record check over seeds
```

`run.sh` writes `train_time.json` and `train.log`. `eval/run_eval.py` writes `eval-<ckpt>.json` with r, the
win rate against CatBoost, r per slice and the error of every task.

## Layout

| file | status | content |
|---|---|---|
| `train.py` | editable | model, Muon, training loop, `load_model` / `Model.predict` |
| `prior.py` | editable | on-the-fly synthetic prior (TabICLv2 graph_scm, CPU workers) |
| `run.sh` | frozen | timer + `torchrun` |
| `eval/run_eval.py`, `eval/metrics.py` | frozen | harness, score, record check |
| `eval/MANIFEST.json` | frozen | task list, shapes, sha256 of every task file |
| `eval/catboost_ref.json` | frozen | CatBoost-default error per task (mean of seeds 0-2); raw runs in `.jsonl` |
| `tools/export_ba.py` | frozen | one-time export of the eval data from TabArena |
| `tools/catboost_ref.py` | frozen | one-time CatBoost reference |
| `tools/check_port.py` | check | `train.Model` equals upstream Kumo Tabular on the released weights |
| `tools/baselines.py` | check | sanity models for the harness (class prior, released Kumo weights) |

The eval data (about 110 MB of `.npz`) is outside git, at `$TABRUN_DATA` (default
`/path/to/tabrun-data`). `run_eval.py` checks every file against the hashes in `MANIFEST.json`.
To rebuild the data: `sbatch slurm/export.sbatch` (needs the tabarena-latest environment and its data caches).

## Credits

- The model architecture is NVIDIA Kumo Tabular "small" (`NVIDIA/structured-data-models` @ f20f287, Apache-2.0).
  See `NOTICE`.
- The prior, Muon and the schedule come from TabICLv2 (tabicl 2.2.0, BSD-3, see `LICENSE-tabicl`), through
  nanotabiclv2-mainref.
