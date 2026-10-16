"""FROZEN. Task errors, the score r and the record criterion.

    python eval/metrics.py runs/s*/crossing.json [--prev records/<old>/crossing-*.json]    # record check

err    = TabArena metric_error: 1 - ROC AUC (binary), log-loss (multiclass)
r      = exp(mean over tasks of log((err + EPS) / (err_catboost + EPS)));   target r <= 1 (CatBoost-default level)
run    = time (run.sh clock) at its first snapshot on the 250-step grid with r <= 1 (eval/watch.py -> crossing.json)
record = >= 3 seeds, all cross, time = mean crossing time; to replace a record, the times must also be lower than
         the previous record's in a one-sided Welch t-test with p < 0.05
"""
import json
import math

import numpy as np
from scipy.stats import ttest_ind
from sklearn.metrics import log_loss, roc_auc_score

EPS = 1e-3
TARGET = 1.0
MIN_SEEDS, P_MAX = 3, 0.05


def task_error(metric: str, y: np.ndarray, proba: np.ndarray) -> float:
    if metric == "roc_auc":
        return 1.0 - roc_auc_score(y, proba[:, 1])
    assert metric == "log_loss", metric
    return log_loss(y, proba, labels=np.arange(proba.shape[1]))


def size_bucket(n_train_orig: int) -> str:
    return "tiny" if n_train_orig <= 1_000 else "small" if n_train_orig <= 10_000 else "medium" \
        if n_train_orig <= 100_000 else "large"


def score(errors: dict, ref: dict, manifest: dict) -> dict:
    """r overall and per slice, plus the win rate against CatBoost-default."""
    tasks = {t["dataset"]: t for t in manifest["tasks"]}
    assert set(errors) == set(tasks), "every task must be scored"
    log_ratio = {k: math.log((errors[k] + EPS) / (ref[k]["error"] + EPS)) for k in tasks}
    slices = {"all": list(tasks)}
    for k, t in tasks.items():
        for s in ("binary" if t["n_classes"] == 2 else "multiclass", size_bucket(t["n_train_orig"]), t["task_type"]):
            slices.setdefault(s, []).append(k)
    return dict(
        r=math.exp(np.mean(list(log_ratio.values()))),
        win_rate=float(np.mean([errors[k] < ref[k]["error"] for k in tasks])),
        r_by_slice={s: math.exp(np.mean([log_ratio[k] for k in ks])) for s, ks in sorted(slices.items())},
        n_by_slice={s: len(ks) for s, ks in sorted(slices.items())},
    )


def record_check(crossings: list, prev: list | None = None) -> dict:
    from watch import GRID

    times = [c.get("time_s") for c in crossings]
    ok = (len(crossings) >= MIN_SEEDS and all(c["crossed"] and c.get("grid") == GRID for c in crossings)
          and None not in times and len({c.get("seed") for c in crossings}) == len(crossings))
    out = dict(valid=bool(ok), n=len(crossings), time_s=times, steps=[c.get("step") for c in crossings],
               r=[c.get("r") for c in crossings], time_mean_s=float(np.mean(times)) if ok else None)
    if ok and prev:
        old = [c["time_s"] for c in prev]
        p = ttest_ind(times, old, equal_var=False, alternative="less").pvalue
        out.update(prev_time_mean_s=float(np.mean(old)), p=float(p), beats_prev=bool(p < P_MAX))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("crossings", nargs="+")
    ap.add_argument("--prev", nargs="*", default=None)
    a = ap.parse_args()
    load = lambda fs: [json.load(open(f)) for f in fs]
    print(json.dumps(record_check(load(a.crossings), load(a.prev) if a.prev else None), indent=1))
