"""FROZEN. Task errors, the score r and the record criterion.

    python eval/metrics.py runs/a/eval.json runs/b/eval.json runs/c/eval.json    # record check over seeds

err   = TabArena metric_error: 1 - ROC AUC (binary), log-loss (multiclass)
r     = exp(mean over tasks of log((err + EPS) / (err_catboost + EPS)));   target r <= 1 (CatBoost-default level)
record: >= 3 seeds, every r <= 1, one-sided t-test of log r < 0 with p < 0.05; time = mean train_time_s
"""
import json
import math
import sys

import numpy as np
from scipy.stats import ttest_1samp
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


def record_check(results: list) -> dict:
    rs = [x["r"] for x in results]
    times = [x.get("train_time_s") for x in results]
    p = ttest_1samp(np.log(rs), 0.0, alternative="less").pvalue if len(rs) > 1 else float("nan")
    ok = len(rs) >= MIN_SEEDS and all(r <= TARGET for r in rs) and p < P_MAX and None not in times
    return dict(valid=bool(ok), n=len(rs), r=rs, r_mean=float(np.mean(rs)), p=float(p),
                train_time_s=times, train_time_mean_s=float(np.mean(times)) if None not in times else None)


if __name__ == "__main__":
    results = [json.load(open(f)) for f in sys.argv[1:]]
    print(json.dumps(record_check(results), indent=1))
