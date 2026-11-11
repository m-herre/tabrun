"""FROZEN. Task errors, the score r and the record criterion.

    python eval/metrics.py runs/NAME [--prev records/OLD]    # record check

err    = TabArena metric_error: 1 - ROC AUC (binary), log-loss (multiclass)
r      = exp(mean over tasks of log((err + EPS) / (err_catboost + EPS)));   target r <= 1 (CatBoost-default level)
run    = time (run.sh clock) at its first snapshot on the 250-step grid with r <= 1 (eval/watch.py -> crossing.json)
record = every seed in launched.txt (slurm/record.sh), seeds 0..k-1 with k >= 8, all cross; time = mean crossing
         time; to replace a record, the times must also be lower than the previous record's in a one-sided Welch
         t-test with p < 0.05, on the same GPU type
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind
from sklearn.metrics import log_loss, roc_auc_score

EPS = 1e-2  # above CatBoost's own seed noise on near-perfect tasks
TARGET = 1.0
MIN_SEEDS, P_MAX = 8, 0.05  # 8 seeds since 2026-11-11 (records 0-5: 3)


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


def load_record(root: str) -> list:
    """The crossing.json of every launched seed of a record attempt (a missing one counts as not crossed)."""
    root = Path(root)
    seeds = [int(x) for x in (root / "launched.txt").read_text().split()]
    out = []
    for s in seeds:
        f = root / f"seed{s}" / "crossing.json"
        out.append(dict(json.loads(f.read_text()), launched_seed=s) if f.exists() else
                   dict(crossed=False, launched_seed=s))
    return out


def record_check(crossings: list, prev: list | None = None) -> dict:
    from watch import GRID

    seeds = sorted(c["launched_seed"] for c in crossings)
    times = [c.get("time_s") for c in crossings]
    gpus = {c.get("gpu") for c in crossings}
    problems = [f"{len(seeds)} seeds launched, need >= {MIN_SEEDS}"] * (len(seeds) < MIN_SEEDS)
    problems += ["seeds must be 0..k-1, each launched once"] * (seeds != list(range(len(seeds))))
    problems += [f"seed {c['launched_seed']}: no crossing" for c in crossings if not c.get("crossed")]
    problems += [f"seed {c['launched_seed']}: grid {c.get('grid')} != {GRID}" for c in crossings
                 if c.get("crossed") and c.get("grid") != GRID]
    problems += [f"seed {c['launched_seed']}: run seed {c.get('seed')}" for c in crossings
                 if c.get("crossed") and c.get("seed") != c["launched_seed"]]
    problems += ["mixed GPU types"] * (len(gpus) > 1)
    ok = not problems
    out = dict(valid=ok, problems=problems, n=len(crossings), time_s=times, steps=[c.get("step") for c in crossings],
               r=[c.get("r") for c in crossings], gpu=sorted(map(str, gpus)),
               time_mean_s=float(np.mean(times)) if ok else None)
    if ok and prev:
        old = [c["time_s"] for c in prev]
        if {c.get("gpu") for c in prev} != gpus:
            out.update(valid=False, problems=["previous record ran on another GPU type"])
            return out
        p = ttest_ind(times, old, equal_var=False, alternative="less").pvalue
        out.update(prev_time_mean_s=float(np.mean(old)), p=float(p), beats_prev=bool(p < P_MAX))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="runs/NAME (holds launched.txt and seed<S>/crossing.json)")
    ap.add_argument("--prev", default=None, help="the current record's folder, same layout")
    a = ap.parse_args()
    print(json.dumps(record_check(load_record(a.root), load_record(a.prev) if a.prev else None), indent=1))
