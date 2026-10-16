"""One-time CatBoost-default reference on the frozen eval data -> eval/catboost_ref.json.

    uv run --group ref python tools/catboost_ref.py [--data $TABRUN_DATA] [--jobs 8] [--threads 8]

CatBoostClassifier() with default parameters on CPU, categorical columns passed as cat_features, 3 seeds; the
reference error of a task is the mean over seeds. Results are appended to eval/catboost_ref.jsonl as they finish,
so a rerun resumes.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from metrics import task_error  # noqa: E402
from run_eval import DEFAULT_DATA, load_task  # noqa: E402

SEEDS = (0, 1, 2)


def frame(X: np.ndarray, cat: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(X)
    for j in np.flatnonzero(cat):  # ordinal codes -> strings, missing -> its own category
        df[j] = pd.Series(np.where(np.isnan(X[:, j]), -1, X[:, j]).astype(np.int64)).astype(str)
    return df


def fit_task(data: str, entry: dict, seed: int, threads: int) -> dict:
    from catboost import CatBoostClassifier

    a = load_task(Path(data), entry)
    cat = list(np.flatnonzero(a["cat_mask"]))
    t = time.time()
    model = CatBoostClassifier(random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False)
    model.fit(frame(a["X_train"], a["cat_mask"]), a["y_train"], cat_features=cat)
    proba = np.zeros((len(a["y_test"]), entry["n_classes"]))
    proba[:, model.classes_.astype(int)] = model.predict_proba(frame(a["X_test"], a["cat_mask"]))
    return dict(dataset=entry["dataset"], seed=seed, error=task_error(entry["metric"], a["y_test"], proba),
                fit_s=round(time.time() - t, 2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    manifest = json.loads((ROOT / "eval" / "MANIFEST.json").read_text())
    log = ROOT / "eval" / "catboost_ref.jsonl"
    done = {(r["dataset"], r["seed"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    todo = [(e, s) for e in manifest["tasks"] for s in SEEDS if (e["dataset"], s) not in done]
    with ProcessPoolExecutor(args.jobs) as pool, open(log, "a") as f:
        futures = [pool.submit(fit_task, args.data, e, s, args.threads) for e, s in todo]
        for fut in as_completed(futures):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps(r), flush=True)

    rows = [json.loads(line) for line in log.read_text().splitlines()]
    ref = {}
    for e in manifest["tasks"]:
        rs = sorted((r for r in rows if r["dataset"] == e["dataset"]), key=lambda r: r["seed"])
        assert [r["seed"] for r in rs] == list(SEEDS), e["dataset"]
        ref[e["dataset"]] = dict(error=float(np.mean([r["error"] for r in rs])), errors=[r["error"] for r in rs],
                                 fit_s=float(np.mean([r["fit_s"] for r in rs])))
    (ROOT / "eval" / "catboost_ref.json").write_text(json.dumps(ref, indent=1) + "\n")
    print(f"wrote eval/catboost_ref.json ({len(ref)} tasks)")


if __name__ == "__main__":
    main()
