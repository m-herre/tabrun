"""One-time export of the frozen eval data: BeyondArena core2k & lite & classification (98 tasks), split 0.

    TABARENA_CACHE=~/.cache/tabarena-latest <tabarena-latest venv>/bin/python tools/export_ba.py --out $TABRUN_DATA

Writes one ``<dataset>.npz`` per task and ``eval/MANIFEST.json``. The rules below are frozen; changing them
changes the benchmark. Order per task:
  1. split 0 (fold 0, repeat 0) of the task's own protocol (iid / grouped / temporal)
  2. stratified subsample of train and test to <= 10k rows each (seed 0)
  3. labels 0..K-1 from the train classes; test rows with an unseen label are dropped
  4. the task's group columns (``group_on``) are dropped, as TabArena's preprocessing does
  5. column types (stored as col_types: 0 numeric, 1 categorical, 2 date): category -> categorical,
     bool / numeric -> numeric, datetime -> date (days since epoch), object / string -> categorical unless it is
     free text (mean > 3 tokens per value), then dropped
  6. drop columns that are constant on train; keep a random 500 if more remain (seed 0, original order kept)
  7. categoricals ordinal-encoded by the sorted train values (0..m-1); a value unseen in train -> m; missing -> NaN;
     all float32
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CAP_ROWS, CAP_FEATURES, SEED = 10_000, 500, 0
SUBSET = ["core2k", "lite", "classification"]
MANIFEST = Path(__file__).resolve().parents[1] / "eval" / "MANIFEST.json"


def content_hash(arrays: dict[str, np.ndarray]) -> str:
    """sha256 over name, dtype, shape and bytes of every array (zip timestamps do not enter)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def subsample(X: pd.DataFrame, y: pd.Series, cap: int) -> tuple[pd.DataFrame, pd.Series]:
    if len(X) <= cap:
        return X, y
    try:
        X, _, y, _ = train_test_split(X, y, train_size=cap, stratify=y, random_state=SEED)
    except ValueError:  # a class with a single row cannot be stratified
        X, _, y, _ = train_test_split(X, y, train_size=cap, random_state=SEED)
    return X, y


def is_text(col: pd.Series) -> bool:
    s = col.dropna().astype(str)
    s = s.sample(min(len(s), 1000), random_state=SEED) if len(s) else s
    return len(s) > 0 and s.str.split().str.len().mean() > 3


NUM, CAT, DATE = 0, 1, 2


def days(s: pd.Series) -> np.ndarray:
    s = s.dt.tz_localize(None) if s.dt.tz is not None else s
    return ((s - pd.Timestamp(0)).dt.total_seconds() / 86400).to_numpy(np.float64)


def encode(Xtr: pd.DataFrame, Xte: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], int]:
    cols, cats, n_text = [], [], 0
    for c in Xtr.columns:
        dt = Xtr[c].dtype
        if isinstance(dt, pd.CategoricalDtype):
            cat = CAT
        elif pd.api.types.is_datetime64_any_dtype(dt):
            cat = DATE
        elif pd.api.types.is_bool_dtype(dt) or pd.api.types.is_numeric_dtype(dt):
            cat = NUM
        elif is_text(Xtr[c]):
            n_text += 1
            continue
        else:
            cat = CAT
        if Xtr[c].nunique(dropna=True) <= 1:
            continue
        cols.append(c)
        cats.append(cat)
    if len(cols) > CAP_FEATURES:
        keep = np.sort(np.random.default_rng(SEED).choice(len(cols), CAP_FEATURES, replace=False))
        cols, cats = [cols[i] for i in keep], [cats[i] for i in keep]

    def column(tr: pd.Series, te: pd.Series, kind: int) -> tuple[np.ndarray, np.ndarray]:
        if kind == DATE:
            return days(tr), days(te)
        if kind == CAT:
            values = sorted(tr.dropna().astype(str).unique())
            index = {v: float(i) for i, v in enumerate(values)}
            unseen = float(len(values))
            f = lambda s: s.astype(object).map(lambda v: np.nan if pd.isna(v) else index.get(str(v), unseen))
            return f(tr).to_numpy(np.float64), f(te).to_numpy(np.float64)
        return tr.astype(np.float64).to_numpy(), te.astype(np.float64).to_numpy()

    pairs = [column(Xtr[c], Xte[c], k) for c, k in zip(cols, cats)]
    X_train = np.stack([p[0] for p in pairs], 1).astype(np.float32)
    X_test = np.stack([p[1] for p in pairs], 1).astype(np.float32)
    return X_train, X_test, np.array(cats, dtype=np.int8), cols, n_text


def tasks():
    from tabarena.contexts import BeyondArenaContext

    ctx = BeyondArenaContext()
    tm = ctx.task_metadata
    tm = tm.assign(split=0) if "split" not in tm.columns else tm[tm["split"] == 0]
    mask = np.logical_and.reduce([ctx.subset_predicates[n].predicate(tm) for n in SUBSET])
    return tm[mask].drop_duplicates("dataset").sort_values("dataset")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--only", default=None, help="comma-separated datasets (debugging; does not write MANIFEST)")
    args = p.parse_args()
    from tabarena.benchmark.task.spec import task_spec_from_task_id_str

    args.out.mkdir(parents=True, exist_ok=True)
    rows = tasks()
    if args.only:
        rows = rows[rows["dataset"].isin(args.only.split(","))]
    manifest = []
    for _, r in rows.iterrows():
        task = task_spec_from_task_id_str(r["task_id_str"]).load()
        Xtr, ytr, Xte, yte = task.get_train_test_split(fold=0, repeat=0)
        n_train_orig, n_test_orig, d_orig = len(Xtr), len(Xte), Xtr.shape[1]
        Xtr, ytr = subsample(Xtr, ytr, CAP_ROWS)
        Xte, yte = subsample(Xte, yte, CAP_ROWS)
        classes = sorted(ytr.astype(str).unique())
        seen = yte.astype(str).isin(classes).to_numpy()
        Xte, yte = Xte[seen], yte[seen]
        index = {c: i for i, c in enumerate(classes)}
        y_train = ytr.astype(str).map(index).to_numpy(np.int64)
        y_test = yte.astype(str).map(index).to_numpy(np.int64)
        groups = r["group_on"] if isinstance(r["group_on"], list) else [r["group_on"]] if r["group_on"] else []
        Xtr, Xte = Xtr.drop(columns=groups), Xte.drop(columns=groups)
        X_train, X_test, col_types, cols, n_text = encode(Xtr, Xte)
        arrays = dict(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, col_types=col_types)
        np.savez(args.out / f"{r['dataset']}.npz", **arrays)
        metric = task.eval_metric
        assert (metric == "roc_auc") == (len(classes) == 2) and metric in ("roc_auc", "log_loss"), (r["dataset"], metric)
        entry = dict(dataset=r["dataset"], metric=metric, n_classes=len(classes), n_train=len(y_train),
                     n_test=len(y_test), n_features=X_train.shape[1], n_categorical=int((col_types == CAT).sum()),
                     n_date=int((col_types == DATE).sum()),
                     n_train_orig=n_train_orig, n_test_orig=n_test_orig, n_features_orig=d_orig,
                     n_text_dropped=n_text, n_text_meta=int(r["num_text_cols"] or 0), task_type=r["task_type"],
                     group_cols_dropped=groups, n_test_dropped_unseen_label=int((~seen).sum()),
                     sha256=content_hash(arrays))
        manifest.append(entry)
        print(json.dumps(entry), flush=True)
    if not args.only:
        MANIFEST.write_text(json.dumps(dict(subset=SUBSET, split=0, cap_rows=CAP_ROWS, cap_features=CAP_FEATURES,
                                            seed=SEED, tasks=manifest), indent=1) + "\n")
        print(f"wrote {MANIFEST} with {len(manifest)} tasks")


if __name__ == "__main__":
    main()
