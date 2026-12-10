"""FROZEN. Score a checkpoint on the 98 frozen BeyondArena-lite classification tasks against CatBoost-default.

    python eval/run_eval.py runs/x/final.pt [--train train.py] [--data $TABRUN_DATA] [--out runs/x/eval.json]

The model comes from ``load_model`` in the given train.py and is called exactly once per task:
``model.predict(X_train, y_train, X_test, col_types, n_classes) -> logits [n_test, n_classes]``.
Tasks are spread over all visible GPUs. Every task file is checked against eval/MANIFEST.json first. The submission's
code runs in worker processes that only receive the predict inputs; test labels and scoring stay in this process.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import score, task_error  # noqa: E402

DEFAULT_DATA = os.environ.get("TABRUN_DATA", str(HERE.parent / "data"))  # see README, "Eval data"


def content_hash(arrays: dict) -> str:  # identical to tools/export_ba.py
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_task(data: Path, entry: dict) -> dict:
    with np.load(data / f"{entry['dataset']}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    if content_hash(arrays) != entry["sha256"]:
        raise RuntimeError(f"{entry['dataset']}: data does not match eval/MANIFEST.json")
    return arrays


def worker(rank: int, args, inbox, outbox) -> None:
    """Runs the submission's code. It gets only the predict inputs; labels and scoring stay in the parent."""
    try:
        torch.cuda.set_device(rank)
        spec = importlib.util.spec_from_file_location("submission", args.train)
        sub = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(Path(args.train).resolve().parent))
        spec.loader.exec_module(sub)
        model = sub.load_model(args.ckpt, device=f"cuda:{rank}")
        for name, X_train, y_train, X_test, col_types, n_classes in iter(inbox.get, None):
            torch.cuda.synchronize()
            t = time.time()
            logits = model.predict(X_train, y_train, X_test, col_types, n_classes)
            proba = torch.softmax(logits.double(), -1).cpu().numpy()
            outbox.put((name, proba, time.time() - t))
    finally:
        outbox.put(None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--train", default=str(HERE.parent / "train.py"), help="the submission's train.py")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default=None, help="default: <ckpt dir>/eval-<ckpt name>.json")
    args = p.parse_args()
    manifest = json.loads((HERE / "MANIFEST.json").read_text())
    ref = json.loads((HERE / "catboost_ref.json").read_text())
    entries = sorted(manifest["tasks"], key=lambda e: -e["n_train"] * e["n_features"])
    tasks = {e["dataset"]: (e, load_task(Path(args.data), e)) for e in entries}  # hash-checked
    n_gpu = torch.cuda.device_count()

    t0 = time.time()
    ctx = mp.get_context("spawn")
    inboxes, outbox = [ctx.Queue() for _ in range(n_gpu)], ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, args, inboxes[r], outbox)) for r in range(n_gpu)]
    for proc in procs:
        proc.start()
    for i, (e, a) in enumerate(tasks.values()):  # largest first, round-robin
        inboxes[i % n_gpu].put((e["dataset"], a["X_train"], a["y_train"], a["X_test"], a["col_types"], e["n_classes"]))
    for q in inboxes:
        q.put(None)
    errors, seconds, done = {}, {}, 0
    while done < n_gpu:
        try:
            item = outbox.get(timeout=30)
        except queue.Empty:
            if any(proc.exitcode not in (None, 0) for proc in procs):
                sys.exit("eval worker died")
            continue
        if item is None:
            done += 1
            continue
        name, proba, sec = item
        e, a = tasks[name]
        assert proba.shape == (e["n_test"], e["n_classes"]), (name, proba.shape)
        errors[name], seconds[name] = task_error(e["metric"], a["y_test"], proba), sec
        print(f"{len(errors):3d}/{len(entries)} {name:60s} err {errors[name]:.4f}  ref {ref[name]['error']:.4f}  "
              f"{sec:.1f}s", flush=True)
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            sys.exit(f"eval worker failed (exit {proc.exitcode})")

    result = dict(ckpt=str(args.ckpt), train=str(args.train), **score(errors, ref, manifest),
                  eval_time_s=round(time.time() - t0, 1), predict_time_s=round(sum(seconds.values()), 1),
                  errors=errors)
    time_file = Path(args.ckpt).parent / "train_time.json"
    if time_file.exists():
        result["train_time_s"] = json.loads(time_file.read_text())["train_time_s"]
    out = args.out or str(Path(args.ckpt).parent / f"eval-{Path(args.ckpt).stem}.json")
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"score_r: {result['r']:.4f}  win_rate: {result['win_rate']:.3f}  "
          f"train_time_s: {result.get('train_time_s')}  eval_time_s: {result['eval_time_s']}  -> {out}")


if __name__ == "__main__":
    main()
