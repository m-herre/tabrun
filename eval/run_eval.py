"""FROZEN. Score a checkpoint on the 98 frozen BeyondArena-lite classification tasks against CatBoost-default.

    python eval/run_eval.py runs/x/final.pt [--train train.py] [--data $TABRUN_DATA] [--out runs/x/eval.json]

The model comes from ``load_model`` in the given train.py and is called exactly once per task:
``model.predict(X_train, y_train, X_test, cat_mask, n_classes) -> logits [n_test, n_classes]``.
Tasks are spread over all visible GPUs. Every task file is checked against eval/MANIFEST.json first.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import score, task_error  # noqa: E402

DEFAULT_DATA = os.environ.get("TABRUN_DATA", "/path/to/tabrun-data")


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


def worker(rank: int, args, entries: list, queue) -> None:
    try:
        run_shard(rank, args, entries, queue)
    finally:
        queue.put(None)  # the parent counts shards; a failed shard exits non-zero and is caught there


def run_shard(rank: int, args, entries: list, queue) -> None:
    torch.cuda.set_device(rank)
    spec = importlib.util.spec_from_file_location("submission", args.train)
    sub = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(args.train).resolve().parent))
    spec.loader.exec_module(sub)
    model = sub.load_model(args.ckpt, device=f"cuda:{rank}")
    for e in entries:
        a = load_task(Path(args.data), e)
        torch.cuda.synchronize()
        t = time.time()
        logits = model.predict(a["X_train"], a["y_train"], a["X_test"], a["cat_mask"], e["n_classes"])
        assert logits.shape == (e["n_test"], e["n_classes"]), (e["dataset"], tuple(logits.shape))
        proba = torch.softmax(logits.double(), -1).cpu().numpy()
        torch.cuda.synchronize()
        queue.put((e["dataset"], task_error(e["metric"], a["y_test"], proba), time.time() - t))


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
    n_gpu = torch.cuda.device_count()
    shards = [entries[i::n_gpu] for i in range(n_gpu)]  # largest first, round-robin

    t0 = time.time()
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    procs = [ctx.Process(target=worker, args=(r, args, shards[r], queue)) for r in range(n_gpu)]
    for proc in procs:
        proc.start()
    errors, seconds, done = {}, {}, 0
    while done < n_gpu:
        item = queue.get()
        if item is None:
            done += 1
            continue
        errors[item[0]], seconds[item[0]] = item[1], item[2]
        print(f"{len(errors):3d}/{len(entries)} {item[0]:60s} err {item[1]:.4f}  ref {ref[item[0]]['error']:.4f}  "
              f"{item[2]:.1f}s", flush=True)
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
