"""FROZEN. Evaluate a run's snapshots as they appear and find its first crossing of the target.

    python eval/watch.py runs/x [--no-stop] [--keep-all] [--grid N]

Only snapshots on the record grid (steps that are multiples of GRID) count. The first one with r <= TARGET is the
crossing. Its time is the later of the snapshot's ``time_s`` (written by train.py) and the time run.sh first saw the
file on disk (``seen.txt``). The watcher then writes ``crossing.json`` and ``STOP`` (train.py stops at its next
snapshot) and keeps only the bracket: the last snapshot above the target and the crossing one. If the run ends
without a crossing, ``crossing.json`` says ``"crossed": false``. Snapshots are evaluated with the code that run.sh
copied to ``<run>/code`` at the start.
"""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import TARGET  # noqa: E402

GRID = 250
EVAL_TIMEOUT_S = 600
STALL_S = 1800  # no train.log update for this long and no final.pt: training died
SNAP = re.compile(r"snap-step(\d+)\.pt$")


def evaluate(snapshot: Path, train: Path) -> dict:
    """One eval at a time per node (concurrent evals on one GPU have deadlocked), with a timeout and one retry."""
    cmd = [sys.executable, str(HERE / "run_eval.py"), str(snapshot), "--train", str(train)]
    with open(Path(tempfile.gettempdir()) / f"tabrun-eval-{os.getuid()}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(2):
            try:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True, timeout=EVAL_TIMEOUT_S)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 1:
                    raise
    return json.loads((snapshot.parent / f"eval-{snapshot.stem}.json").read_text())


def seen_s(run: Path, name: str) -> float | None:
    """When run.sh first saw the file (seconds since its clock start)."""
    f = run / "seen.txt"
    rows = [line.split() for line in f.read_text().splitlines()] if f.exists() else []
    return next((float(t) for n, t in rows if n == name), None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--no-stop", action="store_true", help="do not stop training at the crossing (full curve)")
    p.add_argument("--keep-all", action="store_true", help="do not delete snapshots outside the bracket")
    p.add_argument("--grid", type=int, default=GRID, help="research only (e.g. a finer replay); records use GRID")
    args = p.parse_args()
    run = args.run
    crossing_file, final = run / "crossing.json", run / "final.pt"
    if crossing_file.exists():
        sys.exit(f"{crossing_file} exists: this run already has a result")
    evaluated = lambda f: (run / f"eval-{f.stem}.json").exists()
    crossing, below = None, None  # below: last grid snapshot with r > TARGET before the crossing

    while True:
        train = run / "code" / "train.py"
        train = train if train.exists() else HERE.parent / "train.py"  # runs not started by run.sh (research)
        snaps = sorted((int(SNAP.search(f.name)[1]), f) for f in run.glob("snap-step*.pt") if SNAP.search(f.name))
        grid = [(s, f) for s, f in snaps if s % args.grid == 0]
        for step, f in grid:
            if evaluated(f) or (crossing and not args.no_stop):
                continue
            e = evaluate(f, train)
            print(f"step {step:7d}  r {e['r']:.4f}  win {e['win_rate']:.3f}", flush=True)
            if crossing:
                continue
            if e["r"] > TARGET:
                if below is not None and not args.keep_all:
                    below.unlink(missing_ok=True)
                below = f
                continue
            ck = torch.load(f, map_location="cpu", weights_only=True)
            assert ck["step"] == step, (f.name, ck["step"])
            seen = seen_s(run, f.name)
            meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
            time_s = None if ck["time_s"] is None else max(t for t in (ck["time_s"], seen) if t is not None)
            crossing = dict(crossed=True, step=step, time_s=time_s, time_train_s=ck["time_s"], time_seen_s=seen,
                            r=e["r"], win_rate=e["win_rate"], r_by_slice=e["r_by_slice"], snapshot=f.name,
                            below=below.name if below else None, grid=args.grid, seed=ck["args"]["seed"],
                            schedule_steps=ck["args"]["steps"], **meta)
            crossing_file.write_text(json.dumps(crossing, indent=1) + "\n")
            print(f"CROSSING at step {step}, time {time_s} s, r {e['r']:.4f}", flush=True)
            if not args.no_stop:
                (run / "STOP").touch()
        if crossing and not args.keep_all:  # keep the bracket only
            for _, f in snaps:
                if f.name not in (crossing["snapshot"], crossing["below"]) and (evaluated(f) or not args.no_stop):
                    f.unlink(missing_ok=True)
        log = run / "train.log"
        if not final.exists() and log.exists() and time.time() - log.stat().st_mtime > STALL_S:
            sys.exit(f"{run}: training stalled or died (train.log unchanged for {STALL_S} s, no final.pt)")
        ended = final.exists() and all(evaluated(f) for _, f in grid)
        if crossing and (ended or not args.no_stop and final.exists()):
            break
        if ended:
            crossing_file.write_text(json.dumps(dict(crossed=False, last_step=grid[-1][0] if grid else 0)) + "\n")
            print("run ended without a crossing", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
