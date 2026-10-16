"""FROZEN. Evaluate a run's snapshots as they appear and find its first crossing of the target.

    python eval/watch.py runs/x [--train train.py] [--no-stop] [--keep-all]

Only snapshots on the record grid (steps that are multiples of GRID) count. The first one with r <= TARGET is the
crossing; its ``time_s`` (run.sh clock at that step) is the run's time. The watcher then writes ``crossing.json``
and ``STOP`` (train.py stops at its next snapshot) and keeps only the bracket: the last snapshot above the target and
the crossing one. If the run ends without a crossing, ``crossing.json`` says ``"crossed": false``.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import TARGET  # noqa: E402

GRID = 250
SNAP = re.compile(r"snap-step(\d+)\.pt$")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--train", default=str(HERE.parent / "train.py"))
    p.add_argument("--no-stop", action="store_true", help="do not stop training at the crossing (full curve)")
    p.add_argument("--keep-all", action="store_true", help="do not delete snapshots outside the bracket")
    p.add_argument("--grid", type=int, default=GRID, help="research only (e.g. a finer replay); records use GRID")
    args = p.parse_args()
    run = args.run
    crossing_file, final = run / "crossing.json", run / "final.pt"
    evaluated = lambda f: (run / f"eval-{f.stem}.json").exists()
    crossing = None
    below = None  # last grid snapshot with r > TARGET before the crossing (lower bracket)

    while True:
        snaps = sorted((int(SNAP.search(f.name)[1]), f) for f in run.glob("snap-step*.pt") if SNAP.search(f.name))
        grid = [(s, f) for s, f in snaps if s % args.grid == 0]
        for step, f in grid:
            if evaluated(f) or (crossing and not args.no_stop):
                continue
            subprocess.run([sys.executable, str(HERE / "run_eval.py"), str(f), "--train", args.train], check=True,
                           stdout=subprocess.DEVNULL)
            e = json.loads((run / f"eval-{f.stem}.json").read_text())
            print(f"step {step:7d}  r {e['r']:.4f}  win {e['win_rate']:.3f}", flush=True)
            if crossing:
                continue
            if e["r"] > TARGET:
                if below is not None and not args.keep_all:
                    below.unlink(missing_ok=True)
                below = f
                continue
            ck = torch.load(f, map_location="cpu", weights_only=True)
            crossing = dict(crossed=True, step=step, time_s=ck["time_s"], r=e["r"], win_rate=e["win_rate"],
                            snapshot=f.name, below=below.name if below else None, grid=args.grid,
                            seed=ck["args"]["seed"], schedule_steps=ck["args"]["steps"])
            crossing_file.write_text(json.dumps(crossing, indent=1) + "\n")
            print(f"CROSSING at step {step}, time {ck['time_s']} s, r {e['r']:.4f}", flush=True)
            if not args.no_stop:
                (run / "STOP").touch()
        if crossing and not args.keep_all:  # keep the bracket only
            for _, f in snaps:
                if f.name not in (crossing["snapshot"], crossing["below"]) and (evaluated(f) or not args.no_stop):
                    f.unlink(missing_ok=True)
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
