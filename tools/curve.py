"""r against wall time for a calibration run:  python tools/curve.py runs/calib
Snapshots are evaluated with:  sbatch slurm/eval.sbatch runs/calib/snap-*.pt
"""
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
print(f"{'min':>6} {'step':>7} {'r':>7} {'win':>6}")
for f in sorted(run.glob("eval-snap-*.json")):
    m = re.search(r"snap-(\d+)min-step(\d+)", f.name)
    e = json.loads(f.read_text())
    print(f"{int(m[1]):6d} {int(m[2]):7d} {e['r']:7.4f} {e['win_rate']:6.3f}{'  <= target' if e['r'] <= 1 else ''}")
