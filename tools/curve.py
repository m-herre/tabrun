"""r against step and run.sh clock for a run:  python tools/curve.py runs/x"""
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
times = {}
if (run / "log.jsonl").exists():
    times = {r["step"]: r["time_s"] for r in map(json.loads, (run / "log.jsonl").read_text().splitlines())}
print(f"{'step':>7} {'min':>7} {'r':>7} {'win':>6}")
for f in sorted(run.glob("eval-snap-step*.json")):
    step = int(re.search(r"step(\d+)", f.name)[1])
    e = json.loads(f.read_text())
    t = times.get(step)
    print(f"{step:7d} {t / 60 if t else float('nan'):7.1f} {e['r']:7.4f} {e['win_rate']:6.3f}"
          f"{'  <= target' if e['r'] <= 1 else ''}")
if (run / "crossing.json").exists():
    print("crossing:", (run / "crossing.json").read_text().strip().replace("\n", ""))
