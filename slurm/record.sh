#!/bin/bash
# One record attempt: training (2 GPUs) + watcher (1 GPU) per seed.
#   slurm/record.sh NAME "SEEDS" [train.py args...]      e.g.  slurm/record.sh r0 "0 1 2" --steps 12000
# Runs land in runs/NAME/seed<S>; check with: python eval/metrics.py runs/NAME/seed*/crossing.json [--prev ...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; SEEDS=$2; shift 2
for s in $SEEDS; do
  out=runs/$NAME/seed$s
  mkdir -p "$out"
  t=$(sbatch --parsable -J "tabrun-$NAME-s$s" slurm/run.sbatch "$out" --seed "$s" "$@")
  w=$(sbatch --parsable -J "tabrun-watch-$NAME-s$s" slurm/watch.sbatch "$out")
  echo "seed $s: train $t, watch $w -> $out"
done
