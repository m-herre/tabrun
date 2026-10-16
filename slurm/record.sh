#!/bin/bash
# One record attempt: a training job (2 GPUs) per seed and one watcher job (1 GPU) for all seeds, which starts with
# the first training job. Every launch goes into runs/NAME/launched.txt; the record check counts all of them.
#   slurm/record.sh NAME "SEEDS" [train.py args...]      e.g.  slurm/record.sh r0 "0 1 2" --steps 15000
# Check: python eval/metrics.py runs/NAME [--prev records/OLD]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; SEEDS=$2; shift 2
mkdir -p "runs/$NAME"
for s in $SEEDS; do
  out=runs/$NAME/seed$s
  [ -e "$out" ] && { echo "$out exists; use a new NAME or seed"; exit 1; }
done
runs=(); jobs=()
for s in $SEEDS; do
  out=runs/$NAME/seed$s
  mkdir -p "$out"
  echo "$s" >> "runs/$NAME/launched.txt"
  jobs+=("$(sbatch --parsable -J "tabrun-$NAME-s$s" slurm/run.sbatch "$out" --seed "$s" "$@")")
  runs+=("$out")
  echo "seed $s: train ${jobs[-1]} -> $out"
done
w=$(sbatch --parsable --dependency=after:${jobs[0]} -J "tabrun-watch-$NAME" slurm/watch.sbatch "${runs[@]}")
echo "watcher $w"
