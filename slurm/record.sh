#!/bin/bash
# One record attempt: per seed a training job (2 GPUs) and a watcher job (1 GPU, starts with training, cancelled if
# training fails). Every launch goes into runs/NAME/launched.txt; the record check counts all of them.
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
for s in $SEEDS; do
  out=runs/$NAME/seed$s
  mkdir -p "$out"
  echo "$s" >> "runs/$NAME/launched.txt"
  t=$(sbatch --parsable -J "tabrun-$NAME-s$s" slurm/run.sbatch "$out" --seed "$s" "$@")
  w=$(sbatch --parsable --dependency=after:$t -J "tabrun-watch-$NAME-s$s" slurm/watch.sbatch "$out")
  sbatch --parsable --dependency=afternotok:$t --kill-on-invalid-dep=yes -p batch -c 1 --mem=1G -t 0:05:00 -J "tabrun-cancel-$NAME-s$s" \
    -o /dev/null --wrap "scancel $w" > /dev/null
  echo "seed $s: train $t, watch $w -> $out"
done
