#!/bin/bash
#SBATCH -J tabrun-watch
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Evaluate every new snapshot of a run as it appears; stops after final.pt is evaluated.
#   sbatch slurm/watch.sbatch runs/calib
RUN=$1
while true; do
  for ck in "$RUN"/snap-*.pt "$RUN"/final.pt; do
    [ -f "$ck" ] || continue
    out="$RUN/eval-$(basename "$ck" .pt).json"
    [ -f "$out" ] && continue
    sleep 5  # let a just-written checkpoint settle
    .venv/bin/python eval/run_eval.py "$ck" | tail -1
    .venv/bin/python tools/curve.py "$RUN"
  done
  [ -f "$RUN/eval-final.json" ] && break
  sleep 60
done
