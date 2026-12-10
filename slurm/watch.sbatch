#!/bin/bash
#SBATCH -J tabrun-watch
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Cluster-specific: set -p and the --gres GPU type for your cluster (hardware settings, not rules).
# Watch one or more runs (one eval/watch.py each, sharing the GPU); ends when all of them end.
#   sbatch slurm/watch.sbatch RUN_DIR [RUN_DIR...]
for run in "$@"; do .venv/bin/python -u eval/watch.py "$run" 2>&1 | sed -u "s|^|$(basename "$run"): |" & done
wait
