#!/bin/bash
#SBATCH -J tabrun-watch
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Evaluate a run's grid snapshots as they appear, find the crossing, stop training there (eval/watch.py).
#   sbatch slurm/watch.sbatch RUN_DIR [watch.py args...]
.venv/bin/python eval/watch.py "$@"
