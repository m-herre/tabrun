#!/bin/bash
#SBATCH -J tabrun
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Cluster-specific: set -p and the --gres GPU type for your cluster (hardware settings, not rules).
# Record hardware: 2x RTX PRO 6000, 64 CPU cores, 256G. Timed training only; use slurm/record.sh to add the watcher.
#   sbatch slurm/run.sbatch OUT_DIR [train.py args...]
./run.sh "$@"
