#!/bin/bash
#SBATCH -J tabrun
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Record hardware: 2x RTX PRO 6000, 64 CPU cores, 256G. Timed training, then the (untimed) eval.
#   sbatch slurm/run.sbatch OUT_DIR [train.py args...]
set -euo pipefail
OUT=$1
./run.sh "$@"
.venv/bin/python eval/run_eval.py "$OUT/final.pt"
