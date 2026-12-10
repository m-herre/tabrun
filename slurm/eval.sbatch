#!/bin/bash
#SBATCH -J tabrun-eval
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_pro_6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 4:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Cluster-specific: set -p and the --gres GPU type for your cluster (hardware settings, not rules).
# Eval one or more checkpoints:  sbatch slurm/eval.sbatch CKPT [CKPT...]   (EVAL_ARGS="--train path" optional)
for ck in "$@"; do .venv/bin/python eval/run_eval.py "$ck" ${EVAL_ARGS:-}; done
