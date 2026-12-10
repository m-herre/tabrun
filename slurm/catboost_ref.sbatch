#!/bin/bash
#SBATCH -J tabrun-catboost
#SBATCH -p batch
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Cluster-specific: set -p and the --gres GPU type for your cluster (hardware settings, not rules).
# One-time: CatBoost-default reference -> eval/catboost_ref.json (resumes from eval/catboost_ref.jsonl)
.venv/bin/python tools/catboost_ref.py --jobs 8 --threads 8
