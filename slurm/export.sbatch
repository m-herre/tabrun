#!/bin/bash
#SBATCH -J tabrun-export
#SBATCH -p batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/%x-%j.out
# One-time: build the frozen eval data (see README, "Eval data"). Needs a Python environment with TabArena
# (autogluon/tabarena @ 590b351e); the first run downloads the BeyondArena tasks into $TABARENA_CACHE.
#   TABARENA_PYTHON=/path/to/tabarena/.venv/bin/python sbatch slurm/export.sbatch
export TABARENA_CACHE=${TABARENA_CACHE:-$HOME/.cache/tabarena-latest}
TABRUN_DATA=${TABRUN_DATA:-data}
"${TABARENA_PYTHON:-python}" tools/export_ba.py --out "$TABRUN_DATA"
