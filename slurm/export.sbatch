#!/bin/bash
#SBATCH -J tabrun-export
#SBATCH -p batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/%x-%j.out
# One-time: freeze the eval data. Usage: sbatch slurm/export.sbatch  (TABRUN_DATA defaults below)
export TABARENA_CACHE=~/.cache/tabarena-latest
TABRUN_DATA=${TABRUN_DATA:-/path/to/tabrun-data}
<tabarena-venv>/bin/python tools/export_ba.py --out "$TABRUN_DATA"
