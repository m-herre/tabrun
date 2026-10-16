#!/bin/bash
# FROZEN. One timed, end-to-end training run on the record hardware (2x RTX PRO 6000, see slurm/run.sbatch).
#   ./run.sh OUT_DIR [train.py args...]
# The clock starts before torchrun. A run's record time is the clock at its first snapshot on the 250-step grid
# with r <= 1 (found by eval/watch.py, which runs outside the clock on another GPU); train.py logs the clock from
# TABRUN_T0. Imports, compile, spawning the prior workers, prior generation, training steps and the snapshot copies
# are inside; environment setup and eval are outside. train_time.json holds the whole run's wall time.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$1; shift
mkdir -p "$OUT"
if ls "$OUT"/snap-step*.pt "$OUT"/STOP "$OUT"/crossing.json "$OUT"/final.pt >/dev/null 2>&1; then
  echo "$OUT already holds a run; use a fresh directory"; exit 1
fi
# no network during training: synthetic data only
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9
# 2-rank NCCL P2P returns wrong data and hangs on this cluster; world=4 is fine
export NCCL_P2P_DISABLE=1
export PYTHONHASHSEED=0  # the prior is deterministic given its seeds only with a fixed hash seed
NGPU=${NGPU:-2}
start=$(date +%s.%N)
export TABRUN_T0=$start
.venv/bin/torchrun --standalone --nproc_per_node="$NGPU" train.py --out "$OUT" "$@" 2>&1 | tee "$OUT/train.log"
end=$(date +%s.%N)
test -f "$OUT/final.pt" || { echo "no $OUT/final.pt: run failed"; exit 1; }
T=$(.venv/bin/python -c "print(round($end - $start, 2))")
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
cat > "$OUT/train_time.json" <<JSON
{"train_time_s": $T, "ngpu": $NGPU, "gpu": "$GPU", "cpus": $(nproc), "host": "$(hostname)", "commit": "$(git rev-parse --short HEAD 2>/dev/null || echo none)", "dirty": $([ -z "$(git status --porcelain train.py prior.py 2>/dev/null)" ] && echo false || echo true), "args": "$*"}
JSON
echo "train_time_s: $T"
