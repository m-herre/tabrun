#!/bin/bash
# FROZEN. One timed, end-to-end training run on the record hardware (2x RTX PRO 6000, see slurm/run.sbatch).
#   ./run.sh OUT_DIR [train.py args...]
# The clock starts before torchrun and stops when OUT_DIR/final.pt exists. Imports, compile, spawning the
# prior workers, prior generation and all training steps are inside; environment setup and eval are outside.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$1; shift
mkdir -p "$OUT"
rm -f "$OUT/final.pt" "$OUT/train_time.json"
# no network during training: synthetic data only
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9
# 2-rank NCCL P2P returns wrong data and hangs on this cluster; world=4 is fine
export NCCL_P2P_DISABLE=1
NGPU=${NGPU:-2}
start=$(date +%s.%N)
.venv/bin/torchrun --standalone --nproc_per_node="$NGPU" train.py --out "$OUT" "$@" 2>&1 | tee "$OUT/train.log"
end=$(date +%s.%N)
test -f "$OUT/final.pt" || { echo "no $OUT/final.pt: run failed"; exit 1; }
T=$(.venv/bin/python -c "print(round($end - $start, 2))")
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
cat > "$OUT/train_time.json" <<JSON
{"train_time_s": $T, "ngpu": $NGPU, "gpu": "$GPU", "cpus": $(nproc), "host": "$(hostname)", "commit": "$(git rev-parse --short HEAD 2>/dev/null || echo none)", "dirty": $([ -z "$(git status --porcelain train.py prior.py 2>/dev/null)" ] && echo false || echo true), "args": "$*"}
JSON
echo "train_time_s: $T"
