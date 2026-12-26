#!/usr/bin/env bash
# Train the retriever, then test the best checkpoint with CRRM re-ranking (scripts/test.sh).
#   bash scripts/train.sh cuhk
#   GPUS=0,1 OUT=output/cuhk_no_cs bash scripts/train.sh cuhk --crs_mode no_cs
# Environment: GPUS, OUT, DATA_ROOT, PYTHON, MLLM_PYTHON (see scripts/test.sh)
set -euo pipefail
DATASET=${1:?dataset: cuhk | icfg | rstp}; shift
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
OUT=${OUT:-output/$DATASET}
PYTHON=${PYTHON:-python}
NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

LAUNCH=("$PYTHON")
if [ "$NPROC" -gt 1 ]; then
  LAUNCH=("$PYTHON" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="${PORT:-25902}")
fi
"${LAUNCH[@]}" train.py --config "configs/$DATASET.yaml" --output_dir "$OUT" ${DATA_ROOT:+--data_root "$DATA_ROOT"} "$@"

OUT="$OUT/test" bash scripts/test.sh "$DATASET" "$OUT/checkpoint_best.pth"
