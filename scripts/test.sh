#!/usr/bin/env bash
# Test a checkpoint: preliminary retrieval followed by CRRM re-ranking (Sec. 3.2, Algorithm 1).
# The test result is the ranking after re-ranking; it is printed last and written to
# $OUT/crrm_result.json.
#   bash scripts/test.sh icfg checkpoint/pccr_icfg.pth
#   bash scripts/test.sh icfg checkpoint/pccr_icfg.pth crrm/icfg.json     # with stored MLLM outputs
# Without the third argument, step 2 runs Qwen3-VL. If it needs its own environment, set
# MLLM_PYTHON to the python of that environment.
set -euo pipefail
DATASET=${1:?dataset: cuhk | icfg | rstp}
CKPT=${2:?checkpoint}
STORED=${3:-}
CFG=configs/$DATASET.yaml
OUT=${OUT:-output/test_$(basename "$CKPT" .pth)}
PYTHON=${PYTHON:-python}
mkdir -p "$OUT"

# 1. S^(0), confidence margin, top-K candidates of the low-confidence queries
"$PYTHON" tools/crrm_retrieve.py candidates --config "$CFG" --checkpoint "$CKPT" --out_dir "$OUT" \
  ${DATA_ROOT:+--data_root "$DATA_ROOT"}
# 2. enhanced queries (Prompt 3), attribute extraction and verification (Prompts 4-5)
if [ -n "$STORED" ]; then
  cp "$STORED" "$OUT/mllm.json"
else
  "${MLLM_PYTHON:-$PYTHON}" tools/crrm_mllm.py --config "$CFG" --out_dir "$OUT" ${DATA_ROOT:+--data_root "$DATA_ROOT"}
fi
# 3. view scores, adaptive fusion (Eq. 18-22) and evaluation
"$PYTHON" tools/crrm_retrieve.py rerank --config "$CFG" --checkpoint "$CKPT" --out_dir "$OUT" --recompute \
  ${DATA_ROOT:+--data_root "$DATA_ROOT"}
