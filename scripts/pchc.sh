#!/usr/bin/env bash
# Offline PCHC sample generation (Sec. 3.1.1) -> annotations/pchc/<dataset>.json.
# Needs SCHP label maps (see the README). The steps can run in different environments:
# 1 retriever, 2 MLLM (transformers >= 4.57), 3 diffusers. Steps 2 and 3 resume after an
# interruption.
#   bash scripts/pchc.sh cuhk
set -euo pipefail
DATASET=${1:?dataset: cuhk | icfg | rstp}
CFG=configs/$DATASET.yaml
DIR=annotations/pchc
mkdir -p "$DIR"

# 1. hard negatives (Eq. 1-2) and the least similar body part (Eq. 3-5)
python tools/pchc_mine.py --config "$CFG" --output "$DIR/${DATASET}_candidates.json" ${DATA_ROOT:+--data_root "$DATA_ROOT"}
# 2. semantic verification (Prompt 1, Eq. 6-7) and T_c
python tools/pchc_verify.py --config "$CFG" --input "$DIR/${DATASET}_candidates.json" --output "$DIR/${DATASET}_verified.json"
# 3. masked editing with Qwen-Image-Edit (Prompt 2) -> I_c
python tools/pchc_edit.py --config "$CFG" --input "$DIR/${DATASET}_verified.json" --output "$DIR/$DATASET.json" \
  ${DATA_ROOT:+--data_root "$DATA_ROOT"}
