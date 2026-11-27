#!/bin/bash
# Branch-position control on level2 with spatial MSE only (freq_w = 0): U-Net
# branch on the fused block output h (released model, seeds 0-3) vs on the block
# input x_l (standard U-FNO placement, seeds 0-5). 10 runs, 100 epochs each.
# Resumable: runs whose test_metrics.json exists are skipped.
# Usage: [PY=/path/to/python] [CUDA_VISIBLE_DEVICES=N] bash script/branch_position.sh
set -u
cd "$(dirname "$0")/.."
PY="${PY:-python}"
mkdir -p logs
for job in h:0 h:1 h:2 h:3 x:0 x:1 x:2 x:3 x:4 x:5; do
  pos=${job%%:*}; seed=${job##*:}
  out="checkpoints/branch_level2_${pos}_s${seed}"
  [ -f "$out/test_metrics.json" ] && { echo "== skip $out =="; continue; }
  echo "== train $out =="
  "$PY" train.py --data "${FSU_DATA:-$PWD/data}/level2_steady" --out "$out" \
      --freq_w 0.0 --seed "$seed" --unet_input "$pos" 2>&1 | tee "logs/branch_level2_${pos}_s${seed}.log"
done
