#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-$REPO_DIR/traffic_forcasting/TopoJEPA/dataset}"
STAMP_OUTPUT="${STAMP_OUTPUT:-$PROJECT_DIR/runs/salt_Alameda_backbone_teacher_seed2026}"
BASELINE_OUTPUT="${BASELINE_OUTPUT:-$PROJECT_DIR/runs/oakland_multicity_seed2026}"
DEVICE="${DEVICE:-cuda:1}"
SEED="${SEED:-2026}"

cd "$PROJECT_DIR"

python prepare_county_cities.py \
  --county-root "$DATA_ROOT/Alameda" \
  --output-root "$DATA_ROOT" \
  --cities "Oakland,Berkeley,Dublin" \
  --reuse-existing

echo "===== 1/4 supervised TESTAM: Oakland -> Berkeley, horizon 12 ====="
python run.py \
  --data-root "$DATA_ROOT" \
  --source-city "Oakland" \
  --target-cities "Berkeley" \
  --methods "testam" \
  --horizons "12" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$BASELINE_OUTPUT" \
  --force

echo "===== 2/4 TESTAM+STaMP: Oakland -> Berkeley, horizon 12 ====="
python run_salt_multicounty.py \
  --data-root "$DATA_ROOT" \
  --county "Alameda" \
  --source-city "Oakland" \
  --target-cities "Berkeley" \
  --backbones "testam" \
  --horizons "12" \
  --mask-mode "topology_st" \
  --mask-blocks 8 \
  --future-block-ratio 0.5 \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$STAMP_OUTPUT" \
  --force-target

echo "===== 3/4 supervised FlashST: Oakland -> Dublin, horizon 6 ====="
python run.py \
  --data-root "$DATA_ROOT" \
  --source-city "Oakland" \
  --target-cities "Dublin" \
  --methods "flashst" \
  --horizons "6" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$BASELINE_OUTPUT" \
  --force

echo "===== 4/4 FlashST+STaMP: Oakland -> Dublin, horizon 6 ====="
python run_salt_multicounty.py \
  --data-root "$DATA_ROOT" \
  --county "Alameda" \
  --source-city "Oakland" \
  --target-cities "Dublin" \
  --backbones "flashst" \
  --horizons "6" \
  --mask-mode "topology_st" \
  --mask-blocks 8 \
  --future-block-ratio 0.5 \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$STAMP_OUTPUT" \
  --force-target

echo "All four requested reruns completed."
