#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-$REPO_DIR/traffic_forcasting/TopoJEPA/dataset}"
CONTRA_OUTPUT="${CONTRA_OUTPUT:-$PROJECT_DIR/runs/salt_three_counties_backbone_teacher_seed2026}"
ALAMEDA_OUTPUT="${ALAMEDA_OUTPUT:-$PROJECT_DIR/runs/salt_Alameda_backbone_teacher_seed2026}"
BASELINE_OUTPUT="${BASELINE_OUTPUT:-$PROJECT_DIR/runs/oakland_multicity_seed2026}"
DEVICE="${DEVICE:-cuda:1}"
SEED="${SEED:-2026}"

cd "$PROJECT_DIR"

# Ensure that only the required source/target city datasets are prepared.
python prepare_county_cities.py \
  --county-root "$DATA_ROOT/Contra_Costa" \
  --output-root "$DATA_ROOT" \
  --cities "Richmond,Hercules" \
  --reuse-existing

python prepare_county_cities.py \
  --county-root "$DATA_ROOT/Alameda" \
  --output-root "$DATA_ROOT" \
  --cities "Oakland,Dublin" \
  --reuse-existing

echo "===== 1/3 TESTAM+STaMP: Richmond -> Hercules, horizon 9 ====="
python run_salt_multicounty.py \
  --data-root "$DATA_ROOT" \
  --county "Contra Costa" \
  --source-city "Richmond" \
  --target-cities "Hercules" \
  --backbones "testam" \
  --horizons "9" \
  --mask-mode "topology_st" \
  --mask-blocks 8 \
  --future-block-ratio 0.5 \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$CONTRA_OUTPUT" \
  --force-target

echo "===== 2/3 FlashST+STaMP: Oakland -> Dublin, horizon 6 ====="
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
  --output "$ALAMEDA_OUTPUT" \
  --force-target

echo "===== 3/3 supervised FlashST: Oakland -> Dublin, horizon 6 ====="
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

echo "All three requested runs completed."
