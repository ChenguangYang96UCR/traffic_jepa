#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-$REPO_DIR/traffic_forcasting/TopoJEPA/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/runs/salt_three_counties_backbone_teacher_seed2026}"
DEVICE="${DEVICE:-cuda:1}"
SEED="${SEED:-2026}"

# By default, reuse the cached TESTAM Teacher and distilled Student, but rerun
# target-city fine-tuning. Set FORCE_SOURCE=1 to retrain the entire pipeline.
FORCE_SOURCE="${FORCE_SOURCE:-0}"

cd "$PROJECT_DIR"

python prepare_county_cities.py \
  --county-root "$DATA_ROOT/Contra_Costa" \
  --output-root "$DATA_ROOT" \
  --cities "Richmond,Hercules" \
  --reuse-existing

force_args=(--force-target)
if [[ "$FORCE_SOURCE" == "1" ]]; then
  force_args=(--force-teacher)
fi

python run_salt_multicounty.py \
  --data-root "$DATA_ROOT" \
  --county "Contra Costa" \
  --source-city "Richmond" \
  --target-cities "Hercules" \
  --backbones "testam" \
  --horizons "6" \
  --mask-mode "topology_st" \
  --mask-blocks 8 \
  --future-block-ratio 0.5 \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output "$OUTPUT_ROOT" \
  "${force_args[@]}"
