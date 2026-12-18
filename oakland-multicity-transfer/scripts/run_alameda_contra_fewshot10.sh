#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PROJECT_DIR/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-$REPO_DIR/traffic_forcasting/TopoJEPA/dataset}"
DEVICE="${DEVICE:-cuda:1}"
SEED="${SEED:-2026}"
HORIZONS="${HORIZONS:-6,9,12}"
MASK_MODE="${MASK_MODE:-topology_st}"
TARGET_TRAIN_FRACTION="${TARGET_TRAIN_FRACTION:-0.10}"
FEW_SHOT_SELECTION="${FEW_SHOT_SELECTION:-random}"
COUNTY_FILTER="${COUNTY_FILTER:-all}"

METHODS="${METHODS:-ours,pdformer,flashst,testam,patchstg,scjepa,ts_jepa,dcrnn,agcrn,sdgformer,dstfgcn}"

ALAMEDA_ROOT="${ALAMEDA_ROOT:-$DATA_ROOT/Alameda}"
ALAMEDA_SOURCE_CACHE="${ALAMEDA_SOURCE_CACHE:-$PROJECT_DIR/runs/oakland_multicity_seed2026}"
ALAMEDA_OUTPUT="${ALAMEDA_OUTPUT:-$PROJECT_DIR/runs/oakland_alameda_fewshot10_seed${SEED}}"
ALAMEDA_CITIES="Oakland,Berkeley,Dublin,Newark,San Leandro,Pleasanton,Livermore"
ALAMEDA_TARGETS="Berkeley,Dublin,Newark,San Leandro,Pleasanton,Livermore"

CONTRA_ROOT="${CONTRA_ROOT:-$DATA_ROOT/Contra_Costa}"
CONTRA_SOURCE_CACHE="${CONTRA_SOURCE_CACHE:-$PROJECT_DIR/runs/richmond_contra_costa_multicity_seed2026}"
CONTRA_OUTPUT="${CONTRA_OUTPUT:-$PROJECT_DIR/runs/richmond_contra_costa_fewshot10_seed${SEED}}"
CONTRA_CITIES="Richmond,Hercules,Pleasant Hill,Orinda,Lafayette,San Ramon,Martinez"
CONTRA_TARGETS="Hercules,Pleasant Hill,Orinda,Lafayette,San Ramon,Martinez"

cd "$PROJECT_DIR"

ensure_splits() {
  local county_root="$1"
  local missing=0

  for split in train val test; do
    if [[ ! -f "$county_root/incident_${split}.npy" ]]; then
      missing=$((missing + 1))
    fi
  done

  if [[ "$missing" -eq 3 ]]; then
    python "$REPO_DIR/Preprocess/split_county_incidents.py" \
      --county-root "$county_root"
  elif [[ "$missing" -ne 0 ]]; then
    echo "ERROR: partial train/val/test split in $county_root" >&2
    echo "Verify or regenerate the county split before rerunning." >&2
    exit 2
  fi
}

# prepare_county() {
#   local county_root="$1"
#   local cities="$2"

#   ensure_splits "$county_root"
#   python prepare_county_cities.py \
#     --county-root "$county_root" \
#     --output-root "$DATA_ROOT" \
#     --cities "$cities" \
#     --reuse-existing
# }

run_fewshot() {
  local source_city="$1"
  local targets="$2"
  local source_cache="$3"
  local output_root="$4"

  python run.py \
    --data-root "$DATA_ROOT" \
    --source-city "$source_city" \
    --target-cities "$targets" \
    --methods "$METHODS" \
    --horizons "$HORIZONS" \
    --mask-mode "$MASK_MODE" \
    --seed "$SEED" \
    --device "$DEVICE" \
    --source-cache-root "$source_cache" \
    --target-train-fraction "$TARGET_TRAIN_FRACTION" \
    --few-shot-selection "$FEW_SHOT_SELECTION" \
    --output "$output_root"

  python summarize.py --root "$output_root"
}

bash scripts/fetch_ts_jepa.sh

if [[ "$COUNTY_FILTER" == "all" || "$COUNTY_FILTER" == "alameda" ]]; then
  echo "===== 10% few-shot: Alameda (Oakland -> target cities) ====="
  # prepare_county "$ALAMEDA_ROOT" "$ALAMEDA_CITIES"
  run_fewshot \
    "Oakland" \
    "$ALAMEDA_TARGETS" \
    "$ALAMEDA_SOURCE_CACHE" \
    "$ALAMEDA_OUTPUT"
fi

if [[ "$COUNTY_FILTER" == "all" || "$COUNTY_FILTER" == "contra_costa" ]]; then
  echo "===== 10% few-shot: Contra Costa (Richmond -> target cities) ====="
  # prepare_county "$CONTRA_ROOT" "$CONTRA_CITIES"
  run_fewshot \
    "Richmond" \
    "$CONTRA_TARGETS" \
    "$CONTRA_SOURCE_CACHE" \
    "$CONTRA_OUTPUT"
fi
