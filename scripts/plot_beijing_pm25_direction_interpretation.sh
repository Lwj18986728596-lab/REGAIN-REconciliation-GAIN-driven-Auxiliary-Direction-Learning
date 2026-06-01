#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PROJECT_ROOT"

PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
DATA_CSV=${DATA_CSV:-data/BeijingMultisitePM25Daily.csv}
SELECTED_NPZ=${SELECTED_NPZ:-outputs/beijingmultisite/TimesFM/transformers/seed_39/regain_selected_beijingmultisite.npz}
CONFIG_PATH=${CONFIG_PATH:-outputs/beijingmultisite/TimesFM/transformers/seed_39/regain_config_beijingmultisite.json}
OUT_DIR=${OUT_DIR:-outputs/beijingmultisite/figures_direction}
LOADING_SOURCE=${LOADING_SOURCE:-V}
REFRESH_METRICS=${REFRESH_METRICS:-0}

args=(
  -m utils.visualization
  beijing_direction
  --data_csv "$DATA_CSV"
  --selected_npz "$SELECTED_NPZ"
  --config_path "$CONFIG_PATH"
  --out_dir "$OUT_DIR"
  --loading_source "$LOADING_SOURCE"
)

if [[ "$REFRESH_METRICS" == "1" || "$REFRESH_METRICS" == "true" || "$REFRESH_METRICS" == "TRUE" ]]; then
  args+=(--refresh_metrics)
fi

"$PYTHON_BIN" "${args[@]}"
