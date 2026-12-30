#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

python_cmd=${PYTHON_EXE:-python3}
dataset=${DATASET:-beijingmultisite}
plot_kind=${PLOT_KIND:-k_sweep}
results_dir=${RESULTS_DIR:-${1:-outputs/paper}}
out_dir=${OUT_DIR:-"$results_dir/figures/$dataset"}
settings=${SETTINGS:-}
methods=${METHODS:-}
band=${BAND:-std}
stem=${STEM:-}
style=${STYLE:-whitegrid}
k_sweep_csv=${K_SWEEP_CSV:-}

predictor=${PREDICTOR:-Chronos2}
panel_seed=${PANEL_SEED:-42}
prefix_csv=${PREFIX_CSV:-}
candidate_csv=${CANDIDATE_CSV:-}
panel_npz=${PANEL_NPZ:-}

cd "$PROJECT_ROOT"
[[ -d "$results_dir" ]] || { echo "Run directory missing: $results_dir" >&2; exit 1; }
mkdir -p "$out_dir"

case "$plot_kind" in
  k_sweep|ksweep|k-sweep)
    args=(
      -m regain.visualization
      k_sweep
      --dataset "$dataset"
      --results_dir "$results_dir"
      --out_dir "$out_dir"
      --band "$band"
      --style "$style"
    )
    [[ -n "$settings" ]] && args+=(--settings "$settings")
    [[ -n "$methods" ]] && args+=(--methods "$methods")
    [[ -n "$stem" ]] && args+=(--stem "$stem")
    [[ -n "$k_sweep_csv" ]] && args+=(--k_sweep_csv "$k_sweep_csv")
    "$python_cmd" "${args[@]}"
    ;;
  diagnostics|diagnostic)
    args=(
      -m regain.visualization
      diagnostics
      --dataset "$dataset"
      --results_dir "$results_dir"
      --out_dir "$out_dir"
      --predictor "$predictor"
      --panel_seed "$panel_seed"
      --style "$style"
    )
    [[ -n "$prefix_csv" ]] && args+=(--prefix_csv "$prefix_csv")
    [[ -n "$candidate_csv" ]] && args+=(--candidate_csv "$candidate_csv")
    [[ -n "$panel_npz" ]] && args+=(--panel_npz "$panel_npz")
    "$python_cmd" "${args[@]}"
    ;;
  *)
    echo "Unsupported PLOT_KIND=$plot_kind. Use k_sweep or diagnostics." >&2
    exit 1
    ;;
esac
