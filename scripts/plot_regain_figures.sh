#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

if [[ -n "${PYTHON_EXE:-}" ]]; then
  python_cmd=$PYTHON_EXE
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  python_cmd="$PROJECT_ROOT/.venv/bin/python"
else
  python_cmd=python
fi

dataset=${DATASET:-beijingmultisite}
plot_kind=${PLOT_KIND:-k_sweep}

case "$dataset" in
  beijingmultisite|beijing|BeijingMultisite)
    dataset=beijingmultisite
    default_results_dir="outputs/beijingmultisite"
    default_settings="Chronos2:series=Chronos2 indep.,Chronos2:grouped=Chronos2 joint,TimesFM:transformers=TimesFM indep."
    ;;
  tourism)
    default_results_dir="outputs/tourism_chronos2"
    default_settings="Chronos2:grouped=Chronos2 joint"
    ;;
  *)
    default_results_dir="outputs/$dataset"
    default_settings=""
    ;;
esac

results_dir=${RESULTS_DIR:-$default_results_dir}
out_dir=${OUT_DIR:-"$results_dir/figures"}
settings=${SETTINGS:-$default_settings}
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
mkdir -p "$out_dir"

case "$plot_kind" in
  k_sweep|ksweep|k-sweep)
    args=(
      -m utils.visualization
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
      -m utils.visualization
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
