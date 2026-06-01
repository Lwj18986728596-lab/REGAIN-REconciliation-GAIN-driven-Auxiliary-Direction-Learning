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

# BeijingMultisite multiseed runner.
# This dataset has no observed hierarchy, so the experiment is all-series only
# and the summary focuses on total MAE/MSE.
dataset_name=beijingmultisite
base_out_dir=${BASE_OUT_DIR:-outputs/beijingmultisite}
predictor_name=${PREDICTOR:-Chronos2}
case "$predictor_name" in
  Chronos2|chronos2|chronos)
    predictor_name=Chronos2
    ;;
  TimesFM|timesfm|timesfm25|timesfm2.5)
    predictor_name=TimesFM
    ;;
  *)
    echo "Unsupported predictor for this BeijingMultisite script: $predictor_name" >&2
    echo "Use PREDICTOR=Chronos2 or PREDICTOR=TimesFM." >&2
    exit 1
    ;;
esac
seed_list_string=${SEED_LIST:-"44"}
gpu_list_string=${GPU_LIST:-"0,1"}

train_ratio=${TRAIN_RATIO:-0.70}
val_ratio=${VAL_RATIO:-0.10}

regain_k_values=${REGAIN_K_VALUES:-"1,2,4,6,8"}
#MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain
regain_compare_methods=${REGAIN_COMPARE_METHODS:-"MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,RegainStagewise,Regain"}
regain_restarts=${REGAIN_RESTARTS:-3}
regain_max_iter=${REGAIN_MAX_ITER:-15}
regain_basis_dim=${REGAIN_BASIS_DIM:-8}
regain_split_cov_len=${REGAIN_SPLIT_COV_LEN:-}
regain_split_search_len=${REGAIN_SPLIT_SEARCH_LEN:-}
method_shard_label=${REGAIN_METHOD_SHARD_LABEL:-${METHOD_SHARD_LABEL:-FLAP}}

regain_gaintr_stagewise_restarts=${REGAIN_GAINTR_STAGEWISE_RESTARTS:-8}
regain_gaintr_stagewise_outer_loops=${REGAIN_GAINTR_STAGEWISE_OUTER_LOOPS:-3}
regain_gaintr_stagewise_inner_steps=${REGAIN_GAINTR_STAGEWISE_INNER_STEPS:-5}
regain_gaintr_stagewise_lr=${REGAIN_GAINTR_STAGEWISE_LR:-0.05}
regain_gaintr_joint_max_iter=${REGAIN_GAINTR_JOINT_MAX_ITER:-10}
regain_gaintr_radius_init=${REGAIN_GAINTR_RADIUS_INIT:-0.1}
regain_gaintr_radius_max=${REGAIN_GAINTR_RADIUS_MAX:-0.5}
regain_gaintr_radius_min=${REGAIN_GAINTR_RADIUS_MIN:-1e-3}
regain_gaintr_basis_dim=${REGAIN_GAINTR_BASIS_DIM:-8}
regain_gaintr_force_math_sdpa=${REGAIN_GAINTR_FORCE_MATH_SDPA:-true}
regain_export_diagnostics=${REGAIN_EXPORT_DIAGNOSTICS:-false}
regain_diag_random_probe_count=${REGAIN_DIAG_RANDOM_PROBE_COUNT:-64}
regain_diag_export_repr_seed=${REGAIN_DIAG_EXPORT_REPR_SEED:-42}

chronos2_model_id=${CHRONOS2_MODEL_ID:-amazon/chronos-2}
chronos2_torch_dtype=${CHRONOS2_TORCH_DTYPE:-float32}
chronos2_local_files_only=${CHRONOS2_LOCAL_FILES_ONLY:-false}
chronos2_series_mode=${CHRONOS2_SERIES_MODE:-grouped}
case "$chronos2_series_mode" in
  grouped|series)
    ;;
  *)
    echo "Unsupported CHRONOS2_SERIES_MODE=$chronos2_series_mode. Use grouped or series." >&2
    exit 1
    ;;
esac

timesfm25_model_id=${TIMESFM25_MODEL_ID:-google/timesfm-2.5-200m-transformers}
timesfm25_torch_dtype=${TIMESFM25_TORCH_DTYPE:-float32}
timesfm25_local_files_only=${TIMESFM25_LOCAL_FILES_ONLY:-false}
timesfm25_forecast_context_len=${TIMESFM25_FORECAST_CONTEXT_LEN:-}
timesfm25_batch_size=${TIMESFM25_BATCH_SIZE:-64}
timesfm25_backend=${TIMESFM25_BACKEND:-transformers}
timesfm_vendor_dir=${TIMESFM_VENDOR_DIR:-"$PROJECT_ROOT/.vendor/timesfm_tf554"}
run_workers_in_background=${RUN_WORKERS_IN_BACKGROUND:-true}

beijingmultisite_path=${BEIJINGMULTISITE_PATH:-data/BeijingMultisitePM25Daily.csv}
batch_size=${BATCH_SIZE:-2}
test_ratio=$(awk "BEGIN {printf \"%.2f\", 1 - $train_ratio - $val_ratio}")

split_csv_or_space_list() {
  local raw_value=$1
  local -n out_array=$2
  mapfile -t out_array < <(
    printf '%s\n' "$raw_value" \
      | tr ',\t' '  ' \
      | tr ' ' '\n' \
      | sed '/^[[:space:]]*$/d'
  )
}

filter_timesfm_compare_methods() {
  local input_methods=$1
  local backend=$2
  if [[ "$backend" == "transformers" ]]; then
    printf '%s\n' "$input_methods"
    return
  fi

  local old_ifs=$IFS
  IFS=',' read -r -a raw_methods <<< "$input_methods"
  IFS=$old_ifs

  local kept=()
  local method trimmed upper
  for method in "${raw_methods[@]}"; do
    trimmed=$(printf '%s' "$method" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
    upper=$(printf '%s' "$trimmed" | tr '[:lower:]' '[:upper:]')
    case "$upper" in
      PREDICTABILITYRTR|PREDICTABILITY|PREDRTR|REGAINSTAGEWISE|REGAIN|DIRECTGAINRTR|GAINRTR|NEWMETHOD3)
        ;;
      *)
        [[ -n "$trimmed" ]] && kept+=("$trimmed")
        ;;
    esac
  done

  local joined=""
  local item
  for item in "${kept[@]}"; do
    if [[ -z "$joined" ]]; then
      joined="$item"
    else
      joined="$joined,$item"
    fi
  done
  printf '%s\n' "$joined"
}

cd "$PROJECT_ROOT"
mkdir -p "$base_out_dir"

timestamp() {
  date '+%F %T'
}

safe_path_component() {
  local raw_value=$1
  printf '%s' "$raw_value" \
    | tr -c 'A-Za-z0-9_.=-' '_' \
    | sed 's/^_*//; s/_*$//'
}

prepend_pythonpath() {
  local extra_path=$1
  if [[ -z "$extra_path" ]]; then
    printf '%s\n' "${PYTHONPATH:-}"
    return
  fi
  if [[ -n "${PYTHONPATH:-}" ]]; then
    printf '%s:%s\n' "$extra_path" "$PYTHONPATH"
  else
    printf '%s\n' "$extra_path"
  fi
}

split_csv_or_space_list "$seed_list_string" seed_list
split_csv_or_space_list "$gpu_list_string" gpu_list
script_extra_args=("$@")

if [[ ${#gpu_list[@]} -eq 0 ]]; then
  echo "GPU_LIST must contain at least one GPU id." >&2
  exit 1
fi

current_compare_methods="$regain_compare_methods"
if [[ "$predictor_name" == "TimesFM" ]]; then
  current_compare_methods=$(filter_timesfm_compare_methods "$regain_compare_methods" "$timesfm25_backend")
  if [[ -z "$current_compare_methods" ]]; then
    echo "TimesFM backend=$timesfm25_backend left no runnable methods after filtering." >&2
    exit 1
  fi
  experiment_label="$timesfm25_backend"
  predictor_mode="$timesfm25_backend"
else
  experiment_label="$chronos2_series_mode"
  predictor_mode="$chronos2_series_mode"
fi

declare -a tasks=()
for seed in "${seed_list[@]}"; do
  tasks+=("${predictor_name}|${experiment_label}|${predictor_mode}|${seed}|${current_compare_methods}")
done

echo "Using Python: $python_cmd"
echo "Base output dir: $base_out_dir"
echo "Dataset: $dataset_name"
echo "Predictor: $predictor_name"
echo "Seeds: ${seed_list[*]}"
echo "GPUs: ${gpu_list[*]}"
echo "Data split: train=$train_ratio val=$val_ratio test=$test_ratio"
echo "BeijingMultisite path: $beijingmultisite_path"
echo "Forecast batch_size: $batch_size"
echo "regain_k_values: $regain_k_values"
echo "Methods: $current_compare_methods"
if [[ -n "$method_shard_label" ]]; then
  echo "Method shard label: $method_shard_label"
fi
if [[ -n "$regain_split_cov_len" || -n "$regain_split_search_len" ]]; then
  echo "Regain split ratio override: cov:search=$regain_split_cov_len:$regain_split_search_len"
else
  echo "Regain split override: <default policy from run_regain.py>"
  echo "Train partition policy: beijingmultisite defaults to cov≈78% of train and search≈22% of train."
fi
echo "Regain stagewise_restarts=$regain_gaintr_stagewise_restarts outer_loops=$regain_gaintr_stagewise_outer_loops inner_steps=$regain_gaintr_stagewise_inner_steps"
echo "Regain joint_max_iter=$regain_gaintr_joint_max_iter basis_dim=$regain_gaintr_basis_dim math_sdpa=$regain_gaintr_force_math_sdpa"
echo "Diagnostics export=$regain_export_diagnostics random_probe_count=$regain_diag_random_probe_count repr_seed=$regain_diag_export_repr_seed"
if [[ "$predictor_name" == "Chronos2" ]]; then
  echo "Chronos2 series_mode: $chronos2_series_mode"
elif [[ "$predictor_name" == "TimesFM" ]]; then
  echo "TimesFM backend: $timesfm25_backend"
fi
echo "Run workers in background: $run_workers_in_background"
if [[ "$predictor_name" == "TimesFM" && "$timesfm25_backend" == "transformers" ]]; then
  if "$python_cmd" -c "from transformers import TimesFm2_5ModelForPrediction" >/dev/null 2>&1; then
    echo "TimesFM transformers available in active Python; not prepending vendor dir"
    timesfm_vendor_dir=
  else
    if [[ ! -d "$timesfm_vendor_dir/transformers" ]]; then
      echo "Missing vendored TimesFM transformers at: $timesfm_vendor_dir" >&2
      exit 1
    fi
    echo "TimesFM vendor dir: $timesfm_vendor_dir"
  fi
fi
echo "Prepared tasks: ${#tasks[@]}"
for task in "${tasks[@]}"; do
  IFS='|' read -r predictor_name experiment_label predictor_mode seed current_compare_methods <<< "$task"
  if [[ -n "$current_compare_methods" ]]; then
    method_display="$current_compare_methods"
  else
    method_display="<base-only>"
  fi
  echo "  - predictor=$predictor_name experiment=$experiment_label mode=$predictor_mode seed=$seed methods=$method_display"
done

run_worker() {
  local gpu_index=$1
  gpu_id="${gpu_list[$gpu_index]}"
  worker_log="$base_out_dir/worker_gpu${gpu_id}.log"
  echo "[$(timestamp)] spawning worker gpu=$gpu_id log=$worker_log" | tee -a "$base_out_dir/launcher.log"
  (
    current_task="idle"
    trap 'status=$?; echo "[$(timestamp)] worker gpu=$gpu_id exiting status=$status current_task=$current_task" | tee -a "$worker_log"' EXIT
    trap 'echo "[$(timestamp)] worker gpu=$gpu_id received SIGHUP current_task=$current_task" | tee -a "$worker_log"' HUP
    trap 'echo "[$(timestamp)] worker gpu=$gpu_id received SIGINT current_task=$current_task" | tee -a "$worker_log"' INT
    trap 'echo "[$(timestamp)] worker gpu=$gpu_id received SIGTERM current_task=$current_task" | tee -a "$worker_log"' TERM
    ran_any=0
    for task_index in "${!tasks[@]}"; do
      if (( task_index % ${#gpu_list[@]} != gpu_index )); then
        continue
      fi

      IFS='|' read -r predictor_name experiment_label predictor_mode seed current_compare_methods <<< "${tasks[$task_index]}"
      run_out_dir="$base_out_dir/${predictor_name}/${experiment_label}/seed_${seed}"
      if [[ -n "$method_shard_label" ]]; then
        safe_method_shard=$(safe_path_component "$method_shard_label")
        if [[ -z "$safe_method_shard" ]]; then
          echo "Invalid empty method shard label after sanitizing: $method_shard_label" >&2
          exit 1
        fi
        run_out_dir="$run_out_dir/method_${safe_method_shard}"
      fi
      mkdir -p "$run_out_dir"
      current_task="dataset=${dataset_name} predictor=${predictor_name} experiment=${experiment_label} mode=${predictor_mode} seed=${seed}"
      summary_path="$run_out_dir/regain_summary_${dataset_name}.csv"
      if [[ -f "$summary_path" ]]; then
        echo "[$(timestamp)] GPU $gpu_id skipping completed $current_task -> $summary_path" | tee -a "$worker_log"
        current_task="idle"
        continue
      fi

      extra_predictor_args=()
      run_env=()
      if [[ "$predictor_name" == "Chronos2" ]]; then
        extra_predictor_args+=(
          --chronos2_model_id "$chronos2_model_id"
          --chronos2_torch_dtype "$chronos2_torch_dtype"
          --chronos2_local_files_only "$chronos2_local_files_only"
          --chronos2_series_mode "$predictor_mode"
        )
      elif [[ "$predictor_name" == "TimesFM" ]]; then
        extra_predictor_args+=(
          --timesfm25_model_id "$timesfm25_model_id"
          --timesfm25_torch_dtype "$timesfm25_torch_dtype"
          --timesfm25_local_files_only "$timesfm25_local_files_only"
          --timesfm25_batch_size "$timesfm25_batch_size"
          --timesfm25_backend "$predictor_mode"
        )
        if [[ -n "$timesfm25_forecast_context_len" ]]; then
          extra_predictor_args+=(--timesfm25_forecast_context_len "$timesfm25_forecast_context_len")
        fi
        if [[ "$predictor_mode" == "transformers" && -n "$timesfm_vendor_dir" ]]; then
          run_env+=(PYTHONPATH="$(prepend_pythonpath "$timesfm_vendor_dir")")
        fi
      else
        echo "Unsupported predictor: $predictor_name" >&2
        exit 1
      fi

      split_args=()
      if [[ -n "$regain_split_cov_len" ]]; then
        split_args+=(--regain_split_cov_len "$regain_split_cov_len")
      fi
      if [[ -n "$regain_split_search_len" ]]; then
        split_args+=(--regain_split_search_len "$regain_split_search_len")
      fi

      echo "============================================================" | tee -a "$worker_log"
      echo "[$(timestamp)] GPU $gpu_id starting $current_task -> $run_out_dir" | tee -a "$worker_log"
      echo "[$(timestamp)] Methods for this run: $current_compare_methods" | tee -a "$worker_log"
      echo "============================================================" | tee -a "$worker_log"

      set +e
      env "${run_env[@]}" CUDA_VISIBLE_DEVICES="$gpu_id" "$python_cmd" -u run_regain.py \
        --dataset "$dataset_name" \
        --predictor "$predictor_name" \
        --device cuda \
        --out_dir "$run_out_dir" \
        --seed "$seed" \
        --train_ratio "$train_ratio" \
        --val_ratio "$val_ratio" \
        --batch_size "$batch_size" \
        --beijingmultisite_path "$beijingmultisite_path" \
        --regain_k_values "$regain_k_values" \
        --regain_restarts "$regain_restarts" \
        --regain_max_iter "$regain_max_iter" \
        --regain_basis_dim "$regain_basis_dim" \
        --regain_compare_methods "$current_compare_methods" \
        --regain_gaintr_stagewise_restarts "$regain_gaintr_stagewise_restarts" \
        --regain_gaintr_stagewise_outer_loops "$regain_gaintr_stagewise_outer_loops" \
        --regain_gaintr_stagewise_inner_steps "$regain_gaintr_stagewise_inner_steps" \
        --regain_gaintr_stagewise_lr "$regain_gaintr_stagewise_lr" \
        --regain_gaintr_joint_max_iter "$regain_gaintr_joint_max_iter" \
        --regain_gaintr_radius_init "$regain_gaintr_radius_init" \
        --regain_gaintr_radius_max "$regain_gaintr_radius_max" \
        --regain_gaintr_radius_min "$regain_gaintr_radius_min" \
        --regain_gaintr_basis_dim "$regain_gaintr_basis_dim" \
        --regain_gaintr_force_math_sdpa "$regain_gaintr_force_math_sdpa" \
        --regain_export_diagnostics "$regain_export_diagnostics" \
        --regain_diag_random_probe_count "$regain_diag_random_probe_count" \
        --regain_diag_export_repr_seed "$regain_diag_export_repr_seed" \
        "${split_args[@]}" \
        "${extra_predictor_args[@]}" \
        "${script_extra_args[@]}" 2>&1 | tee -a "$worker_log"
      cmd_status=${PIPESTATUS[0]}
      tee_status=0
      if (( ${#PIPESTATUS[@]} > 1 )); then
        tee_status=${PIPESTATUS[1]}
      fi
      set -e
      echo "[$(timestamp)] GPU $gpu_id finished $current_task python_exit=$cmd_status tee_exit=$tee_status" | tee -a "$worker_log"
      if (( cmd_status != 0 )); then
        exit "$cmd_status"
      fi

      ran_any=1
      current_task="idle"
    done

    if (( ran_any == 0 )); then
      echo "[$(timestamp)] GPU $gpu_id had no assigned tasks." | tee -a "$worker_log"
    fi
  )
}

worker_pids=()
for gpu_index in "${!gpu_list[@]}"; do
  if [[ "$run_workers_in_background" == "true" ]]; then
    run_worker "$gpu_index" &
    worker_pids+=("$!")
  else
    run_worker "$gpu_index"
  fi
done

if [[ "$run_workers_in_background" == "true" ]]; then
  echo "[$(timestamp)] waiting for ${#worker_pids[@]} workers" | tee -a "$base_out_dir/launcher.log"
  for worker_pid in "${worker_pids[@]}"; do
    set +e
    wait "$worker_pid"
    worker_status=$?
    set -e
    echo "[$(timestamp)] waited worker pid=$worker_pid exit=$worker_status" | tee -a "$base_out_dir/launcher.log"
    if (( worker_status != 0 )); then
      exit "$worker_status"
    fi
  done
fi

REGAIN_BEIJINGMULTISITE_OUT_DIR="$base_out_dir" "$python_cmd" - <<'PY'
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd

base = Path(os.environ["REGAIN_BEIJINGMULTISITE_OUT_DIR"])
summary_frames = []
k_frames = []
efficiency_frames = []
prefix_frames = []
candidate_frames = []
panel_groups = {}

def infer_run_metadata(csv_path):
    rel_parts = csv_path.relative_to(base).parts
    seed_idx = None
    for idx, part in enumerate(rel_parts[:-1]):
        if part.startswith("seed_"):
            seed_idx = idx
    if seed_idx is None:
        return None
    try:
        seed = int(rel_parts[seed_idx].split("_", 1)[1])
    except Exception:
        return None
    variant = rel_parts[seed_idx - 1] if seed_idx >= 1 else ""
    predictor = rel_parts[seed_idx - 2] if seed_idx >= 2 else ""
    method_shard = ""
    if seed_idx + 1 < len(rel_parts) - 1:
        method_shard = "/".join(rel_parts[seed_idx + 1 : -1])
    return {
        "dataset": "beijingmultisite",
        "predictor": predictor,
        "config": variant,
        "variant": variant,
        "seed": seed,
        "method_shard": method_shard,
    }

def add_metadata(frame, metadata):
    for column in ["method_shard", "seed", "variant", "config", "predictor", "dataset"]:
        if column not in frame.columns:
            frame.insert(0, column, metadata[column])
    return frame

def safe_path_component(value):
    value = re.sub(r"[^A-Za-z0-9_.=-]+", "_", str(value)).strip("_")
    return value or "default"

def dedupe_runs(frames):
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    key_columns = [
        column
        for column in [
            "dataset",
            "predictor",
            "variant",
            "seed",
            "method",
            "k",
            "k_cap",
            "k_effective",
            "selected_on",
        ]
        if column in combined.columns
    ]
    if key_columns:
        combined = combined.drop_duplicates(subset=key_columns, keep="last")
    return combined

for summary_path in sorted(base.glob("**/regain_summary_*.csv")):
    metadata = infer_run_metadata(summary_path)
    if metadata is None:
        continue
    try:
        df = add_metadata(pd.read_csv(summary_path), metadata)
    except Exception as exc:
        print(f"Skipping unreadable summary {summary_path}: {exc}")
        continue
    summary_frames.append(df)

for k_path in sorted(base.glob("**/regain_k_sweep_*.csv")):
    metadata = infer_run_metadata(k_path)
    if metadata is None:
        continue
    try:
        df = add_metadata(pd.read_csv(k_path), metadata)
    except Exception as exc:
        print(f"Skipping unreadable k-sweep {k_path}: {exc}")
        continue
    k_frames.append(df)

for efficiency_path in sorted(base.glob("**/regain_efficiency_*.csv")):
    metadata = infer_run_metadata(efficiency_path)
    if metadata is None:
        continue
    try:
        df = add_metadata(pd.read_csv(efficiency_path), metadata)
    except Exception as exc:
        print(f"Skipping unreadable efficiency {efficiency_path}: {exc}")
        continue
    efficiency_frames.append(df)

for prefix_path in sorted(base.glob("**/regain_prefix_diagnostics_*.csv")):
    metadata = infer_run_metadata(prefix_path)
    if metadata is None:
        continue
    try:
        df = add_metadata(pd.read_csv(prefix_path), metadata)
    except Exception as exc:
        print(f"Skipping unreadable prefix diagnostics {prefix_path}: {exc}")
        continue
    prefix_frames.append(df)

for candidate_path in sorted(base.glob("**/regain_candidate_diagnostics_*.csv")):
    metadata = infer_run_metadata(candidate_path)
    if metadata is None:
        continue
    try:
        df = add_metadata(pd.read_csv(candidate_path), metadata)
    except Exception as exc:
        print(f"Skipping unreadable candidate diagnostics {candidate_path}: {exc}")
        continue
    candidate_frames.append(df)

for panel_path in sorted(base.glob("**/regain_panel_diagnostics_*.npz")):
    metadata = infer_run_metadata(panel_path)
    if metadata is None:
        continue
    key = (metadata["predictor"], metadata["variant"], metadata["seed"])
    panel_groups.setdefault(key, []).append(panel_path)

summary_combined = dedupe_runs(summary_frames)
k_combined = dedupe_runs(k_frames)
if summary_combined is not None:
    summary_combined.to_csv(base / "combined_selected_summary.csv", index=False, float_format="%.6f")
if k_combined is not None:
    k_combined.to_csv(base / "combined_k_sweep.csv", index=False, float_format="%.6f")
efficiency_combined = dedupe_runs(efficiency_frames)
if efficiency_combined is not None:
    efficiency_combined.to_csv(base / "combined_efficiency.csv", index=False, float_format="%.6f")
if prefix_frames:
    pd.concat(prefix_frames, ignore_index=True).to_csv(base / "combined_prefix_diagnostics.csv", index=False, float_format="%.6f")
if candidate_frames:
    pd.concat(candidate_frames, ignore_index=True).to_csv(base / "combined_candidate_diagnostics.csv", index=False, float_format="%.6f")
for (predictor, variant, seed), panel_paths in sorted(panel_groups.items()):
    payload = {}
    for panel_path in panel_paths:
        with np.load(panel_path, allow_pickle=True) as panel:
            for key in panel.files:
                payload[key] = panel[key]
    out_name = (
        f"combined_panel_diagnostics_"
        f"{safe_path_component(predictor)}_"
        f"{safe_path_component(variant)}_"
        f"seed_{seed}.npz"
    )
    np.savez_compressed(base / out_name, **payload)
PY

echo "Combined selected summary: $base_out_dir/combined_selected_summary.csv"
echo "Combined k sweep:         $base_out_dir/combined_k_sweep.csv"
echo "Combined efficiency:      $base_out_dir/combined_efficiency.csv"
echo "Combined prefix diag:     $base_out_dir/combined_prefix_diagnostics.csv"
echo "Combined candidate diag:  $base_out_dir/combined_candidate_diagnostics.csv"
echo "Combined panel diag:      $base_out_dir/combined_panel_diagnostics_<predictor>_<variant>_seed_<seed>.npz"
