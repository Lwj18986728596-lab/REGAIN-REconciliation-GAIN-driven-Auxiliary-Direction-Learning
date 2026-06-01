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

# Tourism-only Regain multiseed runner.
# Default predictor is TimesFM with the transformers backend.
# For Chronos2, grouped mode also reports multivariate base forecasts.
dataset_name=tourism
predictor_name=${PREDICTOR:-Chronos2}
tourism_train_ratio=${TOURISM_TRAIN_RATIO:-0.75}
tourism_val_ratio=${TOURISM_VAL_RATIO:-0.10}
tourism_test_ratio=${TOURISM_TEST_RATIO:-0.15}
tourism_seq_len=${TOURISM_SEQ_LEN:-16}
if [[ -n "${BASE_OUT_DIR:-}" ]]; then
  base_out_dir=$BASE_OUT_DIR
elif [[ "$predictor_name" == "TimesFM" ]]; then
  base_out_dir=outputs/tourism_timesfm
else
  base_out_dir=outputs/tourism_chronos2
fi
seed_list_string=${SEED_LIST:-"42"}
gpu_list_string=${GPU_LIST:-"0 1"}

regain_k_values=${REGAIN_K_VALUES:-"1,2,4,6,8"}
#MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain
regain_compare_methods=${REGAIN_COMPARE_METHODS:-"MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain"}
regain_restarts=${REGAIN_RESTARTS:-3}
regain_max_iter=${REGAIN_MAX_ITER:-15}
regain_basis_dim=${REGAIN_BASIS_DIM:-8}
regain_split_cov_len=${REGAIN_SPLIT_COV_LEN:-144}
regain_split_search_len=${REGAIN_SPLIT_SEARCH_LEN:-36}

regain_gaintr_stagewise_restarts=${REGAIN_GAINTR_STAGEWISE_RESTARTS:-16}
regain_gaintr_stagewise_outer_loops=${REGAIN_GAINTR_STAGEWISE_OUTER_LOOPS:-5}
regain_gaintr_stagewise_inner_steps=${REGAIN_GAINTR_STAGEWISE_INNER_STEPS:-8}
regain_gaintr_stagewise_lr=${REGAIN_GAINTR_STAGEWISE_LR:-0.05}
regain_gaintr_joint_max_iter=${REGAIN_GAINTR_JOINT_MAX_ITER:-30}
regain_gaintr_radius_init=${REGAIN_GAINTR_RADIUS_INIT:-0.1}
regain_gaintr_radius_max=${REGAIN_GAINTR_RADIUS_MAX:-0.5}
regain_gaintr_radius_min=${REGAIN_GAINTR_RADIUS_MIN:-1e-3}
regain_gaintr_basis_dim=${REGAIN_GAINTR_BASIS_DIM:-16}
regain_gaintr_force_math_sdpa=${REGAIN_GAINTR_FORCE_MATH_SDPA:-true}
regain_export_diagnostics=${REGAIN_EXPORT_DIAGNOSTICS:-true}
regain_diag_random_probe_count=${REGAIN_DIAG_RANDOM_PROBE_COUNT:-64}
regain_diag_export_repr_seed=${REGAIN_DIAG_EXPORT_REPR_SEED:-42}

chronos2_model_id=${CHRONOS2_MODEL_ID:-amazon/chronos-2}
chronos2_torch_dtype=${CHRONOS2_TORCH_DTYPE:-float32}
chronos2_local_files_only=${CHRONOS2_LOCAL_FILES_ONLY:-false}
chronos2_series_mode=${CHRONOS2_SERIES_MODE:-series}

timesfm25_model_id=${TIMESFM25_MODEL_ID:-google/timesfm-2.5-200m-transformers}
timesfm25_torch_dtype=${TIMESFM25_TORCH_DTYPE:-float32}
timesfm25_local_files_only=${TIMESFM25_LOCAL_FILES_ONLY:-false}
timesfm25_forecast_context_len=${TIMESFM25_FORECAST_CONTEXT_LEN:-}
timesfm25_batch_size=${TIMESFM25_BATCH_SIZE:-64}
timesfm25_backend=${TIMESFM25_BACKEND:-transformers}
timesfm_vendor_dir=${TIMESFM_VENDOR_DIR:-"$PROJECT_ROOT/.vendor/timesfm_tf554"}

cd "$PROJECT_ROOT"
mkdir -p "$base_out_dir"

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

read -r -a seed_list <<< "$seed_list_string"
read -r -a gpu_list <<< "$gpu_list_string"

if [[ ${#gpu_list[@]} -eq 0 ]]; then
  echo "GPU_LIST must contain at least one GPU id." >&2
  exit 1
fi

declare -a tasks=()
for seed in "${seed_list[@]}"; do
  tasks+=("${dataset_name}|${predictor_name}|${seed}")
done

echo "Using Python: $python_cmd"
echo "Base output dir: $base_out_dir"
echo "Dataset: $dataset_name"
echo "Predictor: $predictor_name"
echo "Seeds: ${seed_list[*]}"
echo "GPUs: ${gpu_list[*]}"
echo "Tourism split: train_ratio=$tourism_train_ratio val_ratio=$tourism_val_ratio test_ratio=$tourism_test_ratio seq_len=$tourism_seq_len"
echo "Regain train partition: cov:search ratio=$regain_split_cov_len:$regain_split_search_len"
echo "regain_k_values: $regain_k_values"
echo "Methods: $regain_compare_methods"
echo "Regain stagewise_restarts=$regain_gaintr_stagewise_restarts outer_loops=$regain_gaintr_stagewise_outer_loops inner_steps=$regain_gaintr_stagewise_inner_steps"
echo "Regain joint_max_iter=$regain_gaintr_joint_max_iter basis_dim=$regain_gaintr_basis_dim math_sdpa=$regain_gaintr_force_math_sdpa"
echo "Diagnostics export=$regain_export_diagnostics random_probe_count=$regain_diag_random_probe_count repr_seed=$regain_diag_export_repr_seed"
if [[ "$predictor_name" == "Chronos2" ]]; then
  echo "Chronos2 series_mode=$chronos2_series_mode"
  echo "Base forecast rows: univariate bottom->all + multivariate bottom->all"
elif [[ "$predictor_name" == "TimesFM" ]]; then
  echo "TimesFM backend=$timesfm25_backend"
  echo "Base forecast rows: univariate bottom->all"
  if [[ "$timesfm25_backend" == "transformers" ]]; then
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
fi

worker_pids=()
for gpu_index in "${!gpu_list[@]}"; do
  gpu_id="${gpu_list[$gpu_index]}"
  (
    ran_any=0
    for task_index in "${!tasks[@]}"; do
      if (( task_index % ${#gpu_list[@]} != gpu_index )); then
        continue
      fi

      IFS='|' read -r dataset_name predictor_name seed <<< "${tasks[$task_index]}"
      if [[ "$predictor_name" == "Chronos2" ]]; then
        run_out_dir="$base_out_dir/${predictor_name}/${chronos2_series_mode}/seed_${seed}"
      else
        run_out_dir="$base_out_dir/${predictor_name}/seed_${seed}"
      fi
      worker_log="$base_out_dir/worker_gpu${gpu_id}.log"
      mkdir -p "$run_out_dir"

      extra_predictor_args=()
      run_env=()
      current_compare_methods="$regain_compare_methods"
      if [[ "$predictor_name" == "Chronos2" ]]; then
        extra_predictor_args+=(
          --chronos2_model_id "$chronos2_model_id"
          --chronos2_torch_dtype "$chronos2_torch_dtype"
          --chronos2_local_files_only "$chronos2_local_files_only"
          --chronos2_series_mode "$chronos2_series_mode"
        )
      elif [[ "$predictor_name" == "TimesFM" ]]; then
        extra_predictor_args+=(
          --timesfm25_model_id "$timesfm25_model_id"
          --timesfm25_torch_dtype "$timesfm25_torch_dtype"
          --timesfm25_local_files_only "$timesfm25_local_files_only"
          --timesfm25_batch_size "$timesfm25_batch_size"
          --timesfm25_backend "$timesfm25_backend"
        )
        if [[ -n "$timesfm25_forecast_context_len" ]]; then
          extra_predictor_args+=(--timesfm25_forecast_context_len "$timesfm25_forecast_context_len")
        fi
        if [[ "$timesfm25_backend" != "transformers" ]]; then
          echo "This tourism script fixes TimesFM to the transformers backend. Got TIMESFM25_BACKEND=$timesfm25_backend" >&2
          exit 1
        fi
        if [[ -n "$timesfm_vendor_dir" ]]; then
          run_env+=(PYTHONPATH="$(prepend_pythonpath "$timesfm_vendor_dir")")
        fi
      else
        echo "Unsupported predictor for this tourism script: $predictor_name" >&2
        exit 1
      fi

      echo "============================================================" | tee -a "$worker_log"
      echo "GPU $gpu_id running dataset=$dataset_name predictor=$predictor_name seed=$seed -> $run_out_dir" | tee -a "$worker_log"
      echo "Methods for this run: $current_compare_methods" | tee -a "$worker_log"
      echo "============================================================" | tee -a "$worker_log"

      env "${run_env[@]}" CUDA_VISIBLE_DEVICES="$gpu_id" "$python_cmd" -u run_regain.py \
        --dataset "$dataset_name" \
        --predictor "$predictor_name" \
        --device cuda \
        --out_dir "$run_out_dir" \
        --train_ratio "$tourism_train_ratio" \
        --val_ratio "$tourism_val_ratio" \
        --test_ratio "$tourism_test_ratio" \
        --seq_len "$tourism_seq_len" \
        --seed "$seed" \
        --regain_k_values "$regain_k_values" \
        --regain_restarts "$regain_restarts" \
        --regain_max_iter "$regain_max_iter" \
        --regain_basis_dim "$regain_basis_dim" \
        --regain_split_cov_len "$regain_split_cov_len" \
        --regain_split_search_len "$regain_split_search_len" \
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
        "${extra_predictor_args[@]}" \
        "$@" 2>&1 | tee -a "$worker_log"

      ran_any=1
    done

    if (( ran_any == 0 )); then
      echo "GPU $gpu_id had no assigned tasks."
    fi
  ) &
  worker_pids+=("$!")
done

for worker_pid in "${worker_pids[@]}"; do
  wait "$worker_pid"
done

REGAIN_MULTI_OUT_DIR="$base_out_dir" "$python_cmd" - <<'PY'
from pathlib import Path
import os
import pandas as pd

base = Path(os.environ["REGAIN_MULTI_OUT_DIR"])
summary_frames = []
k_frames = []
efficiency_frames = []
prefix_frames = []
candidate_frames = []

def iter_result_paths(pattern):
    seen = set()
    for path in sorted(base.glob(f"*/seed_*/{pattern}")):
        if path not in seen:
            seen.add(path)
            yield path
    for path in sorted(base.glob(f"*/*/seed_*/{pattern}")):
        if path not in seen:
            seen.add(path)
            yield path

def result_metadata(path):
    seed_dir = path.parent
    predictor_or_variant_dir = seed_dir.parent
    predictor_dir = predictor_or_variant_dir.parent
    try:
        seed = int(seed_dir.name.split("_", 1)[1])
    except Exception:
        return None
    variant = ""
    if predictor_dir != base:
        predictor = predictor_dir.name
        variant = predictor_or_variant_dir.name
    else:
        predictor = predictor_or_variant_dir.name
    return predictor, variant, seed

for summary_path in iter_result_paths("regain_summary_*.csv"):
    metadata = result_metadata(summary_path)
    if metadata is None:
        continue
    predictor, variant, seed = metadata
    df = pd.read_csv(summary_path)
    df.insert(0, "seed", seed)
    if variant:
        df.insert(0, "variant", variant)
    df.insert(0, "predictor", predictor)
    df.insert(0, "dataset", "tourism")
    summary_frames.append(df)

for k_path in iter_result_paths("regain_k_sweep_*.csv"):
    metadata = result_metadata(k_path)
    if metadata is None:
        continue
    predictor, variant, seed = metadata
    df = pd.read_csv(k_path)
    df.insert(0, "seed", seed)
    if variant:
        df.insert(0, "variant", variant)
    df.insert(0, "predictor", predictor)
    df.insert(0, "dataset", "tourism")
    k_frames.append(df)

for efficiency_path in iter_result_paths("regain_efficiency_*.csv"):
    metadata = result_metadata(efficiency_path)
    if metadata is None:
        continue
    predictor, variant, seed = metadata
    df = pd.read_csv(efficiency_path)
    if "seed" not in df.columns:
        df.insert(0, "seed", seed)
    if variant and "variant" not in df.columns:
        df.insert(0, "variant", variant)
    if "predictor" not in df.columns:
        df.insert(0, "predictor", predictor)
    if "dataset" not in df.columns:
        df.insert(0, "dataset", "tourism")
    efficiency_frames.append(df)

for prefix_path in iter_result_paths("regain_prefix_diagnostics_*.csv"):
    metadata = result_metadata(prefix_path)
    if metadata is None:
        continue
    predictor, variant, seed = metadata
    df = pd.read_csv(prefix_path)
    if "seed" not in df.columns:
        df.insert(0, "seed", seed)
    if variant and "variant" not in df.columns:
        df.insert(0, "variant", variant)
    if "predictor" not in df.columns:
        df.insert(0, "predictor", predictor)
    if "dataset" not in df.columns:
        df.insert(0, "dataset", "tourism")
    prefix_frames.append(df)

for candidate_path in iter_result_paths("regain_candidate_diagnostics_*.csv"):
    metadata = result_metadata(candidate_path)
    if metadata is None:
        continue
    predictor, variant, seed = metadata
    df = pd.read_csv(candidate_path)
    if "seed" not in df.columns:
        df.insert(0, "seed", seed)
    if variant and "variant" not in df.columns:
        df.insert(0, "variant", variant)
    if "predictor" not in df.columns:
        df.insert(0, "predictor", predictor)
    if "dataset" not in df.columns:
        df.insert(0, "dataset", "tourism")
    candidate_frames.append(df)

if summary_frames:
    pd.concat(summary_frames, ignore_index=True).to_csv(base / "combined_selected_summary.csv", index=False, float_format="%.6f")
if k_frames:
    pd.concat(k_frames, ignore_index=True).to_csv(base / "combined_k_sweep.csv", index=False, float_format="%.6f")
if efficiency_frames:
    pd.concat(efficiency_frames, ignore_index=True).to_csv(base / "combined_efficiency.csv", index=False, float_format="%.6f")
if prefix_frames:
    pd.concat(prefix_frames, ignore_index=True).to_csv(base / "combined_prefix_diagnostics.csv", index=False, float_format="%.6f")
if candidate_frames:
    pd.concat(candidate_frames, ignore_index=True).to_csv(base / "combined_candidate_diagnostics.csv", index=False, float_format="%.6f")
PY

echo "Combined selected summary: $base_out_dir/combined_selected_summary.csv"
echo "Combined k sweep:         $base_out_dir/combined_k_sweep.csv"
echo "Combined efficiency:      $base_out_dir/combined_efficiency.csv"
echo "Combined prefix diag:     $base_out_dir/combined_prefix_diagnostics.csv"
echo "Combined candidate diag:  $base_out_dir/combined_candidate_diagnostics.csv"
