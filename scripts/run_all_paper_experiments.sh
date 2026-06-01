#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

timestamp=$(date +%Y%m%d_%H%M%S)
queue_root=${QUEUE_ROOT:-outputs}
queue_dir=${QUEUE_DIR:-"$queue_root/$timestamp"}

tourism_gpu_list=${TOURISM_GPU_LIST:-${GPU_LIST:-"0 1"}}
beijingmultisite_gpu_list=${BEIJINGMULTISITE_GPU_LIST:-${GPU_LIST:-"0 1"}}
tourism_seed_list=${TOURISM_SEED_LIST:-${SEED_LIST:-"42 43 44"}}
beijingmultisite_seed_list=${BEIJINGMULTISITE_SEED_LIST:-${SEED_LIST:-"42 43 44"}}

tourism_compare_methods=${TOURISM_COMPARE_METHODS:-"MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain"}
beijingmultisite_compare_methods=${BEIJINGMULTISITE_COMPARE_METHODS:-"FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain"}

run_tourism_chronos2=${RUN_TOURISM_CHRONOS2:-true}
run_tourism_timesfm=${RUN_TOURISM_TIMESFM:-true}
run_beijingmultisite=${RUN_BEIJINGMULTISITE:-true}

mkdir -p "$queue_dir"

run_step() {
  local label=$1
  shift
  echo
  echo "============================================================"
  echo "[$(date '+%F %T')] START $label"
  echo "============================================================"
  "$@"
  echo "============================================================"
  echo "[$(date '+%F %T')] END   $label"
  echo "============================================================"
}

cd "$PROJECT_ROOT"

echo "Queue dir: $queue_dir"
echo "Tourism GPUs: $tourism_gpu_list"
echo "BeijingMultisite GPUs: $beijingmultisite_gpu_list"
echo "Tourism seeds: $tourism_seed_list"
echo "BeijingMultisite seeds: $beijingmultisite_seed_list"

if [[ "$run_tourism_chronos2" == "true" ]]; then
  run_step \
    "tourism / Chronos2" \
    env \
      GPU_LIST="$tourism_gpu_list" \
      SEED_LIST="$tourism_seed_list" \
      BASE_OUT_DIR="$queue_dir/tourism_chronos2" \
      PREDICTOR="Chronos2" \
      REGAIN_COMPARE_METHODS="$tourism_compare_methods" \
      bash scripts/run_tourism_multiseed.sh
fi

if [[ "$run_tourism_timesfm" == "true" ]]; then
  run_step \
    "tourism / TimesFM / transformers" \
    env \
      GPU_LIST="$tourism_gpu_list" \
      SEED_LIST="$tourism_seed_list" \
      BASE_OUT_DIR="$queue_dir/tourism_timesfm" \
      PREDICTOR="TimesFM" \
      TIMESFM25_BACKEND="transformers" \
      REGAIN_COMPARE_METHODS="$tourism_compare_methods" \
      bash scripts/run_tourism_multiseed.sh
fi

if [[ "$run_beijingmultisite" == "true" ]]; then
  run_step \
    "beijingmultisite / multiseed" \
    env \
      GPU_LIST="$beijingmultisite_gpu_list" \
      SEED_LIST="$beijingmultisite_seed_list" \
      BASE_OUT_DIR="$queue_dir/beijingmultisite" \
      TIMESFM25_BACKEND="transformers" \
      REGAIN_COMPARE_METHODS="$beijingmultisite_compare_methods" \
      bash scripts/run_beijingmultisite_multiseed.sh
fi

echo
echo "Queue complete: $queue_dir"
