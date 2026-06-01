# REGAIN

### REconciliation GAIN-driven Auxiliary Direction Learning

REGAIN learns auxiliary linear measurements that are valuable after reconciliation, selecting directions by downstream target-weighted gain rather than by standalone predictability or fixed component structure.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0%2Bcu128-ee4c2c)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%20cu128-76b900)
![Status](https://img.shields.io/badge/status-research%20code-lightgrey)

## Introduction

**REGAIN** is a paper-code repository for learning auxiliary linear
measurements for forecast reconciliation. The central question is whether
additional directions, forecast as extra series and then reconciled jointly
with the original measurements, can improve the final target forecasts.

Unlike component methods that select auxiliary series by variance explained or
standalone forecastability, REGAIN scores directions by the gain they deliver
after entering the reconciliation system. The experiments use frozen
time-series foundation models as forecasting oracles, so the comparison focuses
on measurement design rather than repeated forecaster retraining.

## Why REGAIN?

Forecast reconciliation typically starts from a measurement system that is already specified, then asks how base forecasts should be projected or combined within that system. REGAIN studies the complementary design problem: whether a small number of learned linear measurements can be added so that, after they are forecast and included in an augmented GLS reconciliation solve, the final forecasts on the original targets improve.

The central point is that auxiliary usefulness is a downstream property. A series with high variance or good standalone predictability may still be nearly redundant with the original forecast errors, while a less obvious direction can be valuable if it carries complementary information about unresolved target-relevant uncertainty and can be forecast with sufficiently low effective noise.

REGAIN therefore evaluates candidate directions by empirical direct gain: the target-weighted loss reduction of the final reconciled forecasts relative to the no-auxiliary comparator. The frozen-oracle design uses a shared forecasting oracle without repeated forecaster adaptation, helping isolate the effect of auxiliary measurement design.

## Features

- Gain-driven auxiliary direction learning for arbitrary multivariate time series, with hierarchical and grouped forecasting as structured special cases.
- Stagewise REGAIN direction discovery with held-out marginal-gain screening.
- Optional REGAIN-JR local joint refinement after the stagewise solution.
- Baselines including no-auxiliary comparators, natural-only/MinT reconciliation for hierarchical settings, FLAP-style principal components, random directions, and predictability-based auxiliary selection.
- Frozen-oracle evaluation with Chronos-2 and TimesFM 2.5.
- Multi-seed experiment scripts for Tourism and BeijingMultisite PM2.5.

## Results

The paper experiments use seeds **39, 40, 41, 42, 43, and 44**. Results are reported on two complementary settings:

- **Beijing PM2.5** is an ordinary multivariate benchmark with 12 station-level daily PM2.5 series. Since there is no supplied hierarchy, improvements come from learned auxiliary measurements of the observed station series.
- **Tourism** is a natural-hierarchy benchmark with 76 bottom-level regional series and 35 upper-level aggregate series. REGAIN evaluates whether learned auxiliary measurements outside the supplied hierarchy can improve forecasts beyond no-auxiliary hierarchical reconciliation.

Across the reported settings, gain-selected directions usually improve over the corresponding no-auxiliary comparator. The strongest improvement appears in the
Tourism setting with Chronos-2 grouped forecasting, where learned auxiliary measurements add information beyond standard MinT reconciliation. The comparisons also show why REGAIN optimizes downstream gain directly: standalone auxiliary predictability and fixed principal-component augmentation can select directions that are less useful after reconciliation.

Aggregated results are written under each output root as:

- `combined_selected_summary.csv`
- `combined_k_sweep.csv`
- `combined_efficiency.csv` for Tourism runs
- `combined_prefix_diagnostics.csv` and `combined_candidate_diagnostics.csv`
  when diagnostics export is enabled

## Installation

### Prerequisites

- Python 3.11+
- PyTorch with a CUDA wheel that matches your local driver and GPU
- `chronos-forecasting` for Chronos-2 experiments
- `transformers`, `accelerate`, `huggingface_hub`, and `safetensors` for foundation-model loading
- A Transformers backend that exposes `TimesFm2_5ModelForPrediction` for the
  TimesFM 2.5 experiments used by the paper scripts
- GPU strongly recommended for full paper runs

This repository does **not** ship a Python environment. Do not commit `.venv/`
or other local environment directories. Create your own environment and point
the runners at its Python executable.

Example setup:

```bash
python3 -m venv /path/to/your/venv
source /path/to/your/venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install numpy pandas scipy scikit-learn matplotlib seaborn tqdm
```

Install PyTorch using the command recommended by the official PyTorch selector
for your platform and CUDA driver. For a CUDA 12.8 setup similar to the reported
experiments, the command is:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

The reported experiments used PyTorch `2.8.0+cu128` (CUDA 12.8 build) with
NVIDIA driver `580.82.07` on Tesla V100-SXM2-16GB GPUs. Other CUDA builds can
be used as long as they are compatible with your driver and GPU.

Install the forecasting backends:

```bash
pip install chronos-forecasting transformers accelerate huggingface_hub safetensors
```

The TimesFM experiments in this repository use `TIMESFM25_BACKEND=transformers`
and the checkpoint `google/timesfm-2.5-200m-transformers`. Your active
Transformers installation must provide `TimesFm2_5ModelForPrediction`. If it
does not, update Transformers to a compatible version or provide a compatible
local Transformers implementation through `TIMESFM_VENDOR_DIR`. The code also
has an experimental `--timesfm25_backend timesfm` path for the official Google
TimesFM package, but the reproduction scripts use the Transformers backend.

The multi-seed scripts use `PYTHON_EXE` when it is set:

```bash
export PYTHON_EXE="/path/to/your/venv/bin/python"
```

Most virtual environments should not set `PYTHONHOME`. Only set it if your
local environment explicitly requires it:

```bash
export PYTHONHOME="/path/to/your/venv"
```

Model weights are downloaded from Hugging Face on first use unless you enable
the corresponding `*_LOCAL_FILES_ONLY=true` option and pre-populate the local
cache. Full seed 39-44 runs can take many hours to days depending on GPU count,
model backend, and method set.

## Data

Processed data files are included under `data/`:

- `data/bts_tourism.csv`: Tourism bottom-level quarterly time series.
- `data/S_tourism.csv`: Tourism aggregation matrix.
- `data/BeijingMultisitePM25Daily.csv`: daily PM2.5 wide table for 12 Beijing monitoring stations.

The raw Beijing PM2.5 source files are also included under
`data/beijing+multi+site+air+quality+data/`. To rebuild the processed daily
PM2.5 file from the original hourly station CSVs, run:

```bash
python data_processing/prepare_beijingmultisite_pm25_daily.py \
  --input_dir data/beijing+multi+site+air+quality+data/PRSA_Data_20130301-20170228 \
  --output_path data/BeijingMultisitePM25Daily.csv
```

The processed files are derived from the public data sources used in the paper:

- Tourism: Rob J Hyndman public tourism data file,
  https://robjhyndman.com/data/TourismData_v4.csv
- Beijing PM2.5: UCI Beijing Multi-Site Air Quality data set,
  https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Dataset use is governed by the original data providers.

## How To Use

`run_regain.py` is the single-run entrypoint. It parses CLI arguments, creates logs and parameter snapshots, runs `regain.experiment.ExpRegain`, and writes
artifacts to `--out_dir`.

Example: run one Tourism experiment with Chronos-2 grouped forecasting.

```bash
"$PYTHON_EXE" run_regain.py \
  --dataset tourism \
  --predictor Chronos2 \
  --device cuda \
  --out_dir outputs/tourism_chronos2/Chronos2/grouped/seed_39 \
  --seed 39 \
  --chronos2_series_mode grouped \
  --regain_k_values 1,2,4,6,8 \
  --regain_compare_methods MinTOLS,MinTVar,MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain
```

Example: run one BeijingMultisite experiment with TimesFM 2.5.

```bash
"$PYTHON_EXE" run_regain.py \
  --dataset beijingmultisite \
  --predictor TimesFM \
  --device cuda \
  --out_dir outputs/beijingmultisite/TimesFM/transformers/seed_39 \
  --seed 39 \
  --timesfm25_backend transformers \
  --regain_k_values 1,2,4,6,8 \
  --regain_compare_methods FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain
```

Common options:

- `--dataset`: `tourism` or `beijingmultisite`.
- `--predictor`: `Chronos2` or `TimesFM`.
- `--chronos2_series_mode`: `series` for independent per-series forecasting or
  `grouped` for grouped multivariate Chronos-2 forecasting.
- `--timesfm25_backend`: use `transformers` for the TimesFM 2.5 backend used in
  the paper experiments.
- `--regain_k_values`: comma-separated auxiliary-direction budgets. The paper
  uses `1,2,4,6,8`.
- `--regain_compare_methods`: comma-separated method list.

When using the multi-seed shell scripts, diagnostic exports are controlled by
environment variables, for example:

```bash
REGAIN_EXPORT_DIAGNOSTICS=true \
REGAIN_DIAG_RANDOM_PROBE_COUNT=64 \
REGAIN_DIAG_EXPORT_REPR_SEED=42 \
bash scripts/run_tourism_multiseed.sh
```


## Outputs

A typical single-seed output directory contains:

```text
outputs/<experiment>/<predictor>/<variant>/seed_<seed>/
|-- logs/
|-- params/
|-- regain_config_<dataset>.json
|-- regain_summary_<dataset>.csv
|-- regain_k_sweep_<dataset>.csv
|-- regain_search_trace_<dataset>.csv
`-- regain_selected_<dataset>.npz
```

The most useful files for reading results are:

- `regain_summary_<dataset>.csv`: selected method summaries for one seed.
- `regain_k_sweep_<dataset>.csv`: performance across auxiliary-direction
  budgets.
- `regain_selected_<dataset>.npz`: accepted direction payloads and related
  arrays.
- `combined_selected_summary.csv`: multi-seed selected summaries.
- `combined_k_sweep.csv`: multi-seed direction-budget sweep.

Diagnostics are optional and can be larger:

- `regain_prefix_diagnostics_<dataset>.csv`
- `regain_candidate_diagnostics_<dataset>.csv`
- `regain_panel_diagnostics_<dataset>.npz`
- `combined_prefix_diagnostics.csv`
- `combined_candidate_diagnostics.csv`


## Repository Layout

```text
regain/
|-- run_regain.py                  # Single-run CLI entrypoint
|-- configs/                       # Lightweight reference presets
|-- data/                          # Processed datasets and data notes
|-- data_processing/               # Dataset preparation scripts
|-- data_provider/                 # Dataset loading, splitting, normalization
|-- regain/                        # Core REGAIN package
|-- exp/                           # Experiment wrapper utilities
|-- models/                        # Predictor and reconciliation model pieces
|-- utils/                         # CLI, runtime, metrics, plotting helpers
|-- scripts/                       # Multi-seed queues and figure scripts
|-- tests/                         # Unit tests and smoke checks
`-- outputs/                       # Runtime outputs and selected result files
```

Key modules:

- `regain/formulation.py`: `RegainProblem`, split precomputation, candidate
  evaluation, and numerical reconciliation routines.
- `regain/geometry.py`: normalized-direction geometry, projections,
  retractions, and basis helpers.
- `regain/optimization.py`: stagewise discovery, joint refinement, surrogate
  construction, and method sweeps.
- `regain/experiment.py`: high-level experiment orchestration and artifact
  writing.
- `regain/predictors.py`: Chronos-2, TimesFM 2.5, and predictor factory code.
- `data_provider/data_factory.py`: dataset loading, defaults, splitting, and
  normalization.
- `utils/cli.py`, `utils/runtime.py`, `utils/metrics.py`: CLI parsing, run
  logging, and evaluation helpers.
