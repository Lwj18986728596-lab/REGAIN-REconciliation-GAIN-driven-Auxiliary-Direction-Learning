# REGAIN: REconciliation GAIN-Driven Auxiliary Direction Learning

Weijia Li, Shun Hu and Yanfei Kang · *Statistical Analysis and Data Mining* 19(6), e70119 (2026) · [Paper](https://doi.org/10.1002/sam.70119)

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

[Use the package](#use-the-package) · [Reproduce the experiments](#reproduce-the-experiments) · [Check the data](data/README.md) · [Run tests](#run-tests)

## Use the package

From the repository root, run `python -m pip install -e .` with Python 3.11 or later. The core API accepts a differentiable PyTorch callable. This example runs on CPU without a pretrained checkpoint.

```python
import torch
from regain import fit_regain

torch.manual_seed(42)
x = torch.randn(100, 4, dtype=torch.float64)

def forecast(windows):
    return windows[:, -1:, :].tanh().expand(-1, 2, -1)

fit = fit_regain(
    x, forecast, seq_len=8, pred_len=2,
    split_ends=(48, 72, 88), k_values=(1, 2),
    joint_refinement=True, seed=42,
)
print(fit.k_effective, fit.test_gain)
print(fit.predict(x).shape)  # torch.Size([2, 4])
```

- Supply `x` as a finite matrix of shape `[time, bottom series]`. The three exclusive endpoints separate covariance fitting, search, selection and test in chronological order.
- The callable maps `[batch, context, channels]` to `[batch, horizon, channels]`. Keep input gradients enabled during search and freeze any model parameters. The channel count can change between calls.
- For a hierarchy, pass `s_matrix=S` with bottom nodes in the last identity block. The optional `q_matrix=Q` weights all reported nodes. The default weights use inverse fit-split variances.
- `fit.directions` contains the accepted original-scale columns. Zero accepted columns is valid. `fit.predict(history)` returns all nodes, including aggregates. The default `joint_refinement=False` runs stagewise REGAIN.

## Reproduce the experiments

### Install the oracle environments

Use separate environments for the two model adapters. The commands below use Bash, Python 3.11 and PyTorch 2.8.0 with CUDA 12.8. For CPU checks replace `cu128` with `cpu` and add `--device cpu` to the launcher.

```bash
python3.11 -m venv .venv-chronos
python3.11 -m venv .venv-timesfm
for env in .venv-chronos .venv-timesfm; do
  "$env/bin/python" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
done
.venv-chronos/bin/python -m pip install -r requirements/chronos2.txt
.venv-timesfm/bin/python -m pip install -r requirements/timesfm.txt
for env in .venv-chronos .venv-timesfm; do
  "$env/bin/python" -m pip install --no-deps -e .
  "$env/bin/python" -m pip check
done
```

The launcher detects both environments. Other interpreter locations can be supplied through `--chronos-python` and `--timesfm-python`, or `CHRONOS_PYTHON` and `TIMESFM_PYTHON`. For a single backend, only its environment is needed. The repository includes the data. The first model run requires Hugging Face access or local checkpoints.

| Frozen oracle | Setting | Checkpoint | Dependencies |
|---|---|---|---|
| Chronos-2 | Independent series and joint groups | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | chronos-forecasting 2.2.2, Transformers 4.57.6 |
| TimesFM 2.5 | Independent series | [google/timesfm-2.5-200m-transformers](https://huggingface.co/google/timesfm-2.5-200m-transformers) | Transformers 5.5.4 |

**Environment difference.** Appendix B.4 lists Transformers 4.57.6. This version lacks `TimesFm2_5ModelForPrediction`, so the TimesFM adapter uses 5.5.4 for differentiable forecasts. Both backends use float32 weights. Chronos-2 uses the median quantile. TimesFM left-pads short contexts to the 32-step patch length.

### Launch

Run the following commands from the repository root. The launcher requires Python 3.11+ and uses only the standard library. The first command prints the 36 jobs without creating files or loading models.

```bash
python3.11 scripts/reproduce.py --dry-run
python3.11 scripts/reproduce.py --smoke --output outputs/smoke
python3.11 scripts/reproduce.py --output outputs/paper
```

The smoke run uses seed 42, budget 1 and a reduced search. It still exercises both data sets, all three oracle settings and all applicable methods. Keep smoke results separate from paper estimates. The full run is computationally expensive. Use `--gpus 0 1` to run one worker per device.

```bash
# Resume a matching interrupted run
python3.11 scripts/reproduce.py --output outputs/paper --resume

# Run one setting with the full search budget
python3.11 scripts/reproduce.py --dataset tourism --backend chronos2 --mode grouped \
  --seeds 39 --output outputs/tourism-39

# Use local, versioned checkpoint directories
python3.11 scripts/reproduce.py --local-files-only --chronos-model /path/to/chronos-2 \
  --timesfm-model /path/to/timesfm-2.5 --output outputs/offline
```

The three `scripts/run_*.sh` wrappers forward the same flags. Set `PYTHON_EXE` if the default `python3` is older than 3.11. For custom runs, use `regain-run --help` or `python run_regain.py --help` from the project root. In the single-run CLI, `RegainStagewise` maps to REGAIN and `Regain` to REGAIN-JR.

### Experimental design

[regain/paper.toml](regain/paper.toml) holds the shared settings. The runner checks the number of rolling origins in each segment against Table 1. The four columns below count forecast origins, not observations.

| Dataset | Bottom / all nodes | Context / horizon | Fit | Search | Select | Test |
|---|---:|---:|---:|---:|---:|---:|
| Beijing PM2.5 | 12 / 12 | 30 / 7 | 761 | 218 | 139 | 286 |
| Tourism | 76 / 111 | 24 / 8 | 77 | 52 | 28 | 28 |

- The grid crosses both datasets with the three oracle settings and seeds 39–44. Each job sweeps direction budgets 1, 2, 4, 6 and 8. The reference is BASE for Beijing and MINT for Tourism. Tourism also reports unreconciled BASE.
- RAND uses three restarts. FLAP uses fit-split principal components. PRED searches for predictable auxiliary series. All auxiliary methods use pooled Ledoit–Wolf covariance estimates and the same regularized GLS projection.
- REGAIN searches each direction from eight starts with three outer updates, five inner steps and step size 0.05. A strictly positive selection gain is required. REGAIN-JR starts from the stagewise solution at the same budget and keeps its accepted dimension. It uses at most ten outer updates with five fixed-covariance steps each. Only improved recomputed search gains are accepted.
- The input data, split definitions and implementation details matter for numerical comparisons. The [data notes](data/README.md) document a discrepancy in missing station-days. Treat the generated tables as new runs. Exact agreement with the published numbers has not been verified.

### Outputs

Each output directory has a manifest with the commands, budgets and SHA-256 fingerprints of the code, requirements and processed data. A job records its arguments, package versions, split boundaries, search trace, selected directions, logs and a completion marker. Resume requires matching settings, paths and fingerprints. Use immutable local checkpoint directories to control weight revisions.

The launcher validates completed jobs and writes `table2_beijing.csv`, `table3_tourism.csv`, `combined_selected_summary.csv`, `combined_k_sweep.csv` and `combined_efficiency.csv` for the requested datasets. The tables report per-seed means and sample standard deviations. Single-seed standard deviations are blank. The summarizer reads only the jobs in this run's manifest.

```bash
python3.11 scripts/aggregate_paper.py outputs/paper
DATASET=tourism PYTHON_EXE=.venv-chronos/bin/python bash scripts/plot_regain_figures.sh outputs/paper
DATASET=beijingmultisite PYTHON_EXE=.venv-chronos/bin/python bash scripts/plot_regain_figures.sh outputs/paper
```

Use `--diagnostics` at launch for additional Tourism diagnostics. Plot per-seed Beijing weights with `PYTHON_BIN=.venv-timesfm/bin/python SEED=39 bash scripts/plot_beijing_pm25_direction_interpretation.sh outputs/paper` using a TimesFM seed that accepted a direction. Generated results and model checkpoints are ignored by Git.

## Run tests

```bash
.venv-chronos/bin/python -m unittest discover -s tests -v
.venv-timesfm/bin/python -m unittest discover -s tests -v
```

The adapter tests create tiny random checkpoints locally and check gradients. Each environment skips the other backend's test. The suite also checks the grid and CLI, the raw Beijing conversion, split counts, selection isolation, GLS predictions, resumption and aggregation. These tests do not measure pretrained forecast accuracy.

## Citation

If you use REGAIN in your research, please cite the [published article](https://doi.org/10.1002/sam.70119).

```bibtex
@article{li2026regain,
  author  = {Li, Weijia and Hu, Shun and Kang, Yanfei},
  title   = {{REGAIN}: {REconciliation} {GAIN}-Driven Auxiliary Direction Learning},
  journal = {Statistical Analysis and Data Mining: An ASA Data Science Journal},
  year    = {2026},
  volume  = {19},
  number  = {6},
  pages   = {e70119},
  doi     = {10.1002/sam.70119},
  url     = {https://doi.org/10.1002/sam.70119}
}
```

## License

The original REGAIN source code is available under the [MIT License](LICENSE).

The [Beijing Multi-Site Air Quality dataset](https://doi.org/10.24432/C5RK5G) by S. Chen (2017), distributed by the UCI Machine Learning Repository, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The daily PM2.5 table is derived from the hourly station observations as described in the [data notes](data/README.md).

The Australian Tourism data and third-party model weights remain subject to their providers' terms.
