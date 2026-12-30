# REGAIN: REconciliation GAIN-Driven Auxiliary Direction Learning

Weijia Li, Shun Hu and Yanfei Kang · *Statistical Analysis and Data Mining* 19(6), e70119 (2026) · [Paper](https://doi.org/10.1002/sam.70119)

REGAIN learns auxiliary linear measurements that are valuable after reconciliation, selecting directions by downstream target-weighted gain rather than by standalone predictability or fixed component structure.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0%2Bcu128-ee4c2c)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%20cu128-76b900)
[![CPU tests](https://github.com/Lwj18986728596-lab/REGAIN-REconciliation-GAIN-driven-Auxiliary-Direction-Learning/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Lwj18986728596-lab/REGAIN-REconciliation-GAIN-driven-Auxiliary-Direction-Learning/actions/workflows/tests.yml)

[Repository structure](#repository-structure) · [Experiments](#reproduce-the-experiments) · [Data](data/README.md) · [Tests](#run-tests) · [Citation](#citation) · [License](#license)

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

[![REGAIN scores auxiliary directions by reconciliation gain, selects them one at a time and optionally refines the accepted directions jointly.](assets/regain-framework.png)](assets/regain-framework.png)

*Figure 1 from [Li, Hu and Kang (2026)](https://doi.org/10.1002/sam.70119). [View full size](assets/regain-framework.png).*

## Features

- Gain-driven auxiliary direction learning for arbitrary multivariate time series, with hierarchical and grouped forecasting as structured special cases.
- Stagewise REGAIN direction discovery with held-out marginal-gain screening.
- Optional REGAIN-JR local joint refinement after the stagewise solution.
- Baselines including no-auxiliary comparators, natural-only/MinT reconciliation for hierarchical settings, FLAP-style principal components, random directions, and predictability-based auxiliary selection.
- Frozen-oracle evaluation with Chronos-2 and TimesFM 2.5.
- Multi-seed experiment scripts for Tourism and BeijingMultisite PM2.5.

## Repository structure

| Task | Where to look |
|---|---|
| Use REGAIN in Python | [`fit_regain` and `RegainResult`](regain/api.py) |
| Follow the method | [Gain, stagewise search and joint refinement](regain/formulation.py) · [Geometry](regain/geometry.py) · [Baselines](regain/baselines.py) |
| Inspect the experiments | [Paper settings](regain/paper.toml) · [Model adapters](regain/predictors.py) · [Experiment logic](regain/experiment.py) |
| Check the data | [Datasets and provenance](data/README.md) · [Beijing daily aggregation](data_processing/prepare_beijingmultisite_pm25_daily.py) |
| Run and summarize experiments | [Single run](run_regain.py) · [Experiment launcher](scripts/reproduce.py) · [Table generation](scripts/aggregate_paper.py) |

## Reproduce the experiments

### Data and settings

Both [datasets](data/README.md) are included. The experiments in Tables 2 and 3 cover three forecasting settings and six seeds (39–44) per dataset. Each of the 36 runs evaluates direction budgets of 1, 2, 4, 6 and 8.

The last four columns count rolling forecast origins. Gain is measured against BASE for Beijing and MinT for Tourism. Tourism also reports unreconciled BASE.

| Dataset | Bottom / all nodes | Context / horizon | Fit | Search | Select | Test |
|---|---:|---:|---:|---:|---:|---:|
| Beijing PM2.5 | 12 / 12 | 30 / 7 | 761 | 218 | 139 | 286 |
| Tourism | 76 / 111 | 24 / 8 | 77 | 52 | 28 | 28 |

<details>
<summary>Direction search and baseline settings</summary>

- RAND uses three restarts. FLAP uses fit-split principal components. PRED searches for predictable auxiliary series. All auxiliary methods use pooled Ledoit–Wolf covariance estimates and the same regularized GLS projection.
- REGAIN searches each direction from eight starts with three outer updates, five inner steps and step size 0.05. A strictly positive selection gain is required. REGAIN-JR starts from the stagewise solution at the same budget and keeps its accepted dimension. It uses at most ten outer updates with five fixed-covariance steps each. Only improved recomputed search gains are accepted.

</details>

The single-run CLI uses `RegainStagewise` for **REGAIN** and `Regain` for **REGAIN-JR**. For custom settings, run `python run_regain.py --help` in an experiment environment.

### Installation

```bash
git clone https://github.com/Lwj18986728596-lab/REGAIN-REconciliation-GAIN-driven-Auxiliary-Direction-Learning.git REGAIN
cd REGAIN
```

Run the remaining commands in Bash from the repository root. The first model run needs access to Hugging Face or a local copy of each checkpoint.

| Frozen forecaster | Forecast mode | Environment |
|---|---|---|
| [Chronos-2](https://huggingface.co/amazon/chronos-2) | Independent and joint | [chronos-forecasting 2.2.2, Transformers 4.57.6](requirements/chronos2.txt) |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-transformers) | Independent | [Transformers 5.5.4](requirements/timesfm.txt) |

Use separate Python 3.11 environments for the two backends. The commands below install PyTorch 2.8.0 with CUDA 12.8. For CPU runs, replace `cu128` with `cpu` and pass `--device cpu` to the launcher.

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

### Experiment scripts

Choose one of the following scripts to run a specific dataset or the full grid. Each accepts the [launcher](scripts/reproduce.py) flags. Set `PYTHON_EXE=python3.11` if your default `python3` is older than 3.11.

| Scope | Script | Jobs |
|---|---|---:|
| Table 2 · Beijing PM2.5 | [`run_beijingmultisite_multiseed.sh`](scripts/run_beijingmultisite_multiseed.sh) | 18 |
| Table 3 · Tourism | [`run_tourism_multiseed.sh`](scripts/run_tourism_multiseed.sh) | 18 |
| Both tables | [`run_all_paper_experiments.sh`](scripts/run_all_paper_experiments.sh) | 36 |

**Preview the 36 jobs.** This command requires only Python 3.11+ and loads no checkpoints.

```bash
python3.11 scripts/reproduce.py --dry-run
```

**Check the setup.** The smoke test runs all six combinations of dataset and forecast mode with seed 42, a budget of one direction and a reduced search. Check for `table2_beijing.csv` and `table3_tourism.csv` in `outputs/smoke/`.

```bash
python3.11 scripts/reproduce.py --smoke --output outputs/smoke
```

**Run the full grid.** This is the computationally expensive step. To use two GPUs, append `--gpus 0 1`.

```bash
PYTHON_EXE=python3.11 bash scripts/run_all_paper_experiments.sh --output outputs/paper
```

<details>
<summary>Single runs, local checkpoints and resuming an experiment</summary>

The launcher detects both environments by name. For other paths, set `--chronos-python` and `--timesfm-python`, or `CHRONOS_PYTHON` and `TIMESFM_PYTHON`. A single-backend run needs only its own environment.

```bash
# Run one Tourism experiment with the full search budget
python3.11 scripts/reproduce.py --dataset tourism --backend chronos2 --mode grouped \
  --seeds 39 --output outputs/tourism-39

# Use local checkpoint directories
python3.11 scripts/reproduce.py --local-files-only --chronos-model /path/to/chronos-2 \
  --timesfm-model /path/to/timesfm-2.5 --output outputs/offline

# Resume the full grid with the original settings and paths
python3.11 scripts/reproduce.py --output outputs/paper --resume
```

</details>

### Results

The launcher saves directions, logs and search traces for each job. It writes the files below to the output directory. The [aggregation script](scripts/aggregate_paper.py) uses only jobs listed in that run's manifest.

| File | Contents |
|---|---|
| `table2_beijing.csv`, `table3_tourism.csv` | Metric means and sample standard deviations across seeds. Standard deviations are blank for a single seed. |
| `combined_selected_summary.csv` | Selected budget, number of accepted directions and metrics for each method and seed |
| `combined_k_sweep.csv` | Metrics at each direction budget |
| `combined_efficiency.csv` | Runtime and computational cost |
| `manifest.json` | Commands, settings, checkpoint identifiers and file fingerprints used to validate resumed runs |

<details>
<summary>Rebuild tables and plot results</summary>

```bash
python3.11 scripts/aggregate_paper.py outputs/paper
DATASET=tourism PYTHON_EXE=.venv-chronos/bin/python bash scripts/plot_regain_figures.sh outputs/paper
DATASET=beijingmultisite PYTHON_EXE=.venv-chronos/bin/python bash scripts/plot_regain_figures.sh outputs/paper
```

For additional Tourism diagnostics, pass `--diagnostics` when launching the experiment. For Beijing station weights, choose a TimesFM seed that accepted a direction.

```bash
PYTHON_BIN=.venv-timesfm/bin/python SEED=39 bash scripts/plot_beijing_pm25_direction_interpretation.sh outputs/paper
```

</details>

### Reproducibility notes

- **Forecasting environment.** Appendix B.4 lists Transformers 4.57.6. The TimesFM adapter uses 5.5.4 because 4.57.6 lacks `TimesFm2_5ModelForPrediction`. Both backends use float32 weights. Chronos-2 uses the median forecast. TimesFM left-pads short contexts to 32 steps.
- **Data.** The Beijing hourly files yield 65 missing station-days before imputation. Appendix B.1 reports 54. The [data notes](data/README.md) document how to rebuild the daily series.
- **Numerical comparisons.** The scripts report results from each new run. Exact agreement with the published tables has not been verified.

## Run tests

[GitHub Actions](https://github.com/Lwj18986728596-lab/REGAIN-REconciliation-GAIN-driven-Auxiliary-Direction-Learning/actions/workflows/tests.yml) runs the [test suite](tests/) on CPU for both backends. The adapter tests use small, randomly initialized models and require no pretrained weights. Each environment skips the other backend's adapter test.

```bash
.venv-chronos/bin/python -m unittest discover -s tests -v
.venv-timesfm/bin/python -m unittest discover -s tests -v
```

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
