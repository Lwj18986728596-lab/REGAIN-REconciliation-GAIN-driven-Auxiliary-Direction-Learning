# REGAIN: REconciliation GAIN-Driven Auxiliary Direction Learning

**Weijia Li** · **[Shun Hu](https://orcid.org/0009-0001-2109-2325)** · **[Yanfei Kang](https://orcid.org/0000-0001-8769-6650)**

*Statistical Analysis and Data Mining* 19(6), e70119 (2026)

[Paper](https://doi.org/10.1002/sam.70119) · [Lab Homepage](https://kllab.org/)

REGAIN learns auxiliary linear measurements that are valuable after reconciliation, selecting directions by downstream target-weighted gain rather than by standalone predictability or fixed component structure.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0%2Bcu128-ee4c2c)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%20cu128-76b900)
![Status](https://img.shields.io/badge/status-research%20code-lightgrey)

[Repository structure](#repository-structure) · [Experiments](#experiments) · [Data](data/README.md) · [Citation](#citation) · [License](#license)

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
- Multi-seed experiment scripts for Tourism and Beijing PM2.5.

## Repository structure

| Directory or file | Description |
|---|---|
| [`regain/`](regain/) | [Python API](regain/api.py), [REGAIN and REGAIN-JR](regain/formulation.py), [geometry](regain/geometry.py) and [baselines](regain/baselines.py) |
| [`data/`](data/) | Beijing PM2.5 and Tourism datasets with [source and preprocessing notes](data/README.md) |
| [`data_processing/`](data_processing/) | [Daily PM2.5 aggregation](data_processing/prepare_beijingmultisite_pm25_daily.py) from hourly station records |
| [`scripts/`](scripts/) | [Experiment launcher](scripts/reproduce.py), [table generation](scripts/aggregate_paper.py) and [visualization](scripts/plot_regain_figures.sh) |
| [`requirements/`](requirements/) | Dependencies for the [Chronos-2 and TimesFM adapters](regain/predictors.py) |
| [`assets/`](assets/) | [REGAIN framework diagram](assets/regain-framework.png) |
| [`run_regain.py`](run_regain.py) | Command-line entry point for a [single experiment](regain/experiment.py) |

## Experiments

### Data preparation

Both [datasets](data/README.md) are ready to use. The [experiment settings](regain/paper.toml) specify six seeds (39–44) and five direction budgets (1, 2, 4, 6 and 8).

| Dataset | Bottom / all series | Context / horizon | Gain relative to |
|---|---:|---:|---|
| Beijing PM2.5 | 12 / 12 | 30 / 7 days | BASE |
| Tourism | 76 / 111 | 24 / 8 months | MinT |

### Environment requirements

Use Python 3.11 and PyTorch 2.8.0. The two forecasters require separate environments because they use different Transformers versions.

| Forecaster | Forecast mode | Dependencies |
|---|---|---|
| [Chronos-2](https://huggingface.co/amazon/chronos-2) | Independent and joint | [Transformers 4.57.6](requirements/chronos2.txt) |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-transformers) | Independent | [Transformers 5.5.4](requirements/timesfm.txt) |

### Installation

```bash
git clone https://github.com/Lwj18986728596-lab/REGAIN-REconciliation-GAIN-driven-Auxiliary-Direction-Learning.git REGAIN
cd REGAIN
```

Run the commands below in Bash from the repository root. They use CUDA 12.8. For CPU runs, replace `cu128` with `cpu` and add `--device cpu` to the experiment command.

**Chronos-2**

```bash
python3.11 -m venv .venv-chronos
source .venv-chronos/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/chronos2.txt
python -m pip install --no-deps -e .
deactivate
```

**TimesFM 2.5**

```bash
python3.11 -m venv .venv-timesfm
source .venv-timesfm/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/timesfm.txt
python -m pip install --no-deps -e .
deactivate
```

### Running experiments

The [launcher](scripts/reproduce.py) detects both environments and downloads pretrained weights from Hugging Face on first use.

**Both datasets (Tables 2 and 3)**

```bash
python3.11 scripts/reproduce.py --output outputs/paper
```

The full run aggregates 36 experiments into `table2_beijing.csv` and `table3_tourism.csv` in `outputs/paper/`.

**Single dataset**

Choose one of the following commands to run 18 experiments on a single dataset.

```bash
# Beijing PM2.5 (Table 2)
python3.11 scripts/reproduce.py --dataset beijingmultisite --output outputs/beijing
```

```bash
# Tourism (Table 3)
python3.11 scripts/reproduce.py --dataset tourism --output outputs/tourism
```

Use a new output directory for each run. For additional options, run `python3.11 scripts/reproduce.py --help`.

### Visualization

After the full run, plot forecast performance across direction budgets for both datasets.

```bash
source .venv-chronos/bin/activate

DATASET=beijingmultisite bash scripts/plot_regain_figures.sh outputs/paper
DATASET=tourism bash scripts/plot_regain_figures.sh outputs/paper

deactivate
```

Figures are saved in `outputs/paper/figures/`. For a single dataset, run only the matching plot command and replace `outputs/paper` with the directory you passed to `--output`.

### Reproducibility notes

- Chronos-2 uses Transformers 4.57.6 as listed in Appendix B.4. The TimesFM environment uses 5.5.4 for `TimesFm2_5ModelForPrediction`.
- The Beijing data contain 65 missing station-days before imputation. Appendix B.1 reports 54. See the [data notes](data/README.md) for details.
- Exact numerical agreement with the published tables has not been verified.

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
