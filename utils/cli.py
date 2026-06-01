import argparse

import torch


def _str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_csv_strings(value):
    if isinstance(value, list):
        return value
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_csv_ints(value):
    if isinstance(value, list):
        return [int(item) for item in value]
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def _add_shared_args(parser):
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--dataset",
        choices=["bts", "tourism", "traffic", "beijingmultisite", "etth1", "etth2", "ettm1", "ettm2", "both"],
        default="bts",
    )
    data_group.add_argument("--bts_path", default="data/bts.csv")
    data_group.add_argument("--S_path", default="data/S.csv")
    data_group.add_argument("--bts_tour_path", default="data/bts_tourism.csv")
    data_group.add_argument("--S_tour_path", default="data/S_tourism.csv")
    data_group.add_argument("--traffic_path", default="data/Traffic.csv")
    data_group.add_argument("--beijingmultisite_path", default="data/BeijingMultisitePM25Daily.csv")
    data_group.add_argument("--etth1_path", default="data/ETTh1.csv")
    data_group.add_argument("--etth2_path", default="data/ETTh2.csv")
    data_group.add_argument("--ettm1_path", default="data/ETTm1.csv")
    data_group.add_argument("--ettm2_path", default="data/ETTm2.csv")
    data_group.add_argument("--train_ratio", type=float, default=0.70)
    data_group.add_argument("--val_ratio", type=float, default=0.15)
    data_group.add_argument(
        "--data_normalization",
        choices=["zscore", "none"],
        default="zscore",
        help="zscore: train-mean/std normalization per series. none: keep data on original scale.",
    )
    data_group.add_argument(
        "--eval_use_prev_history",
        type=_str2bool,
        default=True,
        help="If true, val/test windows can use preceding split history as context when seq_len is large.",
    )

    stat_group = parser.add_argument_group("Statistical Baselines")
    stat_group.add_argument(
        "--seasonal_period",
        type=int,
        default=None,
        help="Season length used by SeasonalNaive baselines. Leave empty to use the dataset default.",
    )
    stat_group.add_argument(
        "--erm_ridge",
        type=float,
        default=1e-4,
        help="Ridge regularization strength used by ERM reconciliation baselines.",
    )

    model_group = parser.add_argument_group("Predictor")
    model_group.add_argument("--seq_len", type=int, default=None)
    model_group.add_argument("--pred_len", type=int, default=None)
    model_group.add_argument("--kernel_size", type=int, default=None)
    model_group.add_argument("--batch_size", type=int, default=32)
    model_group.add_argument("--lr", type=float, default=3e-4)
    model_group.add_argument("--weight_decay", type=float, default=1e-4)
    model_group.add_argument("--gru_wd", type=float, default=5e-4)
    model_group.add_argument("--dropout", type=float, default=0.15)
    model_group.add_argument("--individual", type=_str2bool, default=True)
    model_group.add_argument("--individual_large", type=_str2bool, default=False)
    model_group.add_argument("--epochs_base", type=int, default=None)
    model_group.add_argument("--patience", type=int, default=25)
    model_group.add_argument("--log_interval", type=int, default=30)
    model_group.add_argument("--chronos2_model_id", default="amazon/chronos-2")
    model_group.add_argument(
        "--chronos2_torch_dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Torch dtype used when loading Chronos-2 weights.",
    )
    model_group.add_argument(
        "--chronos2_local_files_only",
        type=_str2bool,
        default=False,
        help="If true, load Chronos-2 from local HuggingFace cache only.",
    )
    model_group.add_argument(
        "--chronos2_series_mode",
        default="grouped",
        choices=["grouped", "series"],
        help="grouped: multivariate grouped input. series: each channel is fed as an independent univariate series.",
    )
    model_group.add_argument(
        "--tirex_model_id",
        default="NX-AI/TiRex-1.1-gifteval",
        help="Model id used by TiRex load_model.",
    )
    model_group.add_argument(
        "--tirex_backend",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Backend passed to TiRex load_model.",
    )
    model_group.add_argument(
        "--tirex_device",
        default="auto",
        help="Device hint passed to TiRex load_model.",
    )
    model_group.add_argument(
        "--timesfm25_model_id",
        default="google/timesfm-2.5-200m-transformers",
        help="Model id used by TimesFM2.5 Transformers checkpoint.",
    )
    model_group.add_argument(
        "--timesfm25_torch_dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Torch dtype used when loading TimesFM2.5 weights.",
    )
    model_group.add_argument(
        "--timesfm25_local_files_only",
        type=_str2bool,
        default=False,
        help="If true, load TimesFM2.5 from local HuggingFace cache only.",
    )
    model_group.add_argument(
        "--timesfm25_forecast_context_len",
        type=int,
        default=None,
        help="Optional context length hint for TimesFM2.5 forecasting.",
    )
    model_group.add_argument(
        "--timesfm25_batch_size",
        type=int,
        default=64,
        help="Micro-batch size used by TimesFM2.5 predictor inference.",
    )
    model_group.add_argument(
        "--moirai2_model_id",
        default="Salesforce/moirai-2.0-R-small",
        help="Model id used by Moirai2Module.from_pretrained.",
    )
    model_group.add_argument(
        "--moirai2_context_length",
        type=int,
        default=None,
        help="Context length used by Moirai2Forecast. If empty, defaults to max(seq_len, pred_len).",
    )
    model_group.add_argument(
        "--moirai2_batch_size",
        type=int,
        default=256,
        help="Batch size used by Moirai2 predictor inference.",
    )

    ours_group = parser.add_argument_group("Ours-orig")
    ours_group.add_argument("--epochs_warmup", type=int, default=None)
    ours_group.add_argument("--epochs_main", type=int, default=150)
    ours_group.add_argument("--lambda_sparse", type=float, default=0.05)
    ours_group.add_argument(
        "--lambda_idem",
        type=float,
        default=1e4,
        help="Strength of the ||PS-I||_F^2 penalty. Default follows the paper-aligned setting for general projection.",
    )
    ours_group.add_argument("--delta_scale", type=float, default=0.3)
    ours_group.add_argument("--lr_S_orig", type=float, default=5e-4)
    ours_group.add_argument("--alt_steps_S", type=int, default=4)
    ours_group.add_argument("--alt_steps_P", type=int, default=2)

    flex_group = parser.add_argument_group("FlexS")
    flex_group.add_argument("--flex_lr_S", type=float, default=1e-3)
    flex_group.add_argument("--flex_lr_P", type=float, default=5e-4)
    flex_group.add_argument(
        "--flex_training_mode",
        choices=["static", "legacy"],
        default="static",
        help="static: train G/H + predictors with explicit reconciliation (no learnable P). legacy: keep original FlexS+P training.",
    )
    flex_group.add_argument("--flex_lambda_sparse", type=float, default=0.003)
    flex_group.add_argument("--flex_lambda_orth", type=float, default=0.01)
    flex_group.add_argument("--flex_lambda_upper", type=float, default=0.5)
    flex_group.add_argument("--flex_epochs_pretrain", type=int, default=None)
    flex_group.add_argument("--flex_n_rounds", type=int, default=60)
    flex_group.add_argument("--flex_adapt_epochs", type=int, default=5)
    flex_group.add_argument("--flex_s_epochs", type=int, default=1)
    flex_group.add_argument("--flex_patience_rounds", type=int, default=12)
    flex_group.add_argument(
        "--flex_skip_first_adapt",
        type=_str2bool,
        default=True,
        help="Skip round-1 adapt stage in FlexS alternating training to avoid repeating Stage-1 behavior.",
    )

    static_group = parser.add_argument_group("Static Reconciliation")
    static_group.add_argument("--static_outer_epochs", type=int, default=80)
    static_group.add_argument(
        "--static_predictor_epochs",
        type=int,
        default=None,
        help="Stage-1 epochs for predictor-only training with fixed initial H/G.",
    )
    static_group.add_argument(
        "--static_predictor_patience",
        type=int,
        default=None,
        help="Early-stopping patience for stage-1 predictor training.",
    )
    static_group.add_argument("--static_theta_steps", type=int, default=2)
    static_group.add_argument("--static_lr_theta", type=float, default=3e-4)
    static_group.add_argument("--static_lr_H", type=float, default=2e-3)
    static_group.add_argument("--static_lr_G", type=float, default=1e-3)
    static_group.add_argument(
        "--static_share_chronos_backbone",
        type=_str2bool,
        default=True,
        help="If true, foundation-model static mode shares one predictor backbone across bottom/latent/observed branches.",
    )
    static_group.add_argument(
        "--static_train_predictor",
        type=_str2bool,
        default=True,
        help="If false, skip stage-1 predictor optimization and keep pretrained predictor weights frozen.",
    )
    static_group.add_argument(
        "--static_eval_pretrained_orig",
        type=_str2bool,
        default=False,
        help="If true, also evaluate direct pretrained predictor on the original hierarchy (upper+bottom as input).",
    )
    static_group.add_argument(
        "--static_eval_pretrained_mint",
        type=_str2bool,
        default=False,
        help="If true, also evaluate pretrained foundation-model forecasts reconciled by MinT (OLS/VAR/SHR).",
    )
    static_group.add_argument("--static_lambda_b", type=float, default=0.3)
    static_group.add_argument("--static_lambda_u", type=float, default=0.5)
    static_group.add_argument("--static_lambda_o", type=float, default=0.3)
    static_group.add_argument("--static_lambda_c", type=float, default=1.0)
    static_group.add_argument("--static_lambda_s", type=float, default=0.02)
    static_group.add_argument("--static_lambda_g", type=float, default=0.01)
    static_group.add_argument("--static_patience", type=int, default=12)
    static_group.add_argument("--static_reweight_interval", type=int, default=1)
    static_group.add_argument(
        "--static_reweight_stage2",
        type=_str2bool,
        default=False,
        help="If true, re-estimate Wb/Wo during stage-2 hierarchy training. Usually unnecessary when predictors are frozen.",
    )
    static_group.add_argument(
        "--static_shrinkage_alpha",
        type=float,
        default=-1.0,
        help="If in [0,1], use manual shrinkage alpha*diag+(1-alpha)*cov. If <0, use Ledoit-Wolf shrinkage.",
    )
    static_group.add_argument("--static_cov_ridge", type=float, default=1e-5)
    static_group.add_argument("--static_nmf_max_iter", type=int, default=300)
    static_group.add_argument("--static_g_init_mass", type=float, default=0.98)
    static_group.add_argument("--static_noisy_uniform", type=float, default=0.02)

    arch_group = parser.add_argument_group("Model Architecture")
    arch_group.add_argument("--mlp_hidden", type=int, default=64)
    arch_group.add_argument("--mlp_dropout", type=float, default=0.15)
    arch_group.add_argument("--gru_hidden", type=int, default=64)
    arch_group.add_argument("--gru_layers", type=int, default=2)
    arch_group.add_argument("--gru_dropout", type=float, default=0.2)

    runtime_group = parser.add_argument_group("Runtime")
    runtime_group.add_argument("--seed", type=int, default=42)
    runtime_group.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    runtime_group.add_argument("--out_dir", default="results")
    return parser


def build_reconciliation_parser():
    parser = argparse.ArgumentParser(description="Hierarchical reconciliation full comparison.")
    _add_shared_args(parser)
    parser.add_argument("--flex_k", type=int, default=10)
    parser.add_argument("--predictors", default="DLinear,MLP,GRU")
    return parser


def build_k_sweep_parser():
    parser = argparse.ArgumentParser(description="K-sweep experiment.")
    _add_shared_args(parser)
    parser.add_argument("--predictors", default="DLinear,MLP,GRU")
    parser.add_argument(
        "--k_values",
        default="",
        help="Comma-separated k list. Leave empty to use 3..n_upper with step=1.",
    )
    return parser



def build_flex_only_parser():
    parser = argparse.ArgumentParser(description="FlexS-only experiment runner.")
    _add_shared_args(parser)
    parser.set_defaults(log_interval=1, flex_only_log_every_round=True)
    parser.add_argument("--flex_k", type=int, default=10)
    parser.add_argument("--predictors", default="DLinear")
    parser.add_argument(
        "--proj_types",
        default="GenProj,Eucl",
        help="Comma-separated FlexS projection types to run.",
    )
    parser.add_argument(
        "--init_methods",
        default="NMF,RandSp",
        help="Comma-separated FlexS initializations to run.",
    )
    return parser



def build_flex_k_sweep_parser():
    parser = argparse.ArgumentParser(description="FlexS-only k-sweep experiment runner.")
    _add_shared_args(parser)
    parser.add_argument("--predictors", default="DLinear")
    parser.add_argument(
        "--proj_types",
        default="GenProj,Eucl",
        help="Comma-separated FlexS projection types to include in the sweep.",
    )
    parser.add_argument(
        "--init_method",
        default="NMF",
        choices=["NMF", "RandSp", "Cluster", "H0Perturb", "SoftMembership", "ProtoKernel"],
        help="Initialization used for each k in the FlexS-only sweep.",
    )
    parser.add_argument(
        "--k_values",
        default="",
        help="Comma-separated k list. Leave empty to use 3..n_upper with step=1.",
    )
    return parser


def build_regain_parser():
    parser = argparse.ArgumentParser(description="Regain experiment runner.")

    data_group = parser.add_argument_group("Data")
    data_group.add_argument("--dataset", choices=["tourism", "beijingmultisite", "etth1"], default="tourism")
    data_group.add_argument("--bts_path", default="data/bts.csv")
    data_group.add_argument("--S_path", default="data/S.csv")
    data_group.add_argument("--bts_tour_path", default="data/bts_tourism.csv")
    data_group.add_argument("--S_tour_path", default="data/S_tourism.csv")
    data_group.add_argument("--beijingmultisite_path", default="data/BeijingMultisitePM25Daily.csv")
    data_group.add_argument("--etth1_path", default="data/ETTh1.csv")
    data_group.add_argument("--train_ratio", type=float, default=0.70)
    data_group.add_argument("--val_ratio", type=float, default=0.15)
    data_group.add_argument(
        "--data_normalization",
        choices=["zscore", "none"],
        default="zscore",
        help="Normalization used only when loading the shared DatasetBundle. Regain itself runs on original scale.",
    )

    model_group = parser.add_argument_group("Predictor")
    model_group.add_argument("--predictor", choices=["Chronos2", "TimesFM", "DLinear", "MLP", "GRU"], default="Chronos2")
    model_group.add_argument("--seq_len", type=int, default=None)
    model_group.add_argument("--pred_len", type=int, default=None)
    model_group.add_argument("--kernel_size", type=int, default=None)
    model_group.add_argument("--batch_size", type=int, default=32)
    model_group.add_argument("--dropout", type=float, default=0.15)
    model_group.add_argument("--chronos2_model_id", default="amazon/chronos-2")
    model_group.add_argument(
        "--chronos2_torch_dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Torch dtype used when loading Chronos-2 weights.",
    )
    model_group.add_argument(
        "--chronos2_local_files_only",
        type=_str2bool,
        default=False,
        help="If true, require a valid local Chronos-2 checkpoint and never download from HuggingFace.",
    )
    model_group.add_argument(
        "--chronos2_series_mode",
        default="grouped",
        choices=["grouped", "series"],
        help="How Chronos-2 groups channels when forecasting a multivariate window.",
    )
    model_group.add_argument(
        "--timesfm25_model_id",
        default="google/timesfm-2.5-200m-transformers",
        help="Model id used by TimesFM2.5 Transformers checkpoint.",
    )
    model_group.add_argument(
        "--timesfm25_torch_dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Torch dtype used when loading TimesFM2.5 weights.",
    )
    model_group.add_argument(
        "--timesfm25_local_files_only",
        type=_str2bool,
        default=False,
        help="If true, load TimesFM2.5 from local HuggingFace cache only.",
    )
    model_group.add_argument(
        "--timesfm25_forecast_context_len",
        type=int,
        default=None,
        help="Optional context length hint for TimesFM2.5 forecasting.",
    )
    model_group.add_argument(
        "--timesfm25_batch_size",
        type=int,
        default=64,
        help="Micro-batch size used by TimesFM2.5 predictor inference.",
    )
    model_group.add_argument(
        "--timesfm25_backend",
        default="auto",
        choices=["auto", "timesfm", "transformers"],
        help="TimesFM2.5 backend selection. Use transformers to keep the differentiable search path available.",
    )

    arch_group = parser.add_argument_group("Model Architecture")
    arch_group.add_argument("--mlp_hidden", type=int, default=64)
    arch_group.add_argument("--mlp_dropout", type=float, default=0.15)
    arch_group.add_argument("--gru_hidden", type=int, default=64)
    arch_group.add_argument("--gru_layers", type=int, default=2)
    arch_group.add_argument("--gru_dropout", type=float, default=0.2)

    regain_group = parser.add_argument_group("Regain")
    regain_group.add_argument("--regain_k_values", "--k_values", dest="regain_k_values", default="1,2,4")
    regain_group.add_argument("--regain_restarts", dest="regain_restarts", type=int, default=3)
    regain_group.add_argument("--regain_max_iter", dest="regain_max_iter", type=int, default=15)
    regain_group.add_argument("--regain_basis_dim", dest="regain_basis_dim", type=int, default=8)
    regain_group.add_argument(
        "--regain_split_cov_len",
        dest="regain_split_cov_len",
        type=int,
        default=108,
        help="When kept at the defaults 108/60, partition the train split proportionally. Custom positive values are treated as explicit cov length.",
    )
    regain_group.add_argument(
        "--regain_split_search_len",
        dest="regain_split_search_len",
        type=int,
        default=60,
        help="When kept at the defaults 108/60, partition the train split proportionally. Custom positive values are treated as explicit search-length compatibility input; current train-partition mode still uses the remainder after cov.",
    )
    regain_group.add_argument(
        "--regain_compare_methods",
        dest="regain_compare_methods",
        default="NaturalOnly,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain",
        help="Comma-separated method set drawn from NaturalOnly, FLAP, RandomU, PredictabilityRTR, RegainStagewise, Regain, DirectGainRTR.",
    )
    regain_group.add_argument(
        "--regain_gaintr_stagewise_restarts",
        dest="regain_gaintr_stagewise_restarts",
        type=int,
        default=8,
    )
    regain_group.add_argument(
        "--regain_gaintr_stagewise_outer_loops",
        dest="regain_gaintr_stagewise_outer_loops",
        type=int,
        default=3,
    )
    regain_group.add_argument(
        "--regain_gaintr_stagewise_inner_steps",
        dest="regain_gaintr_stagewise_inner_steps",
        type=int,
        default=5,
    )
    regain_group.add_argument(
        "--regain_gaintr_stagewise_lr",
        dest="regain_gaintr_stagewise_lr",
        type=float,
        default=0.05,
    )
    regain_group.add_argument(
        "--regain_gaintr_joint_max_iter",
        dest="regain_gaintr_joint_max_iter",
        type=int,
        default=10,
    )
    regain_group.add_argument(
        "--regain_gaintr_radius_init",
        dest="regain_gaintr_radius_init",
        type=float,
        default=0.1,
    )
    regain_group.add_argument(
        "--regain_gaintr_radius_max",
        dest="regain_gaintr_radius_max",
        type=float,
        default=0.5,
    )
    regain_group.add_argument(
        "--regain_gaintr_radius_min",
        dest="regain_gaintr_radius_min",
        type=float,
        default=1e-3,
    )
    regain_group.add_argument(
        "--regain_gaintr_basis_dim",
        dest="regain_gaintr_basis_dim",
        type=int,
        default=None,
    )
    regain_group.add_argument(
        "--regain_gaintr_force_math_sdpa",
        dest="regain_gaintr_force_math_sdpa",
        type=_str2bool,
        default=True,
        help="If true, Regain forces Chronos2 to use the math SDPA backend on differentiable passes.",
    )
    regain_group.add_argument(
        "--regain_val_block_count",
        dest="regain_val_block_count",
        type=int,
        default=1,
        help="Number of validation blocks used to gate accepted Regain directions. Values <=1 use aggregate validation gain.",
    )
    regain_group.add_argument(
        "--regain_val_block_min_positive_fraction",
        dest="regain_val_block_min_positive_fraction",
        type=float,
        default=0.5,
        help="Minimum fraction of validation blocks that must clear --regain_val_block_min_gain.",
    )
    regain_group.add_argument(
        "--regain_val_block_min_gain",
        dest="regain_val_block_min_gain",
        type=float,
        default=0.0,
        help="Minimum validation gain required for aggregate and per-block Regain direction acceptance.",
    )
    regain_group.add_argument(
        "--regain_export_diagnostics",
        dest="regain_export_diagnostics",
        type=_str2bool,
        default=False,
        help="If true, export prefix/candidate/panel diagnostics for tourism figure generation.",
    )
    regain_group.add_argument(
        "--regain_diag_random_probe_count",
        dest="regain_diag_random_probe_count",
        type=int,
        default=64,
        help="Random candidate probes sampled per accepted Regain prefix when diagnostics are enabled.",
    )
    regain_group.add_argument(
        "--regain_diag_export_repr_seed",
        dest="regain_diag_export_repr_seed",
        type=int,
        default=42,
        help="Seed tagged as representative in the panel diagnostics export.",
    )

    runtime_group = parser.add_argument_group("Runtime")
    runtime_group.add_argument("--seed", type=int, default=42)
    runtime_group.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    runtime_group.add_argument("--out_dir", default="results_regain")
    return parser
