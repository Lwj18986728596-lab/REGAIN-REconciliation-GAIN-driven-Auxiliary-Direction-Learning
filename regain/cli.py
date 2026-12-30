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
    data_group.add_argument("--val_ratio", type=float, default=None)
    data_group.add_argument("--test_ratio", type=float, default=None)
    data_group.add_argument(
        "--data_normalization",
        choices=["zscore", "none"],
        default="zscore",
        help="Normalization used only when loading the shared DatasetBundle. Regain itself runs on original scale.",
    )

    model_group = parser.add_argument_group("Predictor")
    model_group.add_argument(
        "--predictor", choices=["Chronos2", "TimesFM", "DLinear", "MLP", "GRU"], default="Chronos2",
        help="Use Chronos2 or TimesFM for REGAIN. DLinear, MLP and GRU are untrained baseline-only options.",
    )
    model_group.add_argument("--seq_len", type=int, default=None)
    model_group.add_argument("--pred_len", type=int, default=None)
    model_group.add_argument("--kernel_size", type=int, default=None)
    model_group.add_argument("--batch_size", type=int, default=32)
    model_group.add_argument("--dropout", type=float, default=0.15)
    model_group.add_argument("--chronos2_revision", help="Commit SHA for the Chronos-2 Hub checkpoint.")
    model_group.add_argument("--timesfm25_revision", help="Commit SHA for the TimesFM Hub checkpoint.")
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
    regain_group.add_argument("--regain_k_values", "--k_values", dest="regain_k_values", default="1,2,4,6,8")
    regain_group.add_argument(
        "--regain_rand_init", choices=["warm", "independent"], default="warm",
        help="RAND uses the previous search winner for restart 0 after the first budget. "
             "Choose independent for separate random draws at every budget.",
    )
    regain_group.add_argument("--regain_restarts", dest="regain_restarts", type=int, default=3)
    regain_group.add_argument("--regain_max_iter", dest="regain_max_iter", type=int, default=15)
    regain_group.add_argument("--regain_basis_dim", dest="regain_basis_dim", type=int, default=8)
    regain_group.add_argument(
        "--regain_split_cov_len",
        dest="regain_split_cov_len",
        type=int,
        default=None,
        help="Relative weight of the covariance segment within training.",
    )
    regain_group.add_argument(
        "--regain_split_search_len",
        dest="regain_split_search_len",
        type=int,
        default=None,
        help="Relative weight of the search segment within training.",
    )
    regain_group.add_argument(
        "--regain_compare_methods",
        dest="regain_compare_methods",
        default="MinTShrinkage,FLAP,RandomU,PredictabilityRTR,RegainStagewise,Regain",
        help="Comma-separated method set drawn from MinTShrinkage, FLAP, RandomU, PredictabilityRTR, RegainStagewise, Regain, DirectGainRTR.",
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
    regain_group.add_argument("--regain_joint_inner_steps", type=int, default=5)
    regain_group.add_argument("--regain_strict_finite_forecast", type=_str2bool, default=True)
    regain_group.add_argument("--paper_protocol", action="store_true",
                              help="Require Table 1 origin counts and export only the paper base forecast.")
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
    runtime_group.add_argument("--out_dir", default="outputs/single")
    return parser

def resolve_splits(args):
    """Resolve dataset-specific defaults and reject contradictory fractions."""
    import math
    beijing = args.dataset == "beijingmultisite"
    if args.val_ratio is None:
        args.val_ratio = (0.10 if beijing else 0.15) if args.test_ratio is None else 1 - args.train_ratio - args.test_ratio
    if args.test_ratio is None:
        args.test_ratio = 1 - args.train_ratio - args.val_ratio
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if not all(0 < x < 1 for x in ratios) or not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("train, validation and test ratios must be positive and sum to one")
    if args.regain_split_cov_len is None:
        args.regain_split_cov_len = 78 if beijing else 108
    if args.regain_split_search_len is None:
        args.regain_split_search_len = 22 if beijing else 60
    return args
