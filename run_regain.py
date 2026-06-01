#!/usr/bin/env python3
import os
import warnings

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")


def main():
    from utils.cli import build_regain_parser, parse_csv_ints, parse_csv_strings
    from utils.runtime import prepare_run_artifacts, tee_output

    parser = build_regain_parser()
    args = parser.parse_args()
    if getattr(args, "test_ratio", None) is not None:
        args.val_ratio = 1.0 - float(args.test_ratio) - float(args.train_ratio)
        if args.val_ratio <= 0.0:
            parser.error("--train_ratio and --test_ratio must leave a positive validation segment.")
    args.regain_k_values = parse_csv_ints(args.regain_k_values)
    args.regain_compare_methods = parse_csv_strings(args.regain_compare_methods)
    os.makedirs(args.out_dir, exist_ok=True)
    artifacts = prepare_run_artifacts(args.out_dir, "regain", args)

    with tee_output(artifacts["log_path"]):
        from regain.experiment import ExpRegain

        experiment = ExpRegain(args)

        print(f"Run ID: {artifacts['run_id']}")
        print(f"Args JSON: {artifacts['args_path']}")
        print(f"Log File: {artifacts['log_path']}")
        print(f"Device: {args.device}")
        print(f"Dataset: {args.dataset}")
        print(f"Predictor: {args.predictor}")
        print(f"k values: {args.regain_k_values}")
        print(f"Methods: {', '.join(args.regain_compare_methods)}")
        predictor_key = "".join(ch for ch in str(args.predictor).strip().upper() if ch.isalnum())
        if predictor_key in {"CHRONOS2", "CHRONOS"}:
            print(
                "Chronos-2: "
                f"model_id={args.chronos2_model_id}  "
                f"dtype={args.chronos2_torch_dtype}  "
                f"local_files_only={args.chronos2_local_files_only}  "
                f"series_mode={args.chronos2_series_mode}"
            )
        elif predictor_key in {"TIMESFM", "TIMESFM25", "TIMESFM2P5", "TIMESFM25TRANSFORMERS"}:
            print(
                "TimesFM2.5: "
                f"model_id={args.timesfm25_model_id}  "
                f"dtype={args.timesfm25_torch_dtype}  "
                f"local_files_only={args.timesfm25_local_files_only}  "
                f"backend={args.timesfm25_backend}  "
                f"context_len={args.timesfm25_forecast_context_len}  "
                f"batch_size={args.timesfm25_batch_size}"
            )
        print(
            "Regain metrics: gain on original scale Q-weighted reconciliation loss; "
            "reported error metrics depend on dataset structure."
        )
        experiment.run(args.dataset)


if __name__ == "__main__":
    main()
