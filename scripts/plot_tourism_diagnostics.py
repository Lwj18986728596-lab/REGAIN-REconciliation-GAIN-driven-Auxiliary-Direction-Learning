#!/usr/bin/env python3
"""Backward-compatible entrypoint for exported Regain diagnostic figures."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.visualization import plot_regain_diagnostic_figures


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Plot exported Regain diagnostic figures for any dataset."
    )
    parser.add_argument(
        "--results_dir",
        default="outputs/tourism_chronos2",
        help="Root directory containing combined diagnostics and per-seed panel outputs.",
    )
    parser.add_argument(
        "--dataset",
        default="tourism",
        help="Dataset name used in diagnostic filenames, e.g. tourism or beijingmultisite.",
    )
    parser.add_argument(
        "--prefix_csv",
        default="",
        help="Optional override for combined_prefix_diagnostics.csv.",
    )
    parser.add_argument(
        "--candidate_csv",
        default="",
        help="Optional override for combined_candidate_diagnostics.csv.",
    )
    parser.add_argument(
        "--panel_npz",
        default="",
        help="Optional override for the representative seed panel npz.",
    )
    parser.add_argument(
        "--predictor",
        default="Chronos2",
        help="Predictor subdirectory used when inferring the representative seed panel file.",
    )
    parser.add_argument(
        "--panel_seed",
        type=int,
        default=42,
        help="Representative seed used for diagnostic figures.",
    )
    parser.add_argument(
        "--out_dir",
        default="",
        help="Output directory. Defaults to <results_dir>/<dataset>_diagnostic_figures.",
    )
    parser.add_argument(
        "--style",
        default="whitegrid",
        help="Seaborn style name.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    out_dir = plot_regain_diagnostic_figures(
        results_dir=args.results_dir,
        dataset=args.dataset,
        out_dir=args.out_dir or None,
        predictor=args.predictor,
        panel_seed=args.panel_seed,
        prefix_csv=args.prefix_csv,
        candidate_csv=args.candidate_csv,
        panel_npz=args.panel_npz,
        style=args.style,
    )
    print(f"Wrote diagnostic figures to {out_dir}")


if __name__ == "__main__":
    main()
