"""Rolling forecast origins for the two experiments in Table 1."""

import tomllib
from pathlib import Path


def protocol():
    return tomllib.loads(Path(__file__).with_name("paper.toml").read_text(encoding="utf-8"))


def validate_layout(dataset, context, horizon, layout):
    cfg = protocol()[dataset]
    actual = [context, horizon, *(layout[k]["n_origins"] for k in ("cov", "search", "val", "test"))]
    expected = [cfg["seq_len"], cfg["pred_len"], *cfg["origins"]]
    if actual != expected:
        raise ValueError(f"Table 1 mismatch for {dataset}. Expected {expected}, got {actual}.")
