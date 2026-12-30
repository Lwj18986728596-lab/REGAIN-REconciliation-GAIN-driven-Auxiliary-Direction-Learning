"""Rolling forecast origins for the two experiments in Table 1."""

import tomllib
from pathlib import Path


def protocol():
    return tomllib.loads(Path(__file__).with_name("paper.toml").read_text(encoding="utf-8"))


def pin_default_checkpoint(args):
    """Resolve paper model IDs before the CLI saves its parameter snapshot."""
    key = {"Chronos2": "chronos2", "TimesFM": "timesfm25"}.get(args.predictor)
    if not key:
        return
    ref = protocol()["checkpoints"][key]
    source = getattr(args, key + "_model_id")
    revision = getattr(args, key + "_revision")
    if Path(source).expanduser().is_dir():
        if revision:
            raise ValueError(f"A Hub revision cannot verify a local checkpoint directory: {source}")
        setattr(args, key + "_model_id", str(Path(source).expanduser().resolve()))
    elif source == ref["model_id"] and not revision:
        setattr(args, key + "_revision", ref["revision"])


def validate_layout(dataset, context, horizon, layout):
    cfg = protocol()[dataset]
    actual = [context, horizon, *(layout[k]["n_origins"] for k in ("cov", "search", "val", "test"))]
    expected = [cfg["seq_len"], cfg["pred_len"], *cfg["origins"]]
    if actual != expected:
        raise ValueError(f"Table 1 mismatch for {dataset}. Expected {expected}, got {actual}.")
