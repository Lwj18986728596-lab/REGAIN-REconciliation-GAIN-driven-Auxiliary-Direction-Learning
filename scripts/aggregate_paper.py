#!/usr/bin/env python3
"""Rebuild paper tables from complete jobs in a single run manifest.

Each selected method contributes one observation per seed. Standard deviations
use the sample convention (ddof=1) and are blank for a single seed.
"""
import argparse
import csv
import json
import math
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

METHODS = {
    "Baseline direct forecast (input to MinT)": "BASE",
    "MinT-Shrinkage": "MINT",
    "Random auxiliary directions": "RAND",
    "FLAP": "FLAP",
    "Predictability-based auxiliary selection": "PRED",
    "Regain-Stagewise": "REGAIN",
    "Regain": "REGAIN-JR",
}
METRICS = {
    "beijingmultisite": {"mae": "test_mae_all", "rmse": "test_rmse_all", "gain": "test_gain"},
    "tourism": {"rmse_bottom": "test_rmse_bottom", "rmse_upper": "test_rmse_upper",
                "rmse_all": "test_rmse_all", "gain": "test_gain"},
}
TABLES = {"beijingmultisite": "table2_beijing.csv", "tourism": "table3_tourism.csv"}
COMBINED = {"summary": "combined_selected_summary.csv", "k_sweep": "combined_k_sweep.csv",
            "efficiency": "combined_efficiency.csv"}
IDENTITY = ("dataset", "predictor", "variant", "seed")
MODES = {"Chronos2": ("series", "grouped"), "TimesFM": ("transformers",)}


def _jobs(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    jobs = manifest["jobs"]
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Expected a nonempty jobs list in manifest.json")
    seen, paths, protocols = set(), set(), {}
    for job in jobs:
        identity = tuple(job[key] for key in IDENTITY)
        dataset, predictor, variant, seed = identity
        if dataset not in METRICS or variant not in MODES.get(predictor, ()) or type(seed) is not int:
            raise ValueError(f"Invalid job {identity}")
        folder = (root / job["relpath"]).resolve()
        if not folder.is_relative_to(root) or folder == root or Path(job["relpath"]).is_absolute():
            raise ValueError(f"Job path outside the run directory for {identity}")
        if identity in seen or folder in paths:
            raise ValueError(f"Duplicate job or output directory for {identity}")
        seen.add(identity)
        paths.add(folder)
        if not (folder / "DONE").is_file():
            raise ValueError(f"Incomplete job {folder} (missing DONE)")
        budgets = job["k_values"]
        if (not isinstance(budgets, list) or not budgets or any(type(k) is not int or k <= 0 for k in budgets)
                or len(set(budgets)) != len(budgets) or budgets != jobs[0]["k_values"]):
            raise ValueError(f"Invalid or inconsistent k_values for {identity}")
        # Check the actual emitted settings if a run snapshot is available.
        config_path = folder / f"regain_config_{dataset}.json"
        protocol = {}
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            mode = "chronos2_series_mode" if predictor == "Chronos2" else "timesfm25_backend"
            expected = dict(dataset=dataset, predictor=predictor, seed=seed, regain_k_values=budgets)
            expected[mode] = variant
            backend = "chronos2_" if predictor == "Chronos2" else "timesfm25_"
            for field in ("model_id", "revision", "rand_init"):
                if field in job:
                    key = "regain_rand_init" if field == "rand_init" else backend + field
                    expected[key] = job[field]
            if any(config.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Configuration disagrees with manifest at {config_path}")
            protocol = {
                key: value for key, value in config.items()
                if key.startswith(("regain_gaintr_", "regain_val_block_", "regain_split_"))
                or key in {"seq_len", "pred_len", "split_layout", "regain_restarts", "regain_joint_inner_steps",
                           "train_ratio", "val_ratio", "data_normalization", "regain_compare_methods",
                           "regain_rand_init", backend + "model_id", backend + "torch_dtype",
                           backend + "revision"}
            }
        group = identity[:3]
        if protocols.setdefault(group, protocol) != protocol:
            raise ValueError(f"Inconsistent configuration across seeds for {group}")
        yield job, folder


def _number(row, key, source):
    try:
        value = float(row[key])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Missing or invalid {key} in {source}") from exc
    if not math.isfinite(value) or (key != "test_gain" and value < 0):
        raise ValueError(f"Invalid {key} in {source}")
    return value


def _read(job, folder, kind):
    dataset = job["dataset"]
    path = folder / f"regain_{kind}_{dataset}.csv"
    identity = {key: str(job[key]) for key in IDENTITY}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if "method" not in header or len(set(header)) != len(header):
            raise ValueError(f"Invalid CSV header in {path}")
        for row in reader:
            source = f"{path} line {reader.line_num}"
            if None in row or None in row.values() or not row["method"].strip():
                raise ValueError(f"Malformed row in {source}")
            if any(row.get(k, v) != v for k, v in identity.items()):
                raise ValueError(f"Job metadata mismatch in {source}")
            if any(v.strip().lower() in {"nan", "inf", "+inf", "-inf", "infinity", "-infinity"}
                   for v in row.values()):
                raise ValueError(f"Nonfinite value in {source}")
            method = row["method"]
            k = int(row.get("k_cap", row["k"]))
            key = (method, k) if kind == "k_sweep" else method
            if key in rows:
                raise ValueError(f"Duplicate {key} in {source}")
            if kind == "efficiency":
                _number(row, "runtime_s", source)
                _number(row, "test_gain", source)
            else:
                # Early Beijing CSVs store MSE only. Recover RMSE per seed.
                if dataset == "beijingmultisite" and not row.get("test_rmse_all"):
                    row["test_rmse_all"] = str(math.sqrt(_number(row, "test_mse_all", source)))
                for field in METRICS[dataset].values():
                    _number(row, field, source)
            rows[key] = {**identity, **row}
    return rows


def _validate(job, files):
    summary, sweep, efficiency = (files[key] for key in ("summary", "k_sweep", "efficiency"))
    location = job["relpath"]
    required = {method for method, label in METHODS.items() if job["dataset"] == "tourism" or label != "MINT"}
    if missing := required.difference(summary):
        raise ValueError(f"Missing selected methods {sorted(missing)} in {location}")
    if set(summary) != set(efficiency) or set(summary) != {name for name, _ in sweep}:
        raise ValueError(f"Different method sets across CSVs in {location}")
    for method, selected in summary.items():
        budgets = {k for name, k in sweep if name == method}
        if method in required:
            expected = {0} if METHODS[method] in {"BASE", "MINT"} else set(job["k_values"])
            if budgets != expected:
                raise ValueError(f"Incomplete or unexpected k sweep for {method} in {location}")
        k = int(selected.get("k_cap", selected["k"]))
        if k not in budgets:
            raise ValueError(f"Selected k={k} missing from sweep for {method} in {location}")
        for other in (sweep[method, k], efficiency[method]):
            for key in ("k", "k_cap", "k_effective", *METRICS[job["dataset"]].values()):
                if key in other and key in selected and float(selected[key]) != float(other[key]):
                    raise ValueError(f"Conflicting {key} for {method} in {location}")


def _tables(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = METHODS.get(row["method"])
        if name is None or (name == "MINT" and row["dataset"] != "tourism"):
            continue
        group = row["dataset"], row["predictor"], row["variant"]
        groups[group][name].append(row)
    tables = defaultdict(list)
    for (dataset, predictor, variant), methods in sorted(groups.items()):
        for method in METHODS.values():
            if method not in methods:
                continue
            samples = methods[method]
            record = dict(dataset=dataset, predictor=predictor, variant=variant, method=method, n=len(samples))
            for name, field in METRICS[dataset].items():
                values = [float(row[field]) for row in samples]
                record[f"{name}_mean"] = statistics.mean(values)
                record[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else ""
            tables[TABLES[dataset]].append(record)
    return tables


def aggregate(root: Path):
    """Validate all manifest jobs before replacing any combined files."""
    root = Path(root).resolve()
    combined = {filename: [] for filename in COMBINED.values()}
    for job, folder in _jobs(root):
        files = {kind: _read(job, folder, kind) for kind in COMBINED}
        _validate(job, files)
        for kind, filename in COMBINED.items():
            combined[filename].extend(files[kind].values())
    combined.update(_tables(combined[COMBINED["summary"]]))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for filename, rows in combined.items():
            columns = list(dict.fromkeys(key for row in rows for key in row))
            with (Path(tmp) / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        for filename in combined:
            (Path(tmp) / filename).replace(root / filename)
    return [root / filename for filename in combined]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory containing manifest.json")
    try:
        for output in aggregate(parser.parse_args().root):
            print(output)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.error(str(error))
