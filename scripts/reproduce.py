#!/usr/bin/env python3
"""Run the Table 2/3 grid. Only the child interpreters need ML dependencies."""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "regain" / "paper.toml"
DATA = {"tourism": ["bts_tourism.csv", "S_tourism.csv"],
        "beijingmultisite": ["BeijingMultisitePM25Daily.csv"]}


def default_python(name):
    local = ROOT / f".venv-{name}" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return os.getenv(f"{name.upper()}_PYTHON", str(local) if local.exists() else sys.executable)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["all", *DATA], default="all")
    p.add_argument("--backend", choices=["all", "chronos2", "timesfm"], default="all")
    p.add_argument("--mode", choices=["both", "series", "grouped"], default="both",
                   help="Restrict the Chronos-2 settings.")
    p.add_argument("--rand-init", choices=["warm", "independent"],
                   help="Change RAND initialization. The original sweep uses warm starts.")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--gpus", type=int, nargs="+", help="One concurrent worker per CUDA device ID.")
    p.add_argument("--chronos-python", default=default_python("chronos"))
    p.add_argument("--timesfm-python", default=default_python("timesfm"))
    p.add_argument("--chronos-model", default="amazon/chronos-2")
    p.add_argument("--timesfm-model", default="google/timesfm-2.5-200m-transformers")
    p.add_argument("--chronos-revision", help="Full Hub commit SHA when overriding the Chronos-2 checkpoint.")
    p.add_argument("--timesfm-revision", help="Full Hub commit SHA when overriding the TimesFM checkpoint.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print commands without writing files or loading weights.")
    p.add_argument("--resume", action="store_true", help="Skip completed jobs in the same run.")
    p.add_argument("--smoke", action="store_true", help="Use one seed and a minimal optimization budget.")
    p.add_argument("--diagnostics", action="store_true", help="Export additional Tourism diagnostics.")
    return p


def checkpoint_options(cfg, key, model, revision):
    """Use the same immutable Hub snapshot across jobs or an explicit local folder."""
    path = Path(model).expanduser()
    if not path.is_absolute() and not path.exists() and (ROOT / path).is_dir():
        path = ROOT / path
    if path.is_dir():
        if revision:
            raise ValueError("Local checkpoints cannot have a Hub revision.")
        return {key + "_model_id": str(path.resolve())}
    ref = cfg["checkpoints"][key]
    if not revision and model == ref["model_id"]:
        revision = ref["revision"]
    if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        flag = "--chronos-revision" if key == "chronos2" else "--timesfm-revision"
        raise ValueError(f"Supply a local directory or set {flag} to the full Hub commit SHA for {model}.")
    return {key + "_model_id": model, key + "_revision": revision.lower()}


def local_checkpoint_hashes(jobs):
    # Only explicit local snapshots need a content fingerprint. Hub jobs carry a commit ID.
    hashes = {}
    for job in jobs:
        folder = Path(job["model_id"])
        if not folder.is_absolute() or str(folder) in hashes:
            continue
        digests = {}
        for path in sorted(folder.rglob("*")):
            if path.suffix not in {".json", ".safetensors", ".bin", ".pt", ".pth"} or not path.is_file():
                continue
            with path.open("rb") as stream:
                digests[str(path.relative_to(folder))] = hashlib.file_digest(stream, "sha256").hexdigest()
        if "config.json" not in digests or not any(not name.endswith(".json") for name in digests):
            raise ValueError(f"Missing configuration or weights in {folder}")
        hashes[str(folder)] = digests
    return hashes


def build_jobs(args, output):
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    seeds = args.seeds or ([42] if args.smoke else cfg["seeds"])
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("Use distinct seeds in [0, 2**32).")
    if args.smoke and len(seeds) != 1:
        raise ValueError("--smoke takes only one seed.")
    if args.gpus and (args.device != "cuda" or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus)):
        raise ValueError("--gpus requires distinct nonnegative CUDA device IDs and --device cuda.")
    budgets = [1] if args.smoke else cfg["k_values"]
    search = cfg["search"].copy()
    if args.rand_init is not None:
        search["regain_rand_init"] = args.rand_init
    if args.smoke:
        for key in ("regain_restarts", "regain_gaintr_stagewise_restarts",
                    "regain_gaintr_stagewise_outer_loops", "regain_gaintr_stagewise_inner_steps",
                    "regain_gaintr_joint_max_iter", "regain_joint_inner_steps"):
            search[key] = 1
    settings = []
    if args.backend in ("all", "chronos2"):
        snapshot = checkpoint_options(cfg, "chronos2", args.chronos_model, args.chronos_revision)
        for mode in (["series", "grouped"] if args.mode == "both" else [args.mode]):
            settings.append(("Chronos2", mode, args.chronos_python, dict(
                **snapshot, chronos2_series_mode=mode,
                chronos2_local_files_only=args.local_files_only)))
    if args.backend in ("all", "timesfm"):
        snapshot = checkpoint_options(cfg, "timesfm25", args.timesfm_model, args.timesfm_revision)
        settings.append(("TimesFM", "transformers", args.timesfm_python, dict(
            **snapshot, timesfm25_backend="transformers",
            timesfm25_local_files_only=args.local_files_only)))
    jobs = []
    for dataset in (DATA if args.dataset == "all" else [args.dataset]):
        data = {k: v for k, v in cfg[dataset].items() if k != "origins"}
        for predictor, variant, python, backend in settings:
            prefix = "chronos2_" if predictor == "Chronos2" else "timesfm25_"
            exe = os.path.abspath(shutil.which(python) or os.path.expanduser(python))
            for seed in seeds:
                relpath = f"{dataset}/{predictor}/{variant}/seed_{seed}"
                params = dict(dataset=dataset, predictor=predictor, seed=seed, device=args.device,
                              out_dir=output / relpath, regain_k_values=",".join(map(str, budgets)),
                              regain_export_diagnostics=args.diagnostics and dataset == "tourism",
                              **data, **search, **backend)
                command = [exe, str(ROOT / "run_regain.py"), "--paper_protocol"]
                for key, value in params.items():
                    command.extend([f"--{key}", str(value)])
                jobs.append(dict(dataset=dataset, predictor=predictor, variant=variant, seed=seed,
                                 relpath=relpath, k_values=budgets, command=command,
                                 model_id=backend[prefix + "model_id"], revision=backend.get(prefix + "revision"),
                                 rand_init=search["regain_rand_init"]))
    return jobs


def fingerprints(jobs):
    paths = [CONFIG, ROOT / "run_regain.py", Path(__file__).resolve(), ROOT / "scripts" / "aggregate_paper.py"]
    for subdir in ("regain", "data_processing", "requirements"):
        paths.extend((ROOT / subdir).glob("*.txt" if subdir == "requirements" else "*.py"))
    for dataset in {job["dataset"] for job in jobs}:
        paths.extend(ROOT / "data" / name for name in DATA[dataset])
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.resume and not args.output:
        p.error("--resume requires an explicit --output.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT / "outputs" / (("smoke-" if args.smoke else "paper-") + stamp)).resolve()
    try:
        jobs = build_jobs(args, output)
    except ValueError as exc:
        p.error(str(exc))
    print(f"{len(jobs)} jobs in {output}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job["command"]))
        return
    for exe in {j["command"][0] for j in jobs}:
        if not os.access(exe, os.X_OK) or not Path(exe).is_file():
            p.error(f"Missing interpreter {exe}")
    try:
        checkpoints = local_checkpoint_hashes(jobs)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    manifest = dict(smoke=args.smoke, sha256=fingerprints(jobs), checkpoints=checkpoints, jobs=jobs)
    index = output / "manifest.json"
    if args.resume:
        if not index.is_file() or json.loads(index.read_text(encoding="utf-8")) != manifest:
            p.error("Settings, code, data or checkpoint weights differ from the manifest. Choose a new --output.")
    else:
        if output.exists():
            p.error("Output exists. Choose a new directory or use --resume for the same run.")
        output.mkdir(parents=True)
        index.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    devices = args.gpus or [None]

    def worker(idx):
        env = os.environ.copy()
        if devices[idx] is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(devices[idx])
        for job in jobs[idx::len(devices)]:
            folder = output / job["relpath"]
            done = folder / "DONE"
            names = ["summary", "k_sweep", "efficiency", "config", "selected", "search_trace"]
            suffix = {"config": "json", "selected": "npz"}
            paths = [folder / f"regain_{name}_{job['dataset']}.{suffix.get(name, 'csv')}" for name in names]
            if args.resume and done.is_file() and all(path.is_file() for path in paths):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            done.unlink(missing_ok=True)
            print(f"Running {job['relpath']}", flush=True)
            subprocess.run(job["command"], check=True, cwd=ROOT, env=env)
            if not all(path.is_file() for path in paths):
                raise RuntimeError(f"Incomplete results in {folder}")
            done.write_text("ok\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
    if __package__:
        from .aggregate_paper import aggregate
    else:
        from aggregate_paper import aggregate
    for path in aggregate(output):
        print(path)


if __name__ == "__main__":
    main()
