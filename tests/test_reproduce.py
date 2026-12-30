"""Offline regression checks for the paper launcher and its child CLI."""
import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from regain.cli import build_regain_parser, parse_csv_ints, parse_csv_strings, resolve_splits
from regain.data import prepare_data_bundle
from regain.experiment import ExpRegain
from regain.formulation import RegainProblem
from regain.protocol import validate_layout
from scripts import aggregate_paper, reproduce


def child_args(command):
    args = build_regain_parser().parse_args(command[2:])
    resolve_splits(args)
    args.regain_k_values = parse_csv_ints(args.regain_k_values)
    args.regain_compare_methods = parse_csv_strings(args.regain_compare_methods)
    return args


class ReproduceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name).resolve() / "paper results"

    def jobs(self, *argv):
        return reproduce.build_jobs(reproduce.parser().parse_args(argv), self.output)

    def test_default_grid_and_child_arguments(self):
        jobs = self.jobs()
        self.assertEqual(len(jobs), 36)
        self.assertEqual({job["relpath"] for job in jobs}, {
            f"{dataset}/{backend}/seed_{seed}"
            for dataset in ("tourism", "beijingmultisite")
            for backend in ("Chronos2/series", "Chronos2/grouped", "TimesFM/transformers")
            for seed in range(39, 45)
        })
        for job in jobs:
            with self.subTest(run=job["relpath"]):
                self.assertEqual(Path(job["command"][1]), reproduce.ROOT / "run_regain.py")
                args = child_args(job["command"])
                variant = args.chronos2_series_mode if args.predictor == "Chronos2" else args.timesfm25_backend
                self.assertEqual(job["relpath"], f"{args.dataset}/{args.predictor}/{variant}/seed_{args.seed}")
                self.assertEqual(Path(args.out_dir), self.output / job["relpath"])
                self.assertTrue(args.paper_protocol)
                self.assertEqual(args.regain_k_values, [1, 2, 4, 6, 8])
                self.assertEqual(args.regain_k_values, job["k_values"])
                self.assertEqual(args.data_normalization, "none")
                self.assertEqual((args.regain_restarts, args.regain_gaintr_stagewise_restarts,
                                  args.regain_gaintr_stagewise_outer_loops, args.regain_gaintr_stagewise_inner_steps,
                                  args.regain_gaintr_stagewise_lr, args.regain_gaintr_joint_max_iter,
                                  args.regain_joint_inner_steps), (3, 8, 3, 5, 0.05, 10, 5))
                methods = ["RandomU", "FLAP", "PredictabilityRTR", "RegainStagewise", "Regain"]
                if args.dataset == "tourism":
                    methods.append("MinTShrinkage")
                self.assertCountEqual(args.regain_compare_methods, methods)

    def test_checkpoint_revisions_and_rand_protocol(self):
        for job in self.jobs("--seeds", "42"):
            args = child_args(job["command"])
            key = "chronos2" if job["predictor"] == "Chronos2" else "timesfm25"
            self.assertEqual(job["revision"], getattr(args, key + "_revision"))
            self.assertRegex(job["revision"], r"^[a-f0-9]{40}$")
            self.assertEqual(args.regain_rand_init, "warm")
        job, = self.jobs("--dataset", "tourism", "--backend", "timesfm", "--seeds", "40",
                         "--rand-init", "independent", "--timesfm-revision", "f" * 40)
        args = child_args(job["command"])
        self.assertEqual(args.regain_rand_init, "independent")
        self.assertEqual(args.timesfm25_revision, "f" * 40)
        with self.assertRaisesRegex(ValueError, "full Hub commit"):
            self.jobs("--timesfm-revision", "main")
        with self.assertRaisesRegex(ValueError, "full Hub commit"):
            self.jobs("--chronos-model", "other/checkpoint")

    def test_resume_rejects_replaced_weights_at_same_path(self):
        folder = self.output.parent / "local weights"
        folder.mkdir()
        (folder / "config.json").write_text("{}", encoding="utf-8")
        weights = folder / "model.safetensors"
        weights.write_bytes(b"original")
        argv = ["--output", str(self.output), "--backend", "chronos2", "--chronos-model", str(folder),
                "--chronos-python", sys.executable, "--dataset", "tourism", "--mode", "series", "--smoke"]
        with patch.object(reproduce.subprocess, "run", side_effect=RuntimeError("interrupted")) as launch, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                reproduce.main(argv)
            original = (self.output / "manifest.json").read_bytes()
            self.assertIsNone(json.loads(original)["jobs"][0]["revision"])
            weights.write_bytes(b"modified")
            with self.assertRaises(SystemExit):
                reproduce.main([*argv, "--resume"])
            self.assertIn("checkpoint weights", err.getvalue())
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(original, (self.output / "manifest.json").read_bytes())

    def test_table1_on_bundled_data(self):
        jobs = self.jobs("--backend", "timesfm", "--seeds", "39", "--device", "cpu")
        self.assertEqual(len(jobs), 2)
        for job in jobs:
            with self.subTest(dataset=job["dataset"]), chdir(reproduce.ROOT):
                args = child_args(job["command"])
                if args.dataset == "tourism":
                    ratios, weights, sizes, counts = (0.70, 0.15, 0.15), (108, 60), (24, 8), [77, 52, 28, 28]
                else:
                    ratios, weights, sizes, counts = (0.70, 0.10, 0.20), (78, 22), (30, 7), [761, 218, 139, 286]
                self.assertEqual((args.train_ratio, args.val_ratio, args.test_ratio), ratios)
                self.assertEqual((args.regain_split_cov_len, args.regain_split_search_len), weights)
                self.assertEqual((args.seq_len, args.pred_len), sizes)
                bundle = prepare_data_bundle(args, args.dataset)
                bounds = ExpRegain(args)._build_problem_split_bounds(bundle, bundle.meta["T"])
                problem = RegainProblem(
                    bottom_series=np.concatenate([bundle.train, bundle.val, bundle.test]),
                    s_matrix=bundle.S0, n_upper=bundle.meta["n_upper"], seq_len=args.seq_len,
                    pred_len=args.pred_len, forecaster=None, split_bounds=bounds, device=args.device,
                )
                layout = problem.split_layout()
                self.assertEqual([layout[k]["n_origins"] for k in ("cov", "search", "val", "test")], counts)
                validate_layout(args.dataset, args.seq_len, args.pred_len, layout)
                layout["test"]["n_origins"] -= 1
                with self.assertRaisesRegex(ValueError, "Table 1"):
                    validate_layout(args.dataset, args.seq_len, args.pred_len, layout)

    def test_smoke_dry_run_without_dependencies_or_writes(self):
        result = subprocess.run([
            sys.executable, "-I", "-S", str(reproduce.ROOT / "scripts/reproduce.py"),
            "--dataset", "tourism", "--backend", "chronos2", "--mode", "series", "--device", "cpu",
            "--smoke", "--local-files-only", "--dry-run", "--output", str(self.output),
        ], cwd=self.output.parent, check=True, capture_output=True, text=True)
        self.assertEqual(list(self.output.parent.iterdir()), [])
        header, command = result.stdout.splitlines()
        self.assertEqual(header.split()[0], "1")
        args = child_args(shlex.split(command))
        self.assertEqual((args.dataset, args.predictor, args.chronos2_series_mode), ("tourism", "Chronos2", "series"))
        self.assertEqual((args.seed, args.device, args.regain_k_values), (42, "cpu", [1]))
        self.assertTrue(args.chronos2_local_files_only)
        self.assertEqual(Path(args.out_dir), self.output / "tourism/Chronos2/series/seed_42")
        for key in ("regain_restarts", "regain_gaintr_stagewise_restarts", "regain_gaintr_stagewise_outer_loops",
                    "regain_gaintr_stagewise_inner_steps", "regain_gaintr_joint_max_iter", "regain_joint_inner_steps"):
            self.assertEqual(getattr(args, key), 1, key)

    def test_invalid_seeds_devices_and_ratios(self):
        for flags in (["--seeds", "39", "39"], ["--seeds", "-1"], ["--smoke", "--seeds", "39", "40"],
                      ["--gpus", "1", "1"], ["--device", "cpu", "--gpus", "0"]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.jobs(*flags)
        with self.assertRaises(ValueError):
            resolve_splits(build_regain_parser().parse_args(["--val_ratio", "0.15", "--test_ratio", "0.2"]))

    def test_resume_respects_manifest_and_requires_complete_results(self):
        argv = ["--output", str(self.output), "--dataset", "beijingmultisite", "--backend", "timesfm",
                "--timesfm-python", sys.executable, "--device", "cpu", "--seeds", "44", "--local-files-only"]

        def fake_run(command, *, check, cwd, env):
            args = child_args(command)
            self.assertTrue(args.timesfm25_local_files_only)
            self.assertEqual(args.seed, 44)
            self.assertTrue(check)
            self.assertEqual(cwd, reproduce.ROOT)
            for name in ("summary.csv", "k_sweep.csv", "efficiency.csv", "config.json", "selected.npz", "search_trace.csv"):
                key, extension = name.split(".")
                (Path(args.out_dir) / f"regain_{key}_{args.dataset}.{extension}").touch()

        with patch.object(reproduce.subprocess, "run", side_effect=fake_run) as launch, \
                patch.object(aggregate_paper, "aggregate", return_value=[]), redirect_stdout(io.StringIO()):
            reproduce.main(argv)
            manifest = self.output / "manifest.json"
            original = manifest.read_bytes()
            job, = json.loads(original)["jobs"]
            folder = self.output / job["relpath"]
            self.assertTrue((folder / "DONE").is_file())
            reproduce.main([*argv, "--resume"])
            self.assertEqual(launch.call_count, 1)
            (folder / "regain_summary_beijingmultisite.csv").unlink()
            reproduce.main([*argv, "--resume"])
            self.assertEqual(launch.call_count, 2)
            with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                reproduce.main([*argv, "--resume", "--smoke"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("manifest", stderr.getvalue())
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(manifest.read_bytes(), original)
