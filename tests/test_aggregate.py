import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.aggregate_paper import aggregate


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class PaperTablesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = []

    def add_job(self, dataset, seed, error=2.0, variant="grouped"):
        predictor = "TimesFM" if variant == "transformers" else "Chronos2"
        relpath = f"{dataset}/{predictor}/{variant}/seed_{seed}"
        job = dict(dataset=dataset, predictor=predictor, variant=variant, seed=seed,
                   relpath=relpath, k_values=[1, 2])
        folder = self.root / relpath
        folder.mkdir(parents=True)
        (folder / "DONE").touch()
        self.jobs.append(job)
        methods = ["Baseline direct forecast (input to MinT)", "Random auxiliary directions", "FLAP",
                   "Predictability-based auxiliary selection", "Regain-Stagewise", "Regain"]
        if dataset == "tourism":
            methods.append("MinT-Shrinkage")
        summary, sweep, efficiency = [], [], []
        for method in methods:
            budgets = [0] if method.startswith(("Baseline", "MinT")) else job["k_values"]
            for k in budgets:
                row = dict(method=method, k=k, k_cap=k, test_gain=error - 3,
                           test_mae_all=error, test_mse_all=error ** 2,
                           test_rmse_bottom="", test_rmse_upper="", test_rmse_all="")
                if dataset == "tourism":
                    row.update(test_rmse_bottom=error / 2, test_rmse_upper=error * 2, test_rmse_all=error)
                sweep.append(row)
            summary.append(row)
            efficiency.append(dict(dataset=dataset, predictor=predictor, seed=seed, method=method,
                                   k=k, test_gain=row["test_gain"], runtime_s=0.25))
        for name, rows in (("summary", summary), ("k_sweep", sweep), ("efficiency", efficiency)):
            write_csv(folder / f"regain_{name}_{dataset}.csv", rows)
        (self.root / "manifest.json").write_text(json.dumps({"jobs": self.jobs}), encoding="utf-8")
        return folder

    def test_tables_group_by_variant_and_ignore_unlisted_seeds(self):
        self.add_job("beijingmultisite", 39, 2)
        self.add_job("beijingmultisite", 40, 4)
        self.add_job("tourism", 39)
        self.add_job("tourism", 39, 6, variant="transformers")
        stale = self.root / "tourism/Chronos2/grouped/seed_99"
        stale.mkdir()
        (stale / "regain_summary_tourism.csv").write_text("old data", encoding="utf-8")
        aggregate(self.root)
        table = read_csv(self.root / "table2_beijing.csv")
        self.assertEqual([row["method"] for row in table], ["BASE", "RAND", "FLAP", "PRED", "REGAIN", "REGAIN-JR"])
        self.assertEqual(table[-1]["n"], "2")
        self.assertEqual(float(table[-1]["rmse_mean"]), 3.0)
        self.assertAlmostEqual(float(table[-1]["rmse_std"]), math.sqrt(2))
        self.assertEqual(float(table[-1]["gain_mean"]), 0.0)
        tourism = read_csv(self.root / "table3_tourism.csv")
        self.assertEqual(len(tourism), 14)
        self.assertEqual({row["variant"] for row in tourism}, {"grouped", "transformers"})
        self.assertEqual(tourism[1]["method"], "MINT")
        self.assertEqual(tourism[1]["rmse_all_std"], "")
        self.assertEqual(float(tourism[-1]["rmse_upper_mean"]), 12.0)
        self.assertEqual(len(read_csv(self.root / "combined_selected_summary.csv")), 26)
        self.assertEqual(len(read_csv(self.root / "combined_k_sweep.csv")), 46)
        self.assertEqual(len(read_csv(self.root / "combined_efficiency.csv")), 26)

    def test_cli_writes_only_requested_table(self):
        self.add_job("tourism", 42)
        script = Path(__file__).resolve().parents[1] / "scripts/aggregate_paper.py"
        subprocess.run([sys.executable, "-I", str(script), str(self.root)], check=True, capture_output=True)
        self.assertTrue((self.root / "table3_tourism.csv").is_file())
        self.assertFalse((self.root / "table2_beijing.csv").exists())

    def test_incomplete_job_and_duplicate_manifest(self):
        folder = self.add_job("tourism", 42)
        (folder / "DONE").unlink()
        with self.assertRaisesRegex(ValueError, "DONE"):
            aggregate(self.root)
        (folder / "DONE").touch()
        (self.root / "manifest.json").write_text(json.dumps({"jobs": self.jobs * 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate job"):
            aggregate(self.root)

    def test_invalid_rows_cannot_publish_partial_tables(self):
        folder = self.add_job("tourism", 39)
        cases = [
            ("summary", lambda rows: rows + [dict(rows[-1], k=1)]),
            ("summary", lambda rows: rows[:-1]),
            ("summary", lambda rows: [dict(rows[0], test_gain="nan"), *rows[1:]]),
            ("k_sweep", lambda rows: rows[:1] + rows[2:]),
            ("k_sweep", lambda rows: [dict(rows[0], test_gain="99"), *rows[1:]]),
            ("efficiency", lambda rows: [dict(rows[0], seed=99), *rows[1:]]),
        ]
        for name, mutate in cases:
            with self.subTest(file=name):
                path = folder / f"regain_{name}_tourism.csv"
                original = read_csv(path)
                write_csv(path, mutate(original))
                with self.assertRaises(ValueError):
                    aggregate(self.root)
                self.assertFalse((self.root / "combined_selected_summary.csv").exists())
                write_csv(path, original)

    def test_different_configs_across_seeds_are_rejected(self):
        for seed, context in [(39, 24), (40, 16)]:
            folder = self.add_job("tourism", seed)
            config = dict(dataset="tourism", predictor="Chronos2", chronos2_series_mode="grouped",
                          seed=seed, regain_k_values=[1, 2], seq_len=context)
            (folder / "regain_config_tourism.json").write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Inconsistent configuration"):
            aggregate(self.root)


if __name__ == "__main__":
    unittest.main()
