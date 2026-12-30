"""End-to-end costs for a joint refinement that reuses a completed search."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from regain.cli import build_regain_parser
from regain.experiment import ExpRegain


class EfficiencyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        data = Path(__file__).resolve().parents[1] / "data" / "BeijingMultisitePM25Daily.csv"
        args = build_regain_parser().parse_args([
            "--dataset", "beijingmultisite", "--beijingmultisite_path", str(data),
            "--device", "cpu", "--out_dir", str(self.output), "--paper_protocol",
            "--regain_compare_methods", "RegainStagewise,Regain", "--k_values", "1,2",
            "--regain_gaintr_stagewise_restarts", "1", "--regain_gaintr_stagewise_outer_loops", "1",
            "--regain_gaintr_stagewise_inner_steps", "1", "--regain_gaintr_joint_max_iter", "1",
            "--regain_joint_inner_steps", "1",
        ])
        self.experiment = ExpRegain(args)

    def test_shared_costs_are_included_in_all_exports(self):
        def predict(series, indices, **kwargs):
            return series[indices[:, -1:]].tanh().expand(-1, 7, -1)

        with patch("regain.experiment.FrozenPredictorForecaster") as model, redirect_stdout(io.StringIO()):
            model.return_value.forecast.side_effect = predict
            self.experiment.run("beijingmultisite")

        for kind in ("summary", "k_sweep", "efficiency"):
            frame = pd.read_csv(self.output / f"regain_{kind}_beijingmultisite.csv")
            stage = frame[frame.method == "Regain-Stagewise"].set_index("k")
            joint = frame[frame.method == "Regain"].set_index("k")
            self.assertEqual(len(joint), 2 if kind == "k_sweep" else 1)
            for k, row in joint.iterrows():
                with self.subTest(kind=kind, k=k):
                    self.assertAlmostEqual(row.runtime_s, stage.loc[k].runtime_s + row.incremental_runtime_s,
                                           delta=2e-6)
                    self.assertEqual(row.total_candidate_evals,
                                     stage.loc[k].total_candidate_evals + row.incremental_candidate_evals)
                    if kind == "efficiency":
                        self.assertEqual(row.stagewise_trace_rows, stage.loc[k].stagewise_trace_rows)
                        self.assertGreater(row.stagewise_trace_rows, 0)

    def test_gain_per_second_uses_full_wall_time(self):
        stage = dict(runtime_s=6, wall_time_s=7, total_candidate_evals=12, per_k=[])
        joint = dict(runtime_s=2, wall_time_s=3, total_candidate_evals=4, per_k=[])
        self.experiment._include_stagewise_cost(joint, stage)
        summary = dict(joint, method="Regain", test_gain=2)
        row, = self.experiment._build_efficiency_rows("beijingmultisite", [summary], [], {"Regain": joint})
        self.assertEqual(row["algorithm_runtime_s"], 8)
        self.assertEqual(row["incremental_runtime_s"], 3)
        self.assertEqual(row["runtime_s"], 10)
        self.assertEqual(row["test_gain_per_second"], 0.2)
        self.assertEqual(row["test_gain_per_candidate_eval"], 2 / 16)

    def test_standalone_cost_is_unchanged(self):
        costs = dict(runtime_s=6, wall_time_s=7, total_candidate_evals=12)
        joint = costs.copy()
        self.experiment._include_stagewise_cost(joint, None)
        self.assertEqual(joint, costs)

    def test_excess_budget_fails_before_loading_weights(self):
        self.experiment.args.regain_k_values = [12, 13]
        with patch("regain.experiment.FrozenPredictorForecaster") as model:
            with self.assertRaisesRegex(ValueError, "12 bottom series"):
                self.experiment.run("beijingmultisite")
            model.assert_not_called()
