import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from data_provider.data_factory import load_dataset
from exp import exp_regain as exp_regain_module
from models.regain import (
    RegainProblem,
    build_direct_gain_surrogate,
    compute_error_metrics,
    compute_rmse_metrics,
    ledoit_wolf_cov,
    psd_project,
    qr_retr,
    run_method_sweep,
    spd_project,
    stable_spd_inverse,
)
from models.predictors import Chronos2Predictor, _resolve_chronos2_source
from data_processing.prepare_beijingmultisite_pm25_daily import (
    BEIJINGMULTISITE_STATIONS,
    prepare_beijingmultisite_pm25_daily,
)
from utils.visualization import _extract_regain_u
from utils.cli import build_regain_parser


class RepeatLastForecaster:
    def __init__(self, pred_len):
        self.pred_len = int(pred_len)
        self.used_math_sdpa = False

    def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
        del allow_grad
        del create_graph
        series_matrix = torch.as_tensor(series_matrix, dtype=torch.float32)
        context_indices = torch.as_tensor(context_indices, dtype=torch.long)
        context = series_matrix[context_indices]
        last_step = context[:, -1:, :]
        return last_step.repeat(1, self.pred_len, 1)


class RegainNumericsTest(unittest.TestCase):
    @staticmethod
    def _make_problem(bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6):
        s_matrix = np.vstack([np.ones((1, bottom.shape[1]), dtype=np.float32), np.eye(bottom.shape[1], dtype=np.float32)]).astype(np.float32)
        problem = RegainProblem(
            bottom_series=bottom,
            s_matrix=s_matrix,
            n_upper=1,
            seq_len=seq_len,
            pred_len=pred_len,
            forecaster=RepeatLastForecaster(pred_len=pred_len),
            split_cov_len=split_cov_len,
            split_search_len=split_search_len,
            device="cpu",
        )
        problem.precompute()
        return problem

    def test_qr_retr_returns_stiefel(self):
        torch.manual_seed(7)
        base = torch.linalg.qr(torch.randn(9, 3), mode="reduced").Q
        delta = 0.05 * torch.randn(9, 3)
        retr = qr_retr(base, delta)
        gram = retr.T @ retr
        self.assertTrue(torch.allclose(gram, torch.eye(3), atol=1e-6, rtol=1e-6))

    def test_spd_psd_project_floor(self):
        matrix = torch.tensor([[1.0, 2.0], [2.0, -3.0]], dtype=torch.float64)
        floor = 0.25
        for projector in [spd_project, psd_project]:
            projected = projector(matrix, floor)
            eigenvalues = torch.linalg.eigvalsh(projected)
            self.assertGreaterEqual(float(torch.min(eigenvalues).item()), floor - 1e-8)

    def test_stable_spd_inverse_handles_singular_precision(self):
        precision = torch.tensor([[0.0, 0.0], [0.0, 2.0]], dtype=torch.float64, requires_grad=True)
        inverse = stable_spd_inverse(precision)
        self.assertTrue(torch.all(torch.isfinite(inverse)))
        self.assertGreater(float(torch.min(torch.linalg.eigvalsh(inverse)).item()), 0.0)

        loss = inverse.trace()
        loss.backward()
        self.assertIsNotNone(precision.grad)
        self.assertTrue(torch.all(torch.isfinite(precision.grad)))

    def test_stable_spd_inverse_bypasses_eigh_failure(self):
        original_eigh = torch.linalg.eigh

        def failing_eigh(*args, **kwargs):
            raise torch._C._LinAlgError("simulated linalg.eigh convergence failure")

        precision = torch.tensor([[1.0, 0.999999], [0.999999, 1.0]], dtype=torch.float64, requires_grad=True)
        torch.linalg.eigh = failing_eigh
        try:
            inverse = stable_spd_inverse(precision)
        finally:
            torch.linalg.eigh = original_eigh

        self.assertTrue(torch.all(torch.isfinite(inverse)))
        self.assertGreater(float(torch.min(original_eigh(inverse)[0]).item()), 0.0)
        inverse.trace().backward()
        self.assertIsNotNone(precision.grad)
        self.assertTrue(torch.all(torch.isfinite(precision.grad)))

    def test_spd_project_retries_eigh_failure(self):
        original_eigh = torch.linalg.eigh
        calls = {"count": 0}

        def flaky_eigh(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise torch._C._LinAlgError("simulated linalg.eigh convergence failure")
            return original_eigh(*args, **kwargs)

        matrix = torch.tensor([[1.0, 2.0], [2.0, -3.0]], dtype=torch.float64)
        torch.linalg.eigh = flaky_eigh
        try:
            projected = spd_project(matrix, 0.25)
        finally:
            torch.linalg.eigh = original_eigh

        eigenvalues = original_eigh(projected)[0]
        self.assertGreaterEqual(float(torch.min(eigenvalues).item()), 0.25 - 1e-8)
        self.assertGreaterEqual(calls["count"], 2)

    def test_zero_covariance_channel_uses_relative_variance_floor(self):
        length = 24
        time_index = np.arange(length, dtype=np.float32)
        bottom = np.stack(
            [
                np.ones(length, dtype=np.float32) * 7.0,
                time_index,
                2.0 * time_index,
            ],
            axis=1,
        )
        problem = RegainNumericsTest._make_problem(
            bottom=bottom,
            pred_len=2,
            seq_len=4,
            split_cov_len=10,
            split_search_len=6,
        )

        q_diag = torch.diag(problem.q_matrix)
        whitener_diag = torch.diag(problem.d_inv_half)

        self.assertTrue(torch.all(torch.isfinite(q_diag)))
        self.assertTrue(torch.all(torch.isfinite(whitener_diag)))
        self.assertLess(float(q_diag.max().item() / q_diag.min().item()), 1e9)
        self.assertLess(float(whitener_diag.max().item() / whitener_diag.min().item()), 1e5)

    def test_baseline_path_matches_zero_auxiliary_candidate(self):
        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                10.0 + np.sin(time_index / 3.0),
                15.0 + np.cos(time_index / 4.0),
                20.0 + 0.5 * np.sin(time_index / 5.0 + 0.3),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        baseline = problem.baseline["search"]
        candidate = problem.evaluate_candidate(None, "search")
        self.assertAlmostEqual(candidate["loss"], baseline["loss"], places=8)
        self.assertAlmostEqual(candidate["G_emp"], 0.0, places=8)
        self.assertAlmostEqual(candidate["rmse"]["all"], baseline["rmse"]["all"], places=8)

    def test_regain_baseline_matches_pooled_mint_shrinkage(self):
        time_index = np.arange(28, dtype=np.float32)
        bottom = np.stack(
            [
                8.0 + np.sin(time_index / 3.0),
                11.0 + np.cos(time_index / 4.0),
                13.0 + 0.25 * np.sin(time_index / 5.0 + 0.3),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=12, split_search_len=6)
        stats = problem.estimate_natural_reconciliation_stats(
            "shrinkage",
            split_name="cov",
            pool_horizons=True,
        )
        mint_shrinkage = problem.evaluate_natural_reconciliation("test", fixed_stats=stats)
        baseline = problem.baseline["test"]

        self.assertAlmostEqual(mint_shrinkage["loss"], baseline["loss"], places=8)
        self.assertAlmostEqual(mint_shrinkage["G_emp"], 0.0, places=8)
        self.assertAlmostEqual(mint_shrinkage["rmse"]["all"], baseline["rmse"]["all"], places=8)

    def test_direct_gain_objective_matches_baseline_at_k_zero(self):
        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                2.0 + np.sin(time_index / 3.0),
                4.0 + np.cos(time_index / 5.0),
                6.0 + 0.2 * np.sin(time_index / 7.0 + 0.5),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        empty_v = torch.zeros((problem.n_bottom, 0), dtype=problem.dtype, device=problem.device)
        objective = problem.direct_gain_objective(empty_v, split_name="search")
        self.assertAlmostEqual(float(objective["loss"].item()), float(problem.baseline["search"]["loss"]), places=8)
        self.assertAlmostEqual(float(objective["G_emp"].item()), 0.0, places=8)

    def test_identity_hierarchy_baseline_uses_no_aux_forecast_directly(self):
        time_index = np.arange(80, dtype=np.float32)
        channels = []
        for channel_idx in range(16):
            scale = 1.0 + 0.3 * channel_idx
            channels.append(
                scale * (10.0 + np.sin(time_index / 5.0) + 0.05 * np.cos(time_index / (2.0 + channel_idx)))
            )
        bottom = np.stack(channels, axis=1).astype(np.float32)
        s_matrix = np.eye(bottom.shape[1], dtype=np.float32)
        problem = RegainProblem(
            bottom_series=bottom,
            s_matrix=s_matrix,
            n_upper=0,
            seq_len=6,
            pred_len=3,
            forecaster=RepeatLastForecaster(pred_len=3),
            split_cov_len=30,
            split_search_len=20,
            device="cpu",
        )
        problem.precompute()

        self.assertTrue(problem.has_identity_hierarchy)
        for p0_h in problem.p0:
            self.assertTrue(torch.allclose(p0_h, problem.eye_bottom, atol=0.0, rtol=0.0))

        split = problem.splits["test"]
        yhat = split.yhat_nat.reshape(-1, problem.n_all)
        truth = split.target_all.reshape(-1, problem.n_all)
        direct_metrics = compute_error_metrics(yhat, truth, problem.n_upper, mase_scale=problem.mase_scale)
        self.assertAlmostEqual(problem.baseline["test"]["rmse"]["mae_all"], direct_metrics["mae_all"], places=8)
        self.assertAlmostEqual(problem.baseline["test"]["rmse"]["all"], direct_metrics["all"], places=8)
        self.assertAlmostEqual(problem.baseline["test"]["rmse"]["mase_all"], direct_metrics["mase_all"], places=8)

    def test_predictability_objective_is_zero_at_k_zero(self):
        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                1.0 + np.sin(time_index / 3.0),
                3.0 + np.cos(time_index / 4.0),
                5.0 + 0.2 * np.sin(time_index / 6.0 + 0.1),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        empty_v = torch.zeros((problem.n_bottom, 0), dtype=problem.dtype, device=problem.device)
        objective = problem.predictability_objective(empty_v, split_name="search")
        self.assertAlmostEqual(float(objective["loss"].item()), 0.0, places=8)
        self.assertAlmostEqual(float(objective["score"].item()), 0.0, places=8)

    def test_direct_gain_surrogate_returns_finite_second_order_terms(self):
        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                10.0 + np.sin(time_index / 3.0),
                13.0 + np.cos(time_index / 4.0),
                18.0 + 0.3 * np.sin(time_index / 5.0 + 0.2),
            ],
            axis=1,
        ).astype(np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        torch.manual_seed(5)
        v0 = torch.linalg.qr(torch.randn(problem.n_bottom, 1, dtype=problem.dtype), mode="reduced").Q
        stats = problem.estimate_augmented_stats(v_matrix=v0, split_name="cov")
        basis, surrogate, hessian, grad_coeff = build_direct_gain_surrogate(
            problem=problem,
            v_matrix=v0,
            fixed_stats=stats,
            basis_dim=1,
            generator=torch.Generator().manual_seed(11),
        )
        self.assertEqual(len(basis), 1)
        self.assertTrue(torch.isfinite(hessian).all().item())
        self.assertTrue(torch.isfinite(grad_coeff).all().item())
        value = surrogate(torch.zeros((1,), dtype=problem.dtype, device=problem.device))
        self.assertTrue(torch.isfinite(value).item())

    def test_augmented_stats_pools_cov_residuals_across_horizons(self):
        time_index = np.arange(30, dtype=np.float32)
        bottom = np.stack(
            [
                10.0 + np.sin(time_index / 3.0),
                13.0 + np.cos(time_index / 4.0),
                18.0 + 0.3 * np.sin(time_index / 5.0 + 0.2),
            ],
            axis=1,
        ).astype(np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=3, seq_len=4, split_cov_len=14, split_search_len=6)
        torch.manual_seed(12)
        v0 = torch.linalg.qr(torch.randn(problem.n_bottom, 1, dtype=problem.dtype), mode="reduced").Q
        stats = problem.estimate_augmented_stats(v_matrix=v0, split_name="cov")

        self.assertEqual(stats["mode"], "pooled_horizons")
        for horizon_idx in range(1, problem.pred_len):
            self.assertTrue(torch.allclose(stats["K"][0], stats["K"][horizon_idx]))
            self.assertTrue(torch.allclose(stats["R"][0], stats["R"][horizon_idx]))
            self.assertTrue(torch.allclose(stats["W"][0], stats["W"][horizon_idx]))
            self.assertTrue(torch.allclose(stats["Sigma"][0], stats["Sigma"][horizon_idx]))

    def test_direct_gain_stagewise_stops_when_val_gain_is_non_positive(self):
        bottom = np.full((24, 3), 7.0, dtype=np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        selection = run_method_sweep(
            problem=problem,
            method_name="DirectGainRTR",
            k_values=[2],
            restarts=1,
            max_iter=2,
            basis_dim=2,
            seed=7,
            stagewise_restarts=2,
            stagewise_outer_loops=1,
            stagewise_inner_steps=1,
            stagewise_lr=0.05,
            joint_max_iter=2,
            radius_init_scale=0.1,
            radius_max_scale=0.5,
            radius_min_scale=1e-3,
            direct_gain_basis_dim=2,
        )
        self.assertEqual(selection["method"], "Regain")
        self.assertEqual(int(selection["k_effective"]), 0)
        self.assertLessEqual(int(selection["k_effective"]), int(selection["k_cap"]))
        self.assertTrue(any(row["phase"] == "stagewise-select" for row in selection["trace"]))
        self.assertIn("k_cap", selection)
        self.assertIn("k_effective", selection)
        self.assertIn("k_cap", selection["per_k"][0])
        self.assertIn("k_effective", selection["per_k"][0])

    def test_regain_stagewise_has_no_joint_trace(self):
        bottom = np.full((24, 3), 7.0, dtype=np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        selection = run_method_sweep(
            problem=problem,
            method_name="RegainStagewise",
            k_values=[2],
            restarts=1,
            max_iter=2,
            basis_dim=2,
            seed=7,
            stagewise_restarts=2,
            stagewise_outer_loops=1,
            stagewise_inner_steps=1,
            stagewise_lr=0.05,
            joint_max_iter=0,
            radius_init_scale=0.1,
            radius_max_scale=0.5,
            radius_min_scale=1e-3,
        )
        phases = {row["phase"] for row in selection["trace"]}
        self.assertEqual(selection["method"], "Regain-Stagewise")
        self.assertIn("stagewise-select", phases)
        self.assertNotIn("joint", phases)

    def test_regain_with_joint_refinement_emits_joint_trace(self):
        import models.regain as regain_module

        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                10.0 + np.sin(time_index / 3.0),
                13.0 + np.cos(time_index / 4.0),
                18.0 + 0.3 * np.sin(time_index / 5.0 + 0.2),
            ],
            axis=1,
        ).astype(np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        original_stagewise = regain_module._run_direct_stagewise_restart
        original_joint = regain_module.run_direct_gain_joint_refinement

        def fake_stagewise_restart(problem, current_v, direction_idx, restart_idx, outer_loops, inner_steps, stagewise_lr, generator):
            del restart_idx, outer_loops, inner_steps, stagewise_lr, generator
            v_matrix = torch.linalg.qr(
                torch.arange(
                    1,
                    int(problem.n_bottom * direction_idx) + 1,
                    dtype=problem.dtype,
                    device=problem.device,
                ).reshape(problem.n_bottom, direction_idx),
                mode="reduced",
            ).Q
            stats = problem.estimate_augmented_stats(v_matrix=v_matrix, split_name="cov")
            search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=stats, v_matrix=v_matrix)
            val_eval = dict(problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=stats, v_matrix=v_matrix))
            val_eval["G_emp"] = max(float(val_eval["G_emp"]), 1.0)
            return {
                "V": v_matrix,
                "stats": stats,
                "search_eval": search_eval,
                "val_eval": val_eval,
                "accepted_steps": 1,
                "total_candidate_evals": 1,
                "trace": [{"phase": "stagewise"}],
            }

        def fake_joint_refinement(problem, v0, max_iter, basis_dim, radius_init_scale, radius_max_scale, radius_min_scale, solver_lr, generator=None):
            del max_iter, basis_dim, radius_init_scale, radius_max_scale, radius_min_scale, solver_lr, generator
            stats = problem.estimate_augmented_stats(v_matrix=v0, split_name="cov")
            search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=stats, v_matrix=v0)
            return {
                "V": v0,
                "stats": stats,
                "search_eval": search_eval,
                "accepted_steps": 1,
                "total_candidate_evals": 1,
                "trace": [{"phase": "joint"}],
            }

        regain_module._run_direct_stagewise_restart = fake_stagewise_restart
        regain_module.run_direct_gain_joint_refinement = fake_joint_refinement
        try:
            selection = run_method_sweep(
                problem=problem,
                method_name="Regain",
                k_values=[1],
                restarts=1,
                max_iter=2,
                basis_dim=2,
                seed=7,
                stagewise_restarts=2,
                stagewise_outer_loops=1,
                stagewise_inner_steps=1,
                stagewise_lr=0.05,
                joint_max_iter=1,
                radius_init_scale=0.1,
                radius_max_scale=0.5,
                radius_min_scale=1e-3,
                direct_gain_basis_dim=2,
            )
        finally:
            regain_module._run_direct_stagewise_restart = original_stagewise
            regain_module.run_direct_gain_joint_refinement = original_joint
        phases = {row["phase"] for row in selection["trace"]}
        self.assertEqual(selection["method"], "Regain")
        self.assertIn("joint", phases)

    def test_predictability_selection_keeps_stagewise_and_joint_names(self):
        bottom = np.full((24, 3), 7.0, dtype=np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        selection = run_method_sweep(
            problem=problem,
            method_name="PredictabilityRTR",
            k_values=[2],
            restarts=1,
            max_iter=2,
            basis_dim=2,
            seed=7,
            stagewise_restarts=2,
            stagewise_outer_loops=1,
            stagewise_inner_steps=1,
            stagewise_lr=0.05,
            joint_max_iter=0,
            radius_init_scale=0.1,
            radius_max_scale=0.5,
            radius_min_scale=1e-3,
        )
        phases = {row["phase"] for row in selection["trace"]}
        self.assertEqual(selection["method"], "Predictability-based auxiliary selection")
        self.assertIn("stagewise-select", phases)
        self.assertNotIn("joint", phases)

    def test_flap_uses_pca_components_and_clips_effective_rank(self):
        time_index = np.arange(24, dtype=np.float32)
        base = np.stack(
            [
                5.0 + np.sin(time_index / 3.0),
                7.0 + 0.5 * np.sin(time_index / 3.0 + 0.2),
                9.0 + np.cos(time_index / 4.0),
            ],
            axis=1,
        ).astype(np.float32)
        bottom = np.stack(
            [
                base[:, 0] + 0.1 * base[:, 2],
                0.8 * base[:, 0] + base[:, 1],
                base[:, 1] - 0.2 * base[:, 2],
            ],
            axis=1,
        ).astype(np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        selection = run_method_sweep(
            problem=problem,
            method_name="FLAP",
            k_values=[1, 5],
            restarts=1,
            max_iter=1,
            basis_dim=1,
            seed=7,
        )
        self.assertEqual(selection["method"], "FLAP")
        self.assertEqual(len(selection["per_k"]), 2)
        self.assertEqual(selection["per_k"][0]["k"], 1)
        self.assertEqual(selection["per_k"][0]["k_effective"], 1)
        self.assertLessEqual(selection["per_k"][1]["k_effective"], selection["per_k"][1]["k_cap"])
        self.assertLessEqual(selection["k_effective"], selection["k_cap"])
        self.assertIsNotNone(selection["U"])
        self.assertIsNotNone(selection["Phi"])
        self.assertEqual(selection["Phi"].shape[0], selection["k_effective"])
        self.assertEqual(selection["U"].shape[1], selection["k_effective"])
        self.assertTrue(np.isfinite(selection["test_eval"]["rmse"]["all"]))
        fixed_stats = problem.estimate_flap_projection_stats(phi_matrix=selection["Phi"], split_name="cov")
        projected = problem.evaluate_flap_projection(
            "test",
            fixed_stats=fixed_stats,
            phi_matrix=selection["Phi"],
            return_projected=True,
        )
        implied_components = torch.einsum("bhi,ki->bhk", projected["pred_all"], selection["Phi"])
        self.assertTrue(torch.allclose(projected["pred_comp"], implied_components, atol=1e-6, rtol=1e-6))

    def test_series_mean_rmse_matches_mean_of_per_series_rmse(self):
        pred = torch.tensor(
            [
                [0.0, 2.0, 4.0],
                [0.0, 4.0, 8.0],
            ],
            dtype=torch.float64,
        )
        target = torch.zeros_like(pred)
        metrics = compute_rmse_metrics(pred, target, n_upper=1)
        expected = np.mean(
            [
                np.sqrt(np.mean([0.0**2, 0.0**2])),
                np.sqrt(np.mean([2.0**2, 4.0**2])),
                np.sqrt(np.mean([4.0**2, 8.0**2])),
            ]
        )
        self.assertAlmostEqual(metrics["series_mean"], float(expected), places=8)
        self.assertAlmostEqual(metrics["mae_all"], float(torch.mean(torch.abs(pred)).item()), places=8)
        self.assertAlmostEqual(metrics["mse_all"], float(torch.mean(pred * pred).item()), places=8)

    def test_mase_metrics_use_per_series_training_scale(self):
        pred = torch.tensor(
            [
                [2.0, 5.0],
                [4.0, 7.0],
            ],
            dtype=torch.float64,
        )
        target = torch.ones_like(pred)
        metrics = compute_error_metrics(
            pred,
            target,
            n_upper=1,
            mase_scale=torch.tensor([1.0, 2.0], dtype=torch.float64),
        )
        self.assertAlmostEqual(metrics["mase_upper"], 2.0, places=8)
        self.assertAlmostEqual(metrics["mase_bottom"], 2.5, places=8)
        self.assertAlmostEqual(metrics["mase_all"], 2.25, places=8)

    def test_bottom_only_rmse_metrics_return_nan_for_missing_upper(self):
        pred = torch.tensor(
            [
                [1.0, 2.0],
                [3.0, 4.0],
            ],
            dtype=torch.float64,
        )
        target = torch.zeros_like(pred)
        metrics = compute_rmse_metrics(pred, target, n_upper=0)
        self.assertTrue(np.isnan(metrics["upper"]))
        self.assertAlmostEqual(metrics["bottom"], metrics["all"], places=8)
        self.assertAlmostEqual(metrics["mae_all"], float(torch.mean(torch.abs(pred)).item()), places=8)
        self.assertAlmostEqual(metrics["mse_all"], float(torch.mean(pred * pred).item()), places=8)

    def test_compute_error_metrics_supports_reported_subset(self):
        pred = torch.tensor(
            [
                [2.0, 10.0, 4.0],
                [4.0, 12.0, 8.0],
            ],
            dtype=torch.float64,
        )
        target = torch.tensor(
            [
                [1.0, 7.0, 1.0],
                [1.0, 8.0, 4.0],
            ],
            dtype=torch.float64,
        )
        metrics = compute_error_metrics(
            pred,
            target,
            n_upper=0,
            subset_indices=[0, 2],
            subset_label="reported_subset",
        )
        self.assertAlmostEqual(metrics["mae_reported_subset"], 2.75, places=8)
        self.assertAlmostEqual(metrics["mse_reported_subset"], 8.75, places=8)
        self.assertAlmostEqual(metrics["rmse_reported_subset"], float(np.sqrt(8.75)), places=8)
        self.assertEqual(metrics["reported_subset_count"], 2)

    def test_detailed_candidate_and_single_direction_diagnostics_have_expected_shapes(self):
        time_index = np.arange(24, dtype=np.float32)
        bottom = np.stack(
            [
                2.0 + np.sin(time_index / 3.0),
                4.0 + np.cos(time_index / 5.0),
                6.0 + 0.2 * np.sin(time_index / 7.0 + 0.5),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        n_test_origins = int(problem.splits["test"].origins.numel())
        torch.manual_seed(3)
        direction = torch.linalg.qr(torch.randn(problem.n_bottom, 1, dtype=problem.dtype), mode="reduced").Q
        detailed = problem.evaluate_candidate_detailed("test", v_matrix=direction)
        self.assertEqual(detailed["pred_all"].shape, (n_test_origins, 2, 4))
        self.assertEqual(detailed["per_origin_per_horizon_loss"].shape, (n_test_origins, 2))
        self.assertEqual(detailed["per_h_gain_emp"].shape, (2,))
        summary = problem.summarize_single_direction_diagnostics(problem.d_inv_half @ direction, eval_split="test", stats_split="cov")
        self.assertEqual(summary["predictability_loss"].shape, (2,))
        self.assertEqual(summary["K_term"].shape, (2,))
        self.assertEqual(summary["R_term"].shape, (2,))
        self.assertEqual(summary["analytic_gain_h"].shape, (2,))
        self.assertEqual(summary["empirical_gain_h"].shape, (2,))

    def test_invalid_method_tokens_raise_errors(self):
        bottom = np.full((24, 3), 7.0, dtype=np.float32)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
        for method_name in ["LegacyMethod", "SearchBaseline"]:
            with self.assertRaises(ValueError):
                run_method_sweep(
                    problem=problem,
                    method_name=method_name,
                    k_values=[1],
                    restarts=1,
                    max_iter=1,
                    basis_dim=1,
                    seed=7,
                )

    def test_mint_shrinkage_variant_evaluates(self):
        bottom = np.stack([
            np.linspace(1.0, 5.0, 28, dtype=np.float32),
            np.linspace(2.0, 3.0, 28, dtype=np.float32),
            np.sin(np.linspace(0.0, 2.0, 28)).astype(np.float32) + 4.0,
        ], axis=1)
        problem = self._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=12, split_search_len=6)
        stats = problem.estimate_natural_reconciliation_stats("shrinkage", split_name="cov")
        result = problem.evaluate_natural_reconciliation("test", fixed_stats=stats)
        self.assertEqual(stats["variant"], "shrinkage")
        self.assertTrue(np.isfinite(result["loss"]))
        self.assertEqual(len(stats["P"]), 2)
        full_stats = problem.estimate_natural_reconciliation_stats("full_cov", split_name="cov")
        self.assertTrue(torch.allclose(stats["W"][0], full_stats["W"][0]))
        pooled_stats = problem.estimate_natural_reconciliation_stats("shrinkage", split_name="cov", pool_horizons=True)
        pooled_residual = problem._natural_residuals_for_stats("cov", pool_horizons=True)
        self.assertTrue(torch.allclose(pooled_stats["W"][0], ledoit_wolf_cov(pooled_residual)))
        var_stats = problem.estimate_natural_reconciliation_stats("var", split_name="cov")
        self.assertTrue(torch.allclose(var_stats["W"][0], torch.diag(torch.diag(var_stats["W"][0]))))


class RegainInterfaceTest(unittest.TestCase):
    def test_explicit_mint_aliases_select_standard_mint_variants(self):
        args = SimpleNamespace(regain_compare_methods=["MinTOLS", "MinTVar", "MinTShrinkage"], out_dir=tempfile.mkdtemp(), device="cpu", seed=42)
        experiment = exp_regain_module.ExpRegain(args)
        methods = experiment._canonical_method_names()
        self.assertEqual(methods, ["MinT-OLS", "MinT-Var", "MinT-Shrinkage"])

    def test_build_regain_parser_accepts_new_flags(self):
        parser = build_regain_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "beijingmultisite",
                "--beijingmultisite_path",
                "data/BeijingMultisitePM25Daily.csv",
                "--regain_compare_methods",
                "RegainStagewise,Regain",
                "--regain_export_diagnostics",
                "true",
                "--regain_diag_random_probe_count",
                "17",
                "--regain_diag_export_repr_seed",
                "44",
            ]
        )
        self.assertEqual(args.dataset, "beijingmultisite")
        self.assertEqual(args.beijingmultisite_path, "data/BeijingMultisitePM25Daily.csv")
        self.assertEqual(args.regain_compare_methods, "RegainStagewise,Regain")
        self.assertTrue(args.regain_export_diagnostics)
        self.assertEqual(args.regain_diag_random_probe_count, 17)
        self.assertEqual(args.regain_diag_export_repr_seed, 44)

        synthetic_args = parser.parse_args(
            [
                "--dataset",
                "synthetic_aux",
                "--predictor",
                "SyntheticOracle",
                "--synthetic_aux_scenario",
                "null",
                "--synthetic_aux_signal_strength",
                "0.5",
            ]
        )
        self.assertEqual(synthetic_args.predictor, "SyntheticOracle")
        self.assertEqual(synthetic_args.synthetic_aux_scenario, "null")
        self.assertEqual(synthetic_args.synthetic_aux_n_distractor_aux, 2)
        self.assertAlmostEqual(synthetic_args.synthetic_aux_signal_strength, 0.5)

    def test_synthetic_aux_gain_surface_metadata(self):
        args = SimpleNamespace(
            synthetic_aux_total_steps=96,
            synthetic_aux_n_bottom=8,
            synthetic_aux_n_true_aux=2,
            synthetic_aux_n_distractor_aux=2,
            synthetic_aux_scenario="gain_surface",
            synthetic_aux_signal_strength=1.0,
            synthetic_aux_ar_phi=0.65,
        )
        series, s_matrix, meta = load_dataset(args, "synthetic_aux")
        self.assertEqual(series.shape, (96, 8))
        self.assertTrue(np.allclose(s_matrix, np.eye(8, dtype=np.float32)))
        self.assertEqual(meta["synthetic_aux_truth_source"], "frozen_oracle_gain_surface")
        self.assertEqual(meta["synthetic_aux_role_labels"][:4], ["true_gain_1", "true_gain_2", "predictability_distractor", "pca_distractor"])
        gains = np.asarray(meta["synthetic_aux_oracle_true_gain_diag"], dtype=np.float64)
        self.assertGreater(gains[0], gains[3])
        self.assertGreater(gains[1], gains[3])
        self.assertLess(gains[2], gains[3])
        self.assertGreater(meta["synthetic_aux_series_variance_diag"][3], meta["synthetic_aux_series_variance_diag"][0])

    def test_synthetic_oracle_forecaster_matches_planted_residuals(self):
        args = SimpleNamespace(
            synthetic_aux_total_steps=80,
            synthetic_aux_n_bottom=6,
            synthetic_aux_n_true_aux=2,
            synthetic_aux_n_distractor_aux=2,
            synthetic_aux_scenario="gain_surface",
            synthetic_aux_signal_strength=1.0,
            synthetic_aux_ar_phi=0.65,
        )
        series, _, meta = load_dataset(args, "synthetic_aux")
        forecaster = exp_regain_module.SyntheticAuxOracleForecaster(series, meta, pred_len=1, device="cpu")
        context_indices = torch.as_tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
        target_indices = context_indices[:, -1:] + 1

        natural_pred = forecaster.forecast(torch.as_tensor(series, dtype=torch.float64), context_indices)
        natural_error = torch.as_tensor(meta["synthetic_aux_oracle_natural_error"], dtype=torch.float64)[target_indices]
        target_bottom = torch.as_tensor(series, dtype=torch.float64)[target_indices]
        self.assertTrue(torch.allclose(target_bottom - natural_pred, natural_error, atol=1e-8, rtol=1e-6))

        true_u = torch.as_tensor(meta["synthetic_aux_true_directions"][:, :1], dtype=torch.float64)
        aux_series = torch.as_tensor(series, dtype=torch.float64) @ true_u
        aux_pred = forecaster.forecast(aux_series, context_indices)
        aux_error = torch.as_tensor(meta["synthetic_aux_oracle_aux_error_driver"], dtype=torch.float64)[target_indices] @ true_u
        self.assertTrue(torch.allclose(target_bottom @ true_u - aux_pred, aux_error, atol=1e-5, rtol=1e-5))

    def test_base_forecast_selection_uses_observed_hierarchy_labels(self):
        class DummyForecaster:
            def __init__(self, experiment, predictor_name, mode="joint", foundation_series_mode=None):
                del experiment, predictor_name, foundation_series_mode
                self.mode = mode
                self.used_math_sdpa = False

            def preflight(self, n_series, seq_len):
                del n_series, seq_len

            def supports_joint_interaction(self, n_series):
                del n_series
                return self.mode == "joint"

            def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
                del allow_grad, create_graph
                series_matrix = torch.as_tensor(series_matrix, dtype=torch.float32)
                context_indices = torch.as_tensor(context_indices, dtype=torch.long)
                context = series_matrix[context_indices]
                return context[:, -1:, :].repeat(1, 2, 1)

        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            chronos2_series_mode="grouped",
        )
        experiment = exp_regain_module.ExpRegain(args)
        bottom = np.stack(
            [
                np.linspace(1.0, 4.0, 24, dtype=np.float32),
                np.linspace(2.0, 5.0, 24, dtype=np.float32),
                np.linspace(3.0, 6.0, 24, dtype=np.float32),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(
            bottom=bottom,
            pred_len=2,
            seq_len=4,
            split_cov_len=10,
            split_search_len=6,
        )
        original_forecaster = exp_regain_module.FrozenPredictorForecaster
        exp_regain_module.FrozenPredictorForecaster = DummyForecaster
        try:
            bundle = SimpleNamespace(meta={"has_observed_upper": True})
            selections = experiment._collect_base_forecast_selections(bundle, problem, DummyForecaster(experiment, "Chronos2"))
        finally:
            exp_regain_module.FrozenPredictorForecaster = original_forecaster
        self.assertEqual(
            set(selections),
            {
                "Base forecast (univariate bottom->all)",
                "Base forecast (multivariate bottom->all)",
            },
        )

    def test_base_forecast_selection_uses_all_series_labels_for_proxy_hierarchy(self):
        class DummyForecaster:
            def __init__(self, experiment, predictor_name, mode="joint", foundation_series_mode=None):
                del experiment, predictor_name, foundation_series_mode
                self.mode = mode
                self.used_math_sdpa = False

            def preflight(self, n_series, seq_len):
                del n_series, seq_len

            def supports_joint_interaction(self, n_series):
                del n_series
                return self.mode == "joint"

            def supports_multivariate_all_output(self, n_series):
                del n_series
                return self.mode == "joint"

            def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
                del allow_grad, create_graph
                series_matrix = torch.as_tensor(series_matrix, dtype=torch.float32)
                context_indices = torch.as_tensor(context_indices, dtype=torch.long)
                context = series_matrix[context_indices]
                return context[:, -1:, :].repeat(1, 2, 1)

        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            chronos2_series_mode="grouped",
        )
        experiment = exp_regain_module.ExpRegain(args)
        bottom = np.stack(
            [
                np.linspace(1.0, 4.0, 24, dtype=np.float32),
                np.linspace(2.0, 5.0, 24, dtype=np.float32),
                np.linspace(3.0, 6.0, 24, dtype=np.float32),
            ],
            axis=1,
        ).astype(np.float32)
        problem = RegainNumericsTest._make_problem(
            bottom=bottom,
            pred_len=2,
            seq_len=4,
            split_cov_len=10,
            split_search_len=6,
        )
        original_forecaster = exp_regain_module.FrozenPredictorForecaster
        exp_regain_module.FrozenPredictorForecaster = DummyForecaster
        try:
            bundle = SimpleNamespace(meta={"has_observed_upper": False})
            selections = experiment._collect_base_forecast_selections(bundle, problem, DummyForecaster(experiment, "Chronos2"))
        finally:
            exp_regain_module.FrozenPredictorForecaster = original_forecaster
        self.assertEqual(
            set(selections),
            {
                "Base forecast (univariate all-series)",
                "Base forecast (multivariate all-series)",
            },
        )

    def test_problem_split_bounds_follow_dataset_boundaries(self):
        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            regain_split_cov_len=6,
            regain_split_search_len=5,
        )
        experiment = exp_regain_module.ExpRegain(args)
        bundle = SimpleNamespace(
            train=np.zeros((20, 3), dtype=np.float32),
            val=np.zeros((6, 3), dtype=np.float32),
            test=np.zeros((8, 3), dtype=np.float32),
        )
        bounds = experiment._build_problem_split_bounds(bundle, total_steps=34)
        self.assertEqual(bounds["cov"], (0, 6))
        self.assertEqual(bounds["search"], (6, 20))
        self.assertEqual(bounds["val"], (20, 26))
        self.assertEqual(bounds["test"], (26, 34))

    def test_problem_split_bounds_default_to_train_ratio_partition(self):
        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            dataset="tourism",
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            regain_split_cov_len=108,
            regain_split_search_len=60,
        )
        experiment = exp_regain_module.ExpRegain(args)
        bundle = SimpleNamespace(
            train=np.zeros((200, 3), dtype=np.float32),
            val=np.zeros((60, 3), dtype=np.float32),
            test=np.zeros((80, 3), dtype=np.float32),
        )
        bounds = experiment._build_problem_split_bounds(bundle, total_steps=340)
        self.assertEqual(bounds["cov"], (0, 129))
        self.assertEqual(bounds["search"], (129, 200))
        self.assertEqual(bounds["val"], (200, 260))
        self.assertEqual(bounds["test"], (260, 340))

    def test_problem_split_bounds_beijingmultisite_defaults_to_safer_train_ratio_partition(self):
        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            dataset="beijingmultisite",
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            regain_split_cov_len=108,
            regain_split_search_len=60,
        )
        experiment = exp_regain_module.ExpRegain(args)
        bundle = SimpleNamespace(
            train=np.zeros((6528, 3), dtype=np.float32),
            val=np.zeros((932, 3), dtype=np.float32),
            test=np.zeros((1866, 3), dtype=np.float32),
        )
        bounds = experiment._build_problem_split_bounds(bundle, total_steps=9326)
        self.assertEqual(bounds["cov"], (0, 5092))
        self.assertEqual(bounds["search"], (5092, 6528))
        self.assertEqual(bounds["val"], (6528, 7460))
        self.assertEqual(bounds["test"], (7460, 9326))

    def test_problem_split_bounds_nn5_daily_uses_nonhierarchical_partition(self):
        args = SimpleNamespace(
            out_dir=tempfile.mkdtemp(),
            device="cpu",
            seed=7,
            dataset="nn5_daily",
            predictor="Chronos2",
            seq_len=4,
            pred_len=2,
            batch_size=8,
            regain_split_cov_len=108,
            regain_split_search_len=60,
        )
        experiment = exp_regain_module.ExpRegain(args)
        bundle = SimpleNamespace(
            train=np.zeros((553, 3), dtype=np.float32),
            val=np.zeros((79, 3), dtype=np.float32),
            test=np.zeros((159, 3), dtype=np.float32),
        )
        bounds = experiment._build_problem_split_bounds(bundle, total_steps=791)
        self.assertEqual(bounds["cov"], (0, 431))
        self.assertEqual(bounds["search"], (431, 553))
        self.assertEqual(bounds["val"], (553, 632))
        self.assertEqual(bounds["test"], (632, 791))

    def test_summary_row_exports_reported_channel_metrics_per_column(self):
        eval_stub = {
            "G_emp": 1.25,
            "rmse": {
                "bottom": 2.0,
                "upper": float("nan"),
                "all": 2.0,
                "series_mean": 1.5,
                "mae_all": 0.9,
                "mse_all": 4.0,
                "mae_reported_subset": 0.7,
                "mse_reported_subset": 3.5,
                "rmse_reported_subset": np.sqrt(3.5),
                "rmse_reported_subset_series_mean": 1.2,
                "mase_bottom": 0.4,
                "mase_upper": float("nan"),
                "mase_all": 0.4,
                "reported_subset_count": 2,
                "per_series_mae": np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
                "per_series_mse": np.asarray([1.0, 2.0, 3.0], dtype=np.float64),
                "per_series_rmse": np.asarray([1.0, np.sqrt(2.0), np.sqrt(3.0)], dtype=np.float64),
            },
        }
        row = exp_regain_module.ExpRegain._summary_row(
            method="demo",
            k_value=0,
            selected_on="baseline",
            eval_search=eval_stub,
            eval_val=eval_stub,
            eval_test=eval_stub,
            accepted_steps=0,
            total_candidate_evals=0,
            runtime_s=0.0,
            has_observed_upper=False,
            reported_subset_label="reported_subset",
            reported_channel_names=["Station A", "Station C"],
            reported_channel_indices=[0, 2],
        )
        self.assertAlmostEqual(row["test_mae_station_a"], 0.1, places=8)
        self.assertAlmostEqual(row["test_mse_station_a"], 1.0, places=8)
        self.assertAlmostEqual(row["test_mase_bottom"], 0.4, places=8)
        self.assertAlmostEqual(row["test_mase_all"], 0.4, places=8)
        self.assertAlmostEqual(row["test_rmse_station_a"], 1.0, places=8)
        self.assertAlmostEqual(row["test_mae_station_c"], 0.3, places=8)
        self.assertAlmostEqual(row["test_mse_station_c"], 3.0, places=8)
        self.assertAlmostEqual(row["test_rmse_station_c"], float(np.sqrt(3.0)), places=8)

    def test_export_diagnostics_writes_prefix_candidate_and_panel_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            bts_path = Path(tmp_dir) / "bts_tourism.csv"
            s_path = Path(tmp_dir) / "S_tourism.csv"
            pd.DataFrame(
                {
                    "Time": ["t0", "t1"],
                    "AAA": [1.0, 2.0],
                    "AAB": [2.0, 3.0],
                    "AAC": [3.0, 4.0],
                }
            ).to_csv(bts_path, index=False)
            pd.DataFrame(
                [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                columns=["V1", "V2", "V3"],
            ).to_csv(s_path)

            args = SimpleNamespace(
                out_dir=tmp_dir,
                device="cpu",
                seed=42,
                predictor="Chronos2",
                seq_len=4,
                pred_len=2,
                batch_size=8,
                chronos2_series_mode="grouped",
                regain_export_diagnostics=True,
                regain_diag_random_probe_count=2,
                regain_diag_export_repr_seed=42,
                regain_k_values=[1, 2],
                bts_tour_path=str(bts_path),
                S_tour_path=str(s_path),
            )
            experiment = exp_regain_module.ExpRegain(args)

            bottom = np.stack(
                [
                    np.linspace(1.0, 4.0, 24, dtype=np.float32),
                    np.linspace(2.0, 5.0, 24, dtype=np.float32),
                    np.linspace(3.0, 6.0, 24, dtype=np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            problem = RegainNumericsTest._make_problem(bottom=bottom, pred_len=2, seq_len=4, split_cov_len=10, split_search_len=6)
            n_test_origins = int(problem.splits["test"].origins.numel())
            bundle = SimpleNamespace(meta={"n": 3, "n_upper": 1}, S0=problem.S.detach().cpu().numpy().astype(np.float32))

            def make_selection(v_matrix):
                u_matrix = problem.d_inv_half @ v_matrix
                stats = problem.estimate_augmented_stats(v_matrix=v_matrix, split_name="cov")
                return {
                    "k": int(v_matrix.shape[1]),
                    "k_effective": int(v_matrix.shape[1]),
                    "U": u_matrix,
                    "V": v_matrix,
                    "search_eval": problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=stats, u_matrix=u_matrix),
                    "val_eval": problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=stats, u_matrix=u_matrix),
                    "test_eval": problem.evaluate_candidate_with_fixed_stats("test", fixed_stats=stats, u_matrix=u_matrix),
                }

            torch.manual_seed(5)
            regain_v = torch.linalg.qr(torch.randn(problem.n_bottom, 1, dtype=problem.dtype), mode="reduced").Q
            torch.manual_seed(6)
            pred_v = torch.linalg.qr(torch.randn(problem.n_bottom, 1, dtype=problem.dtype), mode="reduced").Q
            selected_models = {
                "Predictability-based auxiliary selection": make_selection(pred_v),
                "Regain": make_selection(regain_v),
            }

            experiment._export_diagnostics("tourism", bundle, problem, selected_models)

            prefix_path = Path(tmp_dir) / "regain_prefix_diagnostics_tourism.csv"
            candidate_path = Path(tmp_dir) / "regain_candidate_diagnostics_tourism.csv"
            panel_path = Path(tmp_dir) / "regain_panel_diagnostics_tourism.npz"
            self.assertTrue(prefix_path.exists())
            self.assertTrue(candidate_path.exists())
            self.assertTrue(panel_path.exists())

            prefix_df = pd.read_csv(prefix_path)
            candidate_df = pd.read_csv(candidate_path)
            self.assertIn("Regain", set(prefix_df["method"]))
            self.assertIn("Predictability-based auxiliary selection", set(prefix_df["method"]))
            regain_last = prefix_df[prefix_df["method"] == "Regain"].sort_values("prefix_j").iloc[-1]
            self.assertAlmostEqual(regain_last["test_gain"], float(selected_models["Regain"]["test_eval"]["G_emp"]), places=6)
            self.assertTrue({"random_probe", "predictability_selected", "regain_selected"}.issubset(set(candidate_df["source"])))

            with np.load(panel_path, allow_pickle=True) as panel:
                self.assertEqual(panel["regain_test_per_origin_per_horizon_loss"].shape, (n_test_origins, 2))
                self.assertEqual(panel["regain_test_per_origin_per_node_improvement"].shape, (n_test_origins, 4))
                self.assertEqual(
                    panel["predictability_based_auxiliary_selection_test_per_origin_per_horizon_loss"].shape,
                    (n_test_origins, 2),
                )

    def test_extract_regain_u_supports_legacy_direct_gain_key(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "legacy_selected.npz"
            np.savez_compressed(npz_path, direct_gain_rtr_U=np.asarray([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32))
            u_matrix = _extract_regain_u(npz_path)
            self.assertEqual(u_matrix.shape, (2, 2))
            self.assertAlmostEqual(float(u_matrix[0, 1]), -2.0, places=6)


class ChronosSourceResolutionTest(unittest.TestCase):
    def test_beijingmultisite_load_uses_identity_hierarchy_and_fills_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            beijingmultisite_path = Path(tmp_dir) / "BeijingMultisitePM25Daily.csv"
            pd.DataFrame(
                {
                    "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                    "Aotizhongxin": [1.0, np.nan, 3.0],
                    "Changping": [4.0, 5.0, 6.0],
                    "Dingling": [7.0, 8.0, 9.0],
                    "Dongsi": [10.0, 11.0, 12.0],
                    "Guanyuan": [13.0, 14.0, 15.0],
                    "Gucheng": [16.0, 17.0, 18.0],
                    "Huairou": [19.0, 20.0, 21.0],
                    "Nongzhanguan": [22.0, 23.0, 24.0],
                    "Shunyi": [25.0, 26.0, 27.0],
                    "Tiantan": [28.0, 29.0, 30.0],
                    "Wanliu": [31.0, 32.0, 33.0],
                    "Wanshouxigong": [34.0, 35.0, 36.0],
                }
            ).to_csv(beijingmultisite_path, index=False)

            args = SimpleNamespace(beijingmultisite_path=str(beijingmultisite_path), seed=42)
            series, s_matrix, meta = load_dataset(args, "beijingmultisite")

            self.assertEqual(series.shape, (3, 12))
            self.assertTrue(np.all(np.isfinite(series)))
            self.assertTrue(np.allclose(s_matrix, np.eye(12, dtype=np.float32)))
            self.assertEqual(meta["n"], 12)
            self.assertEqual(meta["N"], 12)
            self.assertEqual(meta["n_upper"], 0)
            self.assertFalse(meta["has_observed_upper"])
            self.assertEqual(meta["hierarchy_source"], "identity")
            self.assertEqual(meta["channel_names"], BEIJINGMULTISITE_STATIONS)
            self.assertEqual(meta["beijingmultisite_stations"], BEIJINGMULTISITE_STATIONS)
            self.assertAlmostEqual(float(series[1, 0]), 1.0, places=8)

    def test_nn5_daily_load_uses_identity_hierarchy_and_fills_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            nn5_daily_path = Path(tmp_dir) / "nn5_daily_dataset_wide.csv"
            pd.DataFrame(
                {
                    "timestamp": ["1996-03-18", "1996-03-19", "1996-03-20"],
                    "T1": [1.0, np.nan, 3.0],
                    "T2": [4.0, 5.0, 6.0],
                    "T3": [7.0, 8.0, 9.0],
                }
            ).to_csv(nn5_daily_path, index=False)

            args = SimpleNamespace(nn5_daily_path=str(nn5_daily_path), seed=42)
            series, s_matrix, meta = load_dataset(args, "nn5_daily")

            self.assertEqual(series.shape, (3, 3))
            self.assertTrue(np.all(np.isfinite(series)))
            self.assertTrue(np.allclose(s_matrix, np.eye(3, dtype=np.float32)))
            self.assertEqual(meta["n"], 3)
            self.assertEqual(meta["N"], 3)
            self.assertEqual(meta["n_upper"], 0)
            self.assertFalse(meta["has_observed_upper"])
            self.assertEqual(meta["hierarchy_source"], "identity")
            self.assertEqual(meta["channel_names"], ["T1", "T2", "T3"])
            self.assertEqual(meta["nn5_daily_channels"], ["T1", "T2", "T3"])
            self.assertAlmostEqual(float(series[1, 0]), 1.0, places=8)

    def test_prepare_beijingmultisite_pm25_daily_aggregates_expected_wide_table(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_dir = Path(tmp_dir) / "raw"
            output_path = Path(tmp_dir) / "BeijingMultisitePM25Daily.csv"
            input_dir.mkdir(parents=True, exist_ok=True)

            for station_idx, station_name in enumerate(BEIJINGMULTISITE_STATIONS):
                base_value = float(station_idx + 1)
                pd.DataFrame(
                    {
                        "year": [2024, 2024, 2024, 2024],
                        "month": [1, 1, 1, 1],
                        "day": [1, 1, 2, 2],
                        "hour": [0, 12, 0, 12],
                        "PM2.5": [base_value, base_value + 2.0, base_value + 10.0, base_value + 14.0],
                        "station": [station_name] * 4,
                    }
                ).to_csv(input_dir / f"PRSA_Data_{station_name}_20130301-20170228.csv", index=False)

            result = prepare_beijingmultisite_pm25_daily(input_dir=input_dir, output_path=output_path)
            prepared = pd.read_csv(output_path)

            self.assertEqual(result["output_path"], str(output_path))
            self.assertEqual(result["n_days"], 2)
            self.assertEqual(list(prepared.columns), ["date", *BEIJINGMULTISITE_STATIONS])
            self.assertEqual(list(prepared["date"]), ["2024-01-01", "2024-01-02"])
            self.assertAlmostEqual(float(prepared.loc[0, "Aotizhongxin"]), 2.0, places=8)
            self.assertAlmostEqual(float(prepared.loc[1, "Wanshouxigong"]), 24.0, places=8)
            self.assertTrue(all(count == 0 for count in result["missing_counts"].values()))

    def test_prepare_beijingmultisite_pm25_daily_rejects_missing_station_set(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_dir = Path(tmp_dir) / "raw"
            output_path = Path(tmp_dir) / "BeijingMultisitePM25Daily.csv"
            input_dir.mkdir(parents=True, exist_ok=True)

            for station_name in BEIJINGMULTISITE_STATIONS[:2]:
                pd.DataFrame(
                    {
                        "year": [2024],
                        "month": [1],
                        "day": [1],
                        "hour": [0],
                        "PM2.5": [1.0],
                        "station": [station_name],
                    }
                ).to_csv(input_dir / f"PRSA_Data_{station_name}_20130301-20170228.csv", index=False)

            with self.assertRaisesRegex(ValueError, "12 expected stations"):
                prepare_beijingmultisite_pm25_daily(input_dir=input_dir, output_path=output_path)

    def test_prepare_beijingmultisite_pm25_daily_rejects_missing_pm25_column(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_dir = Path(tmp_dir) / "raw"
            output_path = Path(tmp_dir) / "BeijingMultisitePM25Daily.csv"
            input_dir.mkdir(parents=True, exist_ok=True)

            pd.DataFrame(
                {
                    "year": [2024],
                    "month": [1],
                    "day": [1],
                    "hour": [0],
                    "PM10": [1.0],
                    "station": [BEIJINGMULTISITE_STATIONS[0]],
                }
            ).to_csv(input_dir / "PRSA_Data_Aotizhongxin_20130301-20170228.csv", index=False)

            with self.assertRaises(ValueError):
                prepare_beijingmultisite_pm25_daily(input_dir=input_dir, output_path=output_path)

    def test_invalid_local_pointer_falls_back_to_remote(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_dir = Path(tmp_dir) / "amazon-chronos-2"
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "config.json").write_text("{}", encoding="utf-8")
            (local_dir / "model.safetensors").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:1234\n"
                "size 123456\n",
                encoding="utf-8",
            )

            previous_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                resolved_model_id, local_only, requested = _resolve_chronos2_source("amazon/chronos-2", False)
                self.assertEqual(resolved_model_id, "amazon/chronos-2")
                self.assertFalse(local_only)
                self.assertEqual(requested, "")

                with self.assertRaises(FileNotFoundError):
                    _resolve_chronos2_source("amazon/chronos-2", True)
            finally:
                os.chdir(previous_cwd)

    def test_chronos2_math_sdpa_supports_second_order_when_local_checkpoint_exists(self):
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except Exception:
            self.skipTest("torch.nn.attention.sdpa_kernel is unavailable.")

        resolved_model_id, local_only, _ = _resolve_chronos2_source("amazon/chronos-2", False)
        if not local_only:
            self.skipTest("No local Chronos2 checkpoint available.")

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = Chronos2Predictor(
            seq_len=16,
            pred_len=4,
            n_series=2,
            model_id=resolved_model_id,
            torch_dtype="float32",
            local_files_only=True,
            series_mode="grouped",
        ).to(device)
        x = torch.randn(1, 16, 2, device=device, requires_grad=True)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            y = model(x)
            first_grad = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
            vector = torch.randn_like(first_grad)
            hvp = torch.autograd.grad((first_grad * vector).sum(), x, retain_graph=False)[0]
        self.assertTrue(torch.isfinite(hvp).all().item())


if __name__ == "__main__":
    unittest.main()
