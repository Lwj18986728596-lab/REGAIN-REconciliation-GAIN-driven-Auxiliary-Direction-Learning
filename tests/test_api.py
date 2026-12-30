"""Tests of the installed API with an offline differentiable forecaster."""

import unittest

import torch

from regain import RegainProblem, RegainResult, fit_regain


def forecast(windows):
    return windows[:, -1:, :].tanh().expand(-1, 2, -1)


class RegainAPITest(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(70, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        self.s = torch.cat([torch.ones(1, 3), torch.eye(3)]).double()
        self.options = dict(
            seq_len=6, pred_len=2, split_ends=(30, 45, 57), seed=7,
            k_values=(1, 2), stagewise_restarts=2, stagewise_outer_loops=1,
            stagewise_inner_steps=2, basis_dim=2, joint_max_iter=1,
        )

    def test_predictions_reproduce_holdout_error(self):
        for jr in (False, True):
            with self.subTest(joint_refinement=jr):
                result = fit_regain(self.x, forecast, s_matrix=self.s, joint_refinement=jr, **self.options)
                self.assertIsInstance(result, RegainResult)
                self.assertEqual(result.directions.shape, (3, result.k_effective))
                self.assertLessEqual(result.k_effective, result.k_cap)
                self.assertGreater(result.k_effective, 0)
                predictions = torch.stack([result.predict(self.x[:i]) for i in range(58, 69)])
                targets = torch.stack([self.x[i:i+2] @ self.s.T for i in range(58, 69)])
                self.assertTrue(torch.allclose(predictions[..., 0], predictions[..., 1:].sum(-1)))
                self.assertAlmostEqual((predictions - targets).square().mean().item(),
                                       result.test_metrics["mse_all"], places=8)

    def test_test_observations_do_not_select_directions(self):
        result = fit_regain(self.x, forecast, s_matrix=self.s, **self.options)
        changed = self.x.clone()
        changed[57:] += 50
        second = fit_regain(changed, forecast, s_matrix=self.s, **self.options)
        torch.testing.assert_close(result.directions, second.directions)
        self.assertAlmostEqual(result.validation_gain, second.validation_gain)
        self.assertNotAlmostEqual(result.test_metrics["mse_all"], second.test_metrics["mse_all"])

    def test_predictions_match_detailed_gls_for_hierarchy_with_and_without_auxiliaries(self):
        class Oracle:
            def forecast(self, x, indices, **kwargs):
                return forecast(x[indices])

        reference = RegainProblem(
            self.x, self.s, 1, 6, 2, Oracle(),
            split_bounds=dict(cov=(0, 30), search=(30, 45), val=(45, 57), test=(57, 70)),
        )
        reference.precompute()
        for cap in (0, 2):
            with self.subTest(cap=cap):
                opts = self.options | {"k_values": (cap,), "joint_refinement": True}
                fit = fit_regain(self.x, forecast, s_matrix=self.s, **opts)
                self.assertEqual(fit.k_effective > 0, cap > 0)
                u = fit.directions
                detailed = reference.evaluate_candidate_detailed("test", u_matrix=u)
                predictions = torch.stack([fit.predict(self.x[:i]) for i in range(58, 69)])
                torch.testing.assert_close(predictions, detailed["pred_all"], rtol=1e-10, atol=1e-10)
                if cap:
                    stats = reference.estimate_augmented_stats(u_matrix=u)
                else:
                    self.assertEqual(fit.test_gain, 0.0)
                    stats = reference.estimate_natural_reconciliation_stats("shrinkage", pool_horizons=True)
                h = torch.cat([self.s, u.T])
                weighted = torch.linalg.solve(stats["W"][0], h)
                precision = h.T @ weighted
                ridge = (1e-6 * precision.trace() / 3) * torch.eye(3, dtype=self.x.dtype)
                expected = torch.linalg.solve(precision + ridge, weighted.T)
                torch.testing.assert_close(fit._projection, expected.expand(2, -1, -1),
                                           rtol=1e-10, atol=1e-10)

    def test_zero_accepted_directions_and_identity_hierarchy(self):
        x = torch.ones_like(self.x)
        result = fit_regain(x, lambda w: w[:, -1:, :].expand(-1, 2, -1), **self.options)
        self.assertEqual(result.k_effective, 0)
        torch.testing.assert_close(result.predict(x), x[-2:])
        self.assertEqual(result.test_gain, 0.0)

    def test_reject_invalid_inputs(self):
        for overrides in (dict(split_ends=(12, 12, 50)), dict(s_matrix=self.s.T),
                          dict(k_values=(4,)), dict(q_matrix=-torch.eye(3))):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                fit_regain(self.x, forecast, **(self.options | overrides))
        with self.assertRaisesRegex(ValueError, "shape"):
            fit_regain(self.x, lambda w: w[:, 0], **self.options)
        with self.assertRaisesRegex(ValueError, "gradients"):
            fit_regain(self.x, lambda w: forecast(w).detach(), **self.options)
