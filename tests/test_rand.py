"""Regression tests for the original RAND search and independent draws."""

import unittest
from collections import Counter

import torch

from regain.baselines import run_random_sweep
from regain.formulation import _random_orthogonal_direction, run_method_sweep
from regain.geometry import random_stiefel, warm_start_stiefel


class TinyProblem:
    device = "cpu"
    dtype = torch.float64
    n_bottom = 4
    d_inv_half = torch.eye(4, dtype=dtype)

    def __init__(self):
        self.calls = Counter()
        self.draws = []

    def estimate_augmented_stats(self, v_matrix, split_name):
        assert split_name == "cov"
        self.draws.append(v_matrix.clone())
        return {}

    def evaluate_candidate_with_fixed_stats(self, split_name, fixed_stats, v_matrix):
        self.calls[split_name] += 1
        # Make the validation and test rankings disagree.
        sign = -1 if split_name == "test" else 1
        return {"G_emp": sign * (v_matrix.size(1) + float(v_matrix[0, 0]) / 4)}


class RandTest(unittest.TestCase):
    def test_original_protocol_uses_previous_search_winner(self):
        p = TinyProblem()
        result = run_method_sweep(p, "RandomU", [1, 2, 4], 3, 0, 0, seed=41)
        self.assertEqual([r["init"] for r in result["trace"]],
                         ["random"] * 3 + ["warm", "random", "random"] * 2)
        self.assertEqual(p.calls, {"search": 9, "val": 3, "test": 3})
        self.assertEqual(result["k"], 4)
        for i, k in enumerate([1, 2, 4]):
            rows = result["trace"][3*i:3*i+3]
            self.assertEqual(sum(r["selected_restart"] for r in rows), 1)
            self.assertTrue(max(rows, key=lambda r: r["search_gain"])["selected_restart"])
            self.assertEqual([r["draw_seed"] for r in rows], [41 + 1000*k + j for j in range(3)])
            if i:
                previous = result["per_k"][i-1]["V"]
                torch.testing.assert_close(p.draws[3*i][:, :previous.shape[1]], previous)
                self.assertEqual(rows[0]["parent_k"], previous.shape[1])

    def test_independent_is_invariant_to_budget_list(self):
        p, q = TinyProblem(), TinyProblem()
        a = run_random_sweep(p, [2], 3, seed=41, initialization="independent")
        b = run_random_sweep(q, [1, 2, 4], 3, seed=41, initialization="independent")
        for single, swept in zip(p.draws, q.draws[3:6], strict=True):
            torch.testing.assert_close(single, swept, atol=0, rtol=0)
        torch.testing.assert_close(a["V"], b["per_k"][1]["V"])
        self.assertTrue(all(r["init"] == "random" for r in b["trace"]))

    def test_no_infinite_retry_beyond_dimension(self):
        p = TinyProblem()
        full = torch.eye(p.n_bottom, dtype=p.dtype)
        with self.assertRaises(ValueError):
            warm_start_stiefel(full, 5)
        with self.assertRaises(ValueError):
            random_stiefel(4, 5, "cpu", p.dtype)
        with self.assertRaises(ValueError):
            _random_orthogonal_direction(full, 4, "cpu", p.dtype)
        with self.assertRaises(ValueError):
            run_random_sweep(p, [4, 5], 3)
        self.assertEqual(p.draws, [])
