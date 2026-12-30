"""RAND and principal-component (FLAP) auxiliary direction baselines."""

import time

import torch

from .geometry import qr_retr, random_stiefel, warm_start_stiefel


def run_random_u(problem, v0):
    fixed_stats = problem.estimate_augmented_stats(v_matrix=v0, split_name="cov")
    search_eval = problem.evaluate_candidate_with_fixed_stats(
        "search",
        fixed_stats=fixed_stats,
        v_matrix=v0,
    )
    return {
        "V": v0.clone(),
        "stats": fixed_stats,
        "search_eval": search_eval,
        "accepted_steps": 0,
        "total_candidate_evals": 1,
        "trace": [],
    }


def run_flap_sweep(problem, k_values, pca_split="cov"):
    requested_k = [int(value) for value in k_values]
    method_start = time.perf_counter()
    per_k_records = []

    if requested_k:
        flap_basis = problem.build_flap_basis(max(requested_k), split_name=pca_split)
        max_effective = int(flap_basis["k"])
        full_u = flap_basis["U"]
        full_phi = flap_basis["Phi"]
    else:
        max_effective = 0
        full_u = None
        full_phi = None

    for k_cap in requested_k:
        budget_start = time.perf_counter()
        k_effective = min(int(max(0, k_cap)), max_effective)
        if k_effective <= 0 or full_u is None or full_phi is None:
            u_matrix = None
            phi_matrix = None
            search_eval = problem.baseline["search"]
            val_eval = problem.baseline["val"]
            test_eval = problem.baseline["test"]
            total_candidate_evals = 0
        else:
            u_matrix = full_u[:, :k_effective].detach().clone()
            phi_matrix = full_phi[:k_effective, :].detach().clone()
            # Appendix B.3 maps the PCA span back through S, then normalizes
            # it in the same whitened geometry as all other auxiliary methods.
            whitened = torch.linalg.solve(problem.d_inv_half, u_matrix)
            v_matrix = qr_retr(whitened, torch.zeros_like(whitened))
            u_matrix = problem.d_inv_half @ v_matrix
            fixed_stats = problem.estimate_augmented_stats(u_matrix=u_matrix, split_name="cov")
            search_eval, val_eval, test_eval = (
                problem.evaluate_candidate_with_fixed_stats(split, fixed_stats=fixed_stats, u_matrix=u_matrix)
                for split in ("search", "val", "test")
            )
            total_candidate_evals = 3

        per_k_records.append(
            {
                "method": "FLAP",
                "k": int(k_cap),
                "k_cap": int(k_cap),
                "k_effective": int(k_effective),
                "V": v_matrix if u_matrix is not None else None,
                "U": u_matrix,
                "Phi": phi_matrix,
                "search_eval": search_eval,
                "val_eval": val_eval,
                "test_eval": test_eval,
                "accepted_steps": 0,
                "total_candidate_evals": int(total_candidate_evals),
                "runtime_s": float(time.perf_counter() - budget_start),
            }
        )

    if not per_k_records:
        baseline_search = problem.baseline["search"]
        baseline_val = problem.baseline["val"]
        baseline_test = problem.baseline["test"]
        return {
            "method": "FLAP",
            "k": 0,
            "k_cap": 0,
            "k_effective": 0,
            "V": None,
            "U": None,
            "Phi": None,
            "search_eval": baseline_search,
            "val_eval": baseline_val,
            "test_eval": baseline_test,
            "accepted_steps": 0,
            "total_candidate_evals": 0,
            "selected_on": "val_gain",
            "trace": [],
            "per_k": [],
            "runtime_s": float(time.perf_counter() - method_start),
        }

    selected = dict(max(per_k_records, key=lambda item: item["val_eval"]["G_emp"]))
    selected["total_candidate_evals"] = sum(row["total_candidate_evals"] for row in per_k_records)
    selected["selected_on"] = "val_gain"
    selected["trace"] = []
    selected["per_k"] = per_k_records
    selected["runtime_s"] = float(time.perf_counter() - method_start)
    return selected


def run_random_sweep(problem, k_values, restarts, seed=42, initialization="warm"):
    """Fit RAND on the search split and choose the budget on the selection split.

    The published repository (a5ce337d) extends the preceding budget's search
    winner for restart 0 after the first budget. Independent mode starts all
    draws from scratch so the candidate set is invariant to the budget list.
    """
    budgets = [int(k) for k in k_values]
    if not budgets or min(budgets) < 1 or max(budgets) > problem.n_bottom:
        raise ValueError(f"RAND budgets must be between 1 and {problem.n_bottom}.")
    if len(set(budgets)) != len(budgets) or int(restarts) < 1:
        raise ValueError("RAND requires distinct budgets and at least one restart.")
    if initialization not in {"warm", "independent"}:
        raise ValueError("RAND initialization must be warm or independent.")

    label = "Random auxiliary directions"
    trace, records = [], []
    previous = None
    start = time.perf_counter()
    for k in budgets:
        budget_start = time.perf_counter()
        best = None
        winning_row = None
        for restart in range(int(restarts)):
            draw_seed = int(seed) + 1000 * k + restart
            rng = torch.Generator(device=problem.device).manual_seed(draw_seed)
            warm = initialization == "warm" and restart == 0 and previous is not None
            if warm:
                v = warm_start_stiefel(previous, k, generator=rng)
            else:
                v = random_stiefel(problem.n_bottom, k, problem.device, problem.dtype, generator=rng)
            candidate = run_random_u(problem, v)
            gain = float(candidate["search_eval"]["G_emp"])
            trace.append(dict(method=label, phase="rand", k=k, k_cap=k, restart=restart,
                              init="warm" if warm else "random", draw_seed=draw_seed,
                              parent_k=previous.shape[1] if warm else None,
                              search_gain=gain, selected_restart=0))
            if best is None or gain > best["search_eval"]["G_emp"]:
                best, winning_row = candidate, trace[-1]
        winning_row["selected_restart"] = 1
        previous = best["V"]
        val, test = (
            problem.evaluate_candidate_with_fixed_stats(
                split, fixed_stats=best["stats"], v_matrix=previous,
            )
            for split in ("val", "test")
        )
        records.append(dict(
            method=label, k=k, k_cap=k, k_effective=k, V=previous,
            U=problem.d_inv_half @ previous, search_eval=best["search_eval"],
            val_eval=val, test_eval=test, accepted_steps=0,
            total_candidate_evals=int(restarts), runtime_s=time.perf_counter() - budget_start,
        ))

    selected = dict(max(records, key=lambda item: item["val_eval"]["G_emp"]))
    selected.update(selected_on="val_gain", trace=trace, per_k=records,
                    total_candidate_evals=len(trace), runtime_s=time.perf_counter() - start)
    return selected
