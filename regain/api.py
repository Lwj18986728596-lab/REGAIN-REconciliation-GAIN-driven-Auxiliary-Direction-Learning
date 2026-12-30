"""Fit REGAIN with a user-supplied, differentiable window forecaster."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import index

import numpy as np
import torch

from .formulation import RegainProblem, run_method_sweep


@dataclass
class _WindowForecaster:
    function: Callable[[torch.Tensor], torch.Tensor]
    horizon: int

    def __call__(self, windows):
        result = self.function(windows)
        expected = (windows.shape[0], self.horizon, windows.shape[2])
        if not isinstance(result, torch.Tensor) or result.shape != expected:
            raise ValueError(f"forecaster must return a torch.Tensor with shape {expected}")
        if windows.requires_grad and torch.is_grad_enabled() and not result.requires_grad:
            raise ValueError("forecaster must preserve gradients with respect to its input")
        if not torch.isfinite(result).all():
            raise ValueError("forecaster returned a non-finite prediction")
        return result.to(windows)

    def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
        with torch.set_grad_enabled(allow_grad or create_graph):
            return self(series_matrix[context_indices])


@dataclass
class RegainResult:
    """Selected original-scale directions, held-out scores and fitted GLS maps."""

    directions: torch.Tensor
    k_cap: int
    validation_gain: float
    test_gain: float
    test_metrics: dict[str, float | np.ndarray]
    _seq_len: int = field(repr=False)
    _s: torch.Tensor = field(repr=False)
    _projection: torch.Tensor = field(repr=False)
    _forecaster: _WindowForecaster = field(repr=False)

    @property
    def k_effective(self) -> int:
        """Number of accepted directions, possibly zero."""
        return self.directions.shape[1]

    @torch.no_grad()
    def predict(self, history) -> torch.Tensor:
        """Forecast all nodes from a bottom-level history. Returns [horizon, nodes]."""
        history = torch.as_tensor(history, dtype=self._s.dtype, device=self._s.device)
        if history.ndim != 2 or history.shape[1] != self._s.shape[1] or len(history) < self._seq_len:
            raise ValueError(f"Expected history with >= {self._seq_len} rows and {self._s.shape[1]} columns")
        context = history[None, -self._seq_len:]
        if not torch.isfinite(context).all():
            raise ValueError("The last context window contains a non-finite observation")
        forecasts = self._forecaster(context @ self._s.T)
        if self.k_effective:
            aux = self._forecaster(context @ self.directions)
            forecasts = torch.cat((forecasts, aux), dim=-1)
        bottom = torch.einsum("hnm,hm->hn", self._projection, forecasts[0])
        return bottom @ self._s.T


def fit_regain(
    bottom_series,
    forecaster: Callable[[torch.Tensor], torch.Tensor],
    *,
    seq_len: int,
    pred_len: int,
    split_ends: Sequence[int],
    s_matrix=None,
    q_matrix=None,
    k_values: Sequence[int] = (1,),
    joint_refinement: bool = False,
    seed: int = 42,
    device: str | torch.device = "cpu",
    stagewise_restarts: int = 8,
    stagewise_outer_loops: int = 3,
    stagewise_inner_steps: int = 5,
    stagewise_lr: float = 0.05,
    joint_max_iter: int = 10,
    joint_inner_steps: int = 5,
    basis_dim: int = 8,
) -> RegainResult:
    """Learn directions and evaluate a chronological holdout.

    Pass a finite [time, bottom series] array and three exclusive endpoints
    for covariance fitting, search and validation. The remaining observations
    form the test segment. Each segment must allow at least one rolling origin
    and covariance fitting needs at least two. A zero budget explicitly
    evaluates the no-auxiliary comparator.
    Optional S maps the bottom series to all nodes and ends in an identity block.
    Optional Q weights the all-node quadratic loss.

    The fixed forecaster receives float64 windows [batch, seq_len, channels]
    and returns [batch, pred_len, channels]. Channels vary between natural and
    auxiliary forecasts. Use independent batch elements, keep the input gradient
    path intact, and put neural networks in eval mode before fitting. Cast inputs
    inside the callable if the model uses another dtype.

    Example
    -------
    >>> import torch
    >>> x = torch.randn(100, 4)
    >>> last = lambda w: w[:, -1:, :].expand(-1, 2, -1)
    >>> result = fit_regain(x, last, seq_len=8, pred_len=2, split_ends=(48, 72, 88))  # doctest: +ELLIPSIS
        [Regain-Stagewise] k=1 start
        [Regain-Stagewise] k=1 done ...
    >>> result.predict(x).shape
    torch.Size([2, 4])
    """
    if not callable(forecaster):
        raise TypeError("forecaster must be callable on a batch of windows")
    seq_len, pred_len = index(seq_len), index(pred_len)
    if min(seq_len, pred_len, stagewise_restarts, stagewise_outer_loops,
           stagewise_inner_steps, stagewise_lr, joint_inner_steps, basis_dim) <= 0 or joint_max_iter < 0:
        raise ValueError("Lengths and search settings must be positive; joint_max_iter can be zero")
    x = torch.as_tensor(bottom_series, dtype=torch.float64, device=device).detach()
    if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("bottom_series must be a finite nonempty [time, bottom series] array")
    n = x.shape[1]
    caps = tuple(map(index, k_values))
    if not caps or min(caps) < 0 or max(caps) > n or len(set(caps)) != len(caps):
        raise ValueError(f"k_values must be distinct integers between 0 and {n}")
    ends = tuple(map(index, split_ends))
    if len(ends) != 3 or not 0 < ends[0] < ends[1] < ends[2] < len(x):
        raise ValueError("split_ends must contain three increasing indices strictly inside the series")
    bounds = dict(zip(("cov", "search", "val", "test"), zip((0, *ends), (*ends, len(x)))))
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    s = eye if s_matrix is None else torch.as_tensor(s_matrix, dtype=x.dtype, device=x.device).detach()
    if (s.ndim != 2 or s.shape[1] != n or s.shape[0] < n or not torch.isfinite(s).all()
            or not torch.allclose(s[-n:], eye)):
        raise ValueError("s_matrix must have one column per bottom series and end with an identity block")
    if q_matrix is not None:
        q_matrix = torch.as_tensor(q_matrix, dtype=x.dtype, device=x.device).detach()
        if (q_matrix.shape != (len(s), len(s)) or not torch.isfinite(q_matrix).all()
                or not torch.allclose(q_matrix, q_matrix.T) or torch.linalg.eigvalsh(q_matrix).min() < -1e-10):
            raise ValueError("q_matrix must be a finite symmetric positive semidefinite all-node matrix")

    adapter = _WindowForecaster(forecaster, pred_len)
    problem = RegainProblem(
        bottom_series=x, s_matrix=s, n_upper=len(s) - n, q_matrix=q_matrix,
        seq_len=seq_len, pred_len=pred_len, forecaster=adapter,
        split_bounds=bounds, device=device,
    )
    problem.precompute()
    selected = run_method_sweep(
        problem=problem, method_name="Regain" if joint_refinement else "RegainStagewise",
        k_values=caps, seed=seed, restarts=stagewise_restarts, max_iter=joint_max_iter,
        basis_dim=basis_dim, stagewise_restarts=stagewise_restarts,
        stagewise_outer_loops=stagewise_outer_loops, stagewise_inner_steps=stagewise_inner_steps,
        stagewise_lr=stagewise_lr, joint_max_iter=joint_max_iter, joint_inner_steps=joint_inner_steps,
    )
    u = selected["U"].detach()
    if u.numel():
        # Reuse the selected pooled covariance. Sigma already includes the GLS ridge.
        stats = selected["stats"]
        h = torch.cat((s, u.T))
        pooled = stats["Sigma"][0] @ torch.linalg.solve(stats["W"][0], h).T
        projection = pooled.expand(pred_len, -1, -1)
    else:
        projection = torch.stack(problem.p0)
    return RegainResult(
        directions=u, k_cap=selected["k_cap"], validation_gain=selected["val_eval"]["G_emp"],
        test_gain=selected["test_eval"]["G_emp"], test_metrics=dict(selected["test_eval"]["rmse"]),
        _seq_len=seq_len, _s=s.clone(), _projection=projection, _forecaster=adapter,
    )
