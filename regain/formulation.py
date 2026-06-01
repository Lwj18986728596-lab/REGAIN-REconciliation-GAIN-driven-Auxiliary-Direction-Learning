import math
import time
from dataclasses import dataclass

import numpy as np
import torch


def tangent_dimension(n_bottom, k):
    return int(n_bottom * k - (k * (k + 1)) // 2)


def sample_cov(matrix):
    if matrix.ndim != 2:
        raise ValueError(f"sample_cov expects a 2D matrix, got shape={tuple(matrix.shape)}")
    n_obs = int(matrix.shape[0])
    if n_obs <= 1:
        return torch.zeros((matrix.shape[1], matrix.shape[1]), dtype=matrix.dtype, device=matrix.device)
    work_dtype = torch.float64 if matrix.dtype in (torch.float16, torch.bfloat16, torch.float32) else matrix.dtype
    work_matrix = matrix.to(dtype=work_dtype)
    centered = work_matrix - work_matrix.mean(dim=0, keepdim=True)
    covariance = (centered.T @ centered) / float(max(1, n_obs - 1))
    return covariance.to(dtype=matrix.dtype)


def sample_cross_cov(left, right):
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("sample_cross_cov expects 2D inputs.")
    if left.shape[0] != right.shape[0]:
        raise ValueError("sample_cross_cov expects matching sample counts.")
    n_obs = int(left.shape[0])
    if n_obs <= 1:
        return torch.zeros((left.shape[1], right.shape[1]), dtype=left.dtype, device=left.device)
    work_dtype = torch.float64 if left.dtype in (torch.float16, torch.bfloat16, torch.float32) else left.dtype
    left_centered = left.to(dtype=work_dtype) - left.to(dtype=work_dtype).mean(dim=0, keepdim=True)
    right_centered = right.to(dtype=work_dtype) - right.to(dtype=work_dtype).mean(dim=0, keepdim=True)
    covariance = (left_centered.T @ right_centered) / float(max(1, n_obs - 1))
    return covariance.to(dtype=left.dtype)


def _canonicalize_loading_signs(loadings):
    if loadings.numel() == 0:
        return loadings
    col_indices = torch.arange(loadings.shape[1], device=loadings.device)
    anchor_rows = torch.argmax(torch.abs(loadings), dim=0)
    anchor_values = loadings[anchor_rows, col_indices]
    signs = torch.sign(anchor_values)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return loadings * signs


def pca_loadings(matrix, k):
    if matrix.ndim != 2:
        raise ValueError(f"pca_loadings expects a 2D matrix, got shape={tuple(matrix.shape)}")
    dim = int(matrix.shape[1])
    max_rank = min(dim, max(0, int(matrix.shape[0]) - 1))
    k = min(int(max(0, k)), max_rank)
    if k == 0 or dim == 0:
        return torch.zeros((dim, 0), dtype=matrix.dtype, device=matrix.device)
    covariance = sample_cov(matrix)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    top_indices = torch.argsort(eigenvalues, descending=True)[:k]
    return _canonicalize_loading_signs(eigenvectors[:, top_indices])


def shrink_cov(covariance, num_samples=None, lam=None, eps=1e-6):
    covariance = 0.5 * (covariance + covariance.T)
    dim = int(covariance.shape[0])
    if dim == 0:
        return covariance
    if lam is None:
        if num_samples is None or int(num_samples) <= 0:
            lam = 0.5
        else:
            lam = min(0.5, float(dim) / float(max(1, int(num_samples))))
    diagonal = torch.diag(torch.diag(covariance))
    trace_scale = torch.trace(covariance).abs() / float(max(1, dim))
    eye = torch.eye(dim, dtype=covariance.dtype, device=covariance.device)
    return (1.0 - float(lam)) * covariance + float(lam) * diagonal + float(eps) * trace_scale * eye


def ledoit_wolf_cov(matrix, eps=1e-6):
    """Estimate a Ledoit-Wolf shrinkage covariance, with a deterministic fallback."""
    if matrix.ndim != 2:
        raise ValueError(f"ledoit_wolf_cov expects a 2D matrix, got shape={tuple(matrix.shape)}")
    dim = int(matrix.shape[1])
    if dim == 0:
        return torch.zeros((0, 0), dtype=matrix.dtype, device=matrix.device)
    if int(matrix.shape[0]) <= 1:
        return torch.eye(dim, dtype=matrix.dtype, device=matrix.device)

    try:
        from sklearn.covariance import LedoitWolf

        covariance_np = LedoitWolf().fit(matrix.detach().to(device="cpu", dtype=torch.float64).numpy()).covariance_
        covariance = torch.as_tensor(covariance_np, dtype=matrix.dtype, device=matrix.device)
    except Exception:
        sample = sample_cov(matrix)
        diagonal = torch.diag(torch.diag(sample))
        covariance = 0.5 * diagonal + 0.5 * sample

    covariance = 0.5 * (covariance + covariance.T)
    trace_scale = torch.trace(covariance).abs() / float(max(1, dim))
    eye = torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
    return covariance + float(eps) * trace_scale * eye


def _floor_from_trace(matrix, dim, scale=1e-6):
    dim = int(max(1, dim))
    trace_value = float(torch.trace(matrix).abs().item()) if matrix.numel() else 0.0
    base = trace_value / float(dim) if trace_value > 0.0 else 1.0
    return float(scale) * base


def _eye_like(matrix):
    return torch.eye(int(matrix.shape[0]), dtype=matrix.dtype, device=matrix.device)


def _replace_nonfinite_matrix(matrix):
    finite_mask = torch.isfinite(matrix)
    if bool(finite_mask.all().detach().cpu().item()):
        return matrix
    finite_values = torch.abs(matrix[finite_mask])
    if finite_values.numel():
        scale = float(torch.clamp(torch.median(finite_values.detach()), min=1.0).cpu().item())
    else:
        scale = 1.0
    return torch.nan_to_num(matrix, nan=0.0, posinf=scale, neginf=-scale)


def _finite_trace_scale(matrix):
    dim = int(max(1, matrix.shape[0]))
    trace_scale = torch.abs(torch.trace(matrix)) / float(dim)
    if not bool(torch.isfinite(trace_scale).detach().cpu().item()):
        return torch.as_tensor(1.0, dtype=matrix.dtype, device=matrix.device)
    return torch.clamp(trace_scale, min=torch.as_tensor(1.0, dtype=matrix.dtype, device=matrix.device))


def _safe_symmetric_eigh(matrix, min_jitter=0.0, max_attempts=6):
    matrix = 0.5 * (matrix + matrix.T)
    matrix = _replace_nonfinite_matrix(matrix)
    if matrix.numel() == 0:
        return torch.empty((0,), dtype=matrix.dtype, device=matrix.device), matrix

    eye = _eye_like(matrix)
    min_jitter = torch.as_tensor(min_jitter, dtype=matrix.dtype, device=matrix.device)
    jitter_base = torch.maximum(_finite_trace_scale(matrix) * 1e-8, min_jitter)
    last_error = None

    for attempt in range(int(max_attempts)):
        candidate = matrix if attempt == 0 else matrix + eye * jitter_base * (10.0 ** (attempt - 1))
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(candidate)
            if torch.isfinite(eigenvalues).all() and torch.isfinite(eigenvectors).all():
                return eigenvalues, eigenvectors
        except RuntimeError as exc:
            last_error = exc

    if matrix.device.type != "cpu":
        cpu_matrix = matrix.to(device="cpu", dtype=torch.float64)
        cpu_eye = torch.eye(int(cpu_matrix.shape[0]), dtype=cpu_matrix.dtype, device=cpu_matrix.device)
        cpu_jitter_base = torch.maximum(
            _finite_trace_scale(cpu_matrix) * 1e-8,
            min_jitter.to(device="cpu", dtype=torch.float64),
        )
        for attempt in range(int(max_attempts)):
            candidate = cpu_matrix if attempt == 0 else cpu_matrix + cpu_eye * cpu_jitter_base * (10.0 ** (attempt - 1))
            try:
                eigenvalues, eigenvectors = torch.linalg.eigh(candidate)
                if torch.isfinite(eigenvalues).all() and torch.isfinite(eigenvectors).all():
                    return (
                        eigenvalues.to(dtype=matrix.dtype, device=matrix.device),
                        eigenvectors.to(dtype=matrix.dtype, device=matrix.device),
                    )
            except RuntimeError as exc:
                last_error = exc

    message = "symmetric eigendecomposition failed after jitter and CPU fallback"
    if last_error is not None:
        raise RuntimeError(message) from last_error
    raise RuntimeError(message)


def spd_project(matrix, floor):
    matrix = 0.5 * (matrix + matrix.T)
    matrix = _replace_nonfinite_matrix(matrix)
    if matrix.numel() == 0:
        return matrix
    try:
        eigenvalues, eigenvectors = _safe_symmetric_eigh(matrix, min_jitter=float(floor))
        eigenvalues = torch.clamp(eigenvalues, min=float(floor))
        return eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.T
    except RuntimeError:
        eye = _eye_like(matrix)
        floor_tensor = torch.as_tensor(float(floor), dtype=matrix.dtype, device=matrix.device)
        load_base = torch.maximum(floor_tensor, _finite_trace_scale(matrix) * 1e-6)
        for attempt in range(14):
            loaded = matrix + eye * load_base * (10.0 ** attempt)
            try:
                _, info = torch.linalg.cholesky_ex(loaded, check_errors=False)
                if int(torch.max(info).detach().cpu().item()) == 0 and torch.isfinite(loaded).all():
                    return 0.5 * (loaded + loaded.T)
            except RuntimeError:
                pass
            if matrix.device.type != "cpu":
                cpu_loaded = loaded.to(device="cpu", dtype=torch.float64)
                try:
                    _, info = torch.linalg.cholesky_ex(cpu_loaded, check_errors=False)
                    if int(torch.max(info).detach().cpu().item()) == 0 and torch.isfinite(cpu_loaded).all():
                        cpu_loaded = 0.5 * (cpu_loaded + cpu_loaded.T)
                        return cpu_loaded.to(dtype=matrix.dtype, device=matrix.device)
                except RuntimeError:
                    pass
        raise


def psd_project(matrix, floor):
    return spd_project(matrix, floor)


def stable_spd_inverse(matrix, relative_floor=1e-6, absolute_floor=1e-8):
    matrix = 0.5 * (matrix + matrix.T)
    matrix = _replace_nonfinite_matrix(matrix)
    if matrix.numel() == 0:
        return matrix
    dim = int(max(1, matrix.shape[0]))
    trace_scale = torch.abs(torch.trace(matrix)) / float(dim)
    floor = torch.clamp(trace_scale * float(relative_floor), min=float(absolute_floor))
    if not bool(torch.isfinite(floor).detach().cpu().item()):
        floor = torch.as_tensor(float(absolute_floor), dtype=matrix.dtype, device=matrix.device)

    eye = _eye_like(matrix)
    for attempt in range(8):
        loaded = matrix if attempt == 0 else matrix + eye * floor * (10.0 ** (attempt - 1))
        try:
            chol, info = torch.linalg.cholesky_ex(loaded, check_errors=False)
            if int(torch.max(info).detach().cpu().item()) == 0 and torch.isfinite(chol).all():
                inverse = torch.cholesky_inverse(chol)
                return 0.5 * (inverse + inverse.T)
        except RuntimeError:
            pass
        if matrix.device.type != "cpu":
            cpu_loaded = loaded.to(device="cpu", dtype=torch.float64)
            try:
                chol, info = torch.linalg.cholesky_ex(cpu_loaded, check_errors=False)
                if int(torch.max(info).detach().cpu().item()) == 0 and torch.isfinite(chol).all():
                    inverse = torch.cholesky_inverse(chol)
                    inverse = 0.5 * (inverse + inverse.T)
                    return inverse.to(dtype=matrix.dtype, device=matrix.device)
            except RuntimeError:
                pass

    eigenvalues, eigenvectors = _safe_symmetric_eigh(matrix, min_jitter=floor)
    eigenvalues = torch.maximum(eigenvalues, floor.to(dtype=eigenvalues.dtype, device=eigenvalues.device))
    inverse = (eigenvectors * torch.reciprocal(eigenvalues).unsqueeze(0)) @ eigenvectors.T
    return 0.5 * (inverse + inverse.T)


def proj_tangent(v_matrix, z_matrix):
    sym = 0.5 * (v_matrix.T @ z_matrix + z_matrix.T @ v_matrix)
    return z_matrix - v_matrix @ sym


def qr_retr(v_matrix, delta):
    q_matrix, r_matrix = torch.linalg.qr(v_matrix + delta, mode="reduced")
    if r_matrix.numel():
        signs = torch.sign(torch.diag(r_matrix))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q_matrix = q_matrix @ torch.diag(signs)
    return q_matrix


def random_stiefel(n_bottom, k, device, dtype, generator=None):
    q_matrix, r_matrix = torch.linalg.qr(
        torch.randn((int(n_bottom), int(k)), device=device, dtype=dtype, generator=generator),
        mode="reduced",
    )
    if r_matrix.numel():
        signs = torch.sign(torch.diag(r_matrix))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q_matrix = q_matrix @ torch.diag(signs)
    return q_matrix


def warm_start_stiefel(previous_v, k, generator=None):
    if previous_v is None:
        raise ValueError("warm_start_stiefel requires a previous V matrix.")
    n_bottom = int(previous_v.shape[0])
    target_k = int(k)
    device = previous_v.device
    dtype = previous_v.dtype
    if previous_v.shape[1] >= target_k:
        truncated = previous_v[:, :target_k]
        return qr_retr(truncated, torch.zeros_like(truncated))

    current = previous_v
    while current.shape[1] < target_k:
        candidate = torch.randn((n_bottom, 1), device=device, dtype=dtype, generator=generator)
        candidate = candidate - current @ (current.T @ candidate)
        norm = torch.norm(candidate)
        if norm <= 1e-10:
            continue
        current = torch.cat([current, candidate / norm], dim=1)
    return qr_retr(current, torch.zeros_like(current))


def fro_inner(left, right):
    return float(torch.sum(left * right).item())


def combine_basis_step(basis, alpha):
    if not basis:
        raise ValueError("combine_basis_step requires at least one basis direction.")
    delta = torch.zeros_like(basis[0])
    for index, direction in enumerate(basis):
        delta = delta + alpha[index] * direction
    return delta


def sample_ball_vector(dim, radius, device, dtype, generator=None):
    dim = int(dim)
    if dim <= 0:
        return torch.zeros(0, dtype=dtype, device=device)
    direction = torch.randn((dim,), device=device, dtype=dtype, generator=generator)
    direction_norm = torch.norm(direction)
    if direction_norm <= 1e-12:
        direction = torch.ones((dim,), device=device, dtype=dtype)
        direction_norm = torch.norm(direction)
    direction = direction / direction_norm
    scale = float(torch.rand(1, device=device, dtype=dtype, generator=generator).item()) ** (1.0 / float(dim))
    return direction * (float(radius) * scale)


def _weighted_quadratic_loss(diff_matrix, q_matrix):
    return torch.einsum("bi,ij,bj->b", diff_matrix, q_matrix, diff_matrix)


def _normalize_subset_indices(subset_indices, n_series):
    if subset_indices is None:
        return []
    normalized = []
    for value in subset_indices:
        index = int(value)
        if 0 <= index < int(n_series):
            normalized.append(index)
    return normalized


def _safe_nanmean(tensor):
    finite = torch.isfinite(tensor)
    if not bool(finite.any().detach().cpu().item()):
        return float("nan")
    return float(torch.mean(tensor[finite]).item())


def _mase_values(absolute, mase_scale):
    if mase_scale is None:
        return None
    scale = torch.as_tensor(mase_scale, dtype=absolute.dtype, device=absolute.device)
    if scale.ndim != 1 or int(scale.shape[0]) != int(absolute.shape[1]):
        raise ValueError(
            "mase_scale must be a 1D tensor with one scale per series; "
            f"got scale_shape={tuple(scale.shape)} and absolute_shape={tuple(absolute.shape)}."
        )
    valid_scale = torch.isfinite(scale) & (scale > 0)
    safe_scale = torch.where(valid_scale, scale, torch.full_like(scale, float("nan")))
    return absolute / safe_scale[None, :]


def compute_error_metrics(pred_all, true_all, n_upper, subset_indices=None, subset_label="reported", mase_scale=None):
    diff = pred_all - true_all
    absolute = torch.abs(diff)
    squared = diff * diff
    per_series_mae = torch.mean(absolute, dim=0)
    per_series_mse = torch.mean(squared, dim=0)
    per_series_rmse = torch.sqrt(torch.mean(squared, dim=0))
    n_series = int(squared.shape[1])
    n_upper = int(min(max(0, int(n_upper)), n_series))
    bottom_rmse = float(torch.sqrt(torch.mean(squared[:, n_upper:])).item()) if n_upper < n_series else float("nan")
    upper_rmse = float(torch.sqrt(torch.mean(squared[:, :n_upper])).item()) if n_upper > 0 else float("nan")
    metrics = {
        "bottom": bottom_rmse,
        "upper": upper_rmse,
        "all": float(torch.sqrt(torch.mean(squared)).item()),
        "series_mean": float(torch.mean(per_series_rmse).item()),
        "mae_all": float(torch.mean(absolute).item()),
        "mse_all": float(torch.mean(squared).item()),
        "per_series_mae": per_series_mae.detach().cpu().numpy().astype(np.float64),
        "per_series_mse": per_series_mse.detach().cpu().numpy().astype(np.float64),
        "per_series_rmse": per_series_rmse.detach().cpu().numpy().astype(np.float64),
    }
    scaled_absolute = _mase_values(absolute, mase_scale)
    if scaled_absolute is not None:
        metrics["mase_bottom"] = (
            _safe_nanmean(scaled_absolute[:, n_upper:]) if n_upper < n_series else float("nan")
        )
        metrics["mase_upper"] = (
            _safe_nanmean(scaled_absolute[:, :n_upper]) if n_upper > 0 else float("nan")
        )
        metrics["mase_all"] = _safe_nanmean(scaled_absolute)
    normalized_subset = _normalize_subset_indices(subset_indices, n_series)
    if normalized_subset:
        subset_tensor = torch.as_tensor(normalized_subset, dtype=torch.long, device=pred_all.device)
        subset_absolute = absolute.index_select(dim=1, index=subset_tensor)
        subset_squared = squared.index_select(dim=1, index=subset_tensor)
        subset_per_series_rmse = torch.sqrt(torch.mean(subset_squared, dim=0))
        label = str(subset_label).strip().lower()
        metrics[f"mae_{label}"] = float(torch.mean(subset_absolute).item())
        metrics[f"mse_{label}"] = float(torch.mean(subset_squared).item())
        metrics[f"rmse_{label}"] = float(torch.sqrt(torch.mean(subset_squared)).item())
        metrics[f"rmse_{label}_series_mean"] = float(torch.mean(subset_per_series_rmse).item())
        if scaled_absolute is not None:
            metrics[f"mase_{label}"] = _safe_nanmean(scaled_absolute.index_select(dim=1, index=subset_tensor))
        metrics[f"{label}_count"] = int(len(normalized_subset))
    return metrics


def compute_rmse_metrics(pred_all, true_all, n_upper):
    return compute_error_metrics(pred_all, true_all, n_upper)


@dataclass
class SplitData:
    name: str
    start: int
    end: int
    origins: torch.Tensor
    context_indices: torch.Tensor
    target_indices: torch.Tensor
    target_bottom: torch.Tensor
    target_all: torch.Tensor
    yhat_nat: torch.Tensor | None = None


class RegainProblem:
    def __init__(
        self,
        bottom_series,
        s_matrix,
        n_upper,
        seq_len,
        pred_len,
        forecaster,
        q_matrix=None,
        split_cov_len=108,
        split_search_len=60,
        split_bounds=None,
        reported_series_indices=None,
        reported_series_label="reported",
        device="cpu",
        dtype=torch.float64,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.forecaster = forecaster
        self.n_upper = int(n_upper)
        self.reported_series_indices = tuple(int(value) for value in (reported_series_indices or []))
        self.reported_series_label = str(reported_series_label).strip().lower()

        self.bottom_series = torch.as_tensor(bottom_series, dtype=self.dtype, device=self.device)
        self.S = torch.as_tensor(s_matrix, dtype=self.dtype, device=self.device)
        self._provided_q_matrix = None if q_matrix is None else torch.as_tensor(q_matrix, dtype=self.dtype, device=self.device)
        self.y_series = self.bottom_series @ self.S.T

        self.total_steps = int(self.bottom_series.shape[0])
        self.n_bottom = int(self.bottom_series.shape[1])
        self.n_all = int(self.S.shape[0])
        self.eye_bottom = torch.eye(self.n_bottom, dtype=self.dtype, device=self.device)
        self.has_identity_hierarchy = bool(
            self.n_upper == 0
            and self.n_all == self.n_bottom
            and torch.allclose(self.S, self.eye_bottom, atol=1e-10, rtol=1e-10)
        )

        self.split_cov_len = int(split_cov_len)
        self.split_search_len = int(split_search_len)
        self.split_bounds = None
        if split_bounds is not None:
            required_keys = {"cov", "search", "val", "test"}
            provided_keys = set(split_bounds)
            if provided_keys != required_keys:
                raise ValueError(
                    f"split_bounds must define exactly {sorted(required_keys)}; got {sorted(provided_keys)}."
                )
            normalized_bounds = {}
            for name in ["cov", "search", "val", "test"]:
                start, end = split_bounds[name]
                start = int(start)
                end = int(end)
                if start < 0 or end > self.total_steps or end <= start:
                    raise ValueError(
                        f"Invalid split_bounds for '{name}': start={start}, end={end}, total={self.total_steps}."
                    )
                normalized_bounds[name] = (start, end)
            self.split_bounds = normalized_bounds
            self.split_val_len = int(normalized_bounds["val"][1] - normalized_bounds["val"][0])
            self.split_test_len = int(normalized_bounds["test"][1] - normalized_bounds["test"][0])
        else:
            remaining = int(self.total_steps - self.split_cov_len - self.split_search_len)
            if remaining < 2:
                raise ValueError(
                    "Regain split lengths must leave at least two timesteps for val/test. "
                    f"Got total={self.total_steps}, cov={self.split_cov_len}, search={self.split_search_len}."
                )
            self.split_val_len = remaining // 2
            self.split_test_len = remaining - self.split_val_len

        self.splits = self._build_splits()
        self.mase_scale = self._build_mase_scale()

        self.q_matrix = self._build_q_matrix()
        self.sqs_matrix = self.S.T @ self.q_matrix @ self.S

        self.d_inv_half = self._build_diagonal_whitener()
        self.wyy = []
        self.p0 = []
        self.sigma0 = []
        self.baseline = {}
        self._baseline_detailed_cache = {}
        self._natural_residual_cache = {}

    def _build_splits(self):
        if self.split_bounds is not None:
            offsets = {name: self.split_bounds[name] for name in ["cov", "search", "val", "test"]}
        else:
            offsets = {
                "cov": (0, self.split_cov_len),
                "search": (self.split_cov_len, self.split_cov_len + self.split_search_len),
                "val": (
                    self.split_cov_len + self.split_search_len,
                    self.split_cov_len + self.split_search_len + self.split_val_len,
                ),
                "test": (
                    self.split_cov_len + self.split_search_len + self.split_val_len,
                    self.total_steps,
                ),
            }
        splits = {}
        context_offsets = torch.arange(self.seq_len, device=self.device, dtype=torch.long)
        target_offsets = torch.arange(1, self.pred_len + 1, device=self.device, dtype=torch.long)
        for name, (start, end) in offsets.items():
            origin_start = max(int(start), self.seq_len - 1)
            origin_stop = int(end) - self.pred_len
            if origin_stop <= origin_start:
                raise ValueError(
                    f"Split '{name}' has no feasible forecast origins with "
                    f"seq_len={self.seq_len} and pred_len={self.pred_len}. "
                    f"Bounds are start={int(start)}, end={int(end)}, "
                    f"origin_start={origin_start}, origin_stop={origin_stop}."
                )
            origins = torch.arange(origin_start, origin_stop, device=self.device, dtype=torch.long)
            context_indices = origins[:, None] - (self.seq_len - 1) + context_offsets[None, :]
            target_indices = origins[:, None] + target_offsets[None, :]
            splits[name] = SplitData(
                name=name,
                start=int(start),
                end=int(end),
                origins=origins,
                context_indices=context_indices,
                target_indices=target_indices,
                target_bottom=self.bottom_series[target_indices],
                target_all=self.y_series[target_indices],
            )
        return splits

    def _build_q_matrix(self):
        if self._provided_q_matrix is not None:
            if tuple(self._provided_q_matrix.shape) != (self.n_all, self.n_all):
                raise ValueError(
                    "q_matrix must have shape [n_all, n_all]; "
                    f"got {tuple(self._provided_q_matrix.shape)} for n_all={self.n_all}."
                )
            return 0.5 * (self._provided_q_matrix + self._provided_q_matrix.T)

        cov_all = self.y_series[self.splits["cov"].start : self.splits["cov"].end]
        series_cov = sample_cov(cov_all)
        variances = torch.diag(series_cov)
        variance_floor = self._variance_floor(variances)
        inv_diag = 1.0 / torch.clamp(variances, min=variance_floor)
        return torch.diag(inv_diag)

    def _build_diagonal_whitener(self):
        cov_bottom = self.bottom_series[self.splits["cov"].start : self.splits["cov"].end]
        bottom_cov = sample_cov(cov_bottom)
        variances = torch.diag(bottom_cov)
        inv_scale = torch.rsqrt(torch.clamp(variances, min=self._variance_floor(variances)))
        return torch.diag(inv_scale)

    @staticmethod
    def _variance_floor(variances, relative_floor=1e-4, absolute_floor=1e-8):
        """Cap inverse-variance weights so low-variance channels cannot dominate Q."""
        finite_positive = variances[torch.isfinite(variances) & (variances > 0)]
        absolute = torch.as_tensor(absolute_floor, dtype=variances.dtype, device=variances.device)
        if finite_positive.numel() == 0:
            return absolute
        relative = torch.median(finite_positive) * float(relative_floor)
        return torch.maximum(absolute, relative)

    def split_layout(self):
        return {
            name: {
                "start": split.start,
                "end": split.end,
                "n_origins": int(split.origins.numel()),
            }
            for name, split in self.splits.items()
        }

    def _build_mase_scale(self):
        train_end = int(self.splits["search"].end)
        history = self.y_series[:train_end]
        if int(history.shape[0]) <= 1:
            return torch.full((self.n_all,), float("nan"), dtype=self.dtype, device=self.device)
        scale = torch.mean(torch.abs(history[1:] - history[:-1]), dim=0)
        valid = torch.isfinite(scale) & (scale > 0)
        return torch.where(valid, scale, torch.full_like(scale, float("nan")))

    def _compute_error_metrics(self, pred_all, true_all, n_upper=None, subset_indices=None, subset_label=None):
        if n_upper is None:
            n_upper = self.n_upper
        if subset_indices is None:
            subset_indices = self.reported_series_indices
        if subset_label is None:
            subset_label = self.reported_series_label
        return compute_error_metrics(
            pred_all,
            true_all,
            n_upper,
            subset_indices=subset_indices,
            subset_label=subset_label,
            mase_scale=self.mase_scale,
        )

    def precompute(self):
        self._precompute_natural_forecasts()
        self._precompute_baseline_statistics()

    def _forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
        try:
            return self.forecaster.forecast(
                series_matrix,
                context_indices,
                allow_grad=allow_grad,
                create_graph=create_graph,
            )
        except TypeError as error:
            message = str(error)
            if ("allow_grad" not in message) and ("create_graph" not in message):
                raise
        try:
            return self.forecaster.forecast(series_matrix, context_indices, allow_grad=allow_grad)
        except TypeError as error:
            if "allow_grad" not in str(error):
                raise
        return self.forecaster.forecast(series_matrix, context_indices)

    def _resolve_u_matrix(self, u_matrix=None, v_matrix=None):
        if v_matrix is not None:
            v_matrix = torch.as_tensor(v_matrix, dtype=self.dtype, device=self.device)
            return self.d_inv_half @ v_matrix
        if u_matrix is None:
            return None
        return torch.as_tensor(u_matrix, dtype=self.dtype, device=self.device)

    def _precompute_natural_forecasts(self):
        for split in self.splits.values():
            split.yhat_nat = self._forecast(self.y_series, split.context_indices).to(dtype=self.dtype, device=self.device)

    def _precompute_baseline_statistics(self):
        cov_split = self.splits["cov"]
        for horizon_idx in range(self.pred_len):
            natural_residual = cov_split.target_all[:, horizon_idx, :] - cov_split.yhat_nat[:, horizon_idx, :]
            wyy_h = ledoit_wolf_cov(natural_residual)
            wyy_h = spd_project(wyy_h, _floor_from_trace(wyy_h, self.n_all))
            self.wyy.append(wyy_h)

        if self.has_identity_hierarchy:
            self.p0 = [self.eye_bottom.clone() for _ in range(self.pred_len)]
        else:
            baseline_stats = self.estimate_natural_reconciliation_stats(
                variant="shrinkage",
                split_name="cov",
                pool_horizons=True,
            )
            self.p0 = [p_h.clone() for p_h in baseline_stats["P"]]

        baseline_cov = self._evaluate_baseline_split("cov", store_bottom=True)
        pred_bottom_by_h = baseline_cov.pop("pred_bottom_by_h")
        for horizon_idx in range(self.pred_len):
            residual = cov_split.target_bottom[:, horizon_idx, :] - pred_bottom_by_h[horizon_idx]
            sigma0_h = ledoit_wolf_cov(residual)
            sigma0_h = spd_project(sigma0_h, _floor_from_trace(sigma0_h, self.n_bottom))
            self.sigma0.append(sigma0_h)
        baseline_cov["Sigma"] = list(self.sigma0)
        self.baseline["cov"] = baseline_cov

        for split_name in ["search", "val", "test"]:
            self.baseline[split_name] = self._evaluate_baseline_split(split_name, store_bottom=False)

    def _evaluate_baseline_split(self, split_name, store_bottom=False):
        split = self.splits[split_name]
        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        pred_bottom_by_h = []
        for horizon_idx in range(self.pred_len):
            p0_h = self.p0[horizon_idx]
            pred_bottom = split.yhat_nat[:, horizon_idx, :] @ p0_h.T
            pred_all = pred_bottom @ self.S.T
            diff = pred_all - split.target_all[:, horizon_idx, :]
            per_h_losses.append(torch.mean(_weighted_quadratic_loss(diff, self.q_matrix)))
            pred_all_rows.append(pred_all)
            true_all_rows.append(split.target_all[:, horizon_idx, :])
            if store_bottom:
                pred_bottom_by_h.append(pred_bottom)

        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        result = {
            "loss": float(torch.mean(torch.stack(per_h_losses)).item()),
            "G_emp": 0.0,
            "G_ana": 0.0,
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "R": [],
            "K": [],
            "Sigma": list(self.sigma0),
        }
        if store_bottom:
            result["pred_bottom_by_h"] = pred_bottom_by_h
        return result

    def evaluate_baseline_detailed(self, split_name):
        split_name = str(split_name)
        cached = self._baseline_detailed_cache.get(split_name)
        if cached is not None:
            return cached
        split = self.splits[split_name]
        n_origins = int(split.origins.numel())
        pred_all = torch.zeros((n_origins, self.pred_len, self.n_all), dtype=self.dtype, device=self.device)
        pred_bottom = torch.zeros((n_origins, self.pred_len, self.n_bottom), dtype=self.dtype, device=self.device)
        per_origin_per_horizon_loss = torch.zeros((n_origins, self.pred_len), dtype=self.dtype, device=self.device)
        per_h_losses = []

        for horizon_idx in range(self.pred_len):
            pred_bottom_h = split.yhat_nat[:, horizon_idx, :] @ self.p0[horizon_idx].T
            pred_all_h = pred_bottom_h @ self.S.T
            diff_h = pred_all_h - split.target_all[:, horizon_idx, :]
            losses_h = _weighted_quadratic_loss(diff_h, self.q_matrix)

            pred_all[:, horizon_idx, :] = pred_all_h
            pred_bottom[:, horizon_idx, :] = pred_bottom_h
            per_origin_per_horizon_loss[:, horizon_idx] = losses_h
            per_h_losses.append(torch.mean(losses_h))

        per_h_loss = torch.stack(per_h_losses)
        stacked_pred = pred_all.reshape(-1, self.n_all)
        stacked_true = split.target_all.reshape(-1, self.n_all)
        result = {
            "loss": float(torch.mean(per_h_loss).item()),
            "G_emp": 0.0,
            "G_ana": 0.0,
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "R": [],
            "K": [],
            "Sigma": list(self.sigma0),
            "pred_all": pred_all,
            "pred_bottom": pred_bottom,
            "true_all": split.target_all.clone(),
            "true_bottom": split.target_bottom.clone(),
            "per_origin_per_horizon_loss": per_origin_per_horizon_loss,
            "per_h_loss": per_h_loss,
            "per_h_gain_emp": torch.zeros((self.pred_len,), dtype=self.dtype, device=self.device),
            "per_h_gain_ana": torch.zeros((self.pred_len,), dtype=self.dtype, device=self.device),
            "baseline_loss": float(self.baseline[split_name]["loss"]),
        }
        self._baseline_detailed_cache[split_name] = result
        return result

    def estimate_augmented_stats(self, u_matrix=None, v_matrix=None, split_name="cov"):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=v_matrix)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            return {
                "split": str(split_name),
                "mode": "baseline",
                "k": 0,
                "U": None,
                "K": [],
                "R": [],
                "W": list(self.wyy),
                "Sigma": list(self.sigma0),
            }

        split = self.splits[str(split_name)]
        u_detached = u_matrix.detach()
        chat = self._forecast(self.bottom_series @ u_detached, split.context_indices, allow_grad=False).to(
            dtype=self.dtype,
            device=self.device,
        )
        h_aug = torch.cat([self.S, u_detached.T], dim=0)
        k = int(u_detached.shape[1])

        ey = (split.target_all - split.yhat_nat).reshape(-1, self.n_all)
        ec = (split.target_bottom @ u_detached - chat).reshape(-1, k)

        wyy_pooled = ledoit_wolf_cov(ey)
        wyy_pooled = spd_project(wyy_pooled, _floor_from_trace(wyy_pooled, self.n_all))
        k_pooled = sample_cross_cov(ey, ec)
        r_pooled = ledoit_wolf_cov(ec)
        r_pooled = psd_project(r_pooled, _floor_from_trace(r_pooled, k))

        w_full = torch.cat(
            [
                torch.cat([wyy_pooled, k_pooled], dim=1),
                torch.cat([k_pooled.T, r_pooled], dim=1),
            ],
            dim=0,
        )
        w_full = spd_project(w_full, _floor_from_trace(w_full, self.n_all + k))

        w_inv_h = torch.linalg.solve(w_full, h_aug)
        precision = h_aug.T @ w_inv_h
        sigma_shared = stable_spd_inverse(precision)

        return {
            "split": str(split_name),
            "mode": "pooled_horizons",
            "k": k,
            "U": u_detached,
            "K": [k_pooled.clone() for _ in range(self.pred_len)],
            "R": [r_pooled.clone() for _ in range(self.pred_len)],
            "W": [w_full.clone() for _ in range(self.pred_len)],
            "Sigma": [sigma_shared.clone() for _ in range(self.pred_len)],
        }

    def build_flap_basis(self, k, split_name="cov"):
        split = self.splits[str(split_name)]
        train_all = self.y_series[split.start : split.end]
        loadings = pca_loadings(train_all, k)
        if loadings.numel() == 0 or int(loadings.shape[1]) == 0:
            return {
                "split": str(split_name),
                "k": 0,
                "Phi": torch.zeros((0, self.n_all), dtype=self.dtype, device=self.device),
                "U": None,
            }
        return {
            "split": str(split_name),
            "k": int(loadings.shape[1]),
            "Phi": loadings.T,
            "U": self.S.T @ loadings,
        }

    def estimate_flap_stats(self, u_matrix=None, split_name="cov", forecast_horizon=0):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=None)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            return {
                "split": str(split_name),
                "k": 0,
                "U": None,
                "K": [],
                "R": [],
                "W": list(self.wyy),
                "Sigma": list(self.sigma0),
            }

        split = self.splits[str(split_name)]
        horizon_idx = int(min(max(0, int(forecast_horizon)), self.pred_len - 1))
        u_detached = u_matrix.detach()
        chat = self._forecast(self.bottom_series @ u_detached, split.context_indices, allow_grad=False).to(
            dtype=self.dtype,
            device=self.device,
        )
        h_aug = torch.cat([self.S, u_detached.T], dim=0)
        k = int(u_detached.shape[1])

        ey = split.target_all[:, horizon_idx, :] - split.yhat_nat[:, horizon_idx, :]
        ec = split.target_bottom[:, horizon_idx, :] @ u_detached - chat[:, horizon_idx, :]

        k_h = sample_cross_cov(ey, ec)
        r_h = ledoit_wolf_cov(ec)
        r_h = psd_project(r_h, _floor_from_trace(r_h, k))

        w_full = torch.cat(
            [
                torch.cat([self.wyy[horizon_idx], k_h], dim=1),
                torch.cat([k_h.T, r_h], dim=1),
            ],
            dim=0,
        )
        w_full = spd_project(w_full, _floor_from_trace(w_full, self.n_all + k))

        w_inv_h = torch.linalg.solve(w_full, h_aug)
        precision = h_aug.T @ w_inv_h
        sigma_h = stable_spd_inverse(precision)

        return {
            "split": str(split_name),
            "mode": "flap_1step_shared_w",
            "k": k,
            "U": u_detached,
            "K": [k_h.clone() for _ in range(self.pred_len)],
            "R": [r_h.clone() for _ in range(self.pred_len)],
            "W": [w_full.clone() for _ in range(self.pred_len)],
            "Sigma": [sigma_h.clone() for _ in range(self.pred_len)],
        }

    def estimate_flap_projection_stats(self, phi_matrix=None, split_name="cov"):
        if phi_matrix is None or phi_matrix.numel() == 0 or int(phi_matrix.shape[0]) == 0:
            return {
                "split": str(split_name),
                "mode": "flap_projection",
                "k": 0,
                "Phi": None,
                "W": list(self.wyy),
                "Sigma": list(self.wyy),
            }

        phi_matrix = torch.as_tensor(phi_matrix, dtype=self.dtype, device=self.device).detach()
        split = self.splits[str(split_name)]
        component_series = self.y_series @ phi_matrix.T
        component_forecast = self._forecast(
            component_series,
            split.context_indices,
            allow_grad=False,
            create_graph=False,
        ).to(dtype=self.dtype, device=self.device)

        k = int(phi_matrix.shape[0])
        constraint = torch.cat(
            [-phi_matrix, torch.eye(k, dtype=self.dtype, device=self.device)],
            dim=1,
        )
        w_blocks = []
        sigma_blocks = []
        for horizon_idx in range(self.pred_len):
            original_residual = split.target_all[:, horizon_idx, :] - split.yhat_nat[:, horizon_idx, :]
            component_residual = (
                split.target_all[:, horizon_idx, :] @ phi_matrix.T
                - component_forecast[:, horizon_idx, :]
            )
            residual = torch.cat([original_residual, component_residual], dim=1)
            w_full = ledoit_wolf_cov(residual)
            w_full = spd_project(w_full, _floor_from_trace(w_full, self.n_all + k))

            wc_t = w_full @ constraint.T
            middle = constraint @ wc_t
            middle = spd_project(middle, _floor_from_trace(middle, k))
            projection = (
                torch.eye(self.n_all + k, dtype=self.dtype, device=self.device)
                - wc_t @ torch.linalg.solve(middle, constraint)
            )
            sigma_aug = projection @ w_full @ projection.T
            sigma_original = sigma_aug[: self.n_all, : self.n_all]
            sigma_original = 0.5 * (sigma_original + sigma_original.T)

            w_blocks.append(w_full)
            sigma_blocks.append(sigma_original)

        return {
            "split": str(split_name),
            "mode": "flap_projection",
            "k": k,
            "Phi": phi_matrix,
            "W": w_blocks,
            "Sigma": sigma_blocks,
        }

    def _project_flap_forecasts(self, original_forecast, component_forecast, phi_matrix, w_full):
        k = int(phi_matrix.shape[0])
        constraint = torch.cat(
            [-phi_matrix, torch.eye(k, dtype=self.dtype, device=self.device)],
            dim=1,
        )
        w_full = w_full.to(dtype=self.dtype, device=self.device)
        wc_t = w_full @ constraint.T
        middle = constraint @ wc_t
        middle = spd_project(middle, _floor_from_trace(middle, k))
        z_hat = torch.cat([original_forecast, component_forecast], dim=1)
        rhs = z_hat @ constraint.T
        lagrange = torch.linalg.solve(middle, rhs.T).T
        projected = z_hat - lagrange @ wc_t.T
        return projected[:, : self.n_all], projected[:, self.n_all :]

    def evaluate_flap_projection(self, split_name, fixed_stats=None, phi_matrix=None, return_projected=False):
        split_name = str(split_name)
        if phi_matrix is None or phi_matrix.numel() == 0 or int(phi_matrix.shape[0]) == 0:
            result = dict(self.baseline[split_name])
            if return_projected:
                details = self.evaluate_baseline_detailed(split_name)
                result["pred_all"] = details["pred_all"]
                result["pred_comp"] = torch.zeros(
                    (int(self.splits[split_name].origins.numel()), self.pred_len, 0),
                    dtype=self.dtype,
                    device=self.device,
                )
            return result

        phi_matrix = torch.as_tensor(phi_matrix, dtype=self.dtype, device=self.device)
        if fixed_stats is None:
            fixed_stats = self.estimate_flap_projection_stats(phi_matrix=phi_matrix, split_name="cov")

        split = self.splits[split_name]
        component_series = self.y_series @ phi_matrix.T
        component_forecast = self._forecast(
            component_series,
            split.context_indices,
            allow_grad=False,
            create_graph=False,
        ).to(dtype=self.dtype, device=self.device)

        n_origins = int(split.origins.numel())
        k = int(phi_matrix.shape[0])
        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        sigma_blocks = []
        pred_all_tensor = None
        pred_comp_tensor = None
        if return_projected:
            pred_all_tensor = torch.zeros((n_origins, self.pred_len, self.n_all), dtype=self.dtype, device=self.device)
            pred_comp_tensor = torch.zeros((n_origins, self.pred_len, k), dtype=self.dtype, device=self.device)

        for horizon_idx in range(self.pred_len):
            pred_all_h, pred_comp_h = self._project_flap_forecasts(
                original_forecast=split.yhat_nat[:, horizon_idx, :],
                component_forecast=component_forecast[:, horizon_idx, :],
                phi_matrix=phi_matrix,
                w_full=fixed_stats["W"][horizon_idx],
            )
            diff_h = pred_all_h - split.target_all[:, horizon_idx, :]
            per_h_losses.append(torch.mean(_weighted_quadratic_loss(diff_h, self.q_matrix)))
            pred_all_rows.append(pred_all_h)
            true_all_rows.append(split.target_all[:, horizon_idx, :])
            sigma_blocks.append(fixed_stats["Sigma"][horizon_idx].to(dtype=self.dtype, device=self.device))
            if return_projected:
                pred_all_tensor[:, horizon_idx, :] = pred_all_h
                pred_comp_tensor[:, horizon_idx, :] = pred_comp_h

        loss_tensor = torch.mean(torch.stack(per_h_losses))
        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        gain_ana = 0.0
        for horizon_idx in range(self.pred_len):
            gain_ana += float(torch.trace(self.q_matrix @ (self.wyy[horizon_idx] - sigma_blocks[horizon_idx])).item())
        gain_ana /= float(self.pred_len)

        result = {
            "loss": float(loss_tensor.item()),
            "G_emp": float(self.baseline[split_name]["loss"] - loss_tensor.item()),
            "G_ana": float(gain_ana),
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "Sigma": sigma_blocks,
            "W": list(fixed_stats.get("W", [])),
        }
        if return_projected:
            result["pred_all"] = pred_all_tensor
            result["pred_comp"] = pred_comp_tensor
        return result

    def _context_target_indices_for_bounds(self, start, end):
        context_offsets = torch.arange(self.seq_len, device=self.device, dtype=torch.long)
        target_offsets = torch.arange(1, self.pred_len + 1, device=self.device, dtype=torch.long)
        origin_start = max(int(start), self.seq_len - 1)
        origin_stop = int(end) - self.pred_len
        if origin_stop <= origin_start:
            raise ValueError(
                "Stats bounds have no feasible forecast origins with "
                f"seq_len={self.seq_len} and pred_len={self.pred_len}. "
                f"Bounds are start={int(start)}, end={int(end)}, "
                f"origin_start={origin_start}, origin_stop={origin_stop}."
            )
        origins = torch.arange(origin_start, origin_stop, device=self.device, dtype=torch.long)
        context_indices = origins[:, None] - (self.seq_len - 1) + context_offsets[None, :]
        target_indices = origins[:, None] + target_offsets[None, :]
        return context_indices, target_indices

    def _natural_residuals_for_stats(self, split_name, pool_horizons=False):
        split_key = str(split_name).strip().lower()
        pool_horizons = bool(pool_horizons)
        cache_key = (split_key, pool_horizons)
        cached = self._natural_residual_cache.get(cache_key)
        if cached is not None:
            return cached

        if split_key == "train":
            start = self.splits["cov"].start
            end = self.splits["search"].end
            context_indices, target_indices = self._context_target_indices_for_bounds(start, end)
            yhat_nat = self._forecast(self.y_series, context_indices).to(dtype=self.dtype, device=self.device)
            target_all = self.y_series[target_indices]
        else:
            split = self.splits[split_key]
            if split.yhat_nat is None:
                raise RuntimeError(f"Natural forecasts have not been precomputed for split={split_key}.")
            yhat_nat = split.yhat_nat
            target_all = split.target_all

        residual = target_all - yhat_nat
        if pool_horizons:
            residual = residual.reshape(-1, self.n_all)
        self._natural_residual_cache[cache_key] = residual
        return residual

    def estimate_natural_reconciliation_stats(self, variant="full_cov", split_name="cov", pool_horizons=False):
        variant_key = str(variant).strip().lower().replace("-", "_")
        if variant_key in {"wls", "wlsdiag"}:
            variant_key = "wls_diag"
        if variant_key in {"full", "fullcov", "mint"}:
            variant_key = "full_cov"
        if variant_key in {"var", "mintvar"}:
            variant_key = "wls_diag"
        if variant_key in {"shr", "shrink", "shrinkage", "mintshr", "mintshrinkage"}:
            variant_key = "shrinkage"
        if variant_key not in {"ols", "wls_diag", "full_cov", "shrinkage"}:
            raise ValueError(f"Unknown natural reconciliation variant: {variant}")

        split_key = str(split_name).strip().lower()
        w_blocks = []
        sigma_blocks = []
        p_blocks = []
        eye_all = torch.eye(self.n_all, dtype=self.dtype, device=self.device)

        def build_weight(residual, horizon_idx=None):
            if variant_key == "ols":
                return eye_all
            if variant_key == "full_cov" and horizon_idx is not None and split_key == "cov" and not pool_horizons:
                return self.wyy[horizon_idx].to(dtype=self.dtype, device=self.device)
            if variant_key == "wls_diag":
                cov_h = ledoit_wolf_cov(residual)
                w_h = torch.diag(torch.diag(cov_h))
            elif variant_key == "shrinkage":
                w_h = ledoit_wolf_cov(residual)
            else:
                cov_h = sample_cov(residual)
                w_h = shrink_cov(cov_h, num_samples=residual.shape[0])
            return spd_project(0.5 * (w_h + w_h.T), _floor_from_trace(w_h, self.n_all))

        def append_projection(w_h):
            w_inv_s = torch.linalg.solve(w_h, self.S)
            precision = self.S.T @ w_inv_s
            sigma_h = stable_spd_inverse(precision)
            p_h = sigma_h @ w_inv_s.T
            w_blocks.append(w_h)
            sigma_blocks.append(sigma_h)
            p_blocks.append(p_h)

        if bool(pool_horizons):
            residual = self._natural_residuals_for_stats(split_key, pool_horizons=True)
            w_shared = build_weight(residual)
            w_inv_s = torch.linalg.solve(w_shared, self.S)
            precision = self.S.T @ w_inv_s
            sigma_shared = stable_spd_inverse(precision)
            p_shared = sigma_shared @ w_inv_s.T
            for _ in range(self.pred_len):
                w_blocks.append(w_shared)
                sigma_blocks.append(sigma_shared)
                p_blocks.append(p_shared)
        else:
            residual_tensor = self._natural_residuals_for_stats(split_key, pool_horizons=False)
            for horizon_idx in range(self.pred_len):
                w_h = build_weight(residual_tensor[:, horizon_idx, :], horizon_idx=horizon_idx)
                append_projection(w_h)

        return {
            "split": str(split_name),
            "variant": variant_key,
            "W": w_blocks,
            "Sigma": sigma_blocks,
            "P": p_blocks,
        }

    def evaluate_natural_reconciliation(self, split_name, fixed_stats=None, variant="full_cov"):
        split_name = str(split_name)
        if fixed_stats is None:
            fixed_stats = self.estimate_natural_reconciliation_stats(variant=variant, split_name="cov")

        split = self.splits[split_name]
        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        for horizon_idx in range(self.pred_len):
            p_h = fixed_stats["P"][horizon_idx].to(dtype=self.dtype, device=self.device)
            pred_bottom = split.yhat_nat[:, horizon_idx, :] @ p_h.T
            pred_all = pred_bottom @ self.S.T
            diff = pred_all - split.target_all[:, horizon_idx, :]
            per_h_losses.append(torch.mean(_weighted_quadratic_loss(diff, self.q_matrix)))
            pred_all_rows.append(pred_all)
            true_all_rows.append(split.target_all[:, horizon_idx, :])

        loss_tensor = torch.mean(torch.stack(per_h_losses))
        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        return {
            "loss": float(loss_tensor.item()),
            "G_emp": float(self.baseline[split_name]["loss"] - loss_tensor.item()),
            "G_ana": 0.0,
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "Sigma": list(fixed_stats.get("Sigma", [])),
        }

    def evaluate_candidate_with_fixed_stats(
        self,
        split_name,
        fixed_stats=None,
        u_matrix=None,
        v_matrix=None,
        return_tensor=False,
        create_graph=False,
    ):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=v_matrix)
        split_name = str(split_name)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            baseline = self.baseline[split_name]
            if return_tensor:
                baseline_loss = torch.as_tensor(baseline["loss"], dtype=self.dtype, device=self.device)
                return {
                    "loss": baseline_loss,
                    "G_emp": torch.zeros((), dtype=self.dtype, device=self.device),
                    "G_ana": torch.zeros((), dtype=self.dtype, device=self.device),
                    "Sigma": list(self.sigma0),
                }
            return {
                "loss": baseline["loss"],
                "G_emp": baseline["G_emp"],
                "G_ana": baseline["G_ana"],
                "rmse": dict(baseline["rmse"]),
                "Sigma": list(self.sigma0),
            }

        if fixed_stats is None:
            fixed_stats = self.estimate_augmented_stats(u_matrix=u_matrix, split_name="cov")

        split = self.splits[split_name]
        allow_grad = bool(return_tensor or create_graph or u_matrix.requires_grad)
        chat = self._forecast(
            self.bottom_series @ u_matrix,
            split.context_indices,
            allow_grad=allow_grad,
            create_graph=create_graph,
        ).to(dtype=self.dtype, device=self.device)
        h_aug = torch.cat([self.S, u_matrix.T], dim=0)

        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        sigma_blocks = []

        for horizon_idx in range(self.pred_len):
            w_full = fixed_stats["W"][horizon_idx].to(dtype=self.dtype, device=self.device)
            w_inv_h = torch.linalg.solve(w_full, h_aug)
            precision = h_aug.T @ w_inv_h
            sigma_h = stable_spd_inverse(precision)
            recon_map = sigma_h @ w_inv_h.T

            z_hat = torch.cat([split.yhat_nat[:, horizon_idx, :], chat[:, horizon_idx, :]], dim=1)
            pred_bottom = z_hat @ recon_map.T
            pred_all = pred_bottom @ self.S.T
            diff = pred_all - split.target_all[:, horizon_idx, :]

            per_h_losses.append(torch.mean(_weighted_quadratic_loss(diff, self.q_matrix)))
            pred_all_rows.append(pred_all)
            true_all_rows.append(split.target_all[:, horizon_idx, :])
            sigma_blocks.append(sigma_h)

        loss_tensor = torch.mean(torch.stack(per_h_losses))
        gain_tensor = torch.as_tensor(self.baseline[split_name]["loss"], dtype=self.dtype, device=self.device) - loss_tensor

        if return_tensor:
            gain_ana = torch.zeros((), dtype=self.dtype, device=self.device)
            for horizon_idx in range(self.pred_len):
                gain_ana = gain_ana + torch.trace(self.sqs_matrix @ (self.sigma0[horizon_idx] - sigma_blocks[horizon_idx]))
            gain_ana = gain_ana / float(self.pred_len)
            return {
                "loss": loss_tensor,
                "G_emp": gain_tensor,
                "G_ana": gain_ana,
                "Sigma": sigma_blocks,
            }

        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        gain_ana = 0.0
        for horizon_idx in range(self.pred_len):
            gain_ana += float(torch.trace(self.sqs_matrix @ (self.sigma0[horizon_idx] - sigma_blocks[horizon_idx])).item())
        gain_ana /= float(self.pred_len)
        return {
            "loss": float(loss_tensor.item()),
            "G_emp": float(gain_tensor.item()),
            "G_ana": float(gain_ana),
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "Sigma": sigma_blocks,
        }

    def direct_gain_objective(self, v_matrix, split_name="search", fixed_stats=None, create_graph=False):
        return self.evaluate_candidate_with_fixed_stats(
            split_name=split_name,
            fixed_stats=fixed_stats,
            v_matrix=v_matrix,
            return_tensor=True,
            create_graph=create_graph,
        )

    def evaluate_auxiliary_predictability(
        self,
        split_name,
        u_matrix=None,
        v_matrix=None,
        return_tensor=False,
        create_graph=False,
    ):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=v_matrix)
        split_name = str(split_name)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            if return_tensor:
                return {
                    "loss": zero,
                    "score": zero,
                    "k": 0,
                }
            return {
                "loss": 0.0,
                "score": 0.0,
                "rmse": 0.0,
                "k": 0,
            }

        split = self.splits[split_name]
        allow_grad = bool(return_tensor or create_graph or u_matrix.requires_grad)
        chat = self._forecast(
            self.bottom_series @ u_matrix,
            split.context_indices,
            allow_grad=allow_grad,
            create_graph=create_graph,
        ).to(dtype=self.dtype, device=self.device)

        per_h_losses = []
        residual_rows = []
        for horizon_idx in range(self.pred_len):
            error = split.target_bottom[:, horizon_idx, :] @ u_matrix - chat[:, horizon_idx, :]
            per_h_losses.append(torch.mean(torch.sum(error * error, dim=1)))
            residual_rows.append(error)

        loss_tensor = torch.mean(torch.stack(per_h_losses))
        score_tensor = -loss_tensor
        if return_tensor:
            return {
                "loss": loss_tensor,
                "score": score_tensor,
                "k": int(u_matrix.shape[1]),
            }

        stacked_residual = torch.cat(residual_rows, dim=0)
        rmse = torch.sqrt(torch.mean(stacked_residual * stacked_residual))
        return {
            "loss": float(loss_tensor.item()),
            "score": float(score_tensor.item()),
            "rmse": float(rmse.item()),
            "k": int(u_matrix.shape[1]),
        }

    def evaluate_auxiliary_predictability_detailed(
        self,
        split_name,
        u_matrix=None,
        v_matrix=None,
    ):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=v_matrix)
        split_name = str(split_name)
        split = self.splits[split_name]
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            return {
                "loss": 0.0,
                "score": 0.0,
                "rmse": 0.0,
                "k": 0,
                "per_h_loss": torch.zeros((self.pred_len,), dtype=self.dtype, device=self.device),
                "per_origin_per_horizon_loss": torch.zeros(
                    (int(split.origins.numel()), self.pred_len),
                    dtype=self.dtype,
                    device=self.device,
                ),
            }

        chat = self._forecast(
            self.bottom_series @ u_matrix,
            split.context_indices,
            allow_grad=False,
            create_graph=False,
        ).to(dtype=self.dtype, device=self.device)

        per_h_losses = []
        per_origin_per_horizon_loss = torch.zeros(
            (int(split.origins.numel()), self.pred_len),
            dtype=self.dtype,
            device=self.device,
        )
        residual_rows = []
        for horizon_idx in range(self.pred_len):
            error = split.target_bottom[:, horizon_idx, :] @ u_matrix - chat[:, horizon_idx, :]
            losses_h = torch.sum(error * error, dim=1)
            per_h_losses.append(torch.mean(losses_h))
            per_origin_per_horizon_loss[:, horizon_idx] = losses_h
            residual_rows.append(error)

        per_h_loss = torch.stack(per_h_losses)
        stacked_residual = torch.cat(residual_rows, dim=0)
        rmse = torch.sqrt(torch.mean(stacked_residual * stacked_residual))
        loss = float(torch.mean(per_h_loss).item())
        return {
            "loss": loss,
            "score": -loss,
            "rmse": float(rmse.item()),
            "k": int(u_matrix.shape[1]),
            "per_h_loss": per_h_loss,
            "per_origin_per_horizon_loss": per_origin_per_horizon_loss,
        }

    def predictability_objective(self, v_matrix, split_name="search", create_graph=False):
        return self.evaluate_auxiliary_predictability(
            split_name=split_name,
            v_matrix=v_matrix,
            return_tensor=True,
            create_graph=create_graph,
        )

    def evaluate_candidate(self, u_matrix, split_name):
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            baseline = self.baseline[split_name]
            return {
                "loss": baseline["loss"],
                "G_emp": baseline["G_emp"],
                "G_ana": baseline["G_ana"],
                "rmse": dict(baseline["rmse"]),
                "R": [],
                "K": [],
                "Sigma": list(self.sigma0),
            }

        fixed_stats = self.estimate_augmented_stats(u_matrix=u_matrix, split_name=str(split_name))
        result = self.evaluate_candidate_with_fixed_stats(
            split_name=str(split_name),
            fixed_stats=fixed_stats,
            u_matrix=u_matrix,
        )
        result["R"] = list(fixed_stats.get("R", []))
        result["K"] = list(fixed_stats.get("K", []))
        return result

    def evaluate_candidate_detailed(self, split_name, fixed_stats=None, u_matrix=None, v_matrix=None):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=v_matrix)
        split_name = str(split_name)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) == 0:
            return self.evaluate_baseline_detailed(split_name)

        if fixed_stats is None:
            fixed_stats = self.estimate_augmented_stats(u_matrix=u_matrix, split_name="cov")

        split = self.splits[split_name]
        chat = self._forecast(
            self.bottom_series @ u_matrix,
            split.context_indices,
            allow_grad=False,
            create_graph=False,
        ).to(dtype=self.dtype, device=self.device)
        h_aug = torch.cat([self.S, u_matrix.T], dim=0)
        n_origins = int(split.origins.numel())

        pred_all = torch.zeros((n_origins, self.pred_len, self.n_all), dtype=self.dtype, device=self.device)
        pred_bottom = torch.zeros((n_origins, self.pred_len, self.n_bottom), dtype=self.dtype, device=self.device)
        per_origin_per_horizon_loss = torch.zeros((n_origins, self.pred_len), dtype=self.dtype, device=self.device)
        per_h_losses = []
        sigma_blocks = []

        for horizon_idx in range(self.pred_len):
            w_full = fixed_stats["W"][horizon_idx].to(dtype=self.dtype, device=self.device)
            w_inv_h = torch.linalg.solve(w_full, h_aug)
            precision = h_aug.T @ w_inv_h
            sigma_h = stable_spd_inverse(precision)
            recon_map = sigma_h @ w_inv_h.T

            z_hat = torch.cat([split.yhat_nat[:, horizon_idx, :], chat[:, horizon_idx, :]], dim=1)
            pred_bottom_h = z_hat @ recon_map.T
            pred_all_h = pred_bottom_h @ self.S.T
            diff_h = pred_all_h - split.target_all[:, horizon_idx, :]
            losses_h = _weighted_quadratic_loss(diff_h, self.q_matrix)

            pred_all[:, horizon_idx, :] = pred_all_h
            pred_bottom[:, horizon_idx, :] = pred_bottom_h
            per_origin_per_horizon_loss[:, horizon_idx] = losses_h
            per_h_losses.append(torch.mean(losses_h))
            sigma_blocks.append(sigma_h)

        per_h_loss = torch.stack(per_h_losses)
        baseline_details = self.evaluate_baseline_detailed(split_name)
        per_h_gain_emp = baseline_details["per_h_loss"] - per_h_loss
        per_h_gain_ana = torch.stack(
            [
                torch.trace(self.sqs_matrix @ (self.sigma0[horizon_idx] - sigma_blocks[horizon_idx]))
                for horizon_idx in range(self.pred_len)
            ]
        )
        stacked_pred = pred_all.reshape(-1, self.n_all)
        stacked_true = split.target_all.reshape(-1, self.n_all)
        loss = float(torch.mean(per_h_loss).item())
        return {
            "loss": loss,
            "G_emp": float(self.baseline[split_name]["loss"] - loss),
            "G_ana": float(torch.mean(per_h_gain_ana).item()),
            "rmse": self._compute_error_metrics(
                stacked_pred,
                stacked_true,
                self.n_upper,
                subset_indices=self.reported_series_indices,
                subset_label=self.reported_series_label,
            ),
            "R": list(fixed_stats.get("R", [])),
            "K": list(fixed_stats.get("K", [])),
            "Sigma": sigma_blocks,
            "pred_all": pred_all,
            "pred_bottom": pred_bottom,
            "true_all": split.target_all.clone(),
            "true_bottom": split.target_bottom.clone(),
            "per_origin_per_horizon_loss": per_origin_per_horizon_loss,
            "per_h_loss": per_h_loss,
            "per_h_gain_emp": per_h_gain_emp,
            "per_h_gain_ana": per_h_gain_ana,
            "baseline_loss": float(self.baseline[split_name]["loss"]),
        }

    def evaluate_marginal_gain_blocks(
        self,
        split_name,
        candidate_stats,
        candidate_v,
        reference_stats=None,
        reference_v=None,
        num_blocks=1,
        min_gain=0.0,
    ):
        split_name = str(split_name)
        candidate_details = self.evaluate_candidate_detailed(
            split_name,
            fixed_stats=candidate_stats,
            v_matrix=candidate_v,
        )
        reference_details = self.evaluate_candidate_detailed(
            split_name,
            fixed_stats=reference_stats,
            v_matrix=reference_v,
        )
        candidate_losses = candidate_details["per_origin_per_horizon_loss"]
        reference_losses = reference_details["per_origin_per_horizon_loss"]
        if candidate_losses.shape != reference_losses.shape:
            raise ValueError(
                "Candidate/reference validation losses must have matching shapes; "
                f"got {tuple(candidate_losses.shape)} and {tuple(reference_losses.shape)}."
            )

        n_origins = int(candidate_losses.shape[0])
        block_count = max(1, min(int(num_blocks), n_origins))
        gains = []
        for block_idx in range(block_count):
            start = (block_idx * n_origins) // block_count
            end = ((block_idx + 1) * n_origins) // block_count
            if end <= start:
                continue
            block_gain = torch.mean(reference_losses[start:end] - candidate_losses[start:end])
            gains.append(float(block_gain.item()))

        threshold = float(min_gain)
        positive_count = sum(1 for gain in gains if gain > threshold)
        return {
            "block_count": int(len(gains)),
            "positive_count": int(positive_count),
            "min_gain": threshold,
            "gains": gains,
            "mean_gain": float(np.mean(gains)) if gains else 0.0,
        }

    def summarize_single_direction_diagnostics(self, u_matrix, eval_split="test", stats_split="cov"):
        u_matrix = self._resolve_u_matrix(u_matrix=u_matrix, v_matrix=None)
        if u_matrix is None or u_matrix.numel() == 0 or int(u_matrix.shape[1]) != 1:
            raise ValueError("summarize_single_direction_diagnostics expects a single direction [n_bottom, 1].")

        fixed_stats = self.estimate_augmented_stats(u_matrix=u_matrix, split_name=str(stats_split))
        candidate_eval = self.evaluate_candidate_detailed(
            split_name=str(eval_split),
            fixed_stats=fixed_stats,
            u_matrix=u_matrix,
        )
        predictability_eval = self.evaluate_auxiliary_predictability_detailed(
            split_name=str(eval_split),
            u_matrix=u_matrix,
        )

        k_terms = []
        r_terms = []
        for horizon_idx in range(self.pred_len):
            k_h = fixed_stats["K"][horizon_idx]
            wyy_h = fixed_stats["W"][horizon_idx][: self.n_all, : self.n_all]
            solved = torch.linalg.solve(wyy_h, k_h)
            k_terms.append(torch.trace(k_h.T @ solved))
            r_terms.append(torch.trace(fixed_stats["R"][horizon_idx]))

        return {
            "predictability_loss": predictability_eval["per_h_loss"],
            "K_term": torch.stack(k_terms),
            "R_term": torch.stack(r_terms),
            "analytic_gain_h": candidate_eval["per_h_gain_ana"],
            "empirical_gain_h": candidate_eval["per_h_gain_emp"],
        }


def _forecaster_used_math_sdpa(problem):
    return bool(getattr(problem.forecaster, "used_math_sdpa", False))


def _empty_stiefel(n_bottom, device, dtype):
    return torch.zeros((int(n_bottom), 0), device=device, dtype=dtype)


def _stack_direction(base_v, direction):
    if base_v is None or base_v.numel() == 0:
        return direction
    return torch.cat([base_v, direction], dim=1)


def _random_orthogonal_direction(base_v, n_bottom, device, dtype, generator=None):
    if base_v is None:
        base_v = _empty_stiefel(n_bottom, device=device, dtype=dtype)
    while True:
        direction = torch.randn((int(n_bottom), 1), device=device, dtype=dtype, generator=generator)
        if base_v.numel():
            direction = direction - base_v @ (base_v.T @ direction)
        norm = torch.norm(direction)
        if norm > 1e-10:
            return direction / norm


def _normalize_stagewise_direction(base_v, direction, generator=None):
    n_bottom = int(direction.shape[0])
    if base_v is None:
        base_v = _empty_stiefel(n_bottom, device=direction.device, dtype=direction.dtype)
    projected = direction
    if base_v.numel():
        projected = projected - base_v @ (base_v.T @ projected)
    norm = torch.norm(projected)
    if norm <= 1e-10:
        return _random_orthogonal_direction(base_v, n_bottom=n_bottom, device=direction.device, dtype=direction.dtype, generator=generator)
    return projected / norm


def _riemannian_gradient(v_matrix, objective, create_graph=False):
    grad_e = torch.autograd.grad(objective, v_matrix, create_graph=create_graph, retain_graph=create_graph)[0]
    return proj_tangent(v_matrix, grad_e)


def _radius_from_scale(scale, k):
    return float(scale) * math.sqrt(float(max(1, int(k))))


def _trace_row_defaults(phase, used_math_sdpa, **extra):
    row = {
        "phase": str(phase),
        "direction_idx": np.nan,
        "restart": np.nan,
        "pred_gain": np.nan,
        "act_gain": np.nan,
        "rho": np.nan,
        "radius": np.nan,
        "select_gain": np.nan,
        "used_math_sdpa": int(bool(used_math_sdpa)),
    }
    row.update(extra)
    return row


def _required_positive_blocks(block_count, min_positive_fraction):
    block_count = int(max(1, block_count))
    fraction = float(min_positive_fraction)
    return int(min(block_count, max(1, math.ceil(block_count * fraction))))


def _run_direct_stagewise_restart(
    problem,
    current_v,
    direction_idx,
    restart_idx,
    outer_loops,
    inner_steps,
    stagewise_lr,
    generator=None,
):
    direction = _random_orthogonal_direction(
        current_v,
        n_bottom=problem.n_bottom,
        device=problem.device,
        dtype=problem.dtype,
        generator=generator,
    )
    candidate_v = _stack_direction(current_v, direction)
    best_v = candidate_v.detach().clone()
    best_stats = problem.estimate_augmented_stats(v_matrix=candidate_v, split_name="cov")
    best_search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=best_stats, v_matrix=candidate_v)
    prev_search_gain = float(best_search_eval["G_emp"])
    total_candidate_evals = 1
    trace_rows = []

    for outer_idx in range(1, int(max(1, outer_loops)) + 1):
        fixed_stats = problem.estimate_augmented_stats(v_matrix=candidate_v, split_name="cov")
        for _ in range(int(max(1, inner_steps))):
            v_var = candidate_v.detach().clone().requires_grad_(True)
            objective = problem.direct_gain_objective(
                v_var,
                split_name="search",
                fixed_stats=fixed_stats,
                create_graph=False,
            )["G_emp"]
            grad_r = _riemannian_gradient(v_var, objective, create_graph=False)
            grad_dir = grad_r[:, -1:]
            grad_norm = torch.norm(grad_dir)
            if grad_norm <= 1e-12:
                break
            direction = _normalize_stagewise_direction(
                current_v,
                direction + float(stagewise_lr) * (grad_dir.detach() / grad_norm.detach()),
                generator=generator,
            )
            candidate_v = _stack_direction(current_v, direction)

        candidate_stats = problem.estimate_augmented_stats(v_matrix=candidate_v, split_name="cov")
        candidate_search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=candidate_stats, v_matrix=candidate_v)
        total_candidate_evals += 1
        act_gain = float(candidate_search_eval["G_emp"] - prev_search_gain)
        prev_search_gain = float(candidate_search_eval["G_emp"])
        trace_rows.append(
            _trace_row_defaults(
                phase="stagewise",
                used_math_sdpa=_forecaster_used_math_sdpa(problem),
                iter=int(outer_idx),
                direction_idx=int(direction_idx),
                restart=int(restart_idx),
                act_gain=float(act_gain),
                search_gain=float(candidate_search_eval["G_emp"]),
                k_effective=int(candidate_v.shape[1]),
            )
        )
        if candidate_search_eval["G_emp"] > best_search_eval["G_emp"]:
            best_v = candidate_v.detach().clone()
            best_stats = candidate_stats
            best_search_eval = candidate_search_eval

    best_val_eval = problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=best_stats, v_matrix=best_v)
    total_candidate_evals += 1
    return {
        "V": best_v,
        "stats": best_stats,
        "search_eval": best_search_eval,
        "val_eval": best_val_eval,
        "trace": trace_rows,
        "total_candidate_evals": int(total_candidate_evals),
    }


def build_objective_surrogate(v_matrix, objective_fn, basis_dim, previous_step=None, generator=None):
    basis = build_local_basis(v_matrix, basis_dim, previous_step=previous_step, generator=generator)
    if not basis:
        zero = torch.zeros((0, 0), dtype=v_matrix.dtype, device=v_matrix.device)

        def surrogate(alpha):
            del alpha
            return torch.zeros((), dtype=v_matrix.dtype, device=v_matrix.device)

        return basis, surrogate, zero, torch.zeros((0,), dtype=v_matrix.dtype, device=v_matrix.device)

    v_var = v_matrix.detach().clone().requires_grad_(True)
    objective = objective_fn(v_var)
    grad_r = _riemannian_gradient(v_var, objective, create_graph=True)
    grad_coeff = torch.stack([torch.sum(grad_r * direction) for direction in basis])

    hessian = torch.zeros((len(basis), len(basis)), dtype=v_matrix.dtype, device=v_matrix.device)
    for basis_idx, direction in enumerate(basis):
        hvp_e = torch.autograd.grad(
            torch.sum(grad_r * direction),
            v_var,
            retain_graph=(basis_idx + 1) < len(basis),
            create_graph=False,
        )[0]
        hvp_r = proj_tangent(v_var, hvp_e)
        for inner_idx, left_direction in enumerate(basis):
            hessian[inner_idx, basis_idx] = torch.sum(left_direction * hvp_r)
    hessian = 0.5 * (hessian + hessian.T)

    objective_detached = objective.detach()
    grad_coeff = grad_coeff.detach()
    hessian = hessian.detach()

    def surrogate(alpha):
        if len(basis) == 0:
            return objective_detached
        alpha = alpha.to(dtype=v_matrix.dtype, device=v_matrix.device)
        linear = torch.dot(grad_coeff, alpha)
        quad = 0.5 * torch.einsum("i,ij,j->", alpha, hessian, alpha)
        return objective_detached + linear + quad

    return basis, surrogate, hessian, grad_coeff


def build_direct_gain_surrogate(problem, v_matrix, fixed_stats, basis_dim, previous_step=None, generator=None):
    return build_objective_surrogate(
        v_matrix=v_matrix,
        objective_fn=lambda v_var: problem.direct_gain_objective(
            v_var,
            split_name="search",
            fixed_stats=fixed_stats,
            create_graph=True,
        )["G_emp"],
        basis_dim=basis_dim,
        previous_step=previous_step,
        generator=generator,
    )


def build_predictability_surrogate(problem, v_matrix, basis_dim, previous_step=None, generator=None):
    return build_objective_surrogate(
        v_matrix=v_matrix,
        objective_fn=lambda v_var: problem.predictability_objective(
            v_var,
            split_name="search",
            create_graph=True,
        )["score"],
        basis_dim=basis_dim,
        previous_step=previous_step,
        generator=generator,
    )


def run_direct_gain_joint_refinement(
    problem,
    v0,
    max_iter,
    basis_dim,
    radius_init_scale,
    radius_max_scale,
    radius_min_scale,
    solver_lr,
    generator=None,
):
    v_matrix = v0.clone()
    if v_matrix.numel() == 0 or int(v_matrix.shape[1]) == 0:
        baseline = problem.baseline["search"]
        return {
            "V": v_matrix,
            "stats": {"W": list(problem.wyy), "Sigma": list(problem.sigma0), "k": 0},
            "search_eval": baseline,
            "accepted_steps": 0,
            "total_candidate_evals": 0,
            "trace": [],
        }

    cur_stats = problem.estimate_augmented_stats(v_matrix=v_matrix, split_name="cov")
    cur_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=cur_stats, v_matrix=v_matrix)
    total_candidate_evals = 1
    delta = _radius_from_scale(radius_init_scale, v_matrix.shape[1])
    delta_max = _radius_from_scale(radius_max_scale, v_matrix.shape[1])
    delta_min = _radius_from_scale(radius_min_scale, v_matrix.shape[1])
    previous_step = None
    n_reject = 0
    accepted_gains = []
    accepted_steps = 0
    trace_rows = []

    for iter_idx in range(1, int(max(0, max_iter)) + 1):
        if _should_stop(delta, delta_min, n_reject, accepted_gains):
            break

        effective_basis_dim = min(int(max(1, basis_dim)), tangent_dimension(problem.n_bottom, v_matrix.shape[1]))
        basis, surrogate, _, _ = build_direct_gain_surrogate(
            problem=problem,
            v_matrix=v_matrix,
            fixed_stats=cur_stats,
            basis_dim=effective_basis_dim,
            previous_step=previous_step,
            generator=generator,
        )
        if not basis:
            break

        alpha_star, pred_best = solve_surrogate_ball(
            surrogate=surrogate,
            dim=len(basis),
            radius=delta,
            device=v_matrix.device,
            dtype=v_matrix.dtype,
            lr=float(solver_lr),
            generator=generator,
        )
        pred_zero = float(surrogate(torch.zeros((len(basis),), dtype=v_matrix.dtype, device=v_matrix.device)).item())
        pred_gain = float(pred_best - pred_zero)
        row = _trace_row_defaults(
            phase="joint",
            used_math_sdpa=_forecaster_used_math_sdpa(problem),
            iter=int(iter_idx),
            radius=float(delta),
            pred_gain=float(pred_gain),
            search_gain=float(cur_eval["G_emp"]),
            k_effective=int(v_matrix.shape[1]),
        )

        if pred_gain <= 0.0:
            delta *= 0.5
            n_reject += 1
            trace_rows.append(row)
            continue

        delta_v = combine_basis_step(basis, alpha_star)
        v_trial = qr_retr(v_matrix, delta_v)
        trial_stats = problem.estimate_augmented_stats(v_matrix=v_trial, split_name="cov")
        trial_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=trial_stats, v_matrix=v_trial)
        total_candidate_evals += 1

        act_gain = float(trial_eval["G_emp"] - cur_eval["G_emp"])
        rho = act_gain / (pred_gain + 1e-12)
        row["act_gain"] = float(act_gain)
        row["rho"] = float(rho)

        if act_gain > 0.0 and rho >= 0.1:
            v_matrix = v_trial
            cur_stats = trial_stats
            cur_eval = trial_eval
            previous_step = delta_v.detach().clone()
            accepted_steps += 1
            accepted_gains.append(act_gain)
            n_reject = 0
            row["accepted"] = 1
            row["search_gain"] = float(cur_eval["G_emp"])
        else:
            n_reject += 1
            row["accepted"] = 0

        if rho < 0.25:
            delta *= 0.5
        elif rho > 0.75 and float(torch.norm(alpha_star).item()) > 0.8 * float(delta):
            delta = min(2.0 * delta, delta_max)
        trace_rows.append(row)

    return {
        "V": v_matrix,
        "stats": cur_stats,
        "search_eval": cur_eval,
        "accepted_steps": int(accepted_steps),
        "total_candidate_evals": int(total_candidate_evals),
        "trace": trace_rows,
    }


def run_direct_gain_sweep(
    problem,
    k_values,
    seed=42,
    stagewise_restarts=8,
    stagewise_outer_loops=3,
    stagewise_inner_steps=5,
    stagewise_lr=0.05,
    joint_max_iter=10,
    radius_init_scale=0.1,
    radius_max_scale=0.5,
    radius_min_scale=1e-3,
    basis_dim=8,
    method_label="Regain",
    warm_start_per_k=None,
    val_block_count=1,
    val_block_min_positive_fraction=0.5,
    val_block_min_gain=0.0,
):
    all_traces = []
    per_k_records = []
    method_start = time.time()
    baseline_search = problem.baseline["search"]
    baseline_val = problem.baseline["val"]
    baseline_test = problem.baseline["test"]
    warm_start_by_k = {}
    if warm_start_per_k:
        for item in warm_start_per_k:
            try:
                warm_start_by_k[int(item["k"])] = item
            except Exception:
                continue

    for k_cap in [int(value) for value in k_values]:
        print(f"    [{method_label}] k={int(k_cap)} start")
        warm_start = warm_start_by_k.get(int(k_cap))
        if warm_start is not None:
            current_v = warm_start["V"].detach().clone()
            current_stats = warm_start["stats"]
            current_search_eval = warm_start["search_eval"]
            current_val_eval = warm_start["val_eval"]
            stagewise_accepts = int(warm_start.get("accepted_steps", current_v.shape[1]))
            print(
                f"    [{method_label}] k={int(k_cap)} warm start "
                f"search={current_search_eval['G_emp']:+.4f} val={current_val_eval['G_emp']:+.4f}"
            )
        else:
            current_v = _empty_stiefel(problem.n_bottom, device=problem.device, dtype=problem.dtype)
            current_stats = {"W": list(problem.wyy), "Sigma": list(problem.sigma0), "k": 0}
            current_search_eval = baseline_search
            current_val_eval = baseline_val
            stagewise_accepts = 0
        total_candidate_evals = 0

        if warm_start is None:
            for direction_idx in range(1, int(k_cap) + 1):
                restart_results = []
                for restart_idx in range(int(max(1, stagewise_restarts))):
                    generator = torch.Generator(device=problem.device)
                    generator.manual_seed(int(seed) + 100000 * int(k_cap) + 1000 * int(direction_idx) + int(restart_idx))
                    restart_result = _run_direct_stagewise_restart(
                        problem=problem,
                        current_v=current_v,
                        direction_idx=direction_idx,
                        restart_idx=restart_idx,
                        outer_loops=stagewise_outer_loops,
                        inner_steps=stagewise_inner_steps,
                        stagewise_lr=stagewise_lr,
                        generator=generator,
                    )
                    for row in restart_result["trace"]:
                        row.update(
                            {
                                "method": method_label,
                                "k_cap": int(k_cap),
                                "restart": int(restart_idx),
                            }
                        )
                    all_traces.extend(restart_result["trace"])
                    total_candidate_evals += int(restart_result["total_candidate_evals"])
                    restart_results.append(restart_result)

                best_restart = max(restart_results, key=lambda item: item["search_eval"]["G_emp"])
                select_gain = float(best_restart["val_eval"]["G_emp"] - current_val_eval["G_emp"])
                val_block_count_effective = 0
                val_block_positive_count = 0
                val_block_required_count = 0
                val_block_mean_gain = np.nan
                val_block_gains = ""
                accept_direction = select_gain > float(val_block_min_gain)
                if int(val_block_count) > 1:
                    block_summary = problem.evaluate_marginal_gain_blocks(
                        split_name="val",
                        candidate_stats=best_restart["stats"],
                        candidate_v=best_restart["V"],
                        reference_stats=current_stats,
                        reference_v=current_v,
                        num_blocks=int(val_block_count),
                        min_gain=float(val_block_min_gain),
                    )
                    val_block_count_effective = int(block_summary["block_count"])
                    val_block_positive_count = int(block_summary["positive_count"])
                    val_block_required_count = _required_positive_blocks(
                        val_block_count_effective,
                        val_block_min_positive_fraction,
                    )
                    val_block_mean_gain = float(block_summary["mean_gain"])
                    val_block_gains = ";".join(f"{gain:.6f}" for gain in block_summary["gains"])
                    accept_direction = bool(
                        accept_direction and val_block_positive_count >= val_block_required_count
                    )
                selection_row = _trace_row_defaults(
                    phase="stagewise-select",
                    used_math_sdpa=_forecaster_used_math_sdpa(problem),
                    direction_idx=int(direction_idx),
                    restart=np.nan,
                    act_gain=float(best_restart["search_eval"]["G_emp"] - current_search_eval["G_emp"]),
                    select_gain=float(select_gain),
                    search_gain=float(best_restart["search_eval"]["G_emp"]),
                    val_gain=float(best_restart["val_eval"]["G_emp"]),
                    accepted=int(accept_direction),
                    val_block_count=int(val_block_count_effective),
                    val_block_positive_count=int(val_block_positive_count),
                    val_block_required_count=int(val_block_required_count),
                    val_block_mean_gain=float(val_block_mean_gain),
                    val_block_gains=val_block_gains,
                    k_cap=int(k_cap),
                    k_effective=int(best_restart["V"].shape[1]),
                    method=method_label,
                )
                all_traces.append(selection_row)

                if accept_direction:
                    current_v = best_restart["V"]
                    current_stats = best_restart["stats"]
                    current_search_eval = best_restart["search_eval"]
                    current_val_eval = best_restart["val_eval"]
                    stagewise_accepts += 1
                else:
                    break

        generator = torch.Generator(device=problem.device)
        generator.manual_seed(int(seed) + 999999 * int(max(1, k_cap)))
        joint_result = run_direct_gain_joint_refinement(
            problem=problem,
            v0=current_v,
            max_iter=joint_max_iter,
            basis_dim=basis_dim,
            radius_init_scale=radius_init_scale,
            radius_max_scale=radius_max_scale,
            radius_min_scale=radius_min_scale,
            solver_lr=stagewise_lr,
            generator=generator,
        )
        for row in joint_result["trace"]:
            row.update(
                {
                    "method": method_label,
                    "k_cap": int(k_cap),
                }
            )
        all_traces.extend(joint_result["trace"])
        total_candidate_evals += int(joint_result["total_candidate_evals"])

        final_v = joint_result["V"]
        final_stats = joint_result["stats"]
        final_search_eval = joint_result["search_eval"] if final_v.numel() else baseline_search
        final_val_eval = (
            problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=final_stats, v_matrix=final_v)
            if final_v.numel()
            else baseline_val
        )
        final_test_eval = (
            problem.evaluate_candidate_with_fixed_stats("test", fixed_stats=final_stats, v_matrix=final_v)
            if final_v.numel()
            else baseline_test
        )
        if final_v.numel():
            total_candidate_evals += 2

        per_k_records.append(
            {
                "method": method_label,
                "k": int(k_cap),
                "k_cap": int(k_cap),
                "k_effective": int(final_v.shape[1]),
                "V": final_v,
                "U": problem.d_inv_half @ final_v,
                "search_eval": final_search_eval,
                "val_eval": final_val_eval,
                "test_eval": final_test_eval,
                "accepted_steps": int(stagewise_accepts + joint_result["accepted_steps"]),
                "total_candidate_evals": int(total_candidate_evals),
                "runtime_s": float(time.time() - method_start),
            }
        )
        print(
            f"    [{method_label}] k={int(k_cap)} done "
            f"search={final_search_eval['G_emp']:+.4f} "
            f"val={final_val_eval['G_emp']:+.4f} "
            f"test={final_test_eval['G_emp']:+.4f} "
            f"accepted={int(stagewise_accepts + joint_result['accepted_steps'])}"
        )

    selected = max(per_k_records, key=lambda item: item["val_eval"]["G_emp"])
    selected["selected_on"] = "val_gain"
    selected["trace"] = all_traces
    selected["per_k"] = per_k_records
    selected["runtime_s"] = float(time.time() - method_start)
    return selected


def _run_predictability_stagewise_restart(
    problem,
    current_v,
    direction_idx,
    restart_idx,
    outer_loops,
    inner_steps,
    stagewise_lr,
    generator=None,
):
    direction = _random_orthogonal_direction(
        current_v,
        n_bottom=problem.n_bottom,
        device=problem.device,
        dtype=problem.dtype,
        generator=generator,
    )
    candidate_v = _stack_direction(current_v, direction)
    best_v = candidate_v.detach().clone()
    best_search_eval = problem.evaluate_auxiliary_predictability("search", v_matrix=candidate_v)
    prev_search_score = float(best_search_eval["score"])
    total_candidate_evals = 1
    trace_rows = []

    for outer_idx in range(1, int(max(1, outer_loops)) + 1):
        for _ in range(int(max(1, inner_steps))):
            v_var = candidate_v.detach().clone().requires_grad_(True)
            objective = problem.predictability_objective(
                v_var,
                split_name="search",
                create_graph=False,
            )["score"]
            grad_r = _riemannian_gradient(v_var, objective, create_graph=False)
            grad_dir = grad_r[:, -1:]
            grad_norm = torch.norm(grad_dir)
            if grad_norm <= 1e-12:
                break
            direction = _normalize_stagewise_direction(
                current_v,
                direction + float(stagewise_lr) * (grad_dir.detach() / grad_norm.detach()),
                generator=generator,
            )
            candidate_v = _stack_direction(current_v, direction)

        candidate_search_eval = problem.evaluate_auxiliary_predictability("search", v_matrix=candidate_v)
        total_candidate_evals += 1
        act_gain = float(candidate_search_eval["score"] - prev_search_score)
        prev_search_score = float(candidate_search_eval["score"])
        trace_rows.append(
            _trace_row_defaults(
                phase="stagewise",
                used_math_sdpa=_forecaster_used_math_sdpa(problem),
                iter=int(outer_idx),
                direction_idx=int(direction_idx),
                restart=int(restart_idx),
                act_gain=float(act_gain),
                objective_name="predictability",
                objective_search=float(candidate_search_eval["score"]),
                aux_loss_search=float(candidate_search_eval["loss"]),
                k_effective=int(candidate_v.shape[1]),
            )
        )
        if candidate_search_eval["score"] > best_search_eval["score"]:
            best_v = candidate_v.detach().clone()
            best_search_eval = candidate_search_eval

    best_val_eval = problem.evaluate_auxiliary_predictability("val", v_matrix=best_v)
    total_candidate_evals += 1
    return {
        "V": best_v,
        "objective_search_eval": best_search_eval,
        "objective_val_eval": best_val_eval,
        "trace": trace_rows,
        "total_candidate_evals": int(total_candidate_evals),
    }


def run_predictability_joint_refinement(
    problem,
    v0,
    max_iter,
    basis_dim,
    radius_init_scale,
    radius_max_scale,
    radius_min_scale,
    solver_lr,
    generator=None,
):
    v_matrix = v0.clone()
    if v_matrix.numel() == 0 or int(v_matrix.shape[1]) == 0:
        baseline = problem.evaluate_auxiliary_predictability("search", v_matrix=v_matrix)
        return {
            "V": v_matrix,
            "objective_search_eval": baseline,
            "accepted_steps": 0,
            "total_candidate_evals": 0,
            "trace": [],
        }

    cur_eval = problem.evaluate_auxiliary_predictability("search", v_matrix=v_matrix)
    total_candidate_evals = 1
    delta = _radius_from_scale(radius_init_scale, v_matrix.shape[1])
    delta_max = _radius_from_scale(radius_max_scale, v_matrix.shape[1])
    delta_min = _radius_from_scale(radius_min_scale, v_matrix.shape[1])
    previous_step = None
    n_reject = 0
    accepted_gains = []
    accepted_steps = 0
    trace_rows = []

    for iter_idx in range(1, int(max(0, max_iter)) + 1):
        if _should_stop(delta, delta_min, n_reject, accepted_gains):
            break

        effective_basis_dim = min(int(max(1, basis_dim)), tangent_dimension(problem.n_bottom, v_matrix.shape[1]))
        basis, surrogate, _, _ = build_predictability_surrogate(
            problem=problem,
            v_matrix=v_matrix,
            basis_dim=effective_basis_dim,
            previous_step=previous_step,
            generator=generator,
        )
        if not basis:
            break

        alpha_star, pred_best = solve_surrogate_ball(
            surrogate=surrogate,
            dim=len(basis),
            radius=delta,
            device=v_matrix.device,
            dtype=v_matrix.dtype,
            lr=float(solver_lr),
            generator=generator,
        )
        pred_zero = float(surrogate(torch.zeros((len(basis),), dtype=v_matrix.dtype, device=v_matrix.device)).item())
        pred_gain = float(pred_best - pred_zero)
        row = _trace_row_defaults(
            phase="joint",
            used_math_sdpa=_forecaster_used_math_sdpa(problem),
            iter=int(iter_idx),
            radius=float(delta),
            pred_gain=float(pred_gain),
            objective_name="predictability",
            objective_search=float(cur_eval["score"]),
            aux_loss_search=float(cur_eval["loss"]),
            k_effective=int(v_matrix.shape[1]),
        )

        if pred_gain <= 0.0:
            delta *= 0.5
            n_reject += 1
            trace_rows.append(row)
            continue

        delta_v = combine_basis_step(basis, alpha_star)
        v_trial = qr_retr(v_matrix, delta_v)
        trial_eval = problem.evaluate_auxiliary_predictability("search", v_matrix=v_trial)
        total_candidate_evals += 1

        act_gain = float(trial_eval["score"] - cur_eval["score"])
        rho = act_gain / (pred_gain + 1e-12)
        row["act_gain"] = float(act_gain)
        row["rho"] = float(rho)

        if act_gain > 0.0 and rho >= 0.1:
            v_matrix = v_trial
            cur_eval = trial_eval
            previous_step = delta_v.detach().clone()
            accepted_steps += 1
            accepted_gains.append(act_gain)
            n_reject = 0
            row["accepted"] = 1
            row["objective_search"] = float(cur_eval["score"])
            row["aux_loss_search"] = float(cur_eval["loss"])
        else:
            n_reject += 1
            row["accepted"] = 0

        if rho < 0.25:
            delta *= 0.5
        elif rho > 0.75 and float(torch.norm(alpha_star).item()) > 0.8 * float(delta):
            delta = min(2.0 * delta, delta_max)
        trace_rows.append(row)

    return {
        "V": v_matrix,
        "objective_search_eval": cur_eval,
        "accepted_steps": int(accepted_steps),
        "total_candidate_evals": int(total_candidate_evals),
        "trace": trace_rows,
    }


def run_predictability_sweep(
    problem,
    k_values,
    seed=42,
    stagewise_restarts=8,
    stagewise_outer_loops=3,
    stagewise_inner_steps=5,
    stagewise_lr=0.05,
    joint_max_iter=10,
    radius_init_scale=0.1,
    radius_max_scale=0.5,
    radius_min_scale=1e-3,
    basis_dim=8,
    method_label="Predictability-based auxiliary selection",
):
    all_traces = []
    per_k_records = []
    method_start = time.time()
    baseline_search = problem.baseline["search"]
    baseline_val = problem.baseline["val"]
    baseline_test = problem.baseline["test"]

    for k_cap in [int(value) for value in k_values]:
        current_v = _empty_stiefel(problem.n_bottom, device=problem.device, dtype=problem.dtype)
        total_candidate_evals = 0
        stagewise_accepts = 0

        for direction_idx in range(1, int(k_cap) + 1):
            restart_results = []
            for restart_idx in range(int(max(1, stagewise_restarts))):
                generator = torch.Generator(device=problem.device)
                generator.manual_seed(int(seed) + 100000 * int(k_cap) + 1000 * int(direction_idx) + int(restart_idx))
                restart_result = _run_predictability_stagewise_restart(
                    problem=problem,
                    current_v=current_v,
                    direction_idx=direction_idx,
                    restart_idx=restart_idx,
                    outer_loops=stagewise_outer_loops,
                    inner_steps=stagewise_inner_steps,
                    stagewise_lr=stagewise_lr,
                    generator=generator,
                )
                for row in restart_result["trace"]:
                    row.update(
                        {
                            "method": method_label,
                            "k_cap": int(k_cap),
                            "restart": int(restart_idx),
                        }
                    )
                all_traces.extend(restart_result["trace"])
                total_candidate_evals += int(restart_result["total_candidate_evals"])
                restart_results.append(restart_result)

            best_restart = max(restart_results, key=lambda item: item["objective_search_eval"]["score"])
            all_traces.append(
                _trace_row_defaults(
                    phase="stagewise-select",
                    used_math_sdpa=_forecaster_used_math_sdpa(problem),
                    direction_idx=int(direction_idx),
                    restart=np.nan,
                    objective_name="predictability",
                    objective_search=float(best_restart["objective_search_eval"]["score"]),
                    objective_val=float(best_restart["objective_val_eval"]["score"]),
                    aux_loss_search=float(best_restart["objective_search_eval"]["loss"]),
                    aux_loss_val=float(best_restart["objective_val_eval"]["loss"]),
                    accepted=1,
                    k_cap=int(k_cap),
                    k_effective=int(best_restart["V"].shape[1]),
                    method=method_label,
                )
            )
            current_v = best_restart["V"]
            stagewise_accepts += 1

        generator = torch.Generator(device=problem.device)
        generator.manual_seed(int(seed) + 999999 * int(max(1, k_cap)))
        joint_result = run_predictability_joint_refinement(
            problem=problem,
            v0=current_v,
            max_iter=joint_max_iter,
            basis_dim=basis_dim,
            radius_init_scale=radius_init_scale,
            radius_max_scale=radius_max_scale,
            radius_min_scale=radius_min_scale,
            solver_lr=stagewise_lr,
            generator=generator,
        )
        for row in joint_result["trace"]:
            row.update(
                {
                    "method": method_label,
                    "k_cap": int(k_cap),
                }
            )
        all_traces.extend(joint_result["trace"])
        total_candidate_evals += int(joint_result["total_candidate_evals"])

        final_v = joint_result["V"]
        if final_v.numel():
            final_stats = problem.estimate_augmented_stats(v_matrix=final_v, split_name="cov")
            final_search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=final_stats, v_matrix=final_v)
            final_val_eval = problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=final_stats, v_matrix=final_v)
            final_test_eval = problem.evaluate_candidate_with_fixed_stats("test", fixed_stats=final_stats, v_matrix=final_v)
            total_candidate_evals += 3
        else:
            final_search_eval = baseline_search
            final_val_eval = baseline_val
            final_test_eval = baseline_test

        per_k_records.append(
            {
                "method": method_label,
                "k": int(k_cap),
                "k_cap": int(k_cap),
                "k_effective": int(final_v.shape[1]),
                "V": final_v,
                "U": problem.d_inv_half @ final_v,
                "search_eval": final_search_eval,
                "val_eval": final_val_eval,
                "test_eval": final_test_eval,
                "accepted_steps": int(stagewise_accepts + joint_result["accepted_steps"]),
                "total_candidate_evals": int(total_candidate_evals),
                "runtime_s": float(time.time() - method_start),
            }
        )

    selected = max(per_k_records, key=lambda item: item["val_eval"]["G_emp"])
    selected["selected_on"] = "val_gain"
    selected["trace"] = all_traces
    selected["per_k"] = per_k_records
    selected["runtime_s"] = float(time.time() - method_start)
    return selected


def build_local_basis(v_matrix, basis_dim, previous_step=None, generator=None):
    basis = []
    if previous_step is not None:
        prev_norm = torch.norm(previous_step)
        if prev_norm > 1e-10:
            basis.append(previous_step / prev_norm)

    while len(basis) < int(basis_dim):
        z_matrix = torch.randn(v_matrix.shape, dtype=v_matrix.dtype, device=v_matrix.device, generator=generator)
        candidate = proj_tangent(v_matrix, z_matrix)
        for existing in basis:
            candidate = candidate - fro_inner(candidate, existing) * existing
        norm = torch.norm(candidate)
        if norm <= 1e-10:
            continue
        basis.append(candidate / norm)
    return basis


def solve_surrogate_ball(surrogate, dim, radius, device, dtype, n_restart=5, n_step=40, lr=0.05, generator=None):
    best_alpha = torch.zeros((int(dim),), dtype=dtype, device=device)
    best_value = float(surrogate(best_alpha).item())

    for _ in range(int(max(1, n_restart))):
        alpha = (0.01 * torch.randn((int(dim),), device=device, dtype=dtype, generator=generator)).requires_grad_(True)
        optimizer = torch.optim.Adam([alpha], lr=float(lr))
        for _ in range(int(max(1, n_step))):
            optimizer.zero_grad()
            projected = alpha
            norm = torch.norm(projected)
            if norm > radius:
                projected = projected * (float(radius) / float(norm.item() + 1e-12))
            value = surrogate(projected)
            (-value).backward()
            optimizer.step()
            with torch.no_grad():
                norm = torch.norm(alpha)
                if norm > radius:
                    alpha[:] = alpha * (float(radius) / float(norm.item() + 1e-12))
        with torch.no_grad():
            projected = alpha
            norm = torch.norm(projected)
            if norm > radius:
                projected = projected * (float(radius) / float(norm.item() + 1e-12))
            value = float(surrogate(projected).item())
            if value > best_value:
                best_value = value
                best_alpha = projected.detach().clone()
    return best_alpha, best_value


def build_local_surrogate(problem, v_matrix, cur_eval, delta, basis_dim, previous_step=None, generator=None):
    basis = build_local_basis(v_matrix, basis_dim, previous_step=previous_step, generator=generator)
    probe_radius = 0.5 * float(delta)
    d_r = [[] for _ in range(problem.pred_len)]
    d_k = [[] for _ in range(problem.pred_len)]
    probe_evals = 0

    for direction in basis:
        v_plus = qr_retr(v_matrix, probe_radius * direction)
        v_minus = qr_retr(v_matrix, -probe_radius * direction)
        eval_plus = problem.evaluate_candidate(problem.d_inv_half @ v_plus, "search")
        eval_minus = problem.evaluate_candidate(problem.d_inv_half @ v_minus, "search")
        probe_evals += 2
        for horizon_idx in range(problem.pred_len):
            d_r[horizon_idx].append((eval_plus["R"][horizon_idx] - eval_minus["R"][horizon_idx]) / (2.0 * probe_radius))
            d_k[horizon_idx].append((eval_plus["K"][horizon_idx] - eval_minus["K"][horizon_idx]) / (2.0 * probe_radius))

    def surrogate(alpha):
        delta_v = combine_basis_step(basis, alpha)
        v_loc = qr_retr(v_matrix, delta_v)
        u_loc = problem.d_inv_half @ v_loc
        h_aug = torch.cat([problem.S, u_loc.T], dim=0)
        total = torch.zeros((), dtype=problem.dtype, device=problem.device)
        for horizon_idx in range(problem.pred_len):
            k_loc = cur_eval["K"][horizon_idx].clone()
            r_loc = cur_eval["R"][horizon_idx].clone()
            for basis_idx in range(len(basis)):
                k_loc = k_loc + alpha[basis_idx] * d_k[horizon_idx][basis_idx]
                r_loc = r_loc + alpha[basis_idx] * d_r[horizon_idx][basis_idx]

            r_loc = psd_project(r_loc, _floor_from_trace(cur_eval["R"][horizon_idx], max(1, r_loc.shape[0])))
            w_loc = torch.cat(
                [
                    torch.cat([problem.wyy[horizon_idx], k_loc], dim=1),
                    torch.cat([k_loc.T, r_loc], dim=1),
                ],
                dim=0,
            )
            w_loc = spd_project(w_loc, _floor_from_trace(w_loc, w_loc.shape[0]))
            w_inv_h = torch.linalg.solve(w_loc, h_aug)
            precision = h_aug.T @ w_inv_h
            sigma_loc = stable_spd_inverse(precision)
            total = total + torch.trace(problem.sqs_matrix @ (problem.sigma0[horizon_idx] - sigma_loc)) / float(problem.pred_len)
        return total

    return basis, surrogate, probe_evals


def _should_stop(delta, delta_min, n_reject, accepted_gains):
    if delta < delta_min or n_reject >= 3:
        return True
    if len(accepted_gains) >= 3 and float(np.mean(accepted_gains[-3:])) < 1e-4:
        return True
    return False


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
    method_start = time.time()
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
            fixed_stats = problem.estimate_flap_projection_stats(phi_matrix=phi_matrix, split_name="cov")
            search_eval = problem.evaluate_flap_projection("search", fixed_stats=fixed_stats, phi_matrix=phi_matrix)
            val_eval = problem.evaluate_flap_projection("val", fixed_stats=fixed_stats, phi_matrix=phi_matrix)
            test_eval = problem.evaluate_flap_projection("test", fixed_stats=fixed_stats, phi_matrix=phi_matrix)
            total_candidate_evals = 3

        per_k_records.append(
            {
                "method": "FLAP",
                "k": int(k_cap),
                "k_cap": int(k_cap),
                "k_effective": int(k_effective),
                "V": None,
                "U": u_matrix,
                "Phi": phi_matrix,
                "search_eval": search_eval,
                "val_eval": val_eval,
                "test_eval": test_eval,
                "accepted_steps": 0,
                "total_candidate_evals": int(total_candidate_evals),
                "runtime_s": float(time.time() - method_start),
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
            "runtime_s": float(time.time() - method_start),
        }

    selected = max(per_k_records, key=lambda item: item["val_eval"]["G_emp"])
    selected["selected_on"] = "val_gain"
    selected["trace"] = []
    selected["per_k"] = per_k_records
    selected["runtime_s"] = float(time.time() - method_start)
    return selected


def run_method_sweep(problem, method_name, k_values, restarts, max_iter, basis_dim, seed=42, **kwargs):
    method_token = (
        str(method_name).strip().upper().replace("-", "").replace("_", "").replace(" ", "")
    )
    aliases = {
        "FLAP": "FLAP",
        "RANDOMU": "RANDOMU",
        "RANDOMAUXILIARYDIRECTIONS": "RANDOMU",
        "PREDICTABILITYBASEDAUXILIARYSELECTION": "PREDICTABILITYRTR",
        "PREDICTABILITYRTR": "PREDICTABILITYRTR",
        "PREDICTABILITY": "PREDICTABILITYRTR",
        "PREDRTR": "PREDICTABILITYRTR",
        "REGAINSTAGEWISE": "REGAINSTAGEWISE",
        "REGAIN": "REGAIN",
        "REGAINJR": "REGAIN",
        "DIRECTGAINRTR": "REGAIN",
        "GAINRTR": "REGAIN",
        "NEWMETHOD3": "REGAIN",
    }
    try:
        method_token = aliases[method_token]
    except KeyError as error:
        raise ValueError(f"Unknown sweep method: {method_name}") from error

    if method_token == "FLAP":
        return run_flap_sweep(
            problem=problem,
            k_values=k_values,
            pca_split=str(kwargs.get("flap_pca_split", "cov")),
        )

    if method_token in {"REGAIN", "REGAINSTAGEWISE"}:
        direct_gain_basis_dim = kwargs.get("regain_gaintr_basis_dim", kwargs.get("direct_gain_basis_dim", basis_dim))
        if direct_gain_basis_dim is None:
            direct_gain_basis_dim = basis_dim
        return run_direct_gain_sweep(
            problem=problem,
            k_values=k_values,
            seed=seed,
            stagewise_restarts=int(kwargs.get("stagewise_restarts", 8)),
            stagewise_outer_loops=int(kwargs.get("stagewise_outer_loops", 3)),
            stagewise_inner_steps=int(kwargs.get("stagewise_inner_steps", 5)),
            stagewise_lr=float(kwargs.get("stagewise_lr", 0.05)),
            joint_max_iter=0 if method_token == "REGAINSTAGEWISE" else int(kwargs.get("joint_max_iter", 10)),
            radius_init_scale=float(kwargs.get("radius_init_scale", 0.1)),
            radius_max_scale=float(kwargs.get("radius_max_scale", 0.5)),
            radius_min_scale=float(kwargs.get("radius_min_scale", 1e-3)),
            basis_dim=int(direct_gain_basis_dim),
            method_label="Regain-Stagewise" if method_token == "REGAINSTAGEWISE" else "Regain",
            warm_start_per_k=kwargs.get("direct_gain_warm_start_per_k"),
            val_block_count=int(kwargs.get("val_block_count", 1)),
            val_block_min_positive_fraction=float(kwargs.get("val_block_min_positive_fraction", 0.5)),
            val_block_min_gain=float(kwargs.get("val_block_min_gain", 0.0)),
        )

    if method_token == "PREDICTABILITYRTR":
        predictability_basis_dim = kwargs.get(
            "predictability_basis_dim",
            kwargs.get("regain_gaintr_basis_dim", basis_dim),
        )
        if predictability_basis_dim is None:
            predictability_basis_dim = basis_dim
        return run_predictability_sweep(
            problem=problem,
            k_values=k_values,
            seed=seed,
            stagewise_restarts=int(kwargs.get("stagewise_restarts", 8)),
            stagewise_outer_loops=int(kwargs.get("stagewise_outer_loops", 3)),
            stagewise_inner_steps=int(kwargs.get("stagewise_inner_steps", 5)),
            stagewise_lr=float(kwargs.get("stagewise_lr", 0.05)),
            joint_max_iter=int(kwargs.get("joint_max_iter", 10)),
            radius_init_scale=float(kwargs.get("radius_init_scale", 0.1)),
            radius_max_scale=float(kwargs.get("radius_max_scale", 0.5)),
            radius_min_scale=float(kwargs.get("radius_min_scale", 1e-3)),
            basis_dim=int(predictability_basis_dim),
            method_label="Predictability-based auxiliary selection",
        )

    if method_token != "RANDOMU":
        raise ValueError(f"Unsupported sweep method: {method_name}")

    all_traces = []
    per_k_records = []
    previous_best_v = None
    method_start = time.time()
    display_label = "Random auxiliary directions"

    for k in [int(value) for value in k_values]:
        tangent_dim = tangent_dimension(problem.n_bottom, k)
        effective_basis_dim = min(int(basis_dim), tangent_dim)
        restart_results = []
        for restart_idx in range(int(restarts)):
            generator = torch.Generator(device=problem.device)
            generator.manual_seed(int(seed) + 1000 * int(k) + int(restart_idx))
            if restart_idx == 0 and previous_best_v is not None:
                v0 = warm_start_stiefel(previous_best_v, k, generator=generator)
                init_type = "warm"
            else:
                v0 = random_stiefel(problem.n_bottom, k, device=problem.device, dtype=problem.dtype, generator=generator)
                init_type = "random"

            result = run_random_u(problem, v0)

            for row in result["trace"]:
                row.update(
                    {
                        "method": display_label,
                        "k": int(k),
                        "restart": int(restart_idx),
                        "init": init_type,
                    }
                )
            all_traces.extend(result["trace"])
            restart_results.append(result)

        best_restart = max(restart_results, key=lambda item: item["search_eval"]["G_emp"])
        previous_best_v = best_restart["V"]
        val_eval = problem.evaluate_candidate_with_fixed_stats(
            "val",
            fixed_stats=best_restart["stats"],
            v_matrix=best_restart["V"],
        )
        test_eval = problem.evaluate_candidate_with_fixed_stats(
            "test",
            fixed_stats=best_restart["stats"],
            v_matrix=best_restart["V"],
        )
        per_k_records.append(
            {
                "method": display_label,
                "k": int(k),
                "V": best_restart["V"],
                "U": problem.d_inv_half @ best_restart["V"],
                "search_eval": best_restart["search_eval"],
                "val_eval": val_eval,
                "test_eval": test_eval,
                "accepted_steps": int(best_restart["accepted_steps"]),
                "total_candidate_evals": int(sum(item["total_candidate_evals"] for item in restart_results)),
                "runtime_s": float(time.time() - method_start),
            }
        )

    selected = max(per_k_records, key=lambda item: item["val_eval"]["G_emp"])
    selected["selected_on"] = "val_gain"
    selected["trace"] = all_traces
    selected["per_k"] = per_k_records
    selected["runtime_s"] = float(time.time() - method_start)
    return selected
