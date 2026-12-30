from contextlib import nullcontext
from importlib import metadata
import platform
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch

from regain.formulation import (
    RegainProblem,
    _empty_stiefel,
    _random_orthogonal_direction,
    _stack_direction,
    compute_error_metrics,
    run_method_sweep,
)
from regain.predictors import build_predictor
from regain.data import denormalize_bottom, prepare_data_bundle
from regain.tools import ensure_dir, namespace_to_dict, save_json, set_seed

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:
    SDPBackend = None
    sdpa_kernel = None


class FrozenPredictorForecaster:
    def __init__(self, experiment, predictor_name, mode="joint", foundation_series_mode=None):
        self.experiment = experiment
        self.predictor_name = str(predictor_name)
        self.mode = str(mode).strip().lower()
        if self.mode not in {"joint", "per_series"}:
            raise ValueError(f"Unsupported FrozenPredictorForecaster mode: {mode}")
        self.foundation_series_mode = foundation_series_mode
        self.models = {}
        self.used_math_sdpa = False

    def _predictor_key(self):
        token = "".join(ch for ch in str(self.predictor_name).strip().upper() if ch.isalnum())
        aliases = {
            "CHRONOS2": "CHRONOS2",
            "CHRONOS": "CHRONOS2",
            "TIMESFM": "TIMESFM25",
            "TIMESFM25": "TIMESFM25",
            "TIMESFM2P5": "TIMESFM25",
            "TIMESFM25TRANSFORMERS": "TIMESFM25",
        }
        return aliases.get(token, token)

    def _build_model(self, n_series):
        args = self.experiment.args
        effective_n_series = 1 if self.mode == "per_series" else int(n_series)
        effective_args = args
        if self.foundation_series_mode is not None:
            effective_args = copy.copy(args)
            effective_args.chronos2_series_mode = str(self.foundation_series_mode)
        model = build_predictor(
            effective_args,
            self.predictor_name,
            args.seq_len,
            args.pred_len,
            effective_n_series,
            True if self.mode == "per_series" else False,
        ).to(self.experiment.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        return model

    def _get_model(self, n_series):
        # Both foundation models infer channel count from the input. A new
        # auxiliary budget must not allocate a second copy of frozen weights.
        cache_key = 1 if self.mode == "per_series" or self._predictor_key() in {"CHRONOS2", "TIMESFM25"} else int(n_series)
        if cache_key not in self.models:
            model = self._build_model(n_series)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            model.eval()
            self.models[cache_key] = model
        return self.models[cache_key]

    def preflight(self, n_series, seq_len):
        model = self._get_model(n_series)
        effective_n_series = int(1 if self.mode == "per_series" else n_series)
        with torch.no_grad():
            dummy = torch.zeros((1, int(seq_len), effective_n_series), dtype=torch.float32, device=self.experiment.device)
            _ = model(dummy)

    def _to_series_tensor(self, series_matrix):
        if torch.is_tensor(series_matrix):
            return series_matrix.to(dtype=torch.float32, device=self.experiment.device)
        return torch.as_tensor(series_matrix, dtype=torch.float32, device=self.experiment.device)

    def _to_context_tensor(self, context_indices):
        if torch.is_tensor(context_indices):
            return context_indices.to(dtype=torch.long, device=self.experiment.device)
        return torch.as_tensor(context_indices, dtype=torch.long, device=self.experiment.device)

    def _math_sdpa_context(self, allow_grad, force_math=False):
        should_force_math = bool(getattr(self.experiment.args, "regain_gaintr_force_math_sdpa", True))
        predictor_key = self._predictor_key()
        supports_forced_math_sdpa = predictor_key in {"CHRONOS2", "TIMESFM25"}
        configured_use_math = bool(
            should_force_math
            and supports_forced_math_sdpa
            and sdpa_kernel is not None
            and SDPBackend is not None
        )
        use_math = bool(configured_use_math and (allow_grad or force_math))
        self.used_math_sdpa = bool(self.used_math_sdpa or use_math)
        if not use_math:
            return nullcontext()
        return sdpa_kernel(backends=[SDPBackend.MATH])

    def _forward_batch(self, model, batch_context, allow_grad, force_math=False):
        grad_context = torch.enable_grad() if bool(allow_grad) else torch.no_grad()
        with grad_context, self._math_sdpa_context(allow_grad, force_math=force_math):
            return model(batch_context).to(dtype=torch.float32)

    def _nonfinite_forecast_message(self, prediction, batch_context, start_idx, original_series_idx=None):
        bad = (~torch.isfinite(prediction)).nonzero()
        if bad.numel() == 0:
            return "nonfinite forecast detected"
        first = bad[0].detach().cpu().tolist()
        count = int(bad.shape[0])
        if prediction.ndim >= 3:
            batch_row = int(first[0])
            horizon = int(first[1])
            output_series = int(first[2])
        elif prediction.ndim == 2:
            batch_row = int(first[0])
            horizon = int(first[1])
            output_series = 0
        else:
            batch_row = 0
            horizon = 0
            output_series = 0
        source_series = int(original_series_idx) if original_series_idx is not None else output_series
        context_row = batch_context[batch_row]
        finite_context = torch.isfinite(context_row)
        if bool(finite_context.any()):
            finite_values = context_row[finite_context]
            context_range = f"min={float(finite_values.min().item()):.6g} max={float(finite_values.max().item()):.6g}"
        else:
            context_range = "all_nonfinite"
        return (
            "nonfinite forecast after math-SDPA retry "
            f"predictor={self.predictor_name} mode={self.mode} "
            f"foundation_series_mode={self.foundation_series_mode or getattr(self.experiment.args, 'chronos2_series_mode', '')} "
            f"batch_start={int(start_idx)} batch_row={batch_row} horizon={horizon} "
            f"series={source_series} output_series={output_series} count={count} "
            f"context_finite={bool(finite_context.all())} context_{context_range}"
        )

    def _forward_batch_checked(self, model, batch_context, allow_grad, start_idx, original_series_idx=None):
        prediction = self._forward_batch(model, batch_context, allow_grad, force_math=False)
        strict_finite = bool(getattr(self.experiment.args, "regain_strict_finite_forecast", False))
        if (not strict_finite) or torch.isfinite(prediction).all():
            return prediction
        retry = self._forward_batch(model, batch_context, allow_grad, force_math=True)
        if torch.isfinite(retry).all():
            print(
                "Warning: nonfinite foundation-model forecast recovered by math-SDPA retry "
                f"predictor={self.predictor_name} mode={self.mode} "
                f"batch_start={int(start_idx)} series={original_series_idx if original_series_idx is not None else 'all'}"
            )
            return retry
        raise FloatingPointError(
            self._nonfinite_forecast_message(
                retry,
                batch_context,
                start_idx=start_idx,
                original_series_idx=original_series_idx,
            )
        )

    def supports_direct_gain(self, n_series):
        if self.mode != "joint":
            return False
        model = self._get_model(n_series)
        predictor_key = self._predictor_key()
        if predictor_key == "CHRONOS2":
            return True
        if predictor_key == "TIMESFM25":
            return getattr(model, "backend", "") == "transformers"
        return False

    def supports_joint_interaction(self, n_series):
        n_series = int(n_series)
        if self.mode != "joint" or n_series <= 1:
            return False
        predictor_key = self._predictor_key()
        if predictor_key == "CHRONOS2":
            series_mode = str(self.foundation_series_mode or getattr(self.experiment.args, "chronos2_series_mode", "grouped")).strip().lower()
            return series_mode == "grouped"
        if predictor_key == "GRU":
            return True
        return False

    def supports_multivariate_all_output(self, n_series):
        del n_series
        if self.mode != "joint":
            return False
        predictor_key = self._predictor_key()
        if predictor_key != "CHRONOS2":
            return False
        series_mode = str(self.foundation_series_mode or getattr(self.experiment.args, "chronos2_series_mode", "grouped")).strip().lower()
        return series_mode == "grouped"

    def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
        del create_graph
        series_matrix = self._to_series_tensor(series_matrix)
        context_indices = self._to_context_tensor(context_indices)
        if context_indices.ndim != 2:
            raise ValueError("context_indices must have shape [n_windows, seq_len].")
        if context_indices.shape[0] == 0:
            return torch.zeros((0, self.experiment.args.pred_len, series_matrix.shape[1]), dtype=torch.float32, device=self.experiment.device)

        if self.mode == "per_series":
            model = self._get_model(1)
            forecasts = []
            batch_size = int(max(1, getattr(self.experiment.args, "batch_size", 32)))
            for series_idx in range(int(series_matrix.shape[1])):
                series_column = series_matrix[:, series_idx : series_idx + 1]
                series_parts = []
                for start_idx in range(0, int(context_indices.shape[0]), batch_size):
                    end_idx = min(int(context_indices.shape[0]), start_idx + batch_size)
                    batch_context = series_column[context_indices[start_idx:end_idx]]
                    series_parts.append(
                        self._forward_batch_checked(
                            model,
                            batch_context,
                            allow_grad=allow_grad,
                            start_idx=start_idx,
                            original_series_idx=series_idx,
                        )
                    )
                forecasts.append(torch.cat(series_parts, dim=0))
            return torch.cat(forecasts, dim=2)

        model = self._get_model(series_matrix.shape[1])
        forecasts = []
        batch_size = int(max(1, getattr(self.experiment.args, "batch_size", 32)))
        for start_idx in range(0, int(context_indices.shape[0]), batch_size):
            end_idx = min(int(context_indices.shape[0]), start_idx + batch_size)
            batch_context = series_matrix[context_indices[start_idx:end_idx]]
            forecasts.append(
                self._forward_batch_checked(
                    model,
                    batch_context,
                    allow_grad=allow_grad,
                    start_idx=start_idx,
                )
            )
        return torch.cat(forecasts, dim=0)


class SyntheticAuxOracleForecaster:
    def __init__(self, bottom_series, meta, pred_len, device="cpu", ridge=1e-6):
        self.device = torch.device(device)
        self.pred_len = int(pred_len)
        self.ridge = float(ridge)
        self.used_math_sdpa = False
        self.bottom_series = torch.as_tensor(bottom_series, dtype=torch.float64, device=self.device)
        natural_error = (meta or {}).get("synthetic_aux_oracle_natural_error")
        aux_error_driver = (meta or {}).get("synthetic_aux_oracle_aux_error_driver")
        if natural_error is None or aux_error_driver is None:
            raise ValueError("SyntheticAuxOracleForecaster requires synthetic oracle residuals in dataset metadata.")
        self.natural_error = torch.as_tensor(natural_error, dtype=torch.float64, device=self.device)
        self.aux_error_driver = torch.as_tensor(aux_error_driver, dtype=torch.float64, device=self.device)
        self.synthetic_aux_scenario = str((meta or {}).get("synthetic_aux_scenario", "")).strip().lower()
        self.greedy_trap_true_directions = None
        self.greedy_trap_decoy_direction = None
        if self.synthetic_aux_scenario == "greedy_trap_gain":
            true_directions = (meta or {}).get("synthetic_aux_true_directions")
            decoy_direction = (meta or {}).get("synthetic_aux_greedy_trap_decoy_direction")
            if true_directions is not None and decoy_direction is not None:
                self.greedy_trap_true_directions = torch.as_tensor(
                    true_directions,
                    dtype=torch.float64,
                    device=self.device,
                )
                self.greedy_trap_decoy_direction = torch.as_tensor(
                    decoy_direction,
                    dtype=torch.float64,
                    device=self.device,
                )
            self.greedy_trap_single_high_scale = float((meta or {}).get("synthetic_aux_greedy_trap_single_high_scale", 1.35))
            self.greedy_trap_single_low_scale = float((meta or {}).get("synthetic_aux_greedy_trap_single_low_scale", 0.22))
            self.greedy_trap_joint_high_scale = float((meta or {}).get("synthetic_aux_greedy_trap_joint_high_scale", 1.55))
            self.greedy_trap_joint_low_scale = float((meta or {}).get("synthetic_aux_greedy_trap_joint_low_scale", 0.18))
            self.greedy_trap_joint_power = float((meta or {}).get("synthetic_aux_greedy_trap_joint_power", 6.0))
        if tuple(self.natural_error.shape) != tuple(self.bottom_series.shape):
            raise ValueError(
                "synthetic_aux_oracle_natural_error must match bottom_series shape; "
                f"got {tuple(self.natural_error.shape)} and {tuple(self.bottom_series.shape)}."
            )
        if tuple(self.aux_error_driver.shape) != tuple(self.bottom_series.shape):
            raise ValueError(
                "synthetic_aux_oracle_aux_error_driver must match bottom_series shape; "
                f"got {tuple(self.aux_error_driver.shape)} and {tuple(self.bottom_series.shape)}."
            )

    def preflight(self, n_series, seq_len):
        del n_series, seq_len

    def supports_direct_gain(self, n_series):
        del n_series
        return True

    def supports_joint_interaction(self, n_series):
        del n_series
        return False

    def supports_multivariate_all_output(self, n_series):
        del n_series
        return False

    def _target_indices(self, context_indices):
        offsets = torch.arange(1, self.pred_len + 1, dtype=torch.long, device=context_indices.device)
        return context_indices[:, -1:] + offsets[None, :]

    def _infer_loading(self, series_matrix):
        x = self.bottom_series.to(dtype=series_matrix.dtype, device=series_matrix.device)
        dim = int(x.shape[1])
        eye = torch.eye(dim, dtype=series_matrix.dtype, device=series_matrix.device)
        gram = x.T @ x
        scale = torch.clamp(torch.trace(gram).abs() / float(max(1, dim)), min=1.0)
        return torch.linalg.solve(gram + self.ridge * scale * eye, x.T @ series_matrix)

    def _is_natural_bottom_panel(self, series_matrix):
        if bool(getattr(series_matrix, "requires_grad", False)):
            return False
        if tuple(series_matrix.shape) != tuple(self.bottom_series.shape):
            return False
        reference = self.bottom_series.to(dtype=series_matrix.dtype, device=series_matrix.device)
        return bool(torch.allclose(series_matrix, reference, atol=1e-8, rtol=1e-6))

    def _greedy_trap_error_scale(self, loading):
        if self.greedy_trap_true_directions is None or self.greedy_trap_decoy_direction is None:
            return None
        loading = loading.to(dtype=torch.float64, device=self.device)
        k_eff = int(loading.shape[1])
        eps = torch.as_tensor(1e-12, dtype=loading.dtype, device=loading.device)
        true_dirs = self.greedy_trap_true_directions.to(dtype=loading.dtype, device=loading.device)
        decoy = self.greedy_trap_decoy_direction.to(dtype=loading.dtype, device=loading.device)
        if k_eff <= 1:
            normed = loading / torch.clamp(torch.linalg.norm(loading, dim=0, keepdim=True), min=float(eps.item()))
            true_score = torch.sum((true_dirs.T @ normed) ** 2, dim=0).clamp(0.0, 1.0)
            decoy_score = torch.sum((decoy.T @ normed) ** 2, dim=0).clamp(0.0, 1.0)
            quality = torch.maximum(0.65 * true_score, decoy_score).clamp(0.0, 1.0)
            scale = self.greedy_trap_single_high_scale - (
                self.greedy_trap_single_high_scale - self.greedy_trap_single_low_scale
            ) * (quality**3)
            return scale.reshape((1, 1, k_eff))

        q_loading, _ = torch.linalg.qr(loading, mode="reduced")
        q_true, _ = torch.linalg.qr(true_dirs, mode="reduced")
        rank = min(int(q_loading.shape[1]), int(q_true.shape[1]))
        overlap = torch.sum((q_true[:, :rank].T @ q_loading[:, :rank]) ** 2) / float(max(1, rank))
        overlap = overlap.clamp(0.0, 1.0)
        quality = overlap ** self.greedy_trap_joint_power
        scale = self.greedy_trap_joint_high_scale - (
            self.greedy_trap_joint_high_scale - self.greedy_trap_joint_low_scale
        ) * quality
        return scale.reshape((1, 1, 1))

    def forecast(self, series_matrix, context_indices, allow_grad=False, create_graph=False):
        del allow_grad, create_graph
        if torch.is_tensor(series_matrix):
            series_tensor = series_matrix.to(dtype=torch.float64, device=self.device)
        else:
            series_tensor = torch.as_tensor(series_matrix, dtype=torch.float64, device=self.device)
        context_tensor = torch.as_tensor(context_indices, dtype=torch.long, device=self.device)
        if context_tensor.ndim != 2:
            raise ValueError("context_indices must have shape [n_windows, seq_len].")
        if int(context_tensor.shape[0]) == 0:
            return torch.zeros((0, self.pred_len, series_tensor.shape[1]), dtype=series_tensor.dtype, device=self.device)

        target_indices = self._target_indices(context_tensor)
        target = series_tensor[target_indices]
        if self._is_natural_bottom_panel(series_tensor):
            error = self.natural_error.to(dtype=series_tensor.dtype, device=self.device)[target_indices]
        else:
            loading = self._infer_loading(series_tensor)
            error_driver = self.aux_error_driver.to(dtype=series_tensor.dtype, device=self.device)[target_indices]
            error = error_driver @ loading
            if self.synthetic_aux_scenario == "greedy_trap_gain":
                scale = self._greedy_trap_error_scale(loading)
                if scale is not None:
                    error = error * scale.to(dtype=error.dtype, device=error.device)
        return target - error


class ExpRegain:
    @staticmethod
    def _has_observed_upper(bundle):
        meta = getattr(bundle, "meta", {}) or {}
        return bool(meta.get("has_observed_upper", str(meta.get("dataset", "")).lower() in {"tourism", "bts"}))

    def __init__(self, args):
        from regain.cli import parse_csv_ints, parse_csv_strings, resolve_splits
        if hasattr(args, "train_ratio") and hasattr(args, "dataset"):
            resolve_splits(args)
        for key, parse in (("regain_k_values", parse_csv_ints), ("regain_compare_methods", parse_csv_strings)):
            if isinstance(getattr(args, key, None), str):
                setattr(args, key, parse(getattr(args, key)))
        self.args = args
        ensure_dir(args.out_dir)
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable. Select --device cpu explicitly.")
        set_seed(args.seed)

    def _prepare_bundle(self, dataset):
        return prepare_data_bundle(self.args, dataset)


    DEFAULT_REGAIN_SPLIT_COV_LEN = 108
    DEFAULT_REGAIN_SPLIT_SEARCH_LEN = 60
    BEIJINGMULTISITE_DEFAULT_REGAIN_COV_RATIO = 0.78
    NONHIERARCHICAL_DEFAULT_REGAIN_COV_RATIO = BEIJINGMULTISITE_DEFAULT_REGAIN_COV_RATIO
    METHOD_ALIASES = {
        "NATURALONLY": "MinT-Shrinkage",
        "MINTOLS": "MinT-OLS",
        "OLS": "MinT-OLS",
        "MINTWLSDIAG": "MinT-WLS-diag",
        "WLSDIAG": "MinT-WLS-diag",
        "MINTVAR": "MinT-Var",
        "VAR": "MinT-Var",
        "MINTSHR": "MinT-Shrinkage",
        "MINTSHRINKAGE": "MinT-Shrinkage",
        "SHR": "MinT-Shrinkage",
        "SHRINKAGE": "MinT-Shrinkage",
        "FLAP": "FLAP",
        "RANDOMU": "Random auxiliary directions",
        "RANDOMAUXILIARYDIRECTIONS": "Random auxiliary directions",
        "PREDICTABILITYRTR": "Predictability-based auxiliary selection",
        "PREDICTABILITY": "Predictability-based auxiliary selection",
        "PREDRTR": "Predictability-based auxiliary selection",
        "PREDICTABILITYBASEDAUXILIARYSELECTION": "Predictability-based auxiliary selection",
        "REGAINSTAGEWISE": "Regain-Stagewise",
        "REGAIN": "Regain",
        "REGAINJR": "Regain",
        "ORACLETRUEAUX": "OracleTrueAux",
        "ORACLEAUX": "OracleTrueAux",
        "TRUEAUX": "OracleTrueAux",
        "DIRECTGAINRTR": "Regain",
        "GAINRTR": "Regain",
        "NEWMETHOD3": "Regain",
    }

    @staticmethod
    def _sanitize_prefix(label):
        return "".join(char.lower() if char.isalnum() else "_" for char in str(label)).strip("_")

    @classmethod
    def _reported_channel_metric_columns(cls, reported_channel_names):
        columns = []
        for channel_name in reported_channel_names or []:
            suffix = cls._sanitize_prefix(channel_name)
            columns.extend(
                [
                    f"test_mae_{suffix}",
                    f"test_mse_{suffix}",
                    f"test_rmse_{suffix}",
                ]
            )
        return columns

    def _canonical_method_names(self):
        methods = []
        seen = set()
        for token in getattr(self.args, "regain_compare_methods", []):
            key = str(token).strip().upper().replace("-", "").replace("_", "").replace(" ", "")
            try:
                canonical = self.METHOD_ALIASES[key]
            except KeyError as error:
                raise ValueError(f"Unknown Regain compare method: {token}") from error
            expanded = [canonical]
            for method_name in expanded:
                if method_name in seen:
                    continue
                seen.add(method_name)
                methods.append(method_name)
        return methods

    def _sync_device(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _reset_peak_memory_stats(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def _gpu_memory_snapshot(self):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return {
                "gpu_peak_allocated_mb": np.nan,
                "gpu_peak_reserved_mb": np.nan,
                "gpu_current_allocated_mb": np.nan,
                "gpu_current_reserved_mb": np.nan,
            }
        bytes_per_mb = 1024.0 * 1024.0
        return {
            "gpu_peak_allocated_mb": float(torch.cuda.max_memory_allocated(self.device) / bytes_per_mb),
            "gpu_peak_reserved_mb": float(torch.cuda.max_memory_reserved(self.device) / bytes_per_mb),
            "gpu_current_allocated_mb": float(torch.cuda.memory_allocated(self.device) / bytes_per_mb),
            "gpu_current_reserved_mb": float(torch.cuda.memory_reserved(self.device) / bytes_per_mb),
        }

    @staticmethod
    def _safe_ratio(numerator, denominator):
        denominator = float(denominator)
        if not np.isfinite(denominator) or abs(denominator) <= 1e-12:
            return float("nan")
        return float(numerator) / denominator

    @staticmethod
    def _synthetic_true_aux_directions(bundle):
        meta = getattr(bundle, "meta", {}) or {}
        true_u = meta.get("synthetic_aux_true_directions")
        if true_u is None:
            return None
        true_u = np.asarray(true_u, dtype=np.float64)
        if true_u.ndim != 2 or true_u.shape[1] <= 0:
            return None
        return true_u

    @staticmethod
    def _subspace_recovery_metrics(selected_u, true_u):
        metric_names = [
            "synthetic_subspace_overlap",
            "synthetic_max_principal_angle_deg",
            "synthetic_mean_principal_angle_deg",
            "synthetic_matched_abs_cosine_mean",
            "synthetic_matched_abs_cosine_min",
            "synthetic_true_direction_coverage_mean",
            "synthetic_selected_direction_purity_mean",
        ]
        if selected_u is None or true_u is None:
            return {name: float("nan") for name in metric_names}
        selected = np.asarray(selected_u, dtype=np.float64)
        truth = np.asarray(true_u, dtype=np.float64)
        if selected.ndim != 2 or truth.ndim != 2 or selected.shape[1] <= 0 or truth.shape[1] <= 0:
            return {name: float("nan") for name in metric_names}
        q_selected, _ = np.linalg.qr(selected)
        q_truth, _ = np.linalg.qr(truth)
        rank = int(min(q_selected.shape[1], q_truth.shape[1]))
        if rank <= 0:
            return {name: float("nan") for name in metric_names}
        singular = np.linalg.svd(q_selected[:, :rank].T @ q_truth, compute_uv=False)
        singular = np.clip(singular[:rank], 0.0, 1.0)
        angles = np.degrees(np.arccos(singular))
        abs_cos = np.abs(q_truth.T @ q_selected)
        true_coverage = abs_cos.max(axis=1) if abs_cos.size else np.asarray([], dtype=np.float64)
        selected_purity = abs_cos.max(axis=0) if abs_cos.size else np.asarray([], dtype=np.float64)
        match_rank = int(min(abs_cos.shape[0], abs_cos.shape[1]))
        matched = []
        if match_rank > 0:
            if abs_cos.shape[0] <= 8 and match_rank <= 8:
                best_score = -1.0
                best_values = []
                for true_indices in itertools.permutations(range(abs_cos.shape[0]), match_rank):
                    values = [float(abs_cos[true_idx, selected_idx]) for selected_idx, true_idx in enumerate(true_indices)]
                    score = float(sum(values))
                    if score > best_score:
                        best_score = score
                        best_values = values
                matched = best_values
            else:
                remaining_true = set(range(abs_cos.shape[0]))
                for selected_idx in range(match_rank):
                    true_idx = max(remaining_true, key=lambda idx: float(abs_cos[idx, selected_idx]))
                    remaining_true.remove(true_idx)
                    matched.append(float(abs_cos[true_idx, selected_idx]))
                    if not remaining_true:
                        break
        return {
            "synthetic_subspace_overlap": float(np.mean(singular**2)),
            "synthetic_max_principal_angle_deg": float(np.max(angles)),
            "synthetic_mean_principal_angle_deg": float(np.mean(angles)),
            "synthetic_matched_abs_cosine_mean": float(np.mean(matched)) if matched else float("nan"),
            "synthetic_matched_abs_cosine_min": float(np.min(matched)) if matched else float("nan"),
            "synthetic_true_direction_coverage_mean": float(np.mean(true_coverage)) if true_coverage.size else float("nan"),
            "synthetic_selected_direction_purity_mean": float(np.mean(selected_purity)) if selected_purity.size else float("nan"),
        }

    def _selection_recovery_metrics(self, bundle, selection):
        true_u = self._synthetic_true_aux_directions(bundle)
        if true_u is None or selection is None:
            return {}
        selected_u = selection.get("U")
        if selected_u is None:
            return self._subspace_recovery_metrics(None, true_u)
        if torch.is_tensor(selected_u):
            selected_u = selected_u.detach().cpu().numpy()
        k_effective = int(selection.get("k_effective", selection.get("k", selected_u.shape[1] if selected_u.ndim == 2 else 0)))
        selected_u = np.asarray(selected_u, dtype=np.float64)[:, :k_effective]
        return self._subspace_recovery_metrics(selected_u, true_u)

    def _calibrate_synthetic_error_covariance_truth(self, bundle, problem):
        meta = getattr(bundle, "meta", {}) or {}
        if "synthetic_aux_true_directions" not in meta:
            return
        n_bottom = int(problem.n_bottom)
        k_target = int(min(max([int(value) for value in self.args.regain_k_values] or [1]), meta.get("synthetic_aux_n_true_aux", n_bottom), n_bottom))
        if k_target <= 0:
            return

        rng = np.random.default_rng(int(self.args.seed) + 7919)
        candidate_blocks = []

        seed_dirs = meta.get("synthetic_aux_seed_directions", meta.get("synthetic_aux_true_directions"))
        if seed_dirs is not None:
            seed_dirs = np.asarray(seed_dirs, dtype=np.float64)
            if seed_dirs.ndim == 2 and seed_dirs.shape[0] == n_bottom and seed_dirs.shape[1] > 0:
                candidate_blocks.append(seed_dirs)

        for split_name in ["cov", "search"]:
            split = problem.splits.get(split_name)
            if split is None:
                continue
            yhat = split.yhat_nat[:, :, :n_bottom]
            err = (split.target_bottom - yhat).detach().cpu().numpy().reshape(-1, n_bottom)
            err = err - err.mean(axis=0, keepdims=True)
            if np.isfinite(err).all() and err.shape[0] > 1:
                _, _, vt = np.linalg.svd(err, full_matrices=False)
                candidate_blocks.append(vt[: min(n_bottom, 6)].T)

        random_count = max(4, min(8, n_bottom))
        candidate_blocks.append(rng.normal(size=(n_bottom, random_count)))

        candidates = np.concatenate(candidate_blocks, axis=1).astype(np.float64)
        finite_cols = np.isfinite(candidates).all(axis=0)
        candidates = candidates[:, finite_cols]
        norms = np.linalg.norm(candidates, axis=0)
        candidates = candidates[:, norms > 1e-10]
        norms = np.linalg.norm(candidates, axis=0, keepdims=True)
        candidates = candidates / np.maximum(norms, 1e-10)

        selected = []
        current_u = None
        current_gain = float(problem.baseline["val"].get("G_emp", 0.0))
        best_records = []
        total_evals = 0
        for step_idx in range(k_target):
            best = None
            for col_idx in range(candidates.shape[1]):
                cand = candidates[:, col_idx]
                if selected:
                    basis = np.column_stack(selected)
                    cand = cand - basis @ (basis.T @ cand)
                norm = float(np.linalg.norm(cand))
                if norm <= 1e-8:
                    continue
                cand = cand / norm
                trial_u_np = cand[:, None] if current_u is None else np.column_stack([current_u, cand])
                trial_u = torch.as_tensor(trial_u_np, dtype=problem.dtype, device=problem.device)
                try:
                    fixed_stats = problem.estimate_augmented_stats(u_matrix=trial_u, split_name="cov")
                    val_eval = problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=fixed_stats, u_matrix=trial_u)
                except Exception:
                    continue
                total_evals += 1
                val_gain = float(val_eval.get("G_emp", float("nan")))
                if not np.isfinite(val_gain):
                    continue
                if best is None or val_gain > best["val_gain"]:
                    best = {
                        "direction": cand,
                        "trial_u": trial_u_np,
                        "fixed_stats": fixed_stats,
                        "val_eval": val_eval,
                        "val_gain": val_gain,
                    }
            if best is None:
                break
            if best["val_gain"] <= current_gain + 1e-8 and selected:
                break
            selected.append(best["direction"])
            current_u = best["trial_u"]
            current_gain = best["val_gain"]
            best_records.append({"step": int(step_idx + 1), "val_gain": float(current_gain)})

        if current_u is None or current_u.shape[1] <= 0:
            return

        q, _ = np.linalg.qr(np.asarray(current_u, dtype=np.float64))
        calibrated = q[:, : current_u.shape[1]].astype(np.float32)
        meta["synthetic_aux_true_directions"] = calibrated
        meta["synthetic_aux_truth_source"] = "error_covariance_calibrated_val_gain"
        meta["synthetic_aux_truth_calibration_records"] = best_records
        meta["synthetic_aux_truth_candidate_evals"] = int(total_evals)
        bundle.meta = meta
        print(
            "  calibrated synthetic_aux true directions "
            f"source=error_covariance val_gain={current_gain:+.4f} "
            f"k={calibrated.shape[1]} candidate_evals={total_evals}"
        )

    def _build_oracle_true_aux_selection(self, bundle, problem):
        true_u_np = self._synthetic_true_aux_directions(bundle)
        if true_u_np is None:
            return None
        method_start = time.perf_counter()
        true_u = torch.as_tensor(true_u_np, dtype=problem.dtype, device=problem.device)
        meta = getattr(bundle, "meta", {}) or {}
        greedy_first = meta.get("synthetic_aux_greedy_first_direction")
        greedy_first_u = None
        if greedy_first is not None:
            greedy_first = np.asarray(greedy_first, dtype=np.float64)
            if greedy_first.ndim == 2 and greedy_first.shape[0] == true_u_np.shape[0] and greedy_first.shape[1] >= 1:
                greedy_first_u = torch.as_tensor(greedy_first[:, :1], dtype=problem.dtype, device=problem.device)
        per_k_records = []
        for k_cap in [int(value) for value in self.args.regain_k_values]:
            k_effective = int(min(max(0, k_cap), true_u.shape[1]))
            if k_effective == 1 and greedy_first_u is not None:
                u_k = greedy_first_u
            else:
                u_k = true_u[:, :k_effective]
            fixed_stats = problem.estimate_augmented_stats(u_matrix=u_k, split_name="cov")
            search_eval = problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=fixed_stats, u_matrix=u_k)
            val_eval = problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=fixed_stats, u_matrix=u_k)
            test_eval = problem.evaluate_candidate_with_fixed_stats("test", fixed_stats=fixed_stats, u_matrix=u_k)
            per_k_records.append(
                {
                    "method": "OracleTrueAux",
                    "k": int(k_cap),
                    "k_cap": int(k_cap),
                    "k_effective": int(k_effective),
                    "U": u_k.detach().clone(),
                    "V": None,
                    "search_eval": search_eval,
                    "val_eval": val_eval,
                    "test_eval": test_eval,
                    "accepted_steps": int(k_effective),
                    "total_candidate_evals": 3,
                    "runtime_s": float(time.perf_counter() - method_start),
                }
            )
        if not per_k_records:
            return None
        selected = max(per_k_records, key=lambda item: item["val_eval"]["G_emp"])
        selected = dict(selected)
        selected["selected_on"] = "oracle_true_aux_val_gain"
        selected["trace"] = []
        selected["per_k"] = per_k_records
        selected["runtime_s"] = float(time.perf_counter() - method_start)
        return selected

    @staticmethod
    def _include_stagewise_cost(selection, stage):
        """Charge a reused stagewise sweep once, retaining the measured JR increment."""
        if stage is None:
            return  # A standalone JR sweep already includes direction search.

        def include_cost(record, shared):
            record["incremental_runtime_s"] = record["runtime_s"]
            record["incremental_candidate_evals"] = record["total_candidate_evals"]
            record["runtime_s"] += shared["runtime_s"]
            record["total_candidate_evals"] += shared["total_candidate_evals"]

        selection["incremental_wall_time_s"] = selection["wall_time_s"]
        selection["wall_time_s"] += stage["wall_time_s"]
        include_cost(selection, stage)
        stage_by_k = {record["k"]: record for record in stage["per_k"]}
        for record in selection["per_k"]:
            include_cost(record, stage_by_k[record["k"]])

    def _build_efficiency_rows(self, dataset, summary_rows, trace_rows, method_selections):
        trace_frame = pd.DataFrame(trace_rows)
        rows = []
        for summary in summary_rows:
            method = summary["method"]
            selection = method_selections.get(method, {})
            method_trace = pd.DataFrame()
            if not trace_frame.empty and "method" in trace_frame.columns:
                # Attribute the shared search without duplicating rows in the trace CSV.
                methods = [method]
                if "incremental_wall_time_s" in selection:
                    methods.append("Regain-Stagewise")
                method_trace = trace_frame[trace_frame["method"].isin(methods)]

            phase_counts = {}
            accepted_by_phase = {}
            if not method_trace.empty and "phase" in method_trace.columns:
                phase_counts = method_trace["phase"].value_counts(dropna=False).to_dict()
                if "accepted" in method_trace.columns:
                    for phase, group in method_trace.groupby("phase", dropna=False):
                        accepted_by_phase[str(phase)] = int(
                            pd.to_numeric(group["accepted"], errors="coerce").fillna(0).sum()
                        )

            runtime_s = float(selection.get("wall_time_s", summary.get("runtime_s", 0.0)))
            if runtime_s <= 0.0:
                runtime_s = float(summary.get("runtime_s", 0.0))
            candidate_evals = int(summary.get("total_candidate_evals", 0))
            test_gain = float(summary.get("test_gain", 0.0))
            val_gain = float(summary.get("val_gain", 0.0))
            search_gain = float(summary.get("search_gain", 0.0))
            test_mse_all = float(summary.get("test_mse_all", np.nan))
            test_mae_all = float(summary.get("test_mae_all", np.nan))
            gpu_memory = selection.get("gpu_memory")
            if gpu_memory is None:
                gpu_memory = {
                    "gpu_peak_allocated_mb": np.nan,
                    "gpu_peak_reserved_mb": np.nan,
                    "gpu_current_allocated_mb": np.nan,
                    "gpu_current_reserved_mb": np.nan,
                }

            rows.append(
                {
                    "dataset": str(dataset),
                    "predictor": str(self.args.predictor),
                    "seed": int(self.args.seed),
                    "method": method,
                    "k": int(summary.get("k", 0)),
                    "k_cap": int(summary.get("k_cap", summary.get("k", 0))),
                    "k_effective": int(summary.get("k_effective", summary.get("k", 0))),
                    "selected_on": summary.get("selected_on", ""),
                    "runtime_s": runtime_s,
                    "algorithm_runtime_s": float(summary.get("runtime_s", 0.0)),
                    "incremental_runtime_s": selection.get("incremental_wall_time_s"),
                    "incremental_candidate_evals": summary.get("incremental_candidate_evals"),
                    "total_candidate_evals": candidate_evals,
                    "accepted_steps": int(summary.get("accepted_steps", 0)),
                    "trace_rows": int(len(method_trace)),
                    "stagewise_trace_rows": int(phase_counts.get("stagewise", 0)),
                    "stagewise_select_rows": int(phase_counts.get("stagewise-select", 0)),
                    "joint_trace_rows": int(phase_counts.get("joint", 0)),
                    "stagewise_accepted_steps": int(accepted_by_phase.get("stagewise-select", 0)),
                    "joint_accepted_steps": int(accepted_by_phase.get("joint", 0)),
                    "search_gain": search_gain,
                    "val_gain": val_gain,
                    "test_gain": test_gain,
                    "test_mae_all": test_mae_all,
                    "test_mse_all": test_mse_all,
                    "candidate_evals_per_second": self._safe_ratio(candidate_evals, runtime_s),
                    "seconds_per_candidate_eval": self._safe_ratio(runtime_s, candidate_evals),
                    "test_gain_per_second": self._safe_ratio(test_gain, runtime_s),
                    "val_gain_per_second": self._safe_ratio(val_gain, runtime_s),
                    "search_gain_per_second": self._safe_ratio(search_gain, runtime_s),
                    "test_gain_per_candidate_eval": self._safe_ratio(test_gain, candidate_evals),
                    "val_gain_per_candidate_eval": self._safe_ratio(val_gain, candidate_evals),
                    "mae_per_second": self._safe_ratio(test_mae_all, runtime_s),
                    "mse_per_second": self._safe_ratio(test_mse_all, runtime_s),
                    "used_math_sdpa": int(selection.get("used_math_sdpa", 0)),
                    **gpu_memory,
                }
            )
        return rows

    @staticmethod
    def _summary_row(
        method,
        k_value,
        selected_on,
        eval_search,
        eval_val,
        eval_test,
        accepted_steps,
        total_candidate_evals,
        runtime_s,
        k_cap=None,
        k_effective=None,
        has_observed_upper=True,
        reported_subset_label=None,
        reported_channel_names=None,
        reported_channel_indices=None,
        incremental_runtime_s=None,
        incremental_candidate_evals=None,
    ):
        if k_cap is None:
            k_cap = k_value
        if k_effective is None:
            k_effective = k_value
        if has_observed_upper:
            rmse_bottom = float(eval_test["rmse"]["bottom"])
            rmse_upper = float(eval_test["rmse"]["upper"])
            rmse_all = float(eval_test["rmse"]["all"])
            rmse_series_mean = float(eval_test["rmse"]["series_mean"])
        else:
            rmse_bottom = float("nan")
            rmse_upper = float("nan")
            rmse_all = float(eval_test["rmse"]["all"])
            rmse_series_mean = float("nan")
        reported_subset_label = str(reported_subset_label or "reported").strip().lower()
        reported_mae = float(eval_test["rmse"].get(f"mae_{reported_subset_label}", float("nan")))
        reported_mse = float(eval_test["rmse"].get(f"mse_{reported_subset_label}", float("nan")))
        reported_rmse = float(eval_test["rmse"].get(f"rmse_{reported_subset_label}", float("nan")))
        reported_rmse_series_mean = float(
            eval_test["rmse"].get(f"rmse_{reported_subset_label}_series_mean", float("nan"))
        )
        reported_count = int(eval_test["rmse"].get(f"{reported_subset_label}_count", 0))
        mase_bottom = float(eval_test["rmse"].get("mase_bottom", float("nan")))
        mase_upper = float(eval_test["rmse"].get("mase_upper", float("nan")))
        mase_all = float(eval_test["rmse"].get("mase_all", float("nan")))
        row = {
            "method": method,
            "k": int(k_value),
            "k_cap": int(k_cap),
            "k_effective": int(k_effective),
            "selected_on": selected_on,
            "search_gain": float(eval_search["G_emp"]),
            "val_gain": float(eval_val["G_emp"]),
            "test_gain": float(eval_test["G_emp"]),
            "test_mae_all": float(eval_test["rmse"]["mae_all"]),
            "test_mse_all": float(eval_test["rmse"]["mse_all"]),
            "test_rmse_bottom": rmse_bottom,
            "test_rmse_upper": rmse_upper,
            "test_rmse_all": rmse_all,
            "test_mase_bottom": mase_bottom,
            "test_mase_upper": mase_upper,
            "test_mase_all": mase_all,
            "test_rmse_series_mean": rmse_series_mean,
            "reported_subset_label": reported_subset_label if reported_count > 0 else "",
            "reported_subset_count": reported_count,
            "test_mae_reported": reported_mae,
            "test_mse_reported": reported_mse,
            "test_rmse_reported": reported_rmse,
            "test_rmse_reported_series_mean": reported_rmse_series_mean,
            "accepted_steps": int(accepted_steps),
            "total_candidate_evals": int(total_candidate_evals),
            "runtime_s": float(runtime_s),
            "incremental_runtime_s": incremental_runtime_s,
            "incremental_candidate_evals": incremental_candidate_evals,
        }
        per_series_mae = np.asarray(eval_test["rmse"].get("per_series_mae", []), dtype=np.float64)
        per_series_mse = np.asarray(eval_test["rmse"].get("per_series_mse", []), dtype=np.float64)
        per_series_rmse = np.asarray(eval_test["rmse"].get("per_series_rmse", []), dtype=np.float64)
        for channel_name, index in zip(reported_channel_names or [], reported_channel_indices or []):
            suffix = ExpRegain._sanitize_prefix(channel_name)
            series_index = int(index)
            row[f"test_mae_{suffix}"] = (
                float(per_series_mae[series_index]) if 0 <= series_index < per_series_mae.shape[0] else float("nan")
            )
            row[f"test_mse_{suffix}"] = (
                float(per_series_mse[series_index]) if 0 <= series_index < per_series_mse.shape[0] else float("nan")
            )
            row[f"test_rmse_{suffix}"] = (
                float(per_series_rmse[series_index]) if 0 <= series_index < per_series_rmse.shape[0] else float("nan")
            )
        return row

    def _build_selected_payload(self, bundle, problem, selected_models):
        payload = {
            "S0": bundle.S0.astype(np.float32),
            "split_bounds": np.asarray(
                [
                    [problem.splits["cov"].start, problem.splits["cov"].end],
                    [problem.splits["search"].start, problem.splits["search"].end],
                    [problem.splits["val"].start, problem.splits["val"].end],
                    [problem.splits["test"].start, problem.splits["test"].end],
                ],
                dtype=np.int64,
            ),
            "k_values": np.asarray([int(value) for value in self.args.regain_k_values], dtype=np.int64),
        }
        true_aux = self._synthetic_true_aux_directions(bundle)
        meta = getattr(bundle, "meta", {}) or {}
        if true_aux is not None:
            payload["synthetic_aux_true_directions"] = true_aux.astype(np.float32)
            distractor = meta.get("synthetic_aux_distractor_directions")
            if distractor is not None:
                payload["synthetic_aux_distractor_directions"] = np.asarray(distractor, dtype=np.float32)
        for meta_key in [
            "synthetic_aux_predictability_distractor_directions",
            "synthetic_aux_pca_distractor_directions",
            "synthetic_aux_series_variance_diag",
            "synthetic_aux_oracle_w_diag",
            "synthetic_aux_oracle_r_diag",
            "synthetic_aux_oracle_alpha_diag",
            "synthetic_aux_oracle_true_gain_diag",
            "synthetic_aux_oracle_w_matrix",
            "synthetic_aux_oracle_r_matrix",
            "synthetic_aux_oracle_k_matrix",
            "synthetic_aux_greedy_first_direction",
            "synthetic_aux_greedy_pair_directions",
            "synthetic_aux_orthogonal_matrix",
        ]:
            if meta_key in meta:
                payload[meta_key] = np.asarray(meta[meta_key], dtype=np.float32)
        if "synthetic_aux_role_labels" in meta:
            payload["synthetic_aux_role_labels"] = np.asarray(meta["synthetic_aux_role_labels"], dtype=str)
        for meta_key in [
            "synthetic_aux_population_oracle_gain",
            "synthetic_aux_population_greedy_first_gain",
            "synthetic_aux_population_greedy_pair_gain",
            "synthetic_aux_population_greedy_gap",
            "synthetic_aux_population_relative_greedy_gap",
            "synthetic_aux_non_nested_angle_deg",
            "synthetic_aux_non_nested_attempt",
            "synthetic_aux_non_nested_active_dim",
        ]:
            if meta_key in meta:
                payload[meta_key] = np.asarray([float(meta[meta_key])], dtype=np.float64)
        for method, selection in selected_models.items():
            prefix = self._sanitize_prefix(method)
            payload[f"{prefix}_k"] = np.asarray([int(selection["k"])], dtype=np.int64)
            payload[f"{prefix}_k_effective"] = np.asarray([int(selection.get("k_effective", selection["k"]))], dtype=np.int64)
            payload[f"{prefix}_search_gain"] = np.asarray([float(selection["search_eval"]["G_emp"])], dtype=np.float64)
            payload[f"{prefix}_val_gain"] = np.asarray([float(selection["val_eval"]["G_emp"])], dtype=np.float64)
            payload[f"{prefix}_test_gain"] = np.asarray([float(selection["test_eval"]["G_emp"])], dtype=np.float64)
            payload[f"{prefix}_test_rmse"] = np.asarray(
                [
                    float(selection["test_eval"]["rmse"]["bottom"]),
                    float(selection["test_eval"]["rmse"]["upper"]),
                    float(selection["test_eval"]["rmse"]["all"]),
                ],
                dtype=np.float64,
            )
            payload[f"{prefix}_test_mase"] = np.asarray(
                [
                    float(selection["test_eval"]["rmse"].get("mase_bottom", np.nan)),
                    float(selection["test_eval"]["rmse"].get("mase_upper", np.nan)),
                    float(selection["test_eval"]["rmse"].get("mase_all", np.nan)),
                ],
                dtype=np.float64,
            )
            if selection.get("U") is not None:
                payload[f"{prefix}_U"] = selection["U"].detach().cpu().numpy().astype(np.float32)
            if selection.get("V") is not None:
                payload[f"{prefix}_V"] = selection["V"].detach().cpu().numpy().astype(np.float32)
            if selection.get("Phi") is not None:
                payload[f"{prefix}_Phi"] = selection["Phi"].detach().cpu().numpy().astype(np.float32)
        return payload

    def _regain_diagnostics_enabled(self):
        return bool(getattr(self.args, "regain_export_diagnostics", False))

    def _selection_matrices(self, selection):
        k_effective = int(selection.get("k_effective", selection.get("k", 0)))
        u_matrix = selection.get("U")
        v_matrix = selection.get("V")

        if u_matrix is None or k_effective <= 0:
            return None, None, 0

        u_matrix = torch.as_tensor(u_matrix, dtype=torch.float64, device=self.device)[:, :k_effective]
        if v_matrix is not None:
            v_matrix = torch.as_tensor(v_matrix, dtype=torch.float64, device=self.device)[:, :k_effective]
        return u_matrix, v_matrix, k_effective

    def _load_bottom_labels(self, dataset, bundle):
        n_bottom = int(bundle.meta["n"])
        dataset = str(dataset).strip().lower()
        if dataset in {"tourism", "tourism_small"}:
            header = pd.read_csv(self.args.bts_tour_path, nrows=0).columns.tolist()
            if len(header) >= n_bottom + 1:
                return np.asarray([str(label) for label in header[-n_bottom:]], dtype=object)
        return np.asarray([f"bottom_{idx:03d}" for idx in range(n_bottom)], dtype=object)

    @staticmethod
    def _build_all_node_metadata(bundle, bottom_labels):
        n_bottom = int(bundle.meta["n"])
        n_upper = int(bundle.meta["n_upper"])
        if n_upper <= 0:
            return bottom_labels.copy(), np.asarray(["bottom"] * n_bottom, dtype=object)

        upper_matrix = np.asarray(bundle.S0[:n_upper], dtype=np.float32)
        support_sizes = upper_matrix.sum(axis=1).astype(int).tolist()
        unique_sizes = sorted(set(support_sizes), reverse=True)
        size_to_level = {size: f"upper_level_{idx + 1}" for idx, size in enumerate(unique_sizes)}
        upper_labels = np.asarray([f"agg_{idx:03d}" for idx in range(n_upper)], dtype=object)
        upper_levels = np.asarray([size_to_level[size] for size in support_sizes], dtype=object)
        all_labels = np.concatenate([upper_labels, bottom_labels], axis=0)
        all_levels = np.concatenate([upper_levels, np.asarray(["bottom"] * n_bottom, dtype=object)], axis=0)
        return all_labels, all_levels

    def _evaluate_prefix_sequence(self, problem, method_name, selection):
        u_full, v_full, k_effective = self._selection_matrices(selection)
        if k_effective <= 0 or u_full is None:
            return [], []

        rows = []
        prefix_entries = []
        previous_search_gain = 0.0
        previous_val_gain = 0.0
        previous_test_gain = 0.0

        for prefix_j in range(1, k_effective + 1):
            u_prefix = u_full[:, :prefix_j]
            v_prefix = v_full[:, :prefix_j] if v_full is not None else None
            fixed_stats = problem.estimate_augmented_stats(
                v_matrix=v_prefix,
                u_matrix=None if v_prefix is not None else u_prefix,
                split_name="cov",
            )
            eval_search = problem.evaluate_candidate_with_fixed_stats(
                "search",
                fixed_stats=fixed_stats,
                u_matrix=u_prefix,
            )
            eval_val = problem.evaluate_candidate_with_fixed_stats(
                "val",
                fixed_stats=fixed_stats,
                u_matrix=u_prefix,
            )
            eval_test = problem.evaluate_candidate_with_fixed_stats(
                "test",
                fixed_stats=fixed_stats,
                u_matrix=u_prefix,
            )

            rows.append(
                {
                    "dataset": str(getattr(self.args, "dataset", "")),
                    "predictor": str(self.args.predictor),
                    "seed": int(self.args.seed),
                    "method": method_name,
                    "prefix_j": int(prefix_j),
                    "k_effective": int(k_effective),
                    "search_gain": float(eval_search["G_emp"]),
                    "val_gain": float(eval_val["G_emp"]),
                    "test_gain": float(eval_test["G_emp"]),
                    "search_marginal": float(eval_search["G_emp"] - previous_search_gain),
                    "val_marginal": float(eval_val["G_emp"] - previous_val_gain),
                    "test_marginal": float(eval_test["G_emp"] - previous_test_gain),
                    "selected_direction_idx": int(prefix_j) if method_name == "Regain" else np.nan,
                    "accepted": int(method_name == "Regain"),
                }
            )
            prefix_entries.append(
                {
                    "prefix_j": int(prefix_j),
                    "U": u_prefix.detach().clone(),
                    "V": None if v_prefix is None else v_prefix.detach().clone(),
                    "eval_search": eval_search,
                    "eval_val": eval_val,
                    "eval_test": eval_test,
                    "fixed_stats": fixed_stats,
                }
            )
            previous_search_gain = float(eval_search["G_emp"])
            previous_val_gain = float(eval_val["G_emp"])
            previous_test_gain = float(eval_test["G_emp"])

        return rows, prefix_entries

    def _candidate_diag_row(self, problem, source, prefix_j, direction_u, base_evals, candidate_evals, probe_index=np.nan):
        standalone_search = problem.evaluate_auxiliary_predictability_detailed("search", u_matrix=direction_u)
        standalone_val = problem.evaluate_auxiliary_predictability_detailed("val", u_matrix=direction_u)
        return {
            "dataset": str(getattr(self.args, "dataset", "")),
            "predictor": str(self.args.predictor),
            "seed": int(self.args.seed),
            "source": str(source),
            "prefix_j": int(prefix_j),
            "probe_index": probe_index,
            "standalone_pred_loss_search": float(standalone_search["loss"]),
            "standalone_pred_loss_val": float(standalone_val["loss"]),
            "standalone_pred_rmse_search": float(standalone_search["rmse"]),
            "marginal_gain_search": float(candidate_evals["search"]["G_emp"] - base_evals["search"]["G_emp"]),
            "marginal_gain_val": float(candidate_evals["val"]["G_emp"] - base_evals["val"]["G_emp"]),
            "marginal_gain_test": float(candidate_evals["test"]["G_emp"] - base_evals["test"]["G_emp"]),
            "accepted_prefix": int(prefix_j),
        }

    def _build_candidate_diagnostics(self, problem, selected_models):
        rows = []
        regain_selection = selected_models.get("Regain")
        predict_selection = selected_models.get("Predictability-based auxiliary selection")
        baseline_evals = {
            "search": problem.baseline["search"],
            "val": problem.baseline["val"],
            "test": problem.baseline["test"],
        }

        regain_rows, regain_prefixes = self._evaluate_prefix_sequence(problem, "Regain", regain_selection) if regain_selection else ([], [])
        predict_rows, predict_prefixes = (
            self._evaluate_prefix_sequence(problem, "Predictability-based auxiliary selection", predict_selection)
            if predict_selection
            else ([], [])
        )

        for prefix_entry in regain_prefixes:
            prefix_j = int(prefix_entry["prefix_j"])
            direction_u = prefix_entry["U"][:, prefix_j - 1 : prefix_j]
            base_evals = baseline_evals if prefix_j == 1 else {
                "search": regain_prefixes[prefix_j - 2]["eval_search"],
                "val": regain_prefixes[prefix_j - 2]["eval_val"],
                "test": regain_prefixes[prefix_j - 2]["eval_test"],
            }
            candidate_evals = {
                "search": prefix_entry["eval_search"],
                "val": prefix_entry["eval_val"],
                "test": prefix_entry["eval_test"],
            }
            rows.append(self._candidate_diag_row(problem, "regain_selected", prefix_j, direction_u, base_evals, candidate_evals))

        for prefix_entry in predict_prefixes:
            prefix_j = int(prefix_entry["prefix_j"])
            direction_u = prefix_entry["U"][:, prefix_j - 1 : prefix_j]
            base_evals = baseline_evals if prefix_j == 1 else {
                "search": predict_prefixes[prefix_j - 2]["eval_search"],
                "val": predict_prefixes[prefix_j - 2]["eval_val"],
                "test": predict_prefixes[prefix_j - 2]["eval_test"],
            }
            candidate_evals = {
                "search": prefix_entry["eval_search"],
                "val": prefix_entry["eval_val"],
                "test": prefix_entry["eval_test"],
            }
            rows.append(
                self._candidate_diag_row(
                    problem,
                    "predictability_selected",
                    prefix_j,
                    direction_u,
                    base_evals,
                    candidate_evals,
                )
            )

        if regain_selection is None:
            return regain_rows, rows

        regain_u, regain_v, regain_k = self._selection_matrices(regain_selection)
        if regain_u is None or regain_k <= 0:
            return regain_rows, rows

        probe_count = int(max(0, getattr(self.args, "regain_diag_random_probe_count", 64)))
        for prefix_j in range(1, regain_k + 1):
            base_v = _empty_stiefel(problem.n_bottom, device=problem.device, dtype=problem.dtype) if prefix_j == 1 else regain_v[:, : prefix_j - 1]
            base_evals = baseline_evals if prefix_j == 1 else {
                "search": regain_prefixes[prefix_j - 2]["eval_search"],
                "val": regain_prefixes[prefix_j - 2]["eval_val"],
                "test": regain_prefixes[prefix_j - 2]["eval_test"],
            }
            for probe_index in range(probe_count):
                generator = torch.Generator(device=problem.device)
                generator.manual_seed(int(self.args.seed) + 100000 * prefix_j + int(probe_index))
                direction_v = _random_orthogonal_direction(
                    base_v,
                    n_bottom=problem.n_bottom,
                    device=problem.device,
                    dtype=problem.dtype,
                    generator=generator,
                )
                candidate_v = _stack_direction(base_v, direction_v)
                candidate_u = problem.d_inv_half @ candidate_v
                fixed_stats = problem.estimate_augmented_stats(v_matrix=candidate_v, split_name="cov")
                candidate_evals = {
                    "search": problem.evaluate_candidate_with_fixed_stats("search", fixed_stats=fixed_stats, u_matrix=candidate_u),
                    "val": problem.evaluate_candidate_with_fixed_stats("val", fixed_stats=fixed_stats, u_matrix=candidate_u),
                    "test": problem.evaluate_candidate_with_fixed_stats("test", fixed_stats=fixed_stats, u_matrix=candidate_u),
                }
                rows.append(
                    self._candidate_diag_row(
                        problem,
                        "random_probe",
                        prefix_j,
                        problem.d_inv_half @ direction_v,
                        base_evals,
                        candidate_evals,
                        probe_index=int(probe_index),
                    )
                )

        return regain_rows + predict_rows, rows

    def _build_panel_diagnostics(self, dataset, bundle, problem, selected_models):
        bottom_labels = self._load_bottom_labels(dataset, bundle)
        all_labels, all_levels = self._build_all_node_metadata(bundle, bottom_labels)
        baseline_test = problem.evaluate_baseline_detailed("test")
        baseline_sq_error = (baseline_test["pred_all"] - baseline_test["true_all"]) ** 2

        payload = {
            "seed": np.asarray([int(self.args.seed)], dtype=np.int64),
            "is_representative_seed": np.asarray(
                [int(int(self.args.seed) == int(getattr(self.args, "regain_diag_export_repr_seed", 42)))],
                dtype=np.int64,
            ),
            "bottom_labels": bottom_labels,
            "all_node_labels": all_labels,
            "all_node_levels": all_levels,
        }

        payload["natural_only_reconciliation_test_per_origin_per_horizon_loss"] = (
            baseline_test["per_origin_per_horizon_loss"].detach().cpu().numpy().astype(np.float32)
        )

        for method_name in ["Predictability-based auxiliary selection", "Regain"]:
            selection = selected_models.get(method_name)
            if selection is None:
                continue
            prefix = self._sanitize_prefix(method_name)
            u_matrix, v_matrix, k_effective = self._selection_matrices(selection)
            if u_matrix is None or k_effective <= 0:
                detailed = baseline_test
                u_export = torch.zeros((problem.n_bottom, 0), dtype=problem.dtype, device=problem.device)
            else:
                fixed_stats = problem.estimate_augmented_stats(
                    v_matrix=v_matrix,
                    u_matrix=None if v_matrix is not None else u_matrix,
                    split_name="cov",
                )
                detailed = problem.evaluate_candidate_detailed(
                    "test",
                    fixed_stats=fixed_stats,
                    u_matrix=u_matrix,
                )
                u_export = u_matrix

            sq_error = (detailed["pred_all"] - detailed["true_all"]) ** 2
            per_origin_per_node_improvement = torch.mean(baseline_sq_error - sq_error, dim=1)
            payload[f"{prefix}_U"] = u_export.detach().cpu().numpy().astype(np.float32)
            payload[f"{prefix}_test_per_origin_per_horizon_loss"] = (
                detailed["per_origin_per_horizon_loss"].detach().cpu().numpy().astype(np.float32)
            )
            payload[f"{prefix}_test_per_origin_per_node_improvement"] = (
                per_origin_per_node_improvement.detach().cpu().numpy().astype(np.float32)
            )

        regain_selection = selected_models.get("Regain")
        if regain_selection is not None:
            regain_u, _, regain_k = self._selection_matrices(regain_selection)
            if regain_u is not None and regain_k > 0:
                predictability_loss = []
                k_term = []
                r_term = []
                analytic_gain_h = []
                empirical_gain_h = []
                for direction_idx in range(regain_k):
                    direction_u = regain_u[:, direction_idx : direction_idx + 1]
                    summary = problem.summarize_single_direction_diagnostics(direction_u, eval_split="test", stats_split="cov")
                    predictability_loss.append(summary["predictability_loss"].detach().cpu().numpy())
                    k_term.append(summary["K_term"].detach().cpu().numpy())
                    r_term.append(summary["R_term"].detach().cpu().numpy())
                    analytic_gain_h.append(summary["analytic_gain_h"].detach().cpu().numpy())
                    empirical_gain_h.append(summary["empirical_gain_h"].detach().cpu().numpy())
                payload["regain_direction_indices"] = np.asarray(np.arange(1, regain_k + 1), dtype=np.int64)
                payload["regain_direction_predictability_loss"] = np.asarray(predictability_loss, dtype=np.float32)
                payload["regain_direction_K_term"] = np.asarray(k_term, dtype=np.float32)
                payload["regain_direction_R_term"] = np.asarray(r_term, dtype=np.float32)
                payload["regain_direction_analytic_gain_h"] = np.asarray(analytic_gain_h, dtype=np.float32)
                payload["regain_direction_empirical_gain_h"] = np.asarray(empirical_gain_h, dtype=np.float32)

        return payload

    def _export_diagnostics(self, dataset, bundle, problem, selected_models):
        if not self._regain_diagnostics_enabled():
            return

        prefix_path = f"{self.args.out_dir}/regain_prefix_diagnostics_{dataset}.csv"
        candidate_path = f"{self.args.out_dir}/regain_candidate_diagnostics_{dataset}.csv"
        panel_path = f"{self.args.out_dir}/regain_panel_diagnostics_{dataset}.npz"

        prefix_rows, candidate_rows = self._build_candidate_diagnostics(problem, selected_models)
        prefix_columns = [
            "dataset",
            "predictor",
            "seed",
            "method",
            "prefix_j",
            "k_effective",
            "search_gain",
            "val_gain",
            "test_gain",
            "search_marginal",
            "val_marginal",
            "test_marginal",
            "selected_direction_idx",
            "accepted",
        ]
        candidate_columns = [
            "dataset",
            "predictor",
            "seed",
            "source",
            "prefix_j",
            "probe_index",
            "standalone_pred_loss_search",
            "standalone_pred_loss_val",
            "standalone_pred_rmse_search",
            "marginal_gain_search",
            "marginal_gain_val",
            "marginal_gain_test",
            "accepted_prefix",
        ]
        pd.DataFrame(prefix_rows, columns=prefix_columns).to_csv(prefix_path, index=False, float_format="%.6f")
        pd.DataFrame(candidate_rows, columns=candidate_columns).to_csv(candidate_path, index=False, float_format="%.6f")
        np.savez_compressed(panel_path, **self._build_panel_diagnostics(dataset, bundle, problem, selected_models))

    def _evaluate_unreconciled_forecast(self, problem, forecaster, split_name, forecast_space="bottom"):
        split = problem.splits[str(split_name)]
        forecast_space = str(forecast_space).strip().lower()
        if forecast_space == "bottom":
            base_forecast = forecaster.forecast(problem.bottom_series, split.context_indices, allow_grad=False).to(
                dtype=problem.dtype,
                device=problem.device,
            )
            pred_all = base_forecast @ problem.S.T
        elif forecast_space == "all":
            pred_all = forecaster.forecast(problem.y_series, split.context_indices, allow_grad=False).to(
                dtype=problem.dtype,
                device=problem.device,
            )
        else:
            raise ValueError(f"Unknown forecast_space: {forecast_space}")

        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        for horizon_idx in range(problem.pred_len):
            pred_h = pred_all[:, horizon_idx, :]
            true_h = split.target_all[:, horizon_idx, :]
            diff = pred_h - true_h
            per_h_losses.append(torch.mean(torch.einsum("bi,ij,bj->b", diff, problem.q_matrix, diff)))
            pred_all_rows.append(pred_h)
            true_all_rows.append(true_h)

        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        loss = float(torch.mean(torch.stack(per_h_losses)).item())
        return {
            "loss": loss,
            "G_emp": float(problem.baseline[split_name]["loss"] - loss),
            "G_ana": 0.0,
            "rmse": compute_error_metrics(
                stacked_pred,
                stacked_true,
                problem.n_upper,
                subset_indices=problem.reported_series_indices,
                subset_label=problem.reported_series_label,
                mase_scale=problem.mase_scale,
            ),
        }


    def _evaluate_mint_input_forecast(self, problem, split_name):
        split = problem.splits[str(split_name)]
        per_h_losses = []
        pred_all_rows = []
        true_all_rows = []
        for horizon_idx in range(problem.pred_len):
            pred_h = split.yhat_nat[:, horizon_idx, :]
            true_h = split.target_all[:, horizon_idx, :]
            diff = pred_h - true_h
            per_h_losses.append(torch.mean(torch.einsum("bi,ij,bj->b", diff, problem.q_matrix, diff)))
            pred_all_rows.append(pred_h)
            true_all_rows.append(true_h)

        stacked_pred = torch.cat(pred_all_rows, dim=0)
        stacked_true = torch.cat(true_all_rows, dim=0)
        loss = float(torch.mean(torch.stack(per_h_losses)).item())
        return {
            "loss": loss,
            "G_emp": float(problem.baseline[split_name]["loss"] - loss),
            "G_ana": 0.0,
            "rmse": compute_error_metrics(
                stacked_pred,
                stacked_true,
                problem.n_upper,
                subset_indices=problem.reported_series_indices,
                subset_label=problem.reported_series_label,
                mase_scale=problem.mase_scale,
            ),
        }

    def _base_forecast_spec(self, bundle):
        has_observed_upper = self._has_observed_upper(bundle)
        forecast_space = "bottom" if has_observed_upper else "all"
        if has_observed_upper:
            return {
                "forecast_space": forecast_space,
                "univariate_label": "Base forecast (univariate bottom->all)",
                "multivariate_label": "Base forecast (multivariate bottom->all)",
            }
        return {
            "forecast_space": forecast_space,
            "univariate_label": "Base forecast (univariate all-series)",
            "multivariate_label": "Base forecast (multivariate all-series)",
        }

    def _collect_base_forecast_selections(self, bundle, problem, forecaster):
        selections = {}
        forecast_spec = self._base_forecast_spec(bundle)
        forecast_space = forecast_spec["forecast_space"]

        if isinstance(forecaster, SyntheticAuxOracleForecaster):
            univariate_forecaster = forecaster
        else:
            univariate_forecaster = FrozenPredictorForecaster(
                self,
                self.args.predictor,
                mode="per_series",
                foundation_series_mode="series",
            )
            univariate_forecaster.preflight(1, self.args.seq_len)

        bottom_search = self._evaluate_unreconciled_forecast(problem, univariate_forecaster, "search", forecast_space=forecast_space)
        bottom_val = self._evaluate_unreconciled_forecast(problem, univariate_forecaster, "val", forecast_space=forecast_space)
        bottom_test = self._evaluate_unreconciled_forecast(problem, univariate_forecaster, "test", forecast_space=forecast_space)
        selections[forecast_spec["univariate_label"]] = {
            "k": 0,
            "k_cap": 0,
            "k_effective": 0,
            "V": None,
            "U": None,
            "search_eval": bottom_search,
            "val_eval": bottom_val,
            "test_eval": bottom_test,
            "accepted_steps": 0,
            "total_candidate_evals": 0,
            "runtime_s": 0.0,
        }

        supports_multivariate_base = (
            forecaster.supports_joint_interaction(problem.n_bottom)
            if forecast_space == "bottom"
            else forecaster.supports_multivariate_all_output(problem.n_all)
        )
        if supports_multivariate_base:
            joint_bottom_search = self._evaluate_unreconciled_forecast(problem, forecaster, "search", forecast_space=forecast_space)
            joint_bottom_val = self._evaluate_unreconciled_forecast(problem, forecaster, "val", forecast_space=forecast_space)
            joint_bottom_test = self._evaluate_unreconciled_forecast(problem, forecaster, "test", forecast_space=forecast_space)
            selections[forecast_spec["multivariate_label"]] = {
                "k": 0,
                "k_cap": 0,
                "k_effective": 0,
                "V": None,
                "U": None,
                "search_eval": joint_bottom_search,
                "val_eval": joint_bottom_val,
                "test_eval": joint_bottom_test,
                "accepted_steps": 0,
                "total_candidate_evals": 0,
                "runtime_s": 0.0,
            }

        return selections

    def _build_problem_split_bounds(self, bundle, total_steps):
        train_len = int(len(bundle.train))
        val_len = int(len(bundle.val))
        test_len = int(len(bundle.test))
        total_steps = int(total_steps)

        if train_len + val_len + test_len != total_steps:
            raise ValueError(
                "Bundle split lengths do not match the concatenated series length. "
                f"train={train_len}, val={val_len}, test={test_len}, total={total_steps}."
            )

        requested_cov_len = int(self.args.regain_split_cov_len)
        requested_search_len = int(self.args.regain_split_search_len)
        if requested_cov_len <= 0 or requested_search_len <= 0:
            raise ValueError(
                f"Regain split lengths must be positive; got cov={requested_cov_len}, search={requested_search_len}."
            )

        total_weight = requested_cov_len + requested_search_len
        cov_ratio = float(requested_cov_len) / float(total_weight)
        cov_len = int(round(train_len * cov_ratio))
        cov_len = max(1, min(cov_len, train_len - 1))

        cov_start = 0
        cov_end = cov_start + cov_len
        # Partition the training segment contiguously into cov and search using
        # regain_split_cov_len:regain_split_search_len as ratio weights.
        search_start = cov_end
        search_end = train_len

        return {
            "cov": (cov_start, cov_end),
            "search": (search_start, search_end),
            "val": (train_len, train_len + val_len),
            "test": (train_len + val_len, total_steps),
        }

    def run(self, dataset):
        bundle = self._prepare_bundle(dataset)
        n_bottom = int(bundle.meta["n"])
        if any(k > n_bottom for k in self.args.regain_k_values):
            raise ValueError(f"Direction budgets cannot exceed the {n_bottom} bottom series in {dataset}.")
        full_bottom_orig = np.concatenate(
            [
                denormalize_bottom(bundle.train, bundle.norm_stats),
                denormalize_bottom(bundle.val, bundle.norm_stats),
                denormalize_bottom(bundle.test, bundle.norm_stats),
            ],
            axis=0,
        ).astype(np.float32)
        compare_methods = self._canonical_method_names()
        if bundle.meta.get("synthetic_aux_truth_source") == "frozen_oracle_gain_surface":
            forecaster = SyntheticAuxOracleForecaster(
                full_bottom_orig,
                bundle.meta,
                pred_len=self.args.pred_len,
                device=self.device,
            )
        else:
            forecaster = FrozenPredictorForecaster(self, self.args.predictor)

        print()
        print("=" * 70)
        print(f"  Regain - {dataset}")
        print("=" * 70)
        print(f"  predictor={self.args.predictor}  seq_len={self.args.seq_len}  pred_len={self.args.pred_len}")
        print(f"  T={bundle.meta['T']}  n={bundle.meta['n']}  N={bundle.meta['N']}  n_upper={bundle.meta['n_upper']}")
        reported_channels = bundle.meta.get("reported_channel_subset_channels", [])
        if reported_channels:
            print(
                "  reported_subset="
                f"{bundle.meta.get('reported_channel_subset_name', 'reported')} "
                f"({len(reported_channels)}): {', '.join(str(value) for value in reported_channels)}"
            )
        print(
            f"  k_values={self.args.regain_k_values}  "
            f"restarts={self.args.regain_restarts}  max_iter={self.args.regain_max_iter}"
        )
        print(f"  methods={', '.join(compare_methods)}")

        preflight_start = time.time()
        forecaster.preflight(bundle.meta["N"], self.args.seq_len)
        print(f"  forecaster preflight ok ({time.time() - preflight_start:.2f}s)")
        if any(
            method in compare_methods
            for method in [
                "Predictability-based auxiliary selection",
                "Regain-Stagewise",
                "Regain",
            ]
        ) and not forecaster.supports_direct_gain(bundle.meta["N"]):
            raise ValueError(
                "Predictability-based auxiliary selection and Regain require a differentiable predictor backend. "
                "Chronos2 is supported; TimesFM is supported only with timesfm25_backend=transformers."
            )

        q_matrix = (
            np.eye(int(bundle.meta["N"]), dtype=np.float32)
            if bundle.meta.get("synthetic_aux_truth_source") == "frozen_oracle_gain_surface"
            else None
        )
        problem = RegainProblem(
            bottom_series=full_bottom_orig,
            s_matrix=bundle.S0.astype(np.float32),
            n_upper=bundle.meta["n_upper"],
            q_matrix=q_matrix,
            seq_len=self.args.seq_len,
            pred_len=self.args.pred_len,
            forecaster=forecaster,
            split_cov_len=self.args.regain_split_cov_len,
            split_search_len=self.args.regain_split_search_len,
            split_bounds=self._build_problem_split_bounds(bundle, full_bottom_orig.shape[0]),
            reported_series_indices=bundle.meta.get("reported_channel_subset_indices", []),
            reported_series_label=bundle.meta.get("reported_channel_subset_name", "reported"),
            device=self.device,
            dtype=torch.float64,
        )

        if getattr(self.args, "paper_protocol", False):
            from regain.protocol import validate_layout
            validate_layout(dataset, self.args.seq_len, self.args.pred_len, problem.split_layout())

        precompute_start = time.time()
        problem.precompute()
        print(f"  baseline precompute ok ({time.time() - precompute_start:.2f}s)")
        split_layout = problem.split_layout()
        effective_cov_len = int(split_layout["cov"]["end"] - split_layout["cov"]["start"])
        effective_search_len = int(split_layout["search"]["end"] - split_layout["search"]["start"])
        print(
            "  splits: "
            + " | ".join(
                f"{name}=[{spec['start']},{spec['end']}) origins={spec['n_origins']}"
                for name, spec in split_layout.items()
            )
        )

        config_payload = namespace_to_dict(self.args)
        environment = {"python": platform.python_version(), "cuda": torch.version.cuda}
        for package in ("torch", "numpy", "pandas", "scipy", "scikit-learn",
                        "transformers", "chronos-forecasting", "huggingface-hub", "accelerate"):
            try:
                environment[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
        if self.device.type == "cuda":
            environment["gpu"] = torch.cuda.get_device_name(self.device)
        config_payload["environment"] = environment
        config_payload.update(
            {
                "dataset": dataset,
                "n": bundle.meta["n"],
                "N": bundle.meta["N"],
                "n_upper": bundle.meta["n_upper"],
                "split_layout": split_layout,
                "compare_methods": compare_methods,
                "regain_split_policy": "train_ratio_partition",
                "requested_regain_split_cov_weight": int(self.args.regain_split_cov_len),
                "requested_regain_split_search_weight": int(self.args.regain_split_search_len),
                "requested_regain_split_search_len": int(self.args.regain_split_search_len),
                "effective_regain_split_cov_len": effective_cov_len,
                "effective_regain_split_search_len": effective_search_len,
                "reported_channel_subset_name": bundle.meta.get("reported_channel_subset_name", ""),
                "reported_channel_subset_channels": bundle.meta.get("reported_channel_subset_channels", []),
                "reported_channel_subset_indices": bundle.meta.get("reported_channel_subset_indices", []),
            }
        )
        save_json(config_payload, f"{self.args.out_dir}/regain_config_{dataset}.json")

        summary_rows = []
        per_k_rows = []
        trace_rows = []
        selected_models = {}
        has_observed_upper = self._has_observed_upper(bundle)
        method_selections = {}
        reported_subset_label = bundle.meta.get("reported_channel_subset_name", "reported")
        reported_channel_names = bundle.meta.get("reported_channel_subset_channels", [])
        reported_channel_indices = bundle.meta.get("reported_channel_subset_indices", [])

        # The unreconciled all-node input below is the BASE row in both tables.
        base_forecast_selections = {} if getattr(self.args, "paper_protocol", False) else (
            self._collect_base_forecast_selections(bundle, problem, forecaster)
        )
        for method_name, selection in base_forecast_selections.items():
            selected_models[method_name] = selection
            method_selections[method_name] = selection
            summary_rows.append(
                self._summary_row(
                    method=method_name,
                    k_value=0,
                    selected_on="base_forecast",
                    eval_search=selection["search_eval"],
                    eval_val=selection["val_eval"],
                    eval_test=selection["test_eval"],
                    accepted_steps=0,
                    total_candidate_evals=0,
                    runtime_s=0.0,
                    k_cap=0,
                    k_effective=0,
                    has_observed_upper=has_observed_upper,
                    reported_subset_label=reported_subset_label,
                    reported_channel_names=reported_channel_names,
                    reported_channel_indices=reported_channel_indices,
                )
            )
            per_k_rows.append(
                self._summary_row(
                    method=method_name,
                    k_value=0,
                    selected_on="base_forecast",
                    eval_search=selection["search_eval"],
                    eval_val=selection["val_eval"],
                    eval_test=selection["test_eval"],
                    accepted_steps=0,
                    total_candidate_evals=0,
                    runtime_s=0.0,
                    k_cap=0,
                    k_effective=0,
                    has_observed_upper=has_observed_upper,
                    reported_subset_label=reported_subset_label,
                    reported_channel_names=reported_channel_names,
                    reported_channel_indices=reported_channel_indices,
                )
            )

        mint_input_method = "Baseline direct forecast (input to MinT)"
        mint_input_search = self._evaluate_mint_input_forecast(problem, "search")
        mint_input_val = self._evaluate_mint_input_forecast(problem, "val")
        mint_input_test = self._evaluate_mint_input_forecast(problem, "test")
        mint_input_selection = {
            "k": 0,
            "k_cap": 0,
            "k_effective": 0,
            "V": None,
            "U": None,
            "search_eval": mint_input_search,
            "val_eval": mint_input_val,
            "test_eval": mint_input_test,
            "accepted_steps": 0,
            "total_candidate_evals": 0,
            "runtime_s": 0.0,
        }
        selected_models[mint_input_method] = mint_input_selection
        method_selections[mint_input_method] = mint_input_selection
        for target_rows in (summary_rows, per_k_rows):
            target_rows.append(
                self._summary_row(
                    method=mint_input_method,
                    k_value=0,
                    selected_on="mint_input",
                    eval_search=mint_input_search,
                    eval_val=mint_input_val,
                    eval_test=mint_input_test,
                    accepted_steps=0,
                    total_candidate_evals=0,
                    runtime_s=0.0,
                    k_cap=0,
                    k_effective=0,
                    has_observed_upper=has_observed_upper,
                    reported_subset_label=reported_subset_label,
                    reported_channel_names=reported_channel_names,
                    reported_channel_indices=reported_channel_indices,
                )
            )

        mint_variant_specs = [
            ("MinT-OLS", "ols"),
            ("MinT-Var", "var"),
            ("MinT-Shrinkage", "shrinkage"),
            ("MinT-WLS-diag", "wls_diag"),
        ]
        for mint_method, mint_variant in mint_variant_specs:
            if mint_method not in compare_methods:
                continue
            fixed_stats = problem.estimate_natural_reconciliation_stats(mint_variant, split_name="cov", pool_horizons=True)
            mint_search = problem.evaluate_natural_reconciliation("search", fixed_stats=fixed_stats)
            mint_val = problem.evaluate_natural_reconciliation("val", fixed_stats=fixed_stats)
            mint_test = problem.evaluate_natural_reconciliation("test", fixed_stats=fixed_stats)
            selection = {
                "k": 0,
                "k_cap": 0,
                "k_effective": 0,
                "V": torch.zeros((problem.n_bottom, 0), dtype=problem.dtype, device=problem.device),
                "U": None,
                "search_eval": mint_search,
                "val_eval": mint_val,
                "test_eval": mint_test,
                "accepted_steps": 0,
                "total_candidate_evals": 0,
                "runtime_s": 0.0,
            }
            selected_models[mint_method] = selection
            method_selections[mint_method] = selection
            for target_rows in (summary_rows, per_k_rows):
                target_rows.append(
                    self._summary_row(
                        method=mint_method,
                        k_value=0,
                        selected_on=mint_variant,
                        eval_search=mint_search,
                        eval_val=mint_val,
                        eval_test=mint_test,
                        accepted_steps=0,
                        total_candidate_evals=0,
                        runtime_s=0.0,
                        k_cap=0,
                        k_effective=0,
                        has_observed_upper=has_observed_upper,
                        reported_subset_label=reported_subset_label,
                        reported_channel_names=reported_channel_names,
                        reported_channel_indices=reported_channel_indices,
                    )
                )

        if dataset == "synthetic_aux" and bundle.meta.get("synthetic_aux_truth_source") not in {
            "orthogonal_ar_planted",
            "frozen_oracle_gain_surface",
        }:
            self._calibrate_synthetic_error_covariance_truth(bundle, problem)

        if "OracleTrueAux" in compare_methods:
            print("  running OracleTrueAux ...")
            oracle_selection = self._build_oracle_true_aux_selection(bundle, problem)
            if oracle_selection is None:
                raise ValueError("OracleTrueAux was requested, but dataset metadata has no synthetic true auxiliary directions.")
            selected_models["OracleTrueAux"] = oracle_selection
            method_selections["OracleTrueAux"] = oracle_selection
            summary_rows.append(
                self._summary_row(
                    method="OracleTrueAux",
                    k_value=oracle_selection["k"],
                    selected_on=oracle_selection["selected_on"],
                    eval_search=oracle_selection["search_eval"],
                    eval_val=oracle_selection["val_eval"],
                    eval_test=oracle_selection["test_eval"],
                    accepted_steps=oracle_selection["accepted_steps"],
                    total_candidate_evals=oracle_selection["total_candidate_evals"],
                    runtime_s=oracle_selection["runtime_s"],
                    k_cap=oracle_selection.get("k_cap", oracle_selection["k"]),
                    k_effective=oracle_selection.get("k_effective", oracle_selection["k"]),
                    has_observed_upper=has_observed_upper,
                    reported_subset_label=reported_subset_label,
                    reported_channel_names=reported_channel_names,
                    reported_channel_indices=reported_channel_indices,
                )
            )
            for per_k in oracle_selection.get("per_k", []):
                per_k_rows.append(
                    self._summary_row(
                        method="OracleTrueAux",
                        k_value=per_k["k"],
                        selected_on="oracle_true_aux",
                        eval_search=per_k["search_eval"],
                        eval_val=per_k["val_eval"],
                        eval_test=per_k["test_eval"],
                        accepted_steps=per_k["accepted_steps"],
                        total_candidate_evals=per_k["total_candidate_evals"],
                        runtime_s=per_k["runtime_s"],
                        k_cap=per_k.get("k_cap", per_k["k"]),
                        k_effective=per_k.get("k_effective", per_k["k"]),
                        has_observed_upper=has_observed_upper,
                        reported_subset_label=reported_subset_label,
                        reported_channel_names=reported_channel_names,
                        reported_channel_indices=reported_channel_indices,
                    )
                )

        for method_name in [
            "FLAP",
            "Random auxiliary directions",
            "Predictability-based auxiliary selection",
            "Regain-Stagewise",
            "Regain",
        ]:
            if method_name not in compare_methods:
                continue
            print(f"  running {method_name} ...")
            self._sync_device()
            self._reset_peak_memory_stats()
            method_wall_start = time.perf_counter()
            stage = method_selections.get("Regain-Stagewise") if method_name == "Regain" else None
            selection = run_method_sweep(
                rand_init=getattr(self.args, "regain_rand_init", "warm"),
                direct_gain_warm_start_per_k=stage["per_k"] if stage else None,
                joint_inner_steps=self.args.regain_joint_inner_steps,
                problem=problem,
                method_name=method_name,
                k_values=self.args.regain_k_values,
                restarts=self.args.regain_restarts,
                max_iter=self.args.regain_max_iter,
                basis_dim=self.args.regain_basis_dim,
                seed=self.args.seed,
                stagewise_restarts=self.args.regain_gaintr_stagewise_restarts,
                stagewise_outer_loops=self.args.regain_gaintr_stagewise_outer_loops,
                stagewise_inner_steps=self.args.regain_gaintr_stagewise_inner_steps,
                stagewise_lr=self.args.regain_gaintr_stagewise_lr,
                joint_max_iter=(0 if method_name == "Predictability-based auxiliary selection"
                                and getattr(self.args, "paper_protocol", False) else self.args.regain_gaintr_joint_max_iter),
                radius_init_scale=self.args.regain_gaintr_radius_init,
                radius_max_scale=self.args.regain_gaintr_radius_max,
                radius_min_scale=self.args.regain_gaintr_radius_min,
                regain_gaintr_basis_dim=self.args.regain_gaintr_basis_dim,
                val_block_count=self.args.regain_val_block_count,
                val_block_min_positive_fraction=self.args.regain_val_block_min_positive_fraction,
                val_block_min_gain=self.args.regain_val_block_min_gain,
            )
            self._sync_device()
            selection["wall_time_s"] = float(time.perf_counter() - method_wall_start)
            self._include_stagewise_cost(selection, stage)
            selection["gpu_memory"] = self._gpu_memory_snapshot()
            selection["used_math_sdpa"] = int(bool(getattr(forecaster, "used_math_sdpa", False)))
            selected_models[method_name] = selection
            method_selections[method_name] = selection
            trace_rows.extend(selection.get("trace", []))
            summary_rows.append(
                self._summary_row(
                    method=method_name,
                    k_value=selection["k"],
                    selected_on=selection["selected_on"],
                    eval_search=selection["search_eval"],
                    eval_val=selection["val_eval"],
                    eval_test=selection["test_eval"],
                    accepted_steps=selection["accepted_steps"],
                    total_candidate_evals=selection["total_candidate_evals"],
                    runtime_s=selection["runtime_s"],
                    incremental_runtime_s=selection.get("incremental_runtime_s"),
                    incremental_candidate_evals=selection.get("incremental_candidate_evals"),
                    k_cap=selection.get("k_cap", selection["k"]),
                    k_effective=selection.get("k_effective", selection["k"]),
                    has_observed_upper=has_observed_upper,
                    reported_subset_label=reported_subset_label,
                    reported_channel_names=reported_channel_names,
                    reported_channel_indices=reported_channel_indices,
                )
            )
            for per_k in selection.get("per_k", []):
                per_k_rows.append(
                    self._summary_row(
                        method=method_name,
                        k_value=per_k["k"],
                        selected_on="val_gain",
                        eval_search=per_k["search_eval"],
                        eval_val=per_k["val_eval"],
                        eval_test=per_k["test_eval"],
                        accepted_steps=per_k["accepted_steps"],
                        total_candidate_evals=per_k["total_candidate_evals"],
                        runtime_s=per_k["runtime_s"],
                        incremental_runtime_s=per_k.get("incremental_runtime_s"),
                        incremental_candidate_evals=per_k.get("incremental_candidate_evals"),
                        k_cap=per_k.get("k_cap", per_k["k"]),
                        k_effective=per_k.get("k_effective", per_k["k"]),
                        has_observed_upper=has_observed_upper,
                        reported_subset_label=reported_subset_label,
                        reported_channel_names=reported_channel_names,
                        reported_channel_indices=reported_channel_indices,
                    )
                )

        def enrich_synthetic_recovery(rows):
            if self._synthetic_true_aux_directions(bundle) is None:
                return
            for row in rows:
                method = row.get("method")
                selection = method_selections.get(method)
                if selection is None:
                    continue
                candidate = None
                if int(row.get("k", -1)) == int(selection.get("k", -2)):
                    candidate = selection
                for per_k in selection.get("per_k", []) or []:
                    if int(row.get("k", -1)) == int(per_k.get("k", -2)):
                        candidate = per_k
                        break
                if candidate is not None:
                    row.update(self._selection_recovery_metrics(bundle, candidate))

        enrich_synthetic_recovery(summary_rows)
        enrich_synthetic_recovery(per_k_rows)

        summary_path = f"{self.args.out_dir}/regain_summary_{dataset}.csv"
        per_k_path = f"{self.args.out_dir}/regain_k_sweep_{dataset}.csv"
        trace_path = f"{self.args.out_dir}/regain_search_trace_{dataset}.csv"
        efficiency_path = f"{self.args.out_dir}/regain_efficiency_{dataset}.csv"
        npz_path = f"{self.args.out_dir}/regain_selected_{dataset}.npz"

        summary_columns = [
            "method",
            "k",
            "k_cap",
            "k_effective",
            "selected_on",
            "search_gain",
            "val_gain",
            "test_gain",
            "test_mae_all",
            "test_mse_all",
            "test_rmse_bottom",
            "test_rmse_upper",
            "test_rmse_all",
            "test_mase_bottom",
            "test_mase_upper",
            "test_mase_all",
            "test_rmse_series_mean",
            "reported_subset_label",
            "reported_subset_count",
            "test_mae_reported",
            "test_mse_reported",
            "test_rmse_reported",
            "test_rmse_reported_series_mean",
            *self._reported_channel_metric_columns(reported_channel_names),
            "synthetic_subspace_overlap",
            "synthetic_max_principal_angle_deg",
            "synthetic_mean_principal_angle_deg",
            "synthetic_matched_abs_cosine_mean",
            "synthetic_matched_abs_cosine_min",
            "synthetic_true_direction_coverage_mean",
            "synthetic_selected_direction_purity_mean",
            "accepted_steps",
            "total_candidate_evals",
            "runtime_s",
            "incremental_runtime_s",
            "incremental_candidate_evals",
        ]
        efficiency_rows = self._build_efficiency_rows(dataset, summary_rows, trace_rows, method_selections)
        efficiency_columns = [
            "dataset",
            "predictor",
            "seed",
            "method",
            "k",
            "k_cap",
            "k_effective",
            "selected_on",
            "runtime_s",
            "algorithm_runtime_s",
            "incremental_runtime_s",
            "incremental_candidate_evals",
            "total_candidate_evals",
            "accepted_steps",
            "trace_rows",
            "stagewise_trace_rows",
            "stagewise_select_rows",
            "joint_trace_rows",
            "stagewise_accepted_steps",
            "joint_accepted_steps",
            "search_gain",
            "val_gain",
            "test_gain",
            "test_mae_all",
            "test_mse_all",
            "candidate_evals_per_second",
            "seconds_per_candidate_eval",
            "test_gain_per_second",
            "val_gain_per_second",
            "search_gain_per_second",
            "test_gain_per_candidate_eval",
            "val_gain_per_candidate_eval",
            "mae_per_second",
            "mse_per_second",
            "used_math_sdpa",
            "gpu_peak_allocated_mb",
            "gpu_peak_reserved_mb",
            "gpu_current_allocated_mb",
            "gpu_current_reserved_mb",
        ]
        pd.DataFrame(summary_rows, columns=summary_columns).to_csv(summary_path, index=False, float_format="%.6f")
        pd.DataFrame(per_k_rows, columns=summary_columns).to_csv(per_k_path, index=False, float_format="%.6f")
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False, float_format="%.6f")
        pd.DataFrame(efficiency_rows, columns=efficiency_columns).to_csv(efficiency_path, index=False, float_format="%.6f")
        np.savez_compressed(npz_path, **self._build_selected_payload(bundle, problem, selected_models))
        self._export_diagnostics(dataset, bundle, problem, selected_models)

        print()
        print("=" * 70)
        print(f"  SUMMARY - Regain - {dataset}")
        print("=" * 70)
        for row in summary_rows:
            if has_observed_upper:
                print(
                    f"  {row['method']:<28} "
                    f"k={row['k']:<2d} "
                    f"(cap={row['k_cap']:<2d}, eff={row['k_effective']:<2d}) "
                    f"search={row['search_gain']:+.4f}  "
                    f"val={row['val_gain']:+.4f}  "
                    f"test={row['test_gain']:+.4f}  "
                    f"rmse(bottom/upper/all)="
                    f"{row['test_rmse_bottom']:.4f}/"
                    f"{row['test_rmse_upper']:.4f}/"
                    f"{row['test_rmse_all']:.4f}  "
                    f"mase(bottom/upper/all)="
                    f"{row['test_mase_bottom']:.4f}/"
                    f"{row['test_mase_upper']:.4f}/"
                    f"{row['test_mase_all']:.4f}"
                )
            else:
                reported_suffix = ""
                if int(row.get("reported_subset_count", 0)) > 0:
                    reported_suffix = (
                        f"  mae({row['reported_subset_label']})={row['test_mae_reported']:.4f}"
                        f"  mse({row['reported_subset_label']})={row['test_mse_reported']:.4f}"
                    )
                print(
                    f"  {row['method']:<28} "
                    f"k={row['k']:<2d} "
                    f"(cap={row['k_cap']:<2d}, eff={row['k_effective']:<2d}) "
                    f"search={row['search_gain']:+.4f}  "
                    f"val={row['val_gain']:+.4f}  "
                    f"test={row['test_gain']:+.4f}  "
                    f"mae(all)={row['test_mae_all']:.4f}  "
                    f"mse(all)={row['test_mse_all']:.4f}  "
                    f"mase(all)={row['test_mase_all']:.4f}"
                    f"{reported_suffix}"
                )
        print(f"  summary: {summary_path}")
        print(f"  k-sweep: {per_k_path}")
        print(f"  trace:   {trace_path}")
        print(f"  cost:    {efficiency_path}")
        print(f"  select:  {npz_path}")
        if self._regain_diagnostics_enabled():
            print(f"  prefix:  {self.args.out_dir}/regain_prefix_diagnostics_{dataset}.csv")
            print(f"  cand:    {self.args.out_dir}/regain_candidate_diagnostics_{dataset}.csv")
            print(f"  panel:   {self.args.out_dir}/regain_panel_diagnostics_{dataset}.npz")
