import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_predictor_name(name):
    token = "".join(ch for ch in str(name).strip().upper() if ch.isalnum())
    aliases = {
        "CHRONOS2": "CHRONOS2",
        "CHRONOS": "CHRONOS2",
        "TIREX": "TIREX",
        "TIREX11GIFTEVAL": "TIREX",
        "TIMESFM": "TIMESFM25",
        "TIMESFM25": "TIMESFM25",
        "TIMESFM2P5": "TIMESFM25",
        "TIMESFM25TRANSFORMERS": "TIMESFM25",
        "MOIRAI": "MOIRAI2",
        "MOIRAI2": "MOIRAI2",
        "MOIRAI20": "MOIRAI2",
        "MOIRAI20RSMALL": "MOIRAI2",
    }
    return aliases.get(token, token)


def _resolve_torch_dtype(torch_dtype, arg_name):
    dtype_map = {
        "FLOAT32": torch.float32,
        "FLOAT": torch.float32,
        "FP32": torch.float32,
        "FLOAT16": torch.float16,
        "FP16": torch.float16,
        "BFLOAT16": torch.bfloat16,
        "BF16": torch.bfloat16,
    }
    dtype_token = str(torch_dtype).upper()
    if dtype_token not in dtype_map:
        raise ValueError(f"Unsupported {arg_name}={torch_dtype}")
    return dtype_map[dtype_token]


def _is_hf_model_dir(path_obj):
    path_obj = Path(path_obj).expanduser()
    if not path_obj.is_dir():
        return False
    has_config = (path_obj / "config.json").is_file()
    has_weights = any(
        _is_valid_hf_weight_artifact(path_obj / filename)
        for filename in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    )
    return bool(has_config and has_weights)


def _is_lfs_pointer_file(path_obj):
    path_obj = Path(path_obj).expanduser()
    if not path_obj.is_file():
        return False
    try:
        if path_obj.stat().st_size > 4096:
            return False
        text = path_obj.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return (
        "version https://git-lfs.github.com/spec/v1" in text
        and "oid sha256:" in text
    )


def _is_valid_hf_weight_artifact(path_obj):
    path_obj = Path(path_obj).expanduser()
    if not path_obj.is_file():
        return False

    if path_obj.suffix == ".json":
        try:
            payload = json.loads(path_obj.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shard_names = sorted({str(value) for value in weight_map.values() if str(value).strip()})
        if not shard_names:
            return False
        return all(_is_valid_hf_weight_artifact(path_obj.parent / shard_name) for shard_name in shard_names)

    if _is_lfs_pointer_file(path_obj):
        return False

    try:
        size_bytes = int(path_obj.stat().st_size)
    except OSError:
        return False
    return size_bytes >= 1024


def _candidate_local_model_dirs(model_id):
    token = str(model_id).strip()
    if not token:
        return []

    repo_root = Path(__file__).resolve().parents[1]
    search_roots = [repo_root, Path.cwd()]
    base = Path(token).expanduser()
    candidates = []

    def _push(path_obj):
        candidates.append(Path(path_obj).expanduser())

    # Keep the exact user token first.
    _push(base)
    if not base.is_absolute():
        for root in search_roots:
            _push(root / base)

    # Common local mirror names for HF repo ids such as amazon/chronos-2.
    is_repo_id = (
        token.count("/") == 1
        and "\\" not in token
        and ":" not in token
        and not token.startswith(("/", "./", "../", "~"))
    )
    if is_repo_id:
        leaf = token.split("/")[-1]
        compact_tokens = [token.replace("/", "-"), token.replace("/", "_"), leaf]
        for compact in compact_tokens:
            compact_path = Path(compact)
            _push(compact_path)
            for root in search_roots:
                _push(root / compact_path)

    unique = []
    seen = set()
    for cand in candidates:
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen:
            continue
        seen.add(key)
        unique.append(cand)
    return unique


def _resolve_chronos2_source(model_id, local_files_only):
    requested = str(model_id).strip()
    is_repo_id = (
        requested.count("/") == 1
        and "\\" not in requested
        and ":" not in requested
        and not requested.startswith(("/", "./", "../", "~"))
    )
    # For canonical HuggingFace repo ids, prefer the HF cache/Hub path unless the
    # caller explicitly requests local-only loading. This prevents stray local
    # mirrors or Git-LFS pointer directories from silently changing experiments.
    if is_repo_id and not bool(local_files_only):
        return requested, False, ""

    invalid_candidates = []
    for cand in _candidate_local_model_dirs(requested):
        if _is_hf_model_dir(cand):
            return str(cand.resolve()), True, requested
        if cand.is_dir() and (cand / "config.json").is_file():
            invalid_candidates.append(str(cand.resolve()))
    if bool(local_files_only) and invalid_candidates:
        raise FileNotFoundError(
            "Chronos-2 local_files_only=True was requested, but the discovered local checkpoint "
            "directory contains invalid or placeholder weight files. "
            f"Checked: {', '.join(invalid_candidates)}"
        )
    return requested, bool(local_files_only), ""


class _FoundationPredictorBase(nn.Module):
    def __init__(self, pred_len):
        super().__init__()
        self.pred_len = int(pred_len)
        # Keep a tiny parameter so static mode can still discover predictor params
        # even when a backend model is not an nn.Module.
        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)

    @staticmethod
    def _flatten_multivariate(batch):
        if batch.ndim != 3:
            raise ValueError(f"Expected shape (batch, seq_len, n_series), got {tuple(batch.shape)}.")
        batch_size, seq_len, n_series = batch.shape
        flat = batch.permute(0, 2, 1).reshape(batch_size * n_series, seq_len)
        return flat, int(batch_size), int(n_series)

    @staticmethod
    def _restore_multivariate(point_forecast, batch_size, n_series):
        horizon = point_forecast.shape[-1]
        return point_forecast.reshape(batch_size, n_series, horizon).permute(0, 2, 1).contiguous()

    def forward_with_loss(self, x, y):
        prediction = self.forward(x)
        return prediction, F.mse_loss(prediction, y)


class MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        padding = torch.cat([x[:, :1].expand(-1, self.kernel_size - 1, -1), x], dim=1)
        return self.avg(padding.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, n_series, individual=True, kernel_size=13, dropout=0.1):
        super().__init__()
        self.n_series = n_series
        self.individual = individual
        self.decomposition = MovingAvg(kernel_size)
        self.dropout = nn.Dropout(dropout)

        if individual:
            self.trend_layers = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_series)])
            self.seasonal_layers = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_series)])
        else:
            self.trend_layers = nn.Linear(seq_len, pred_len)
            self.seasonal_layers = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        trend = self.decomposition(x)
        seasonal = x - trend
        trend = self.dropout(trend)
        seasonal = self.dropout(seasonal)

        if self.individual:
            outputs = []
            for index in range(self.n_series):
                outputs.append(self.trend_layers[index](trend[..., index]) + self.seasonal_layers[index](seasonal[..., index]))
            return torch.stack(outputs, dim=-1)

        trend_part = self.trend_layers(trend.permute(0, 2, 1))
        seasonal_part = self.seasonal_layers(seasonal.permute(0, 2, 1))
        return (trend_part + seasonal_part).permute(0, 2, 1)


class ChannelMLP(nn.Module):
    def __init__(self, seq_len, pred_len, n_series, hidden=64, dropout=0.15):
        super().__init__()
        self.n_series = n_series
        self.networks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(seq_len, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, pred_len),
                )
                for _ in range(n_series)
            ]
        )

    def forward(self, x):
        outputs = [self.networks[index](x[..., index]) for index in range(self.n_series)]
        return torch.stack(outputs, dim=-1)


class AutoregressiveGRU(nn.Module):
    def __init__(self, seq_len, pred_len, n_series, hidden=64, n_layers=2, dropout=0.2):
        super().__init__()
        del seq_len
        self.pred_len = pred_len
        self.encoder = nn.GRU(
            n_series,
            hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.decoder = nn.GRU(
            n_series,
            hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.output_layer = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_series))

    def forward(self, x):
        _, hidden = self.encoder(x)
        decoder_input = x[:, -1:, :]
        outputs = []

        for _ in range(self.pred_len):
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            prediction = self.output_layer(decoder_output[:, 0, :])
            outputs.append(prediction)
            decoder_input = prediction.unsqueeze(1)

        return torch.stack(outputs, dim=1)


class Chronos2Predictor(nn.Module):
    """Wrapper around the official Chronos-2 model for multivariate forecasting."""

    def __init__(
        self,
        seq_len,
        pred_len,
        n_series,
        model_id="amazon/chronos-2",
        torch_dtype="float32",
        local_files_only=False,
        series_mode="grouped",
        revision=None,
    ):
        super().__init__()
        del seq_len
        del n_series
        try:
            from chronos.chronos2.model import Chronos2Model
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            message = (
                "Chronos-2 backend import failed. Install requirements/chronos2.txt "
                "in a separate environment from TimesFM. "
                f"Original error: {detail}"
            )
            if "torchvision::nms" in str(error):
                message += (
                    " Detected 'torchvision::nms' registration failure, which usually means "
                    "a broken or mismatched torch/torchvision install."
                )
            raise ImportError(message) from error

        torch_dtype_value = _resolve_torch_dtype(torch_dtype, "chronos2_torch_dtype")

        mode_aliases = {
            "grouped": "grouped",
            "multivariate": "grouped",
            "joint": "grouped",
            "series": "series",
            "single": "series",
            "univariate": "series",
            "independent": "series",
        }
        series_mode_key = str(series_mode).strip().lower()
        if series_mode_key not in mode_aliases:
            raise ValueError(
                f"Unsupported chronos2_series_mode={series_mode}. "
                "Expected one of: grouped, series."
            )
        self.series_mode = mode_aliases[series_mode_key]

        self.pred_len = int(pred_len)
        if revision:
            # A local mirror selected by its short name cannot establish a Hub revision.
            resolved_model_id, resolved_local_files_only, requested_model_id = model_id, local_files_only, ""
        else:
            resolved_model_id, resolved_local_files_only, requested_model_id = _resolve_chronos2_source(
                model_id=model_id, local_files_only=local_files_only,
            )
        if requested_model_id and resolved_model_id != requested_model_id:
            warnings.warn(
                "Chronos-2 local checkpoint detected; loading from local path "
                f"'{resolved_model_id}' instead of '{requested_model_id}'.",
                stacklevel=2,
            )
        self.model = Chronos2Model.from_pretrained(
            resolved_model_id,
            dtype=torch_dtype_value,
            local_files_only=bool(resolved_local_files_only),
            revision=revision,
        )
        self.output_patch_size = int(self.model.chronos_config.output_patch_size)
        self.num_output_patches = max(1, int(math.ceil(self.pred_len / float(self.output_patch_size))))

        quantiles = [float(value) for value in list(self.model.chronos_config.quantiles)]
        self.point_quantile_index = int(min(range(len(quantiles)), key=lambda idx: abs(quantiles[idx] - 0.5)))

    def _flatten_multivariate(self, batch):
        if batch.ndim != 3:
            raise ValueError(
                f"Chronos2Predictor expects shape (batch, seq_len, n_series), got {tuple(batch.shape)}."
            )
        batch_size, seq_len, n_series = batch.shape
        flat = batch.permute(0, 2, 1).reshape(batch_size * n_series, seq_len)
        if self.series_mode == "grouped":
            # Existing grouped mode: channels from the same sample share one group id.
            group_ids = (
                torch.arange(batch_size, device=batch.device, dtype=torch.long)
                .unsqueeze(1)
                .expand(batch_size, n_series)
                .reshape(-1)
            )
        else:
            # Series mode: each channel is treated as an independent univariate sample.
            group_ids = torch.arange(batch_size * n_series, device=batch.device, dtype=torch.long)
        return flat, group_ids, batch_size, n_series

    @staticmethod
    def _restore_multivariate(point_forecast, batch_size, n_series):
        horizon = point_forecast.shape[-1]
        return point_forecast.reshape(batch_size, n_series, horizon).permute(0, 2, 1).contiguous()

    def _point_from_outputs(self, outputs, batch_size, n_series):
        quantile_preds = outputs.quantile_preds
        if quantile_preds is None:
            raise RuntimeError("Chronos-2 forward returned no quantile predictions.")
        # quantile_preds: (batch * n_series, n_quantiles, horizon)
        point = quantile_preds[:, self.point_quantile_index, : self.pred_len]
        return self._restore_multivariate(point, batch_size, n_series)

    def forward_with_loss(self, x, y):
        context_flat, group_ids, batch_size, n_series = self._flatten_multivariate(x)
        target_flat = y.permute(0, 2, 1).reshape(batch_size * n_series, y.shape[1])
        outputs = self.model(
            context=context_flat,
            group_ids=group_ids,
            num_output_patches=self.num_output_patches,
            future_target=target_flat,
        )
        prediction = self._point_from_outputs(outputs, batch_size, n_series)
        loss = outputs.loss
        if loss is None:
            loss = F.mse_loss(prediction, y)
        return prediction, loss

    def forward(self, x):
        context_flat, group_ids, batch_size, n_series = self._flatten_multivariate(x)
        outputs = self.model(
            context=context_flat,
            group_ids=group_ids,
            num_output_patches=self.num_output_patches,
        )
        return self._point_from_outputs(outputs, batch_size, n_series)


class TiRexPredictor(_FoundationPredictorBase):
    """Pretrained TiRex zero-shot predictor."""

    def __init__(
        self,
        seq_len,
        pred_len,
        n_series,
        model_id="NX-AI/TiRex-1.1-gifteval",
        backend="auto",
        device="auto",
    ):
        super().__init__(pred_len=pred_len)
        del seq_len
        del n_series
        try:
            from tirex import load_model
        except Exception as error:
            raise ImportError(
                "TiRex requires tirex-ts. Install it with: pip install \"tirex-ts[all]==1.3.0\""
            ) from error

        backend_token = str(backend).strip().lower()
        device_token = str(device).strip().lower()
        model_kwargs = {}
        if backend_token == "auto":
            if torch.cuda.is_available():
                model_kwargs["backend"] = "cuda"
                if device_token == "auto":
                    model_kwargs["device"] = "cuda"
        else:
            model_kwargs["backend"] = backend
            if device_token != "auto":
                model_kwargs["device"] = device
        if device_token != "auto" and "device" not in model_kwargs:
            model_kwargs["device"] = device

        try:
            self.model = load_model(model_id, **model_kwargs)
        except TypeError:
            self.model = load_model(model_id)

    def _point_from_tirex(self, quantiles, mean, device):
        if mean is not None:
            point = torch.as_tensor(mean, dtype=torch.float32, device=device)
            if point.ndim == 1:
                point = point.unsqueeze(0)
            return point[:, : self.pred_len]

        quantiles_tensor = torch.as_tensor(quantiles, dtype=torch.float32, device=device)
        if quantiles_tensor.ndim == 3:
            median_idx = int(quantiles_tensor.shape[1] // 2)
            return quantiles_tensor[:, median_idx, : self.pred_len]
        if quantiles_tensor.ndim == 2:
            return quantiles_tensor[:, : self.pred_len]
        raise RuntimeError(f"Unexpected TiRex forecast shape: {tuple(quantiles_tensor.shape)}")

    def forward(self, x):
        flat, batch_size, n_series = self._flatten_multivariate(x)
        context = flat.detach().to(dtype=torch.float32)
        quantiles, mean = self.model.forecast(context=context, prediction_length=self.pred_len)
        point = self._point_from_tirex(quantiles, mean, device=x.device)
        if point.shape[0] != flat.shape[0] and point.shape[-1] == flat.shape[0]:
            point = point.transpose(0, 1)
        return self._restore_multivariate(point, batch_size, n_series)


class TimesFM25Predictor(_FoundationPredictorBase):
    """Pretrained TimesFM 2.5 predictor.

    It first tries the official timesfm package path used by GIFT-Eval.
    If unavailable, it falls back to the Transformers checkpoint path.
    """

    def __init__(
        self,
        seq_len,
        pred_len,
        n_series,
        model_id="google/timesfm-2.5-200m-transformers",
        torch_dtype="float32",
        local_files_only=False,
        forecast_context_len=None,
        batch_size=64,
        backend="auto",
        revision=None,
    ):
        super().__init__(pred_len=pred_len)
        del seq_len
        del n_series
        self.backend = None
        self.model = None
        self.tfm = None
        self._timesfm_configs = None
        self._timesfm_compile_signature = None
        self.batch_size = int(max(1, int(batch_size)))
        self._transformers_input_dtype = torch.float32
        requested_backend = str(backend).strip().lower()
        if requested_backend not in {"auto", "timesfm", "transformers"}:
            raise ValueError(
                f"Unsupported timesfm25_backend={backend}. Expected one of: auto, timesfm, transformers."
            )

        should_try_timesfm = requested_backend in {"auto", "timesfm"}
        if should_try_timesfm:
            try:
                from timesfm import configs
                from timesfm.timesfm_2p5 import timesfm_2p5_torch
                from huggingface_hub import hf_hub_download

                load_kwargs = {"revision": revision}
                if bool(local_files_only):
                    load_kwargs["local_files_only"] = True
                model_cls = timesfm_2p5_torch.TimesFM_2p5_200M_torch
                self.tfm = model_cls(torch_compile=False)
                weights_filename = str(getattr(model_cls, "WEIGHTS_FILENAME", "model.safetensors"))
                checkpoint_path = hf_hub_download(
                    repo_id=model_id,
                    filename=weights_filename,
                    **load_kwargs,
                )
                self.tfm.model.load_checkpoint(checkpoint_path, torch_compile=False)
                self._timesfm_configs = configs
                self.backend = "timesfm"
            except Exception as error:
                if requested_backend == "timesfm":
                    raise ImportError(
                        "TimesFM 2.5 official backend was requested but could not be initialized."
                    ) from error

        if self.backend is None:
            try:
                from transformers import TimesFm2_5ModelForPrediction
            except Exception as error:
                raise ImportError(
                    "TimesFM 2.5 requires TimesFm2_5ModelForPrediction. Install "
                    "requirements/timesfm.txt in a separate environment from Chronos-2."
                ) from error

            torch_dtype_value = _resolve_torch_dtype(torch_dtype, "timesfm25_torch_dtype")
            self.model = TimesFm2_5ModelForPrediction.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch_dtype_value,
                local_files_only=bool(local_files_only),
            )
            self.backend = "transformers"
            try:
                self._transformers_input_dtype = next(self.model.parameters()).dtype
            except StopIteration:
                self._transformers_input_dtype = torch_dtype_value
            except Exception:
                self._transformers_input_dtype = torch_dtype_value
        self.forecast_context_len = int(forecast_context_len) if forecast_context_len and int(forecast_context_len) > 0 else None

    def _extract_point_from_timesfm_preds(self, full_preds, device):
        full_preds = np.asarray(full_preds)
        if full_preds.ndim == 3 and full_preds.shape[2] >= 6:
            # Official notebook keeps [:, :, 1:] as quantiles(0.1..0.9).
            median_col = 5
            point_np = full_preds[:, : self.pred_len, median_col]
        elif full_preds.ndim == 3 and full_preds.shape[2] >= 1:
            point_np = full_preds[:, : self.pred_len, 0]
        elif full_preds.ndim == 2:
            point_np = full_preds[:, : self.pred_len]
        else:
            raise RuntimeError(f"Unexpected TimesFM forecast shape: {tuple(full_preds.shape)}")
        return torch.as_tensor(point_np, dtype=torch.float32, device=device)

    def _prepare_transformers_context_row(self, row):
        """Ensure per-series context length is compatible with TimesFM patching."""
        context_row = row.to(dtype=self._transformers_input_dtype)
        config = self.model.config
        patch_len = int(getattr(config, "patch_length", getattr(config, "patch_len", 32)))

        if self.forecast_context_len is not None:
            requested = max(1, int(self.forecast_context_len))
            keep = min(requested, int(context_row.shape[0]))
            context_row = context_row[-keep:]

        current_len = int(context_row.shape[0])
        if current_len == 0:
            raise ValueError("TimesFM needs at least one observation.")
        # Preserve the whole window, including the partial patch at the left edge.
        pad = (-current_len) % patch_len
        if pad:
            context_row = torch.cat([context_row[:1].expand(pad), context_row], dim=0)
        return context_row

    def forward(self, x):
        flat, batch_size, n_series = self._flatten_multivariate(x)
        if self.backend == "timesfm":
            context = [row.detach().to(dtype=torch.float32).cpu().numpy() for row in flat]
            max_context = max((int(arr.shape[0]) for arr in context), default=0)
            p = int(getattr(getattr(self.tfm, "model", None), "p", 1) or 1)
            max_context = ((max_context + p - 1) // p) * p
            compile_kwargs = {
                "max_context": min(15360, max_context),
                "max_horizon": 1024,
                "infer_is_positive": True,
                "use_continuous_quantile_head": True,
                "fix_quantile_crossing": True,
                "force_flip_invariance": True,
                "return_backcast": False,
                "normalize_inputs": True,
                "per_core_batch_size": min(128, self.batch_size),
            }
            if self.forecast_context_len is not None:
                compile_kwargs["max_context"] = int(self.forecast_context_len)
            compile_signature = tuple(sorted((str(key), str(value)) for key, value in compile_kwargs.items()))
            if self._timesfm_compile_signature != compile_signature:
                self.tfm.compile(forecast_config=self._timesfm_configs.ForecastConfig(**compile_kwargs))
                self._timesfm_compile_signature = compile_signature
            point_parts = []
            total = len(context)
            for start_idx in range(0, total, self.batch_size):
                end_idx = min(total, start_idx + self.batch_size)
                _, full_preds = self.tfm.forecast(horizon=self.pred_len, inputs=context[start_idx:end_idx])
                point_parts.append(self._extract_point_from_timesfm_preds(full_preds, device=x.device))
            point = torch.cat(point_parts, dim=0) if point_parts else torch.zeros((0, self.pred_len), dtype=torch.float32, device=x.device)
        else:
            context = [self._prepare_transformers_context_row(row) for row in flat]
            point_parts = []
            total = len(context)
            for start_idx in range(0, total, self.batch_size):
                end_idx = min(total, start_idx + self.batch_size)
                kwargs = {"past_values": context[start_idx:end_idx], "return_dict": True}
                if context and start_idx < len(context):
                    kwargs["forecast_context_len"] = int(context[start_idx].shape[0])
                outputs = self.model(**kwargs)
                if outputs.mean_predictions.shape[1] < self.pred_len:
                    raise ValueError("TimesFM checkpoint horizon is shorter than pred_len.")
                point_parts.append(outputs.mean_predictions[:, : self.pred_len].to(dtype=torch.float32))
            point = torch.cat(point_parts, dim=0) if point_parts else torch.zeros((0, self.pred_len), dtype=torch.float32, device=x.device)
        return self._restore_multivariate(point, batch_size, n_series)


class Moirai2Predictor(_FoundationPredictorBase):
    """Pretrained Moirai-2.0-R predictor using uni2ts."""

    @staticmethod
    def _build_moirai2_forecast(
        Moirai2Forecast,
        Moirai2Module,
        model_id,
        pred_len,
        context_len,
    ):
        module = Moirai2Module.from_pretrained(model_id)
        model_kwargs = {
            "module": module,
            "prediction_length": int(pred_len),
            "context_length": int(context_len),
            "target_dim": 1,
            "feat_dynamic_real_dim": 0,
            "past_feat_dynamic_real_dim": 0,
        }
        try:
            return Moirai2Forecast(**model_kwargs)
        except KeyError as error:
            if str(error).strip("'\"") != "n_series":
                raise

            warnings.warn(
                "Detected uni2ts/lightning incompatibility (missing 'n_series' during "
                "save_hyperparameters). Retrying Moirai2 initialization with a safe fallback.",
                RuntimeWarning,
            )

            original_save_hyperparameters = getattr(Moirai2Forecast, "save_hyperparameters", None)
            if original_save_hyperparameters is None:
                raise

            def _safe_save_hyperparameters(self, *args, **kwargs):
                try:
                    return original_save_hyperparameters(self, *args, **kwargs)
                except KeyError as inner_error:
                    if str(inner_error).strip("'\"") == "n_series":
                        return None
                    raise

            Moirai2Forecast.save_hyperparameters = _safe_save_hyperparameters
            try:
                return Moirai2Forecast(**model_kwargs)
            finally:
                Moirai2Forecast.save_hyperparameters = original_save_hyperparameters

    def __init__(
        self,
        seq_len,
        pred_len,
        n_series,
        model_id="Salesforce/moirai-2.0-R-small",
        context_length=None,
        batch_size=256,
        quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ):
        super().__init__(pred_len=pred_len)
        del n_series
        try:
            from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        except Exception as error:
            raise ImportError(
                "Moirai-2.0 requires uni2ts. Install from source: "
                "git clone https://github.com/SalesforceAIResearch/uni2ts && pip install -e '.[notebook]'"
            ) from error

        context_len = int(context_length) if context_length and int(context_length) > 0 else int(max(seq_len, pred_len))
        self.quantile_levels = tuple(float(q) for q in quantile_levels)
        self.quantile_levels_str = tuple(f"{q:.1f}" for q in self.quantile_levels)
        self.batch_size = int(max(1, int(batch_size)))
        self.model = self._build_moirai2_forecast(
            Moirai2Forecast=Moirai2Forecast,
            Moirai2Module=Moirai2Module,
            model_id=model_id,
            pred_len=pred_len,
            context_len=context_len,
        )

    def _extract_point_forecast(self, forecasts, device):
        forecast_tensor = torch.as_tensor(forecasts, dtype=torch.float32, device=device)
        if forecast_tensor.ndim == 4 and forecast_tensor.shape[-1] == 1:
            forecast_tensor = forecast_tensor.squeeze(-1)
        if forecast_tensor.ndim == 3:
            q_axis = None
            for axis_idx, axis_size in enumerate(forecast_tensor.shape):
                if axis_size == len(self.quantile_levels):
                    q_axis = axis_idx
                    break
            if q_axis is not None:
                forecast_tensor = forecast_tensor.movedim(q_axis, 1)
                q_idx = min(range(len(self.quantile_levels)), key=lambda idx: abs(self.quantile_levels[idx] - 0.5))
                point = forecast_tensor[:, q_idx, :]
            else:
                if forecast_tensor.shape[1] == 1:
                    point = forecast_tensor[:, 0, :]
                elif forecast_tensor.shape[2] == 1:
                    point = forecast_tensor[:, :, 0]
                else:
                    point = forecast_tensor[:, 0, :]
        elif forecast_tensor.ndim == 2:
            point = forecast_tensor
        elif forecast_tensor.ndim == 1:
            point = forecast_tensor.unsqueeze(0)
        else:
            raise RuntimeError(f"Unexpected Moirai2 forecast shape: {tuple(forecast_tensor.shape)}")
        return point[:, : self.pred_len]

    def forward(self, x):
        flat, batch_size, n_series = self._flatten_multivariate(x)
        past_target = [row.detach().to(dtype=torch.float32).cpu().numpy() for row in flat]
        forecast_parts = []
        total = len(past_target)
        for start_idx in range(0, total, self.batch_size):
            end_idx = min(total, start_idx + self.batch_size)
            forecast_parts.append(self.model.predict(past_target[start_idx:end_idx]))
        forecasts = np.concatenate([np.asarray(part) for part in forecast_parts], axis=0) if forecast_parts else np.zeros((0, self.pred_len))
        point = self._extract_point_forecast(forecasts, device=x.device)
        return self._restore_multivariate(point, batch_size, n_series)


def build_predictor(args, name, seq_len, pred_len, n_series, individual=True):
    predictor_name = str(name).strip()
    predictor_key = _normalize_predictor_name(predictor_name)

    if predictor_key == "DLINEAR":
        return DLinear(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            individual=individual,
            kernel_size=args.kernel_size,
            dropout=args.dropout,
        )
    if predictor_key == "MLP":
        return ChannelMLP(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            hidden=args.mlp_hidden,
            dropout=args.mlp_dropout,
        )
    if predictor_key == "GRU":
        return AutoregressiveGRU(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            hidden=args.gru_hidden,
            n_layers=args.gru_layers,
            dropout=args.gru_dropout,
        )
    if predictor_key == "CHRONOS2":
        return Chronos2Predictor(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            model_id=getattr(args, "chronos2_model_id", "amazon/chronos-2"),
            torch_dtype=getattr(args, "chronos2_torch_dtype", "float32"),
            local_files_only=getattr(args, "chronos2_local_files_only", False),
            series_mode=getattr(args, "chronos2_series_mode", "grouped"),
            revision=getattr(args, "chronos2_revision", None),
        )
    if predictor_key == "TIREX":
        return TiRexPredictor(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            model_id=getattr(args, "tirex_model_id", "NX-AI/TiRex-1.1-gifteval"),
            backend=getattr(args, "tirex_backend", "auto"),
            device=getattr(args, "tirex_device", "auto"),
        )
    if predictor_key == "TIMESFM25":
        return TimesFM25Predictor(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            model_id=getattr(args, "timesfm25_model_id", "google/timesfm-2.5-200m-transformers"),
            torch_dtype=getattr(args, "timesfm25_torch_dtype", "float32"),
            local_files_only=getattr(args, "timesfm25_local_files_only", False),
            forecast_context_len=getattr(args, "timesfm25_forecast_context_len", None),
            batch_size=getattr(args, "timesfm25_batch_size", 64),
            backend=getattr(args, "timesfm25_backend", "auto"),
            revision=getattr(args, "timesfm25_revision", None),
        )
    if predictor_key == "MOIRAI2":
        return Moirai2Predictor(
            seq_len=seq_len,
            pred_len=pred_len,
            n_series=n_series,
            model_id=getattr(args, "moirai2_model_id", "Salesforce/moirai-2.0-R-small"),
            context_length=getattr(args, "moirai2_context_length", None),
            batch_size=getattr(args, "moirai2_batch_size", 256),
        )
    raise ValueError(f"Unknown predictor: {name}")
