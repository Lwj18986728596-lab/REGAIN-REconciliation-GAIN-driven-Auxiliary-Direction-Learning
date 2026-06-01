import abc
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data_provider.data_factory import make_loader, make_parallel_loader, prepare_data_bundle
from models.predictors import build_predictor
from models.reconciliation import (
    EuclideanP,
    FlexS,
    IdempotentP,
    LearnableSOrig,
    StaticHierarchy,
    estimate_shrinkage_precision,
    init_static_hierarchy,
)
from utils.metrics import (
    bottom_to_all,
    denormalize_bottom,
    evaluate_split_all_orig,
    evaluate_split_bottom,
    print_bottom_result_table,
    print_result_table,
)
from utils.tools import ensure_dir, set_seed


class ExpBasic(abc.ABC):
    def __init__(self, args):
        self.args = args
        ensure_dir(self.args.out_dir)

        requested_device = str(self.args.device)
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)
        self.args.device = str(self.device)
        set_seed(self.args.seed)

    def _reset_seed(self):
        set_seed(self.args.seed)

    def _prepare_bundle(self, dataset):
        return prepare_data_bundle(self.args, dataset)

    def _make_loader(self, data, shuffle=True, history_data=None):
        return make_loader(
            data,
            self.args.seq_len,
            self.args.pred_len,
            self.args.batch_size,
            shuffle=shuffle,
            history_data=history_data,
        )

    def _make_parallel_loader(self, aggregate_data, bottom_data, shuffle=True):
        return make_parallel_loader(
            aggregate_data,
            bottom_data,
            self.args.seq_len,
            self.args.pred_len,
            self.args.batch_size,
            shuffle=shuffle,
        )

    def _build_predictor(self, predictor_name, n_series, individual=None):
        if individual is None:
            individual = self.args.individual
        return build_predictor(self.args, predictor_name, self.args.seq_len, self.args.pred_len, n_series, individual).to(self.device)

    def _predictor_weight_decay(self, predictor_name):
        return self.args.gru_wd if predictor_name == "GRU" else self.args.weight_decay

    @staticmethod
    def _is_chronos_predictor(predictor_name):
        token = "".join(ch for ch in str(predictor_name).strip().upper() if ch.isalnum())
        return token in {
            "CHRONOS2",
            "CHRONOS",
            "TIREX",
            "TIREX11GIFTEVAL",
            "TIMESFM",
            "TIMESFM25",
            "TIMESFM2P5",
            "MOIRAI",
            "MOIRAI2",
            "MOIRAI20",
            "MOIRAI20RSMALL",
        }

    @staticmethod
    def _has_observed_upper(bundle):
        meta = getattr(bundle, "meta", {}) or {}
        if "has_observed_upper" in meta:
            return bool(meta["has_observed_upper"])
        dataset = str(meta.get("dataset", "")).strip().lower()
        return dataset in {"bts", "tourism"}

    @staticmethod
    def _unique_module_parameters(*modules):
        seen = set()
        unique = []
        for module in modules:
            if module is None:
                continue
            for parameter in module.parameters():
                parameter_id = id(parameter)
                if parameter_id in seen:
                    continue
                seen.add(parameter_id)
                unique.append(parameter)
        return unique

    def _aggregate(self, data, s_matrix):
        return (data @ s_matrix.T).astype(np.float32)

    def _build_all_series_cache(self, bundle):
        if hasattr(bundle, "_all_series_cache"):
            return bundle._all_series_cache

        train_all_orig = bottom_to_all(denormalize_bottom(bundle.train, bundle.norm_stats), bundle.S0).astype(np.float32)
        val_all_orig = bottom_to_all(denormalize_bottom(bundle.val, bundle.norm_stats), bundle.S0).astype(np.float32)
        test_all_orig = bottom_to_all(denormalize_bottom(bundle.test, bundle.norm_stats), bundle.S0).astype(np.float32)

        mean_all = train_all_orig.mean(0, keepdims=True)
        std_all = train_all_orig.std(0, keepdims=True) + 1e-8
        cache = {
            "train_orig": train_all_orig,
            "val_orig": val_all_orig,
            "test_orig": test_all_orig,
            "mean_all": mean_all.astype(np.float32),
            "std_all": std_all.astype(np.float32),
            "train_norm": ((train_all_orig - mean_all) / std_all).astype(np.float32),
            "val_norm": ((val_all_orig - mean_all) / std_all).astype(np.float32),
            "test_norm": ((test_all_orig - mean_all) / std_all).astype(np.float32),
        }
        bundle._all_series_cache = cache
        return cache

    def _bottom_window_to_all_orig(self, x_bottom, bundle):
        return bottom_to_all(denormalize_bottom(x_bottom, bundle.norm_stats), bundle.S0).astype(np.float32)

    def _reconcile_bottom_forecast(self, base_forecast, p_param):
        return base_forecast @ p_param.T

    def _reconcile_all_forecast(self, base_forecast, p_param, s_tensor):
        return self._reconcile_bottom_forecast(base_forecast, p_param) @ s_tensor.T

    def _bottom_target_to_all(self, bottom_target, s_tensor):
        return bottom_target @ s_tensor.T

    def _paper_projection_loss(self, base_forecast, p_param, bottom_target, s_tensor, criterion, identity):
        reconciled_all = self._reconcile_all_forecast(base_forecast, p_param, s_tensor)
        target_all = self._bottom_target_to_all(bottom_target, s_tensor)
        loss_fit = criterion(reconciled_all, target_all)
        loss_idem = self.args.lambda_idem * torch.norm(p_param @ s_tensor - identity, p="fro") ** 2
        return loss_fit + loss_idem

    def _repeat_last(self, history):
        history = np.asarray(history, dtype=np.float32)
        return np.repeat(history[-1:], self.args.pred_len, axis=0).astype(np.float32)

    def _repeat_last_season(self, history, seasonal_period):
        history = np.asarray(history, dtype=np.float32)
        seasonal_period = int(max(1, seasonal_period))
        if history.shape[0] < seasonal_period:
            return self._repeat_last(history)
        start = history.shape[0] - seasonal_period
        indices = [start + (step % seasonal_period) for step in range(self.args.pred_len)]
        return history[indices].astype(np.float32)

    def _resolve_seasonal_period(self, bundle):
        del bundle
        period = getattr(self.args, "seasonal_period", None)
        if period is None:
            period = 12
        return max(1, min(int(period), self.args.seq_len))

    def _make_statistical_all_forecaster(self, bundle, method="naive"):
        seasonal_period = self._resolve_seasonal_period(bundle)

        def forecast_fn(x_bottom):
            history_all = self._bottom_window_to_all_orig(x_bottom, bundle)
            if method == "naive":
                return self._repeat_last(history_all)
            if method == "seasonal":
                return self._repeat_last_season(history_all, seasonal_period)
            raise ValueError(f"Unknown statistical baseline: {method}")

        return forecast_fn

    def _fit_erm_reconciler(self, bundle, base_predict_all_fn):
        n_windows = len(bundle.train) - self.args.seq_len - self.args.pred_len + 1
        if n_windows <= 0:
            raise ValueError("Not enough training windows to fit ERM reconciliation.")

        base_rows = []
        target_rows = []
        for index in range(n_windows):
            window_x = bundle.train[index:index + self.args.seq_len]
            window_y = bundle.train[index + self.args.seq_len:index + self.args.seq_len + self.args.pred_len]
            base_rows.append(base_predict_all_fn(window_x).reshape(-1, bundle.meta["N"]))
            target_rows.append(denormalize_bottom(window_y, bundle.norm_stats).reshape(-1, bundle.meta["n"]))

        base_matrix = np.concatenate(base_rows, axis=0).astype(np.float64)
        target_matrix = np.concatenate(target_rows, axis=0).astype(np.float64)
        base_mean = base_matrix.mean(0, keepdims=True)
        target_mean = target_matrix.mean(0, keepdims=True)
        base_centered = base_matrix - base_mean
        target_centered = target_matrix - target_mean
        ridge = max(0.0, float(getattr(self.args, "erm_ridge", 1e-4)))
        lhs = base_centered.T @ base_centered + ridge * np.eye(base_centered.shape[1], dtype=np.float64)
        weights = np.linalg.pinv(lhs) @ base_centered.T @ target_centered
        bias = target_mean - base_mean @ weights
        return {
            "weights": weights.astype(np.float32),
            "bias": bias.astype(np.float32),
        }

    def _erm_param_count(self, bundle):
        return bundle.meta["N"] * bundle.meta["n"] + bundle.meta["n"]

    def _run_erm_baseline(self, bundle, base_predict_all_fn, label, show_table=True):
        reconciler = self._fit_erm_reconciler(bundle, base_predict_all_fn)

        def predict_fn(x_bottom):
            base_all = base_predict_all_fn(x_bottom).reshape(-1, bundle.meta["N"]).astype(np.float32)
            bottom_forecast = base_all @ reconciler["weights"] + reconciler["bias"]
            return bottom_to_all(bottom_forecast.astype(np.float32), bundle.S0).astype(np.float32)

        results = self._evaluate_bundle(predict_fn, bundle, prediction_space="all")
        if show_table:
            print_result_table(label, results)
        return results

    def _evaluate_bundle(self, predict_fn, bundle, prediction_space="bottom"):
        evaluator = evaluate_split_bottom if prediction_space == "bottom" else evaluate_split_all_orig
        use_prev_history = bool(getattr(self.args, "eval_use_prev_history", True))
        history_by_split = {
            "train": None,
            "val": bundle.train if use_prev_history else None,
            "test": np.concatenate([bundle.train, bundle.val], axis=0).astype(np.float32) if use_prev_history else None,
        }
        return {
            split: evaluator(
                predict_fn,
                getattr(bundle, split),
                bundle.S0,
                bundle.meta["n_upper"],
                bundle.norm_stats,
                self.args.seq_len,
                self.args.pred_len,
                history_data=history_by_split[split],
            )
            for split in ["train", "val", "test"]
        }

    def _evaluate_bundle_bottom_identity(self, predict_fn, bundle):
        """Evaluate bottom-only forecasts without projecting through proxy S0 upper rows."""
        n_bottom = int(bundle.meta["n"])
        identity_s = np.eye(n_bottom, dtype=np.float32)
        use_prev_history = bool(getattr(self.args, "eval_use_prev_history", True))
        history_by_split = {
            "train": None,
            "val": bundle.train if use_prev_history else None,
            "test": np.concatenate([bundle.train, bundle.val], axis=0).astype(np.float32) if use_prev_history else None,
        }
        return {
            split: evaluate_split_bottom(
                predict_fn,
                getattr(bundle, split),
                identity_s,
                0,  # n_upper=0 -> upper metrics are NaN; all metrics equal bottom metrics.
                bundle.norm_stats,
                self.args.seq_len,
                self.args.pred_len,
                history_data=history_by_split[split],
            )
            for split in ["train", "val", "test"]
        }

    def _forward_with_supervision(self, model, batch_x, batch_y, criterion):
        if hasattr(model, "forward_with_loss"):
            prediction, loss = model.forward_with_loss(batch_x, batch_y)
            return prediction, loss
        prediction = model(batch_x)
        return prediction, criterion(prediction, batch_y)

    def _train_predictor(self, train_loader, val_loader, n_series, epochs, predictor_name, log_prefix="", individual=None, verbose=False):
        model = self._build_predictor(predictor_name, n_series, individual=individual)
        optimizer = optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=self._predictor_weight_decay(predictor_name))
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        patience_count = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                _, loss = self._forward_with_supervision(model, batch_x, batch_y, criterion)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    _, val_loss = self._forward_with_supervision(model, batch_x, batch_y, criterion)
                    total_val += float(val_loss.item())
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % self.args.log_interval == 0:
                tag = f"[{log_prefix}] " if log_prefix else ""
                print(f"  {tag}epoch {epoch:4d} val={val_loss:.6f}")
            if patience_count >= self.args.patience:
                if verbose:
                    tag = f"[{log_prefix}] " if log_prefix else ""
                    print(f"  {tag}early stop @ {epoch}")
                break

        model.load_state_dict(best_state)
        return model

    def run_naive(self, bundle, label="Naive", show_table=True):
        predict_fn = self._repeat_last
        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label, results)
        return results

    def run_seasonal_naive(self, bundle, label="SeasonalNaive", show_table=True):
        seasonal_period = self._resolve_seasonal_period(bundle)
        predict_fn = lambda x: self._repeat_last_season(x, seasonal_period)
        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label, results)
        return results

    def run_naive_erm(self, bundle, label="Naive-ERM", show_table=True):
        return self._run_erm_baseline(bundle, self._make_statistical_all_forecaster(bundle, method="naive"), label, show_table=show_table)

    def run_seasonal_naive_erm(self, bundle, label="SeasonalNaive-ERM", show_table=True):
        return self._run_erm_baseline(bundle, self._make_statistical_all_forecaster(bundle, method="seasonal"), label, show_table=show_table)

    def run_direct_bottom(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        model = self._train_predictor(
            self._make_loader(bundle.train),
            self._make_loader(bundle.val, shuffle=False),
            bundle.meta["n"],
            self.args.epochs_base,
            predictor_name,
            log_prefix=f"DB-{predictor_name}",
            individual=self.args.individual,
            verbose=verbose,
        )
        model.eval()

        def predict_fn(x):
            with torch.no_grad():
                tensor_x = torch.tensor(x[None], dtype=torch.float32, device=self.device)
                return model(tensor_x)[0].cpu().numpy()

        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label or f"DirectBtm({predictor_name})", results)
        return results

    def run_baseline_all(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        all_cache = self._build_all_series_cache(bundle)
        model = self._train_predictor(
            self._make_loader(all_cache["train_norm"]),
            self._make_loader(all_cache["val_norm"], shuffle=False),
            bundle.meta["N"],
            self.args.epochs_base,
            predictor_name,
            log_prefix=f"Baseline-{predictor_name}",
            individual=self.args.individual_large,
            verbose=verbose,
        )
        model.eval()

        def predict_fn(x):
            x_all_orig = self._bottom_window_to_all_orig(x, bundle)
            x_all_norm = ((x_all_orig - all_cache["mean_all"]) / all_cache["std_all"]).astype(np.float32)
            with torch.no_grad():
                tensor_x = torch.tensor(x_all_norm[None], dtype=torch.float32, device=self.device)
                forecast_norm = model(tensor_x)[0].cpu().numpy()
            return (forecast_norm * all_cache["std_all"] + all_cache["mean_all"]).astype(np.float32)

        results = self._evaluate_bundle(predict_fn, bundle, prediction_space="all")
        if show_table:
            print_result_table(label or f"Baseline({predictor_name})", results)
        return results

    def run_pretrained_original_hierarchy(self, bundle, predictor_name, label=None, show_table=True):
        if not self._is_chronos_predictor(predictor_name):
            raise ValueError(
                "run_pretrained_original_hierarchy currently supports pretrained foundation predictors "
                "(Chronos2/TiRex/TimesFM2.5/Moirai2)."
            )
        # For datasets without observed upper hierarchy (proxy S0 only),
        # evaluate pretrained predictors in bottom-only mode.
        if not self._has_observed_upper(bundle):
            model = self._build_predictor(predictor_name, bundle.meta["n"], individual=self.args.individual)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            model.eval()
            mean = bundle.norm_stats["mean"].astype(np.float32)
            std = bundle.norm_stats["std"].astype(np.float32)

            def predict_fn(x):
                x_bottom_orig = denormalize_bottom(x, bundle.norm_stats).astype(np.float32)
                with torch.no_grad():
                    tensor_x = torch.tensor(x_bottom_orig[None], dtype=torch.float32, device=self.device)
                    forecast_bottom_orig = model(tensor_x)[0].cpu().numpy().astype(np.float32)
                return ((forecast_bottom_orig - mean) / std).astype(np.float32)

            results = self._evaluate_bundle_bottom_identity(predict_fn, bundle)
            if show_table:
                print_result_table(label or f"PretrainedOrig({predictor_name})", results)
            return results

        model = self._build_predictor(predictor_name, bundle.meta["N"], individual=self.args.individual_large)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()

        def predict_fn(x):
            x_all_orig = self._bottom_window_to_all_orig(x, bundle)
            with torch.no_grad():
                tensor_x = torch.tensor(x_all_orig[None], dtype=torch.float32, device=self.device)
                forecast_all_orig = model(tensor_x)[0].cpu().numpy()
            return forecast_all_orig.astype(np.float32)

        results = self._evaluate_bundle(predict_fn, bundle, prediction_space="all")
        if show_table:
            print_result_table(label or f"PretrainedOrig({predictor_name})", results)
        return results

    def run_pretrained_mint(self, bundle, predictor_name, mint_type="ols", label=None, show_table=True):
        if not self._is_chronos_predictor(predictor_name):
            raise ValueError(
                "run_pretrained_mint currently supports pretrained foundation predictors "
                "(Chronos2/TiRex/TimesFM2.5/Moirai2)."
            )
        mint_type = str(mint_type).lower()
        model = self._build_predictor(predictor_name, bundle.meta["N"], individual=self.args.individual_large)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()

        n_windows = len(bundle.train) - self.args.seq_len - self.args.pred_len + 1
        if n_windows <= 0:
            raise ValueError("Not enough training windows to fit pretrained MinT reconciliation.")

        train_errors = []
        for index in range(n_windows):
            window_x = bundle.train[index:index + self.args.seq_len]
            window_y = bundle.train[index + self.args.seq_len:index + self.args.seq_len + self.args.pred_len]
            window_all_orig = self._bottom_window_to_all_orig(window_x, bundle)
            with torch.no_grad():
                tensor_x = torch.tensor(window_all_orig[None], dtype=torch.float32, device=self.device)
                forecast_all_orig = model(tensor_x)[0].cpu().numpy().astype(np.float64)
            target_all_orig = bottom_to_all(denormalize_bottom(window_y, bundle.norm_stats), bundle.S0).astype(np.float64)
            train_errors.append((forecast_all_orig - target_all_orig).reshape(-1, bundle.meta["N"]))

        error_matrix = np.concatenate(train_errors, axis=0).astype(np.float64)
        s_matrix = bundle.S0.astype(np.float64)
        weight = self._mint_weight_matrix(error_matrix, mint_type)
        weight_inv = np.linalg.pinv(weight)
        projection = np.linalg.pinv(s_matrix.T @ weight_inv @ s_matrix) @ s_matrix.T @ weight_inv
        projection = projection.astype(np.float32)
        s_float = bundle.S0.astype(np.float32)

        def predict_fn(x_bottom):
            x_all_orig = self._bottom_window_to_all_orig(x_bottom, bundle)
            with torch.no_grad():
                tensor_x = torch.tensor(x_all_orig[None], dtype=torch.float32, device=self.device)
                base_all_orig = model(tensor_x)[0].cpu().numpy()
            bottom_reconciled = (base_all_orig @ projection.T).astype(np.float32)
            return (bottom_reconciled @ s_float.T).astype(np.float32)

        results = self._evaluate_bundle(predict_fn, bundle, prediction_space="all")
        if show_table:
            print_result_table(label or f"Pretrained-MinT-{mint_type.upper()}({predictor_name})", results)
        return results

    def run_pretrained_mint_ols(self, bundle, predictor_name, label=None, show_table=True):
        return self.run_pretrained_mint(bundle, predictor_name, mint_type="ols", label=label, show_table=show_table)

    def run_pretrained_mint_var(self, bundle, predictor_name, label=None, show_table=True):
        return self.run_pretrained_mint(bundle, predictor_name, mint_type="var", label=label, show_table=show_table)

    def run_pretrained_mint_shr(self, bundle, predictor_name, label=None, show_table=True):
        return self.run_pretrained_mint(bundle, predictor_name, mint_type="shr", label=label, show_table=show_table)

    def _collect_base_forecast_errors(self, model, aggregate_data):
        loader = self._make_loader(aggregate_data, shuffle=False)
        errors = []
        model.eval()
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                forecast = model(batch_x).cpu().numpy()
                errors.append((forecast - batch_y.numpy()).reshape(-1, forecast.shape[-1]))
        return np.concatenate(errors, axis=0).astype(np.float64)

    def _mint_weight_matrix(self, errors, mint_type):
        n_all = errors.shape[1]
        covariance = np.cov(errors, rowvar=False).astype(np.float64)
        if covariance.ndim == 0:
            covariance = np.array([[float(covariance)]], dtype=np.float64)

        if mint_type == "ols":
            return np.eye(n_all, dtype=np.float64)
        if mint_type == "var":
            diagonal = np.clip(np.diag(covariance), 1e-6, None)
            return np.diag(diagonal)
        if mint_type == "shr":
            try:
                from sklearn.covariance import LedoitWolf

                covariance = LedoitWolf().fit(errors).covariance_.astype(np.float64)
            except Exception:
                diagonal_cov = np.diag(np.diag(covariance))
                shrinkage = 0.5
                covariance = shrinkage * diagonal_cov + (1.0 - shrinkage) * covariance
            return covariance + 1e-6 * np.eye(n_all, dtype=np.float64)
        raise ValueError(f"Unknown MinT type: {mint_type}")

    def run_mint(self, bundle, predictor_name, mint_type="ols", label=None, show_table=True, verbose=False):
        mint_type = str(mint_type).lower()
        aggregate_train = self._aggregate(bundle.train, bundle.S0)
        aggregate_val = self._aggregate(bundle.val, bundle.S0)
        model = self._train_predictor(
            self._make_loader(aggregate_train),
            self._make_loader(aggregate_val, shuffle=False),
            bundle.meta["N"],
            self.args.epochs_base,
            predictor_name,
            log_prefix=f"MinT-{mint_type.upper()}-{predictor_name}",
            individual=self.args.individual_large,
            verbose=verbose,
        )
        model.eval()

        errors = self._collect_base_forecast_errors(model, aggregate_train)
        s_matrix = bundle.S0.astype(np.float64)
        weight = self._mint_weight_matrix(errors, mint_type)
        weight_inv = np.linalg.pinv(weight)
        projection = np.linalg.pinv(s_matrix.T @ weight_inv @ s_matrix) @ s_matrix.T @ weight_inv
        projection = projection.astype(np.float32)

        def predict_fn(x):
            aggregate_x = (x @ bundle.S0.T).astype(np.float32)
            with torch.no_grad():
                tensor_x = torch.tensor(aggregate_x[None], dtype=torch.float32, device=self.device)
                forecast = model(tensor_x)[0].cpu().numpy()
            return (forecast @ projection.T).astype(np.float32)

        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label or f"MinT-{mint_type.upper()}({predictor_name})", results)
        return results

    def run_mint_ols(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        return self.run_mint(bundle, predictor_name, mint_type="ols", label=label, show_table=show_table, verbose=verbose)

    def run_mint_var(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        return self.run_mint(bundle, predictor_name, mint_type="var", label=label, show_table=show_table, verbose=verbose)

    def run_mint_shr(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        return self.run_mint(bundle, predictor_name, mint_type="shr", label=label, show_table=show_table, verbose=verbose)

    def run_e2e(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        n_bottom = bundle.meta["n"]
        aggregate_train = self._aggregate(bundle.train, bundle.S0)
        aggregate_val = self._aggregate(bundle.val, bundle.S0)

        train_loader = self._make_parallel_loader(aggregate_train, bundle.train, shuffle=True)
        val_loader = self._make_parallel_loader(aggregate_val, bundle.val, shuffle=False)

        model = self._build_predictor(predictor_name, bundle.meta["N"], individual=self.args.individual_large)
        s_tensor = torch.tensor(bundle.S0, dtype=torch.float32, device=self.device)
        p_param = nn.Parameter(
            torch.linalg.solve(
                torch.tensor(bundle.S0.T @ bundle.S0 + 1e-5 * np.eye(n_bottom), dtype=torch.float32, device=self.device),
                torch.tensor(bundle.S0.T, dtype=torch.float32, device=self.device),
            )
        )

        optimizer = optim.Adam(list(model.parameters()) + [p_param], lr=self.args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        criterion = nn.MSELoss()
        identity = torch.eye(n_bottom, device=self.device)

        best_val = float("inf")
        best_model_state = copy.deepcopy(model.state_dict())
        best_p = p_param.data.clone()
        patience_count = 0

        for epoch in range(1, self.args.epochs_base + 1):
            model.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                loss = self._paper_projection_loss(model(batch_x), p_param, batch_y, s_tensor, criterion, identity)
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.parameters()) + [p_param], 1.0)
                optimizer.step()

            model.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += self._paper_projection_loss(model(batch_x), p_param, batch_y, s_tensor, criterion, identity).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_p = p_param.data.clone()
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % self.args.log_interval == 0:
                print(f"  [E2E-{predictor_name}] epoch {epoch:4d} val={val_loss:.6f}")
            if patience_count >= self.args.patience:
                if verbose:
                    print(f"  [E2E-{predictor_name}] early stop @ {epoch}")
                break

        model.load_state_dict(best_model_state)
        p_param.data.copy_(best_p)
        model.eval()

        def predict_fn(x):
            aggregate_x = (x @ bundle.S0.T).astype(np.float32)
            with torch.no_grad():
                tensor_x = torch.tensor(aggregate_x[None], dtype=torch.float32, device=self.device)
                return self._reconcile_bottom_forecast(model(tensor_x)[0], p_param).cpu().numpy()

        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label or f"E2E({predictor_name})", results)
        return results

    def run_twostage(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        n_bottom = bundle.meta["n"]
        aggregate_train = self._aggregate(bundle.train, bundle.S0)
        aggregate_val = self._aggregate(bundle.val, bundle.S0)
        s_tensor = torch.tensor(bundle.S0, dtype=torch.float32, device=self.device)

        if verbose:
            print(f"  [TS-{predictor_name}] Stage 1")
        model = self._train_predictor(
            self._make_loader(aggregate_train),
            self._make_loader(aggregate_val, shuffle=False),
            bundle.meta["N"],
            self.args.epochs_warmup,
            predictor_name,
            log_prefix=f"TS1-{predictor_name}",
            individual=self.args.individual_large,
            verbose=verbose,
        )
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        train_loader = self._make_parallel_loader(aggregate_train, bundle.train, shuffle=True)
        val_loader = self._make_parallel_loader(aggregate_val, bundle.val, shuffle=False)

        p_param = nn.Parameter(
            torch.linalg.solve(
                torch.tensor(bundle.S0.T @ bundle.S0 + 1e-5 * np.eye(n_bottom), dtype=torch.float32, device=self.device),
                torch.tensor(bundle.S0.T, dtype=torch.float32, device=self.device),
            )
        )
        optimizer = optim.Adam([p_param], lr=self.args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        criterion = nn.MSELoss()
        identity = torch.eye(n_bottom, device=self.device)

        best_val = float("inf")
        best_p = p_param.data.clone()
        patience_count = 0

        if verbose:
            print(f"  [TS-{predictor_name}] Stage 2")
        for epoch in range(1, self.args.epochs_main + 1):
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                with torch.no_grad():
                    forecast = model(batch_x)
                loss = self._paper_projection_loss(forecast, p_param, batch_y, s_tensor, criterion, identity)
                loss.backward()
                optimizer.step()

            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += self._paper_projection_loss(model(batch_x), p_param, batch_y, s_tensor, criterion, identity).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_p = p_param.data.clone()
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % self.args.log_interval == 0:
                print(f"  [TS-{predictor_name}] epoch {epoch:4d} val={val_loss:.6f}")
            if patience_count >= self.args.patience:
                if verbose:
                    print(f"  [TS-{predictor_name}] early stop @ {epoch}")
                break

        p_param.data.copy_(best_p)

        def predict_fn(x):
            aggregate_x = (x @ bundle.S0.T).astype(np.float32)
            with torch.no_grad():
                tensor_x = torch.tensor(aggregate_x[None], dtype=torch.float32, device=self.device)
                return self._reconcile_bottom_forecast(model(tensor_x)[0], p_param).cpu().numpy()

        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label or f"TwoStage({predictor_name})", results)
        return results

    def run_ours_orig(self, bundle, predictor_name, label=None, show_table=True, verbose=False):
        if not self._has_observed_upper(bundle):
            if verbose:
                print(
                    f"  [Ours-{predictor_name}] no observed upper hierarchy detected -> "
                    "bottom-only mode (ignore proxy S0 upper rows)."
                )
            model = self._train_predictor(
                self._make_loader(bundle.train),
                self._make_loader(
                    bundle.val,
                    shuffle=False,
                    history_data=bundle.train if bool(getattr(self.args, "eval_use_prev_history", True)) else None,
                ),
                bundle.meta["n"],
                self.args.epochs_base,
                predictor_name,
                log_prefix=f"Ours-bottom-only-{predictor_name}",
                individual=self.args.individual,
                verbose=verbose,
            )
            model.eval()

            def predict_fn(x):
                with torch.no_grad():
                    tensor_x = torch.tensor(x[None], dtype=torch.float32, device=self.device)
                    return model(tensor_x)[0].cpu().numpy()

            results = self._evaluate_bundle_bottom_identity(predict_fn, bundle)
            if show_table:
                print_result_table(label or f"Ours-orig({predictor_name})", results)
            return results

        n_bottom = bundle.meta["n"]
        learnable_s = LearnableSOrig(bundle.S0, n_bottom, self.args.delta_scale).to(self.device)
        p_param = nn.Parameter(
            torch.linalg.solve(
                torch.tensor(bundle.S0.T @ bundle.S0 + 1e-5 * np.eye(n_bottom), dtype=torch.float32, device=self.device),
                torch.tensor(bundle.S0.T, dtype=torch.float32, device=self.device),
            )
        )
        model = self._build_predictor(predictor_name, bundle.meta["N"], individual=self.args.individual_large)

        train_loader = self._make_loader(bundle.train)
        val_loader = self._make_loader(
            bundle.val,
            shuffle=False,
            history_data=bundle.train if bool(getattr(self.args, "eval_use_prev_history", True)) else None,
        )
        criterion = nn.MSELoss()
        identity = torch.eye(n_bottom, device=self.device)

        joint_optimizer = optim.Adam(
            [
                {"params": learnable_s.parameters(), "lr": self.args.lr_S_orig},
                {"params": model.parameters(), "lr": self.args.lr, "weight_decay": self.args.weight_decay},
                {"params": [p_param], "lr": self.args.lr},
            ]
        )
        joint_scheduler = optim.lr_scheduler.CosineAnnealingLR(joint_optimizer, T_max=self.args.epochs_warmup, eta_min=1e-5)

        best_val = float("inf")
        best_s_state = copy.deepcopy(learnable_s.state_dict())
        best_model_state = copy.deepcopy(model.state_dict())
        best_p = p_param.data.clone()
        patience_count = 0

        if verbose:
            print(f"  [Ours-{predictor_name}] Warm-up")
        for epoch in range(1, self.args.epochs_warmup + 1):
            learnable_s.train()
            model.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                joint_optimizer.zero_grad()
                s_matrix = learnable_s()
                loss = (
                    criterion(model(batch_x @ s_matrix.T) @ p_param.T, batch_y)
                    + self.args.lambda_sparse * learnable_s.l1_delta()
                    + self.args.lambda_idem * torch.norm(p_param @ s_matrix - identity, p="fro") ** 2
                )
                loss.backward()
                nn.utils.clip_grad_norm_(list(learnable_s.parameters()) + list(model.parameters()) + [p_param], 1.0)
                joint_optimizer.step()
            joint_scheduler.step()

            learnable_s.eval()
            model.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                s_matrix = learnable_s()
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += criterion(model(batch_x @ s_matrix.T) @ p_param.T, batch_y).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            if val_loss < best_val:
                best_val = val_loss
                best_s_state = copy.deepcopy(learnable_s.state_dict())
                best_model_state = copy.deepcopy(model.state_dict())
                best_p = p_param.data.clone()
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % max(20, self.args.log_interval) == 0:
                print(f"  [Ours-{predictor_name}] warm-up {epoch:3d} val={val_loss:.6f}")

        optimizer_s = optim.Adam(learnable_s.parameters(), lr=self.args.lr_S_orig)
        optimizer_m = optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        optimizer_p = optim.Adam([p_param], lr=self.args.lr)
        cycle = self.args.alt_steps_S + self.args.alt_steps_P

        if verbose:
            print(f"  [Ours-{predictor_name}] Alternating")
        patience_count = 0
        for epoch in range(1, self.args.epochs_main + 1):
            phase = "S" if (epoch % cycle) < self.args.alt_steps_S else "P"
            if phase == "S":
                learnable_s.train()
                model.train()
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer_s.zero_grad()
                    optimizer_m.zero_grad()
                    s_matrix = learnable_s()
                    loss = criterion(model(batch_x @ s_matrix.T) @ p_param.detach().T, batch_y) + self.args.lambda_sparse * learnable_s.l1_delta()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(learnable_s.parameters()) + list(model.parameters()), 1.0)
                    optimizer_s.step()
                    optimizer_m.step()
            else:
                learnable_s.eval()
                model.eval()
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer_p.zero_grad()
                    with torch.no_grad():
                        s_matrix = learnable_s()
                        forecast = model(batch_x @ s_matrix.T)
                    loss = criterion(forecast @ p_param.T, batch_y) + self.args.lambda_idem * torch.norm(p_param @ s_matrix.detach() - identity, p="fro") ** 2
                    loss.backward()
                    nn.utils.clip_grad_norm_([p_param], 1.0)
                    optimizer_p.step()

            learnable_s.eval()
            model.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                s_matrix = learnable_s()
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += criterion(model(batch_x @ s_matrix.T) @ p_param.T, batch_y).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            if val_loss < best_val:
                best_val = val_loss
                best_s_state = copy.deepcopy(learnable_s.state_dict())
                best_model_state = copy.deepcopy(model.state_dict())
                best_p = p_param.data.clone()
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % self.args.log_interval == 0:
                print(f"  [Ours-{predictor_name}] alt {epoch:4d} val={val_loss:.6f}")
            if patience_count >= self.args.patience:
                if verbose:
                    print(f"  [Ours-{predictor_name}] early stop @ {epoch}")
                break

        learnable_s.load_state_dict(best_s_state)
        model.load_state_dict(best_model_state)
        p_param.data.copy_(best_p)
        learnable_s.eval()
        model.eval()

        def predict_fn(x):
            with torch.no_grad():
                tensor_x = torch.tensor(x[None], dtype=torch.float32, device=self.device)
                return (model(tensor_x @ learnable_s().T)[0] @ p_param.T).cpu().numpy()

        results = self._evaluate_bundle(predict_fn, bundle)
        if show_table:
            print_result_table(label or f"Ours-orig({predictor_name})", results)
        return results

    def _estimate_static_weights(self, train_loader, model_b, model_u, model_o, hierarchy, h0_tensor, use_observed_upper=True):
        model_b.eval()
        model_u.eval()
        if use_observed_upper and model_o is not None:
            model_o.eval()
        hierarchy.eval()

        errors_b, errors_o = [], []
        with torch.no_grad():
            h = hierarchy.upper()
            k = int(h.shape[0])
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                yb = model_b(batch_x)
                errors_b.append((yb - batch_y).reshape(-1, yb.shape[-1]).cpu().numpy())
                if use_observed_upper and model_o is not None:
                    yo = model_o(batch_x @ h0_tensor.T)
                    errors_o.append((yo - batch_y @ h0_tensor.T).reshape(-1, yo.shape[-1]).cpu().numpy())

        err_b = np.concatenate(errors_b, axis=0).astype(np.float64)

        alpha = float(getattr(self.args, "static_shrinkage_alpha", -1.0))
        ridge = float(getattr(self.args, "static_cov_ridge", 1e-6))
        wb_np, _ = estimate_shrinkage_precision(err_b, shrinkage_alpha=alpha, ridge=ridge)
        if use_observed_upper and errors_o:
            err_o = np.concatenate(errors_o, axis=0).astype(np.float64)
            wo_np, _ = estimate_shrinkage_precision(err_o, shrinkage_alpha=alpha, ridge=ridge)
        else:
            n_upper = int(h0_tensor.shape[0])
            wo_np = np.zeros((n_upper, n_upper), dtype=np.float32)
        # Keep Wu fixed to identity, so it does not change with H.
        wu_np = np.eye(k, dtype=np.float32)

        wb = torch.tensor(wb_np, dtype=torch.float32, device=self.device)
        wu = torch.tensor(wu_np, dtype=torch.float32, device=self.device)
        wo = torch.tensor(wo_np, dtype=torch.float32, device=self.device)
        return wb, wu, wo

    def _static_reconcile(self, yb, yu, yo, h, h0_tensor, wb, wu, wo, ridge=1e-6, use_observed_upper=True):
        n_bottom = h.shape[1]
        q = wb + h.T @ wu @ h
        if use_observed_upper and yo is not None and wo is not None:
            q = q + h0_tensor.T @ wo @ h0_tensor
        q = q + float(max(ridge, 0.0)) * torch.eye(n_bottom, device=q.device, dtype=q.dtype)

        yb_flat = yb.reshape(-1, yb.shape[-1])
        yu_flat = yu.reshape(-1, yu.shape[-1])
        rhs = yb_flat @ wb + yu_flat @ wu @ h
        if use_observed_upper and yo is not None and wo is not None:
            yo_flat = yo.reshape(-1, yo.shape[-1])
            rhs = rhs + yo_flat @ wo @ h0_tensor

        try:
            b_hat_flat = torch.linalg.solve(q, rhs.T).T
        except RuntimeError:
            b_hat_flat = rhs @ torch.linalg.pinv(q).T
        return b_hat_flat.reshape_as(yb), q

    def _static_validation_loss(
        self,
        val_loader,
        model_b,
        model_u,
        model_o,
        hierarchy,
        h0_tensor,
        wb,
        wu,
        wo,
        criterion,
        return_breakdown=False,
        use_observed_upper=True,
    ):
        model_b.eval()
        model_u.eval()
        if use_observed_upper and model_o is not None:
            model_o.eval()
        hierarchy.eval()
        total_rec = 0.0
        total_b = 0.0
        total_u = 0.0
        total_o = 0.0
        batches = 0
        with torch.no_grad():
            h = hierarchy.upper()
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                yb = model_b(batch_x)
                yu = model_u(batch_x @ h.T)
                yo = model_o(batch_x @ h0_tensor.T) if (use_observed_upper and model_o is not None) else None
                u_target = batch_y @ h.T
                b_hat, _ = self._static_reconcile(
                    yb,
                    yu,
                    yo,
                    h,
                    h0_tensor,
                    wb,
                    wu,
                    wo,
                    ridge=float(getattr(self.args, "static_cov_ridge", 1e-6)),
                    use_observed_upper=use_observed_upper,
                )
                total_rec += criterion(b_hat, batch_y).item()
                total_b += criterion(yb, batch_y).item()
                total_u += criterion(yu, u_target).item()
                if use_observed_upper and yo is not None:
                    o_target = batch_y @ h0_tensor.T
                    total_o += criterion(yo, o_target).item()
                batches += 1
        denom = max(batches, 1)
        rec = total_rec / denom
        if not return_breakdown:
            return rec
        return {
            "rec": rec,
            "b": total_b / denom,
            "u": total_u / denom,
            "o": (total_o / denom) if use_observed_upper else float("nan"),
        }

    def _build_static_projection(self, h, h0_tensor, wb, wu, wo, use_observed_upper=True):
        n_bottom = h.shape[1]
        q = wb + h.T @ wu @ h
        if use_observed_upper and wo is not None:
            q = q + h0_tensor.T @ wo @ h0_tensor
        q = q + float(max(getattr(self.args, "static_cov_ridge", 1e-6), 0.0)) * torch.eye(n_bottom, device=q.device, dtype=q.dtype)
        q_inv = torch.linalg.pinv(q)
        p_u = wu @ h @ q_inv
        p_b = wb @ q_inv
        if use_observed_upper and wo is not None:
            p_o = wo @ h0_tensor @ q_inv
            return torch.cat([p_u, p_b, p_o], dim=0).T
        return torch.cat([p_u, p_b], dim=0).T

    def _run_flex_experiment_static(self, bundle, predictor_name, init_name, init_upper, label=None, show_table=True, verbose=False):
        n_bottom = bundle.meta["n"]
        n_upper = bundle.meta["n_upper"]
        h0_upper = bundle.S0[:n_upper].astype(np.float32)
        k = int(init_upper.shape[0])
        if k <= 0:
            raise ValueError("flex_k must be positive for static training.")

        tag = label or f"Static-{init_name}({predictor_name})"
        use_observed_upper = self._has_observed_upper(bundle)
        train_bottom_orig = denormalize_bottom(bundle.train, bundle.norm_stats).astype(np.float32)
        h_init_default, g_init_default, parent_blocks, parent_of_latent = init_static_hierarchy(
            h0_upper=h0_upper,
            train_bottom_orig=train_bottom_orig,
            k=k,
            seed=self.args.seed,
            init_name=init_name,
            nmf_max_iter=getattr(self.args, "static_nmf_max_iter", 300),
            g_diagonal_mass=getattr(self.args, "static_g_init_mass", 0.98),
            noisy_uniform=getattr(self.args, "static_noisy_uniform", 0.02),
        )
        h_init = h_init_default
        g_init = g_init_default

        init_upper_np = np.asarray(init_upper, dtype=np.float32)
        if init_upper_np.shape == (k, n_bottom) and float(np.linalg.norm(init_upper_np)) > 1e-8:
            # Align static-mode H initialization with dynamic FlexS initializers.
            h_init = np.maximum(init_upper_np, 0.0).astype(np.float32)
            parent_of_latent = np.asarray(parent_of_latent, dtype=np.int64)

            for latent_idx in range(k):
                row = h_init[latent_idx]
                scores = []
                for block in parent_blocks:
                    block_idx = np.asarray(block, dtype=np.int64)
                    score = float(row[block_idx].sum()) if block_idx.size else float(row.sum())
                    scores.append(score)

                best_parent = int(np.argmax(np.asarray(scores, dtype=np.float32)))
                parent_of_latent[latent_idx] = best_parent

                block_idx = np.asarray(parent_blocks[best_parent], dtype=np.int64)
                projected = np.zeros(n_bottom, dtype=np.float32)
                if block_idx.size:
                    projected[block_idx] = row[block_idx]
                    block_mass = float(projected[block_idx].sum())
                    if block_mass <= 1e-8:
                        projected[block_idx] = 1.0 / float(block_idx.size)
                    else:
                        projected[block_idx] /= block_mass
                else:
                    projected.fill(1.0 / float(n_bottom))
                h_init[latent_idx] = projected

            g_diagonal_mass = float(getattr(self.args, "static_g_init_mass", 0.98))
            g_init = np.zeros((n_upper, k), dtype=np.float32)
            if n_upper == 1:
                g_init.fill(1.0)
            else:
                off_mass = (1.0 - g_diagonal_mass) / max(n_upper - 1, 1)
                for latent_idx, parent_idx in enumerate(parent_of_latent):
                    g_init[:, latent_idx] = off_mass
                    g_init[int(parent_idx), latent_idx] = g_diagonal_mass
            g_init = np.maximum(g_init, 1e-8)
            g_init /= g_init.sum(axis=0, keepdims=True)

        hierarchy = StaticHierarchy(h_init, g_init, parent_blocks).to(self.device)
        hierarchy.support_projection()

        share_chronos = bool(getattr(self.args, "static_share_chronos_backbone", True))
        use_shared_chronos = self._is_chronos_predictor(predictor_name) and share_chronos
        if use_shared_chronos:
            shared_model = self._build_predictor(predictor_name, n_bottom, individual=True)
            model_b = shared_model
            model_u = shared_model
            model_o = shared_model if use_observed_upper else None
        else:
            model_b = self._build_predictor(predictor_name, n_bottom, individual=True)
            model_u = self._build_predictor(predictor_name, k, individual=True)
            model_o = self._build_predictor(predictor_name, n_upper, individual=True) if use_observed_upper else None
        train_predictor = bool(getattr(self.args, "static_train_predictor", True))
        predictor_params = self._unique_module_parameters(model_b, model_u, model_o)
        if train_predictor and not predictor_params:
            raise RuntimeError("No predictor parameters found for static training.")

        train_loader = self._make_loader(bundle.train, shuffle=True)
        train_eval_loader = self._make_loader(bundle.train, shuffle=False)
        val_loader = self._make_loader(
            bundle.val,
            shuffle=False,
            history_data=bundle.train if bool(getattr(self.args, "eval_use_prev_history", True)) else None,
        )

        criterion = nn.MSELoss()
        h0_tensor = torch.tensor(h0_upper, dtype=torch.float32, device=self.device)
        predictor_weight_decay = self._predictor_weight_decay(predictor_name)
        theta_lr = float(getattr(self.args, "static_lr_theta", self.args.lr))

        opt_theta = None
        if train_predictor:
            opt_theta = optim.Adam(
                predictor_params,
                lr=theta_lr,
                weight_decay=predictor_weight_decay,
            )
        opt_struct = optim.Adam(
            [
                {"params": [hierarchy.H], "lr": float(getattr(self.args, "static_lr_H", self.args.flex_lr_S))},
                {"params": [hierarchy.G], "lr": float(getattr(self.args, "static_lr_G", self.args.flex_lr_P))},
            ]
        )

        lambda_b = float(getattr(self.args, "static_lambda_b", 0.3))
        lambda_u = float(getattr(self.args, "static_lambda_u", 0.5))
        lambda_o = float(getattr(self.args, "static_lambda_o", 0.3))
        lambda_c = float(getattr(self.args, "static_lambda_c", 1.0))
        lambda_s = float(getattr(self.args, "static_lambda_s", 0.01))
        lambda_g = float(getattr(self.args, "static_lambda_g", 0.01))

        predictor_epochs = int(
            max(1, getattr(self.args, "static_predictor_epochs", None) or getattr(self.args, "epochs_base", 120))
        )
        predictor_patience = int(
            max(1, getattr(self.args, "static_predictor_patience", None) or self.args.patience)
        )
        structure_epochs = int(max(1, getattr(self.args, "static_outer_epochs", self.args.flex_n_rounds)))
        patience_limit = int(max(1, getattr(self.args, "static_patience", self.args.patience)))
        reweight_interval = int(max(1, getattr(self.args, "static_reweight_interval", 1)))
        reweight_stage2 = bool(getattr(self.args, "static_reweight_stage2", False))

        wb, wu, wo = self._estimate_static_weights(
            train_eval_loader,
            model_b,
            model_u,
            model_o,
            hierarchy,
            h0_tensor,
            use_observed_upper=use_observed_upper,
        )

        if verbose:
            if use_shared_chronos:
                print(f"  [{tag}] shared Chronos backbone enabled")
            if not use_observed_upper:
                print(f"  [{tag}] proxy hierarchy detected -> disable observed-upper branch (no yo/Wo/o-term)")
            if train_predictor:
                print(
                    f"  [{tag}] stage1 predictor-only training: "
                    f"epochs={predictor_epochs}, patience={predictor_patience}, lr={theta_lr}"
                )
            else:
                print(f"  [{tag}] stage1 skipped (pretrained predictor frozen)")

        if train_predictor:
            for param in hierarchy.parameters():
                param.requires_grad_(False)
            for param in predictor_params:
                param.requires_grad_(True)

            model_b.train()
            model_u.train()
            if use_observed_upper and model_o is not None:
                model_o.train()
            hierarchy.eval()

            scheduler_theta = optim.lr_scheduler.ReduceLROnPlateau(
                opt_theta,
                patience=max(1, predictor_patience // 7),
                factor=0.5,
            )
            best_predictor_val = float("inf")
            if use_shared_chronos:
                best_predictor_state = {
                    "shared_model": copy.deepcopy(model_b.state_dict()),
                    "wb": wb.detach().cpu(),
                    "wu": wu.detach().cpu(),
                    "wo": wo.detach().cpu(),
                }
            else:
                best_predictor_state = {
                    "model_b": copy.deepcopy(model_b.state_dict()),
                    "model_u": copy.deepcopy(model_u.state_dict()),
                    "wb": wb.detach().cpu(),
                    "wu": wu.detach().cpu(),
                    "wo": wo.detach().cpu(),
                }
                if use_observed_upper and model_o is not None:
                    best_predictor_state["model_o"] = copy.deepcopy(model_o.state_dict())
            predictor_patience_count = 0
            for epoch in range(1, predictor_epochs + 1):
                with torch.no_grad():
                    h_fixed = hierarchy.upper()
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    u_target = batch_y @ h_fixed.T

                    yb, l_b = self._forward_with_supervision(model_b, batch_x, batch_y, criterion)
                    yu, l_u = self._forward_with_supervision(model_u, batch_x @ h_fixed.T, u_target, criterion)
                    if use_observed_upper and model_o is not None:
                        o_target = batch_y @ h0_tensor.T
                        yo, l_o = self._forward_with_supervision(model_o, batch_x @ h0_tensor.T, o_target, criterion)
                    else:
                        yo = None
                        l_o = None

                    b_hat, _ = self._static_reconcile(
                        yb,
                        yu,
                        yo,
                        h_fixed,
                        h0_tensor,
                        wb,
                        wu,
                        wo,
                        ridge=float(getattr(self.args, "static_cov_ridge", 1e-6)),
                        use_observed_upper=use_observed_upper,
                    )
                    l_rec = criterion(b_hat, batch_y)
                    loss = l_rec + lambda_b * l_b + lambda_u * l_u
                    if use_observed_upper and l_o is not None:
                        loss = loss + lambda_o * l_o

                    opt_theta.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(predictor_params, 1.0)
                    opt_theta.step()

                if epoch == 1 or (epoch % reweight_interval == 0) or epoch == predictor_epochs:
                    wb, wu, wo = self._estimate_static_weights(
                        train_eval_loader,
                        model_b,
                        model_u,
                        model_o,
                        hierarchy,
                        h0_tensor,
                        use_observed_upper=use_observed_upper,
                    )

                val_metrics = self._static_validation_loss(
                    val_loader,
                    model_b,
                    model_u,
                    model_o,
                    hierarchy,
                    h0_tensor,
                    wb,
                    wu,
                    wo,
                    criterion,
                    return_breakdown=True,
                    use_observed_upper=use_observed_upper,
                )
                val_loss = float(val_metrics["rec"])
                scheduler_theta.step(val_loss)
                if val_loss < best_predictor_val:
                    best_predictor_val = val_loss
                    if use_shared_chronos:
                        best_predictor_state = {
                            "shared_model": copy.deepcopy(model_b.state_dict()),
                            "wb": wb.detach().cpu(),
                            "wu": wu.detach().cpu(),
                            "wo": wo.detach().cpu(),
                        }
                    else:
                        best_predictor_state = {
                            "model_b": copy.deepcopy(model_b.state_dict()),
                            "model_u": copy.deepcopy(model_u.state_dict()),
                            "wb": wb.detach().cpu(),
                            "wu": wu.detach().cpu(),
                            "wo": wo.detach().cpu(),
                        }
                        if use_observed_upper and model_o is not None:
                            best_predictor_state["model_o"] = copy.deepcopy(model_o.state_dict())
                    predictor_patience_count = 0
                else:
                    predictor_patience_count += 1

                if verbose and epoch % max(1, int(self.args.log_interval)) == 0:
                    print(
                        f"  [{tag}] stage1 epoch={epoch:4d} "
                        f"val_rec={val_metrics['rec']:.6f} "
                        f"val_b={val_metrics['b']:.6f} "
                        f"val_u={val_metrics['u']:.6f} "
                        f"val_o={val_metrics['o']:.6f}"
                    )
                if predictor_patience_count >= predictor_patience:
                    if verbose:
                        print(f"  [{tag}] stage1 early stop @ epoch {epoch}")
                    break

            if use_shared_chronos:
                model_b.load_state_dict(best_predictor_state["shared_model"])
            else:
                model_b.load_state_dict(best_predictor_state["model_b"])
                model_u.load_state_dict(best_predictor_state["model_u"])
                if use_observed_upper and model_o is not None and "model_o" in best_predictor_state:
                    model_o.load_state_dict(best_predictor_state["model_o"])
            wb = best_predictor_state["wb"].to(self.device)
            wu = best_predictor_state["wu"].to(self.device)
            wo = best_predictor_state["wo"].to(self.device)
        else:
            for param in predictor_params:
                param.requires_grad_(False)
            model_b.eval()
            model_u.eval()
            if use_observed_upper and model_o is not None:
                model_o.eval()

        if verbose:
            print(
                f"  [{tag}] stage2 hierarchy-only training: "
                f"epochs={structure_epochs}, patience={patience_limit}, "
                f"reweight_stage2={reweight_stage2}, use_observed_upper={use_observed_upper}"
            )

        for param in hierarchy.parameters():
            param.requires_grad_(True)
        for param in predictor_params:
            param.requires_grad_(False)

        model_b.eval()
        model_u.eval()
        if use_observed_upper and model_o is not None:
            model_o.eval()
        hierarchy.train()
        scheduler_struct = optim.lr_scheduler.ReduceLROnPlateau(
            opt_struct,
            patience=max(1, patience_limit // 3),
            factor=0.5,
        )

        best_val = float("inf")
        best_state = {
            "hierarchy": copy.deepcopy(hierarchy.state_dict()),
            "wb": wb.detach().cpu(),
            "wu": wu.detach().cpu(),
            "wo": wo.detach().cpu(),
        }
        patience_count = 0

        for outer_epoch in range(1, structure_epochs + 1):
            if reweight_stage2 and (
                outer_epoch == 1 or (outer_epoch % reweight_interval == 0) or outer_epoch == structure_epochs
            ):
                wb, wu, wo = self._estimate_static_weights(
                    train_eval_loader,
                    model_b,
                    model_u,
                    model_o,
                    hierarchy,
                    h0_tensor,
                    use_observed_upper=use_observed_upper,
                )

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                h = hierarchy.upper()
                g = hierarchy.g_matrix()

                with torch.no_grad():
                    yb = model_b(batch_x)
                    yo = model_o(batch_x @ h0_tensor.T) if (use_observed_upper and model_o is not None) else None
                yu = model_u(batch_x @ h.T)

                b_hat, _ = self._static_reconcile(
                    yb,
                    yu,
                    yo,
                    h,
                    h0_tensor,
                    wb,
                    wu,
                    wo,
                    ridge=float(getattr(self.args, "static_cov_ridge", 1e-6)),
                    use_observed_upper=use_observed_upper,
                )
                u_target = batch_y @ h.T
                l_rec = criterion(b_hat, batch_y)
                l_u = criterion(yu, u_target)
                l_c = torch.norm(h0_tensor - g @ h, p="fro") ** 2
                l_s = hierarchy.sparsity_regularizer()
                l_g = hierarchy.entropy_regularizer()
                loss = l_rec + lambda_u * l_u + lambda_c * l_c + lambda_s * l_s + lambda_g * l_g

                opt_struct.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([hierarchy.H, hierarchy.G], 1.0)
                opt_struct.step()
                hierarchy.support_projection()

            with torch.no_grad():
                support_violation = float(hierarchy.support_violation().item()) if hasattr(hierarchy, "support_violation") else 0.0
            if support_violation > 1e-8:
                raise RuntimeError(f"StaticHierarchy support violated: max outside-block mass={support_violation:.3e}")

            val_loss = self._static_validation_loss(
                val_loader,
                model_b,
                model_u,
                model_o,
                hierarchy,
                h0_tensor,
                wb,
                wu,
                wo,
                criterion,
                use_observed_upper=use_observed_upper,
            )
            scheduler_struct.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_state = {
                    "hierarchy": copy.deepcopy(hierarchy.state_dict()),
                    "wb": wb.detach().cpu(),
                    "wu": wu.detach().cpu(),
                    "wo": wo.detach().cpu(),
                }
                patience_count = 0
            else:
                patience_count += 1

            if verbose and outer_epoch % max(1, int(self.args.log_interval)) == 0:
                h_now = hierarchy.get_upper()
                print(
                    f"  [{tag}] stage2 outer={outer_epoch:3d} val={val_loss:.6f} "
                    f"H={h_now.mean():.4f}/{h_now.max():.4f} support={support_violation:.1e}"
                )
            if patience_count >= patience_limit:
                if verbose:
                    print(f"  [{tag}] stage2 early stop @ outer {outer_epoch}")
                break

        hierarchy.load_state_dict(best_state["hierarchy"])
        wb = best_state["wb"].to(self.device)
        wu = best_state["wu"].to(self.device)
        wo = best_state["wo"].to(self.device)

        hierarchy.eval()
        model_b.eval()
        model_u.eval()
        if use_observed_upper and model_o is not None:
            model_o.eval()

        def predict_fn(x):
            with torch.no_grad():
                h = hierarchy.upper()
                tensor_x = torch.tensor(x[None], dtype=torch.float32, device=self.device)
                yb = model_b(tensor_x)
                yu = model_u(tensor_x @ h.T)
                yo = model_o(tensor_x @ h0_tensor.T) if (use_observed_upper and model_o is not None) else None
                b_hat, _ = self._static_reconcile(
                    yb,
                    yu,
                    yo,
                    h,
                    h0_tensor,
                    wb,
                    wu,
                    wo,
                    ridge=float(getattr(self.args, "static_cov_ridge", 1e-6)),
                    use_observed_upper=use_observed_upper,
                )
                return b_hat[0].cpu().numpy()

        results = (
            self._evaluate_bundle(predict_fn, bundle)
            if use_observed_upper
            else self._evaluate_bundle_bottom_identity(predict_fn, bundle)
        )
        if show_table:
            if use_observed_upper:
                print_result_table(tag, results)
            else:
                print_bottom_result_table(tag, results)

        with torch.no_grad():
            full_projection = self._build_static_projection(
                hierarchy.upper(),
                h0_tensor,
                wb,
                wu,
                wo,
                use_observed_upper=use_observed_upper,
            ).cpu().numpy()
        return results, hierarchy, None, full_projection

    def run_flex_experiment(self, bundle, predictor_name, init_name, init_upper, proj_type="GenProj", label=None, show_table=True, verbose=False):
        if getattr(self.args, "flex_training_mode", "static") == "static":
            return self._run_flex_experiment_static(
                bundle=bundle,
                predictor_name=predictor_name,
                init_name=init_name,
                init_upper=init_upper,
                label=label or f"Static-{init_name}-{predictor_name}",
                show_table=show_table,
                verbose=verbose,
            )

        n_bottom = bundle.meta["n"]
        use_observed_upper = self._has_observed_upper(bundle)
        k = init_upper.shape[0]
        n_all = k + n_bottom
        tag = label or f"{proj_type}-{init_name}({predictor_name})"

        self._reset_seed()
        flex_s = FlexS(init_upper, n_bottom).to(self.device)
        model = self._build_predictor(predictor_name, n_all, individual=True)
        projection = IdempotentP(k, n_bottom, init_upper).to(self.device) if proj_type == "GenProj" else EuclideanP(n_all, n_bottom).to(self.device)
        train_loader = self._make_loader(bundle.train)
        val_loader = self._make_loader(bundle.val, shuffle=False)
        criterion = nn.MSELoss()
        weight_decay = self._predictor_weight_decay(predictor_name)

        def reconcile(y_all, s_matrix, s_upper):
            if proj_type == "GenProj":
                return projection(y_all[:, :, :k], y_all[:, :, k:], s_upper)
            return projection(y_all, s_matrix)

        if verbose:
            print(f"  [{tag}] k={k} N={n_all}")
            print(f"  [{tag}] Stage 1")
        optimizer_stage1 = optim.Adam(
            [
                {"params": model.parameters(), "lr": self.args.lr, "weight_decay": weight_decay},
                {"params": projection.parameters(), "lr": self.args.flex_lr_P},
            ]
        )
        scheduler_stage1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_stage1, patience=10, factor=0.5)
        flex_s.eval()
        with torch.no_grad():
            fixed_s = flex_s()
            fixed_s_upper = flex_s.upper()

        best_val = float("inf")
        best_model_state = copy.deepcopy(model.state_dict())
        best_projection_state = copy.deepcopy(projection.state_dict())
        patience_count = 0

        for epoch in range(1, self.args.flex_epochs_pretrain + 1):
            model.train()
            projection.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer_stage1.zero_grad()
                y_all = model(batch_x @ fixed_s.T)
                y_rec = reconcile(y_all, fixed_s, fixed_s_upper)
                loss = (
                    criterion(y_rec, batch_y)
                    + 0.3 * criterion(y_all[:, :, k:], batch_y)
                    + self.args.flex_lambda_upper * criterion(y_all[:, :, :k], batch_y @ fixed_s_upper.T)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.parameters()) + list(projection.parameters()), 1.0)
                optimizer_stage1.step()

            model.eval()
            projection.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += criterion(reconcile(model(batch_x @ fixed_s.T), fixed_s, fixed_s_upper), batch_y).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            scheduler_stage1.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_projection_state = copy.deepcopy(projection.state_dict())
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % self.args.log_interval == 0:
                print(f"  [{tag}] pre {epoch:4d} val={val_loss:.6f}")
            if patience_count >= self.args.patience:
                break

        model.load_state_dict(best_model_state)
        projection.load_state_dict(best_projection_state)

        if verbose:
            print(f"  [{tag}] Stage 2")
        optimizer_mp = optim.Adam(
            [
                {"params": model.parameters(), "lr": self.args.lr * 0.3, "weight_decay": weight_decay},
                {"params": projection.parameters(), "lr": self.args.flex_lr_P * 0.5},
            ]
        )
        optimizer_s = optim.Adam(flex_s.parameters(), lr=self.args.flex_lr_S)

        best_round_val = float("inf")
        best_s_state = copy.deepcopy(flex_s.state_dict())
        best_model_state = copy.deepcopy(model.state_dict())
        best_projection_state = copy.deepcopy(projection.state_dict())
        patience_rounds = 0

        for round_index in range(1, self.args.flex_n_rounds + 1):
            for parameter in flex_s.parameters():
                parameter.requires_grad_(False)
            for parameter in list(model.parameters()) + list(projection.parameters()):
                parameter.requires_grad_(True)

            adapt_epochs = self.args.flex_adapt_epochs
            if round_index == 1 and self.args.flex_skip_first_adapt:
                adapt_epochs = 0

            for _ in range(adapt_epochs):
                model.train()
                projection.train()
                flex_s.eval()
                with torch.no_grad():
                    s_matrix = flex_s()
                    s_upper = flex_s.upper()

                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer_mp.zero_grad()
                    y_all = model(batch_x @ s_matrix.T)
                    y_rec = reconcile(y_all, s_matrix, s_upper)
                    loss = (
                        criterion(y_rec, batch_y)
                        + 0.3 * criterion(y_all[:, :, k:], batch_y)
                        + self.args.flex_lambda_upper * criterion(y_all[:, :, :k], batch_y @ s_upper.T)
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.parameters()) + list(projection.parameters()), 1.0)
                    optimizer_mp.step()

            for parameter in flex_s.parameters():
                parameter.requires_grad_(True)
            for parameter in list(model.parameters()) + list(projection.parameters()):
                parameter.requires_grad_(False)

            for _ in range(self.args.flex_s_epochs):
                flex_s.train()
                model.eval()
                projection.eval()
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer_s.zero_grad()
                    s_matrix = flex_s()
                    s_upper = flex_s.upper()
                    y_all = model(batch_x @ s_matrix.T)
                    y_rec = reconcile(y_all, s_matrix, s_upper)
                    loss = criterion(y_rec, batch_y) + self.args.flex_lambda_sparse * flex_s.l1_reg() + self.args.flex_lambda_orth * flex_s.orth_reg()
                    loss.backward()
                    nn.utils.clip_grad_norm_(flex_s.parameters(), 1.0)
                    optimizer_s.step()

            for parameter in list(flex_s.parameters()) + list(model.parameters()) + list(projection.parameters()):
                parameter.requires_grad_(False)

            flex_s.eval()
            model.eval()
            projection.eval()
            total_val = 0.0
            n_batches = 0
            with torch.no_grad():
                s_matrix = flex_s()
                s_upper = flex_s.upper()
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    total_val += criterion(reconcile(model(batch_x @ s_matrix.T), s_matrix, s_upper), batch_y).item()
                    n_batches += 1

            val_loss = total_val / max(n_batches, 1)
            if val_loss < best_round_val:
                best_round_val = val_loss
                best_s_state = copy.deepcopy(flex_s.state_dict())
                best_model_state = copy.deepcopy(model.state_dict())
                best_projection_state = copy.deepcopy(projection.state_dict())
                patience_rounds = 0
            else:
                patience_rounds += 1

            if getattr(self.args, "flex_only_log_every_round", False):
                interval = max(1, int(self.args.log_interval))
            else:
                interval = 10
            if verbose and (round_index % interval == 0):
                s_upper_np = flex_s.get_upper()
                print(f"  [{tag}] round {round_index:3d} val={val_loss:.6f} S={s_upper_np.mean():.3f}/{s_upper_np.max():.3f}")
            if patience_rounds >= self.args.flex_patience_rounds:
                if verbose:
                    print(f"  [{tag}] stop round {round_index} best={best_round_val:.6f}")
                break

        flex_s.load_state_dict(best_s_state)
        model.load_state_dict(best_model_state)
        projection.load_state_dict(best_projection_state)
        flex_s.eval()
        model.eval()
        projection.eval()

        def predict_fn(x):
            with torch.no_grad():
                s_matrix = flex_s()
                s_upper = flex_s.upper()
                tensor_x = torch.tensor(x[None], dtype=torch.float32, device=self.device)
                y_all = model(tensor_x @ s_matrix.T)[0]
                if proj_type == "GenProj":
                    return projection(y_all[:, :k].unsqueeze(0), y_all[:, k:].unsqueeze(0), s_upper)[0].cpu().numpy()
                return projection(y_all.unsqueeze(0), s_matrix)[0].cpu().numpy()

        results = (
            self._evaluate_bundle(predict_fn, bundle)
            if use_observed_upper
            else self._evaluate_bundle_bottom_identity(predict_fn, bundle)
        )
        if show_table:
            if use_observed_upper:
                print_result_table(tag, results)
            else:
                print_bottom_result_table(tag, results)

        with torch.no_grad():
            if proj_type == "Eucl":
                full_projection = projection.get_full_projection(flex_s())
            else:
                full_projection = projection.get_full_projection(flex_s.upper())
        return results, flex_s, projection, full_projection

    @abc.abstractmethod
    def run(self, dataset):
        raise NotImplementedError
