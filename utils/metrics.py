import numpy as np


def rmse(prediction, target):
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def denormalize_bottom(bottom_data, norm_stats):
    mean = norm_stats["mean"]
    std = norm_stats["std"]
    return bottom_data * std + mean


def bottom_to_all(bottom_data, s_matrix):
    return bottom_data @ s_matrix.T


def collect_metrics_from_all(pred_all, true_all, n_upper):
    n_series = int(pred_all.shape[1])
    n_upper = int(min(max(0, int(n_upper)), n_series))
    bottom_slice = slice(n_upper, None)
    upper_slice = slice(None, n_upper)
    return {
        "bottom": rmse(pred_all[:, bottom_slice], true_all[:, bottom_slice]) if n_upper < n_series else np.nan,
        "upper": rmse(pred_all[:, upper_slice], true_all[:, upper_slice]) if n_upper > 0 else np.nan,
        "all": rmse(pred_all, true_all),
    }


def collect_denormalized_metrics(pred_bottom, true_bottom, s_matrix, n_upper, norm_stats):
    pred_bottom_orig = denormalize_bottom(pred_bottom, norm_stats)
    true_bottom_orig = denormalize_bottom(true_bottom, norm_stats)
    pred_all = bottom_to_all(pred_bottom_orig, s_matrix)
    true_all = bottom_to_all(true_bottom_orig, s_matrix)
    return collect_metrics_from_all(pred_all, true_all, n_upper)


def _prepare_history_window_data(data, history_data=None):
    data = np.asarray(data, dtype=np.float32)
    if history_data is None:
        history = np.zeros((0, data.shape[1]), dtype=np.float32)
    else:
        history = np.asarray(history_data, dtype=np.float32)
        if history.ndim != 2:
            raise ValueError("history_data must be a 2D array when provided.")
        if history.shape[1] != data.shape[1]:
            raise ValueError("history_data and data must have the same number of series.")
    combined = np.concatenate([history, data], axis=0) if len(history) else data
    return data, history, combined


def _iter_split_windows(data, seq_len, pred_len, history_data=None):
    data, history, combined = _prepare_history_window_data(data, history_data=history_data)
    n_targets = len(data) - pred_len + 1
    if n_targets <= 0:
        return []

    windows = []
    history_len = len(history)
    for offset in range(n_targets):
        target_start_full = history_len + offset
        context_start = target_start_full - seq_len
        if context_start < 0:
            continue
        x_window = combined[context_start:target_start_full]
        if x_window.shape[0] != seq_len:
            continue
        y_window = data[offset:offset + pred_len]
        windows.append((x_window.astype(np.float32), y_window.astype(np.float32)))
    return windows


def evaluate_split_bottom(predict_fn, data, s_matrix, n_upper, norm_stats, seq_len, pred_len, history_data=None):
    windows = _iter_split_windows(data, seq_len, pred_len, history_data=history_data)
    if not windows:
        return {"bottom": np.nan, "upper": np.nan, "all": np.nan}

    predictions = [predict_fn(window_x) for window_x, _ in windows]
    targets = [window_y for _, window_y in windows]
    return collect_denormalized_metrics(np.concatenate(predictions), np.concatenate(targets), s_matrix, n_upper, norm_stats)


def evaluate_split_all_orig(predict_fn, data, s_matrix, n_upper, norm_stats, seq_len, pred_len, history_data=None):
    windows = _iter_split_windows(data, seq_len, pred_len, history_data=history_data)
    if not windows:
        return {"bottom": np.nan, "upper": np.nan, "all": np.nan}

    predictions = []
    targets = []
    for window_x, window_y_bottom in windows:
        predictions.append(predict_fn(window_x))
        targets.append(bottom_to_all(denormalize_bottom(window_y_bottom, norm_stats), s_matrix))
    return collect_metrics_from_all(np.concatenate(predictions), np.concatenate(targets), n_upper)


def evaluate_split(predict_fn, data, s_matrix, n_upper, norm_stats, seq_len, pred_len, history_data=None):
    return evaluate_split_bottom(predict_fn, data, s_matrix, n_upper, norm_stats, seq_len, pred_len, history_data=history_data)


def print_result_table(name, results):
    print()
    print("=" * 60)
    print(f"  {name}")
    print("=" * 60)
    print(f"  {'Split':<8}{'Bottom':>10}{'Upper':>10}{'All':>10}")
    print(f"  {'-' * 38}")
    for split in ["train", "val", "test"]:
        metrics = results[split]
        print(f"  {split:<8}{metrics['bottom']:>10.2f}{metrics['upper']:>10.2f}{metrics['all']:>10.2f}")


def print_bottom_result_table(name, results):
    print()
    print("=" * 60)
    print(f"  {name}")
    print("=" * 60)
    print(f"  {'Split':<8}{'Bottom':>10}")
    print(f"  {'-' * 18}")
    for split in ["train", "val", "test"]:
        metrics = results[split]
        print(f"  {split:<8}{metrics['bottom']:>10.2f}")
