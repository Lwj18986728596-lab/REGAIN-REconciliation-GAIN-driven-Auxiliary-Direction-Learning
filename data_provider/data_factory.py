from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset


DATASET_DEFAULTS = {
    "bts": {
        "seq_len": 36,
        "pred_len": 12,
        "kernel_size": 13,
        "seasonal_period": 12,
        "epochs_warmup": 120,
        "epochs_base": 280,
        "flex_epochs_pretrain": 120,
    },
    "tourism": {
        "seq_len": 16,
        "pred_len": 8,
        "kernel_size": 5,
        "seasonal_period": 12,
        "epochs_warmup": 80,
        "epochs_base": 200,
        "flex_epochs_pretrain": 80,
    },
    "traffic": {
        "seq_len": 168,
        "pred_len": 24,
        "kernel_size": 25,
        "seasonal_period": 24,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
    "beijingmultisite": {
        "seq_len": 30,
        "pred_len": 7,
        "kernel_size": 9,
        "seasonal_period": 7,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
    "etth1": {
        "seq_len": 96,
        "pred_len": 24,
        "kernel_size": 25,
        "seasonal_period": 24,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
    "etth2": {
        "seq_len": 96,
        "pred_len": 24,
        "kernel_size": 25,
        "seasonal_period": 24,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
    "ettm1": {
        "seq_len": 384,
        "pred_len": 96,
        "kernel_size": 49,
        "seasonal_period": 96,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
    "ettm2": {
        "seq_len": 384,
        "pred_len": 96,
        "kernel_size": 49,
        "seasonal_period": 96,
        "epochs_warmup": 40,
        "epochs_base": 120,
        "flex_epochs_pretrain": 40,
    },
}

BEIJINGMULTISITE_STATIONS = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]


@dataclass
class DatasetBundle:
    dataset: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    norm_stats: Dict[str, np.ndarray]
    S0: np.ndarray
    meta: Dict[str, int]


class SlidingWindowDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.x = torch.tensor(data, dtype=torch.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return max(0, len(self.x) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index):
        start = index
        middle = index + self.seq_len
        end = middle + self.pred_len
        return self.x[start:middle], self.x[middle:end]


class SlidingWindowWithHistoryDataset(Dataset):
    def __init__(self, history_data, current_data, seq_len, pred_len):
        self.history = torch.tensor(history_data, dtype=torch.float32)
        self.current = torch.tensor(current_data, dtype=torch.float32)
        if self.history.ndim != 2 or self.current.ndim != 2:
            raise ValueError("history_data and current_data must be 2D arrays.")
        if self.history.shape[1] != self.current.shape[1]:
            raise ValueError("history_data and current_data must have the same number of series.")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.full = torch.cat([self.history, self.current], dim=0) if len(self.history) else self.current

        history_len = int(self.history.shape[0])
        n_targets = max(0, int(self.current.shape[0]) - self.pred_len + 1)
        self.target_offsets = [
            offset for offset in range(n_targets) if (history_len + offset - self.seq_len) >= 0
        ]

    def __len__(self):
        return len(self.target_offsets)

    def __getitem__(self, index):
        offset = int(self.target_offsets[index])
        history_len = int(self.history.shape[0])
        target_start_full = history_len + offset
        context_start = target_start_full - self.seq_len
        context_end = target_start_full
        target_end = offset + self.pred_len
        return self.full[context_start:context_end], self.current[offset:target_end]


def apply_dataset_defaults(args, dataset):
    defaults = DATASET_DEFAULTS[dataset]
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def _autocorr_by_lag(values, lag):
    values = np.asarray(values, dtype=np.float32)
    lag = int(lag)
    if values.ndim != 2 or lag <= 0 or lag >= values.shape[0]:
        return np.zeros(values.shape[1] if values.ndim == 2 else 0, dtype=np.float32)

    left = values[:-lag]
    right = values[lag:]
    left_centered = left - left.mean(axis=0, keepdims=True)
    right_centered = right - right.mean(axis=0, keepdims=True)
    numerator = (left_centered * right_centered).sum(axis=0)
    denominator = np.sqrt((left_centered**2).sum(axis=0) * (right_centered**2).sum(axis=0)) + 1e-8
    return (numerator / denominator).astype(np.float32)


def _split_order_to_binary_rows(order, n_bottom, n_groups):
    n_bottom = int(max(0, n_bottom))
    n_groups = int(max(1, min(n_groups, n_bottom)))
    order = np.asarray(order, dtype=np.int64)
    groups = np.array_split(order, n_groups)
    rows = np.zeros((n_groups, n_bottom), dtype=np.float32)
    for row_idx, members in enumerate(groups):
        if len(members):
            rows[row_idx, members] = 1.0
    return rows


def _build_traffic_binary_hierarchy(series, seed=42):
    # Generic proxy-hierarchy constructor used for datasets without a provided S matrix.
    series = np.asarray(series, dtype=np.float32)
    if series.ndim != 2:
        raise ValueError("Traffic series must be a 2D array with shape [T, n_bottom].")

    n_bottom = int(series.shape[1])
    if n_bottom <= 0:
        raise ValueError("Traffic series has no bottom-level channels.")
    if n_bottom == 1:
        return np.ones((1, 1), dtype=np.float32)

    lag_day = 24 if series.shape[0] > 24 else 1
    head_tail_span = max(1, min(24, series.shape[0] // 8 if series.shape[0] >= 8 else 1))
    trend = series[-head_tail_span:].mean(axis=0) - series[:head_tail_span].mean(axis=0)
    diff_std = np.diff(series, axis=0).std(axis=0) if series.shape[0] > 1 else np.zeros(n_bottom, dtype=np.float32)

    features = np.stack(
        [
            series.mean(axis=0),
            series.std(axis=0),
            diff_std,
            _autocorr_by_lag(series, 1),
            _autocorr_by_lag(series, lag_day),
            trend,
        ],
        axis=1,
    ).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    feature_mean = features.mean(axis=0, keepdims=True)
    feature_std = features.std(axis=0, keepdims=True) + 1e-8
    normalized = (features - feature_mean) / feature_std
    weights = np.array([0.35, 0.25, 0.10, 0.10, 0.10, 0.10], dtype=np.float32)
    score = normalized @ weights

    rng = np.random.RandomState(seed)
    score = score + rng.normal(loc=0.0, scale=1e-3, size=n_bottom).astype(np.float32)
    order = np.argsort(score)

    level_coarse = int(np.clip(round(np.sqrt(n_bottom) / 1.5), 2, 24))
    level_fine = int(np.clip(round(np.sqrt(n_bottom) * 1.5), level_coarse + 1, 96))
    level_coarse = min(level_coarse, n_bottom)
    level_fine = min(level_fine, n_bottom)

    root = np.ones((1, n_bottom), dtype=np.float32)
    coarse_rows = _split_order_to_binary_rows(order, n_bottom, level_coarse)
    fine_rows = _split_order_to_binary_rows(order, n_bottom, level_fine)

    upper = (np.vstack([root, coarse_rows, fine_rows]) > 0.5).astype(np.float32)
    deduped = []
    seen = set()
    for row in upper:
        key = row.tobytes()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    if not deduped:
        return root.astype(np.float32)
    return np.vstack(deduped).astype(np.float32)


def _load_long_or_wide_series(data_path, dataset_name):
    expected_columns = {"date", "data", "cols"}
    header = set(pd.read_csv(data_path, nrows=0).columns)
    if expected_columns.issubset(header):
        raw = pd.read_csv(
            data_path,
            usecols=["date", "data", "cols"],
            dtype={"date": "category", "cols": "category", "data": np.float32},
        )
        wide = raw.pivot(index="date", columns="cols", values="data").sort_index()
        wide = wide.sort_index(axis=1)
    else:
        raw = pd.read_csv(data_path)
        table = raw.copy()
        if "date" in table.columns:
            table = table.sort_values("date").set_index("date")
        numeric = table.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            raise ValueError(
                f"{dataset_name} dataset must either provide columns [date, data, cols] "
                "or contain numeric wide-format channels."
            )
        wide = numeric

    series = wide.values.astype(np.float32)
    if np.isnan(series).any():
        series = pd.DataFrame(series).ffill().bfill().fillna(0.0).values.astype(np.float32)
    channel_names = [str(col) for col in wide.columns]
    return series, channel_names


def _load_traffic_series(traffic_path, seed=42):
    series, _ = _load_long_or_wide_series(traffic_path, dataset_name="traffic")
    s_upper = _build_traffic_binary_hierarchy(series, seed=seed)
    s_matrix = np.vstack([s_upper, np.eye(series.shape[1], dtype=np.float32)]).astype(np.float32)
    return series, s_matrix


def _load_ett_series(ett_path, seed=42):
    series, _ = _load_long_or_wide_series(ett_path, dataset_name="ETT")
    s_upper = _build_traffic_binary_hierarchy(series, seed=seed)
    s_matrix = np.vstack([s_upper, np.eye(series.shape[1], dtype=np.float32)]).astype(np.float32)
    return series, s_matrix


def _identity_s_matrix(n_bottom):
    return np.eye(int(n_bottom), dtype=np.float32)


def _load_beijingmultisite_series(beijingmultisite_path, seed=42):
    del seed
    series, channel_names = _load_long_or_wide_series(beijingmultisite_path, dataset_name="beijingmultisite")
    if channel_names != BEIJINGMULTISITE_STATIONS:
        raise ValueError(
            "BeijingMultisite dataset must contain exactly the 12 PM2.5 station columns in alphabetical order; "
            f"got {channel_names}."
        )
    s_matrix = _identity_s_matrix(series.shape[1])
    meta = {
        "channel_names": list(channel_names),
        "beijingmultisite_stations": list(channel_names),
    }
    return series, s_matrix, meta


def load_dataset(args, dataset):
    extra_meta = {}
    if dataset == "bts":
        series = pd.read_csv(args.bts_path).values.astype(np.float32)
        s_matrix = pd.read_csv(args.S_path).values.astype(np.float32)
    elif dataset == "tourism":
        series = pd.read_csv(args.bts_tour_path).iloc[:, 1:].values.astype(np.float32)
        s_matrix = pd.read_csv(args.S_tour_path, index_col=0).values.astype(np.float32)
    elif dataset == "traffic":
        traffic_path = getattr(args, "traffic_path", "data/Traffic.csv")
        series, s_matrix = _load_traffic_series(traffic_path, seed=int(getattr(args, "seed", 42)))
    elif dataset == "beijingmultisite":
        beijingmultisite_path = getattr(args, "beijingmultisite_path", "data/BeijingMultisitePM25Daily.csv")
        series, s_matrix, extra_meta = _load_beijingmultisite_series(
            beijingmultisite_path,
            seed=int(getattr(args, "seed", 42)),
        )
    elif dataset in {"etth1", "etth2", "ettm1", "ettm2"}:
        ett_paths = {
            "etth1": getattr(args, "etth1_path", "data/ETTh1.csv"),
            "etth2": getattr(args, "etth2_path", "data/ETTh2.csv"),
            "ettm1": getattr(args, "ettm1_path", "data/ETTm1.csv"),
            "ettm2": getattr(args, "ettm2_path", "data/ETTm2.csv"),
        }
        series, s_matrix = _load_ett_series(ett_paths[dataset], seed=int(getattr(args, "seed", 42)))
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    total_steps, n_bottom = series.shape
    n_all = s_matrix.shape[0]
    n_upper = n_all - n_bottom
    if not np.allclose(s_matrix[n_upper:], np.eye(n_bottom, dtype=np.float32)):
        raise ValueError("The lower block of S0 must be an identity matrix.")

    if dataset in {"bts", "tourism"}:
        hierarchy_source = "provided"
    elif dataset == "beijingmultisite":
        hierarchy_source = "identity"
    else:
        hierarchy_source = "proxy"

    meta = {
        "T": total_steps,
        "n": n_bottom,
        "N": n_all,
        "n_upper": n_upper,
        "dataset": dataset,
        "has_observed_upper": dataset in {"bts", "tourism"},
        "hierarchy_source": hierarchy_source,
    }
    meta.update(extra_meta)
    return series, s_matrix, meta


def split_and_normalize(series, train_ratio, val_ratio, normalization="zscore"):
    total_steps = len(series)
    train_end = int(total_steps * train_ratio)
    val_end = int(total_steps * (train_ratio + val_ratio))

    train = series[:train_end]
    val = series[train_end:val_end]
    test = series[val_end:]

    mode = str(normalization).lower().strip()
    if mode == "none":
        mean = np.zeros((1, train.shape[1]), dtype=np.float32)
        std = np.ones((1, train.shape[1]), dtype=np.float32)
        norm_stats = {"mean": mean, "std": std, "mode": "none"}
        return train.astype(np.float32), val.astype(np.float32), test.astype(np.float32), norm_stats

    if mode != "zscore":
        raise ValueError(f"Unknown normalization mode: {normalization}")

    mean = train.mean(0, keepdims=True)
    std = train.std(0, keepdims=True) + 1e-8
    norm_stats = {"mean": mean, "std": std, "mode": "zscore"}
    return (train - mean) / std, (val - mean) / std, (test - mean) / std, norm_stats


def window_count(data, seq_len, pred_len):
    return max(0, len(data) - seq_len - pred_len + 1)


def make_loader(data, seq_len, pred_len, batch_size, shuffle=True, history_data=None):
    if history_data is None:
        dataset = SlidingWindowDataset(data, seq_len, pred_len)
    else:
        dataset = SlidingWindowWithHistoryDataset(history_data, data, seq_len, pred_len)
    if len(dataset) == 0:
        raise ValueError(f"Too few points for seq_len={seq_len}, pred_len={pred_len}.")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def make_parallel_loader(aggregate_data, bottom_data, seq_len, pred_len, batch_size, shuffle=True):
    aggregate_dataset = SlidingWindowDataset(aggregate_data, seq_len, pred_len)
    bottom_dataset = SlidingWindowDataset(bottom_data, seq_len, pred_len)

    if len(aggregate_dataset) != len(bottom_dataset):
        raise ValueError("Aggregate and bottom datasets must produce the same number of windows.")
    if len(aggregate_dataset) == 0:
        raise ValueError(f"Too few points for seq_len={seq_len}, pred_len={pred_len}.")

    inputs = torch.stack([aggregate_dataset[index][0] for index in range(len(aggregate_dataset))])
    targets = torch.stack([bottom_dataset[index][1] for index in range(len(bottom_dataset))])
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def prepare_data_bundle(args, dataset):
    apply_dataset_defaults(args, dataset)
    series, s_matrix, meta = load_dataset(args, dataset)
    train, val, test, norm_stats = split_and_normalize(
        series,
        args.train_ratio,
        args.val_ratio,
        normalization=getattr(args, "data_normalization", "zscore"),
    )
    return DatasetBundle(
        dataset=dataset,
        train=train,
        val=val,
        test=test,
        norm_stats=norm_stats,
        S0=s_matrix,
        meta=meta,
    )
