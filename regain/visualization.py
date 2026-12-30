import os
import glob
import json

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RANDOM_AUX_COLOR = "#6C757D"
PREDICTABILITY_COLOR = "#E69F00"
REGAIN_COLOR = "#56B4E9"
REGAIN_JR_COLOR = "#0072B2"
FLAP_COLOR = "#9C755F"
NATURAL_ONLY_COLOR = "#222222"
GRID_COLOR = "#D9D9D9"

REGAIN_K_SWEEP_METHODS = [
    {
        "method": "Random auxiliary directions",
        "label": "RAND",
        "color": RANDOM_AUX_COLOR,
        "marker": "o",
        "linestyle": "-",
    },
    {
        "method": "Predictability-based auxiliary selection",
        "label": "PRED",
        "color": PREDICTABILITY_COLOR,
        "marker": "s",
        "linestyle": "-",
    },
    {
        "method": "FLAP",
        "label": "FLAP",
        "color": FLAP_COLOR,
        "marker": "v",
        "linestyle": "-.",
    },
    {
        "method": "Regain-Stagewise",
        "label": "REGAIN",
        "color": REGAIN_COLOR,
        "marker": "^",
        "linestyle": "--",
    },
    {
        "method": "Regain",
        "label": "REGAIN-JR",
        "color": REGAIN_JR_COLOR,
        "marker": "D",
        "linestyle": "-",
    },
]

DIAGNOSTIC_SOURCE_LABELS = {
    "random_probe": "RAND",
    "predictability_selected": "PRED",
    "regain_selected": "REGAIN",
}

DIAGNOSTIC_SOURCE_COLORS = {
    "random_probe": RANDOM_AUX_COLOR,
    "predictability_selected": PREDICTABILITY_COLOR,
    "regain_selected": REGAIN_JR_COLOR,
}

DIAGNOSTIC_METHOD_LABELS = {
    "natural_only_reconciliation": "MINT",
    "predictability_based_auxiliary_selection": "PRED",
    "regain": "REGAIN",
}

DIAGNOSTIC_METHOD_COLORS = {
    "natural_only_reconciliation": NATURAL_ONLY_COLOR,
    "predictability_based_auxiliary_selection": PREDICTABILITY_COLOR,
    "regain": REGAIN_COLOR,
}

NONHIERARCHICAL_DATASETS = {
    "beijing",
    "beijingmultisite",
    "beijingpm25",
    "historicalfred",
    "nn5daily",
    "nn5_daily",
    "electricitydaily",
    "electricity_daily",
}


BEIJING_PM25_STATIONS = [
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

BEIJING_PM25_SELECTED_NEGATIVE_STATIONS = [
    "Shunyi",
    "Dingling",
    "Huairou",
    "Dongsi",
    "Gucheng",
    "Tiantan",
    "Changping",
]

BEIJING_PM25_STATION_ABBR = {
    "Aotizhongxin": "AOT",
    "Changping": "CHA",
    "Dingling": "DIN",
    "Dongsi": "DON",
    "Guanyuan": "GUA",
    "Gucheng": "GUC",
    "Huairou": "HUA",
    "Nongzhanguan": "NON",
    "Shunyi": "SHU",
    "Tiantan": "TIA",
    "Wanliu": "WAN",
    "Wanshouxigong": "WSX",
}


def extract_regain_u(selected_npz):
    """Load the selected Regain auxiliary direction matrix from an npz payload."""
    with np.load(selected_npz, allow_pickle=True) as data:
        if "regain_u" in data:
            return np.asarray(data["regain_u"], dtype=np.float32)
        if "direct_gain_rtr_U" in data:
            return np.asarray(data["direct_gain_rtr_U"], dtype=np.float32)
        if "regain_U" in data:
            return np.asarray(data["regain_U"], dtype=np.float32)
        raise KeyError("No Regain U matrix found in selected npz.")


# Backward-compatible private alias used by older tests/scripts.
_extract_regain_u = extract_regain_u


def _save_regain_figure(fig, stem, out_dir, dpi=360):
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _style_regain_axis(axis):
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _standardize_columns(u_matrix):
    denom = np.linalg.norm(u_matrix, axis=0, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    return u_matrix / denom


def _stderr_band(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected 2D array for interval computation, got shape {values.shape}")
    mean = values.mean(axis=0)
    stderr = values.std(axis=0, ddof=1) / np.sqrt(max(values.shape[0], 1))
    return mean, 1.96 * stderr


def _sort_level_name(level):
    if level == "bottom":
        return (999, level)
    prefix = "upper_level_"
    if str(level).startswith(prefix):
        suffix = str(level)[len(prefix) :]
        if suffix.isdigit():
            return (int(suffix), level)
    return (998, level)


def _focus_level_mapping(levels):
    unique_levels = sorted(set(levels), key=_sort_level_name)
    upper_levels = [level for level in unique_levels if level != "bottom"]
    if not upper_levels:
        return {"bottom": "bottom"}
    middle_level = upper_levels[(len(upper_levels) - 1) // 2]
    return {
        upper_levels[0]: "top",
        middle_level: "middle",
        "bottom": "bottom",
    }


def _is_nonhierarchical_dataset(dataset):
    normalized = str(dataset).strip().lower().replace("-", "").replace("_", "")
    return normalized in NONHIERARCHICAL_DATASETS


def _natural_display_label(dataset):
    return "No aux." if _is_nonhierarchical_dataset(dataset) else "MINT"


def _gain_reference_label(dataset):
    return "no-auxiliary base" if _is_nonhierarchical_dataset(dataset) else "MINT"


def _setting_key(row):
    predictor = str(row.get("predictor", "")).strip()
    variant = str(row.get("variant", row.get("mode", ""))).strip()
    if predictor and variant:
        return f"{predictor}:{variant}"
    if predictor:
        return predictor
    return str(row.get("setting", "")).strip()


def _format_setting_label(setting):
    predictor, _, variant = str(setting).partition(":")
    predictor = predictor.strip()
    variant = variant.strip()
    variant_lower = variant.lower()
    if variant_lower in {"series", "indep", "independent", "transformers", "timesfm"}:
        return f"{predictor} indep."
    if variant_lower in {"grouped", "joint", "multivariate"}:
        return f"{predictor} joint"
    if variant:
        return f"{predictor} {variant}"
    return predictor


def _parse_setting_specs(settings):
    if settings is None:
        return None
    if isinstance(settings, str):
        settings = [item.strip() for item in settings.split(",") if item.strip()]
    parsed = []
    for item in settings:
        item = str(item).strip()
        if not item:
            continue
        if "=" in item:
            key, label = item.split("=", 1)
            parsed.append((key.strip(), label.strip()))
        else:
            parsed.append((item, _format_setting_label(item)))
    return parsed


def _infer_k_sweep_metadata(path, results_dir, dataset):
    path = os.path.abspath(os.fspath(path))
    results_dir = os.path.abspath(os.fspath(results_dir))
    rel_parts = os.path.relpath(path, results_dir).split(os.sep)
    metadata = {"dataset": dataset}
    if len(rel_parts) >= 4 and rel_parts[-2].startswith("seed_"):
        metadata["seed"] = int(rel_parts[-2].split("_", 1)[1])
        metadata["variant"] = rel_parts[-3]
        metadata["predictor"] = rel_parts[-4]
    elif len(rel_parts) >= 3 and rel_parts[-2].startswith("seed_"):
        metadata["seed"] = int(rel_parts[-2].split("_", 1)[1])
        metadata["predictor"] = rel_parts[-3]
        metadata["variant"] = ""
    return metadata


def _load_regain_k_sweep_frame(results_dir, dataset, k_sweep_csv=""):
    results_dir = os.fspath(results_dir)
    dataset = str(dataset)
    if k_sweep_csv:
        csv_paths = [os.fspath(k_sweep_csv)]
    else:
        combined_path = os.path.join(results_dir, "combined_k_sweep.csv")
        if os.path.exists(combined_path):
            csv_paths = [combined_path]
        else:
            pattern = os.path.join(results_dir, "**", f"regain_k_sweep_{dataset}.csv")
            csv_paths = sorted(glob.glob(pattern, recursive=True))

    if not csv_paths:
        raise FileNotFoundError(
            f"No k-sweep CSV found for dataset={dataset!r} under {results_dir!r}."
        )

    frames = []
    for csv_path in csv_paths:
        frame = pd.read_csv(csv_path)
        metadata = _infer_k_sweep_metadata(csv_path, results_dir, dataset)
        for key, value in metadata.items():
            if key not in frame.columns:
                frame[key] = value
        if "dataset" in frame.columns:
            frame = frame[frame["dataset"].astype(str) == dataset]
        if "variant" not in frame.columns:
            frame["variant"] = ""
        if "seed" not in frame.columns:
            frame["seed"] = 0
        frames.append(frame)

    out = pd.concat(frames, ignore_index=True)
    if out.empty:
        raise ValueError(f"K-sweep CSVs contained no rows for dataset={dataset!r}.")
    out["setting"] = out.apply(_setting_key, axis=1)
    out["k"] = pd.to_numeric(out["k"], errors="coerce").astype("Int64")
    out["test_gain"] = pd.to_numeric(out["test_gain"], errors="coerce")
    out["test_mse_all"] = pd.to_numeric(out["test_mse_all"], errors="coerce")
    if "test_rmse_all" in out.columns:
        out["test_rmse_plot"] = pd.to_numeric(out["test_rmse_all"], errors="coerce")
    else:
        out["test_rmse_plot"] = np.nan
    missing_rmse = out["test_rmse_plot"].isna() & out["test_mse_all"].notna()
    out.loc[missing_rmse, "test_rmse_plot"] = np.sqrt(out.loc[missing_rmse, "test_mse_all"])
    return out


def _aggregate_metric(df, metric):
    grouped = (
        df.groupby(["method", "k"], dropna=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values(["method", "k"])
    )
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def plot_regain_k_sweep_panel(
    results_dir,
    dataset,
    out_dir=None,
    k_sweep_csv="",
    settings=None,
    methods=None,
    band="std",
    stem=None,
    style="whitegrid",
):
    """Render a generic Regain k-sweep gain/RMSE panel from result CSV files."""
    sns.set_theme(
        style=style,
        context="talk",
        rc={
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "font.family": "serif",
        },
    )
    results_dir = os.fspath(results_dir)
    dataset = str(dataset)
    out_dir = os.fspath(out_dir or os.path.join(results_dir, "figures"))
    stem = stem or f"regain_k_sweep_{dataset}"

    df = _load_regain_k_sweep_frame(results_dir=results_dir, dataset=dataset, k_sweep_csv=k_sweep_csv)
    setting_specs = _parse_setting_specs(settings)
    if setting_specs is None:
        preferred = ["Chronos2:series", "Chronos2:grouped", "TimesFM:transformers"]
        available = list(dict.fromkeys(df["setting"].dropna().astype(str).tolist()))
        ordered = [item for item in preferred if item in available]
        ordered.extend(item for item in available if item not in ordered)
        setting_specs = [(item, _format_setting_label(item)) for item in ordered]

    method_names = None
    if methods:
        if isinstance(methods, str):
            method_names = {item.strip() for item in methods.split(",") if item.strip()}
        else:
            method_names = {str(item).strip() for item in methods if str(item).strip()}
    method_specs = [
        spec for spec in REGAIN_K_SWEEP_METHODS
        if method_names is None or spec["method"] in method_names or spec["label"] in method_names
    ]

    n_columns = len(setting_specs)
    if n_columns == 0:
        raise ValueError("No settings available to plot.")
    fig, axes = plt.subplots(2, n_columns, figsize=(4.8 * n_columns, 6.8), sharex="col")
    if n_columns == 1:
        axes = np.asarray(axes).reshape(2, 1)

    legend_handles = {}
    natural_label = _natural_display_label(dataset)
    for column_index, (setting, label) in enumerate(setting_specs):
        setting_df = df[df["setting"].astype(str) == str(setting)].copy()
        gain_axis = axes[0, column_index]
        rmse_axis = axes[1, column_index]
        gain_axis.set_title(label, fontsize=15)

        reference = ("Baseline direct forecast (input to MinT)" if _is_nonhierarchical_dataset(dataset)
                     else "MinT-Shrinkage")
        natural_df = setting_df[setting_df["method"] == reference]
        if natural_df.empty:
            natural_df = setting_df[setting_df["method"] == "Natural-only reconciliation"]
        if not natural_df.empty:
            natural_gain = float(pd.to_numeric(natural_df["test_gain"], errors="coerce").mean())
            natural_rmse = float(pd.to_numeric(natural_df["test_rmse_plot"], errors="coerce").mean())
            gain_axis.axhline(
                natural_gain,
                color=NATURAL_ONLY_COLOR,
                linestyle="--",
                linewidth=1.4,
                label=natural_label,
                zorder=1,
            )
            rmse_axis.axhline(
                natural_rmse,
                color=NATURAL_ONLY_COLOR,
                linestyle="--",
                linewidth=1.4,
                label=natural_label,
                zorder=1,
            )
            if natural_label not in legend_handles:
                legend_handles[natural_label] = gain_axis.lines[-1]

        for spec in method_specs:
            method_df = setting_df[(setting_df["method"] == spec["method"]) & (setting_df["k"] > 0)]
            if method_df.empty:
                continue
            for axis, metric in [(gain_axis, "test_gain"), (rmse_axis, "test_rmse_plot")]:
                agg = _aggregate_metric(method_df, metric=metric)
                x = agg["k"].astype(int).to_numpy()
                y = agg["mean"].to_numpy(dtype=float)
                y_std = agg["std"].to_numpy(dtype=float)
                if band == "ci95":
                    counts = np.maximum(agg["count"].to_numpy(dtype=float), 1.0)
                    y_band = 1.96 * y_std / np.sqrt(counts)
                elif band == "none":
                    y_band = np.zeros_like(y_std)
                else:
                    y_band = y_std
                line = axis.plot(
                    x,
                    y,
                    marker=spec["marker"],
                    linestyle=spec["linestyle"],
                    linewidth=2.2,
                    markersize=6,
                    color=spec["color"],
                    label=spec["label"],
                    zorder=3,
                )[0]
                if band != "none" and np.any(y_band > 0.0):
                    axis.fill_between(
                        x,
                        y - y_band,
                        y + y_band,
                        color=spec["color"],
                        alpha=0.16,
                        linewidth=0,
                        zorder=2,
                    )
                legend_handles.setdefault(spec["label"], line)

        for axis in [gain_axis, rmse_axis]:
            _style_regain_axis(axis)
            k_values = sorted(
                int(value) for value in setting_df["k"].dropna().unique().tolist()
                if int(value) > 0
            )
            if k_values:
                axis.set_xticks(k_values)

        rmse_axis.set_xlabel("Direction budget", fontsize=14)
        if column_index == 0:
            gain_axis.set_ylabel("Mean test gain", fontsize=14)
            rmse_axis.set_ylabel("Mean test RMSE (ALL)", fontsize=14)

    ordered_labels = [spec["label"] for spec in method_specs] + [natural_label]
    labels = [label for label in ordered_labels if label in legend_handles]
    style_by_label = {spec["label"]: spec for spec in method_specs}
    handles = []
    for label in labels:
        spec = style_by_label.get(label)
        if spec is not None:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=spec["marker"],
                    linestyle=spec["linestyle"],
                    linewidth=2.2,
                    markersize=6,
                    color=spec["color"],
                    label=label,
                )
            )
        elif label == natural_label:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="--",
                    linewidth=1.4,
                    color=NATURAL_ONLY_COLOR,
                    label=label,
                )
            )
        else:
            handles.append(legend_handles[label])
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(handles),
            frameon=False,
            fontsize=12,
        )
    fig.tight_layout(rect=(0.03, 0.0, 1.0, 0.93))
    paths = _save_regain_figure(fig, stem, out_dir)
    return paths[0]


def plot_regain_diagnostic_figures(
    results_dir,
    dataset,
    out_dir=None,
    predictor="Chronos2",
    panel_seed=42,
    prefix_csv="",
    candidate_csv="",
    panel_npz="",
    style="whitegrid",
):
    """Render diagnostic Figures 2-6 for any dataset with exported Regain diagnostics."""
    sns.set_theme(
        style=style,
        context="talk",
        rc={
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
        },
    )
    results_dir = os.fspath(results_dir)
    dataset = str(dataset)
    out_dir = os.fspath(out_dir or os.path.join(results_dir, f"{dataset}_diagnostic_figures"))
    # New manifests keep each oracle and seed separate. Also accept historical exports.
    mode = "grouped" if predictor == "Chronos2" else "transformers"
    run_dir = os.path.join(results_dir, dataset, predictor, mode, f"seed_{int(panel_seed)}")
    if os.path.isdir(run_dir):
        prefix_csv = prefix_csv or os.path.join(run_dir, f"regain_prefix_diagnostics_{dataset}.csv")
        candidate_csv = candidate_csv or os.path.join(run_dir, f"regain_candidate_diagnostics_{dataset}.csv")
        panel_npz = panel_npz or os.path.join(run_dir, f"regain_panel_diagnostics_{dataset}.npz")
    prefix_csv = os.fspath(prefix_csv or os.path.join(results_dir, "combined_prefix_diagnostics.csv"))
    candidate_csv = os.fspath(candidate_csv or os.path.join(results_dir, "combined_candidate_diagnostics.csv"))
    panel_npz = os.fspath(
        panel_npz
        or os.path.join(
            results_dir,
            str(predictor),
            f"seed_{int(panel_seed)}",
            f"regain_panel_diagnostics_{dataset}.npz",
        )
    )
    for path in [prefix_csv, candidate_csv, panel_npz]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required input not found: {path}")

    prefix_df = pd.read_csv(prefix_csv)
    candidate_df = pd.read_csv(candidate_csv)
    panel = np.load(panel_npz, allow_pickle=True)

    _plot_regain_diagnostic_figure_2(prefix_df, seed=panel_seed, out_dir=out_dir)
    _plot_regain_diagnostic_figure_3(candidate_df, out_dir=out_dir)
    _plot_regain_diagnostic_figure_4(panel, out_dir=out_dir)
    _plot_regain_diagnostic_figure_5(panel, out_dir=out_dir)
    _plot_regain_diagnostic_figure_6(panel, out_dir=out_dir, dataset=dataset)
    return out_dir


def _plot_regain_diagnostic_figure_2(prefix_df, seed, out_dir):
    df = prefix_df[(prefix_df["seed"] == seed) & (prefix_df["method"] == "Regain")].copy()
    if df.empty:
        raise ValueError(f"No Regain prefix diagnostics found for seed {seed}.")
    df = df.sort_values("prefix_j")
    x = df["prefix_j"].to_numpy()

    series = [
        ("search_marginal", "Search", RANDOM_AUX_COLOR),
        ("val_marginal", "Select", PREDICTABILITY_COLOR),
        ("test_marginal", "Test", REGAIN_COLOR),
    ]
    cumulative = [
        ("search_gain", "Search", RANDOM_AUX_COLOR),
        ("val_gain", "Select", PREDICTABILITY_COLOR),
        ("test_gain", "Test", REGAIN_COLOR),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), sharex=True)
    for column, label, color in series:
        axes[0].plot(x, df[column], marker="o", linewidth=2, color=color, label=label)
    axes[0].axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    axes[0].set_xlabel("Direction index")
    axes[0].set_ylabel("Marginal gain", labelpad=8)
    _style_regain_axis(axes[0])

    for column, label, color in cumulative:
        axes[1].plot(x, df[column], marker="o", linewidth=2, color=color, label=label)
    axes[1].axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    axes[1].set_xlabel("Direction index")
    axes[1].set_ylabel("Cumulative gain", labelpad=8)
    _style_regain_axis(axes[1])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False)
    fig.tight_layout(rect=(0.04, 0.0, 1.0, 0.93))
    _save_regain_figure(fig, "figure_2_marginal_gain_path", out_dir)


def _plot_regain_diagnostic_figure_3(candidate_df, out_dir):
    df = candidate_df.copy()
    if df.empty:
        raise ValueError("Candidate diagnostics are empty.")
    df["predictability_score"] = -df["standalone_pred_loss_search"]

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for source in ["random_probe", "predictability_selected", "regain_selected"]:
        subset = df[df["source"] == source]
        if subset.empty:
            continue
        size = 28 if source == "random_probe" else 66
        alpha = 0.4 if source == "random_probe" else 0.9
        edgecolor = "none" if source != "regain_selected" else "black"
        linewidth = 0.0 if source != "regain_selected" else 0.8
        ax.scatter(
            subset["predictability_score"],
            subset["marginal_gain_test"],
            s=size,
            alpha=alpha,
            color=DIAGNOSTIC_SOURCE_COLORS[source],
            edgecolors=edgecolor,
            linewidths=linewidth,
            label=DIAGNOSTIC_SOURCE_LABELS[source],
        )

    ax.axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    ax.set_xlabel("Predictability score", fontsize=13)
    ax.set_ylabel("Test marginal gain", labelpad=8, fontsize=13)
    ax.tick_params(axis="both", labelsize=10)
    _style_regain_axis(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=10, handletextpad=0.4, borderaxespad=0.4)
    fig.tight_layout(rect=(0.05, 0.0, 1.0, 1.0))
    _save_regain_figure(fig, "figure_3_predictability_vs_gain", out_dir)


def _plot_regain_diagnostic_figure_4(panel, out_dir):
    predictability_loss = np.asarray(panel["regain_direction_predictability_loss"], dtype=np.float64)
    k_term = np.asarray(panel["regain_direction_K_term"], dtype=np.float64)
    r_term = np.asarray(panel["regain_direction_R_term"], dtype=np.float64)
    analytic = np.asarray(panel["regain_direction_analytic_gain_h"], dtype=np.float64)
    empirical = np.asarray(panel["regain_direction_empirical_gain_h"], dtype=np.float64)

    n_dirs = min(predictability_loss.shape[0], k_term.shape[0], r_term.shape[0], analytic.shape[0], empirical.shape[0])
    if n_dirs == 0:
        raise ValueError("Panel diagnostics do not contain any Regain directions.")

    direction_labels = [f"u{idx + 1}" for idx in range(n_dirs)]
    component_specs = [
        ("Predictability term", -predictability_loss[:n_dirs].mean(axis=1), PREDICTABILITY_COLOR),
        ("Complementary error information", k_term[:n_dirs].mean(axis=1), REGAIN_COLOR),
        ("Residual-noise penalty", r_term[:n_dirs].mean(axis=1), REGAIN_JR_COLOR),
        ("Analytic gain", -analytic[:n_dirs].mean(axis=1), RANDOM_AUX_COLOR),
        ("Empirical gain", empirical[:n_dirs].mean(axis=1), "#C44E52"),
    ]

    x = np.arange(n_dirs)
    width = 0.15
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    for offset, (label, values, color) in enumerate(component_specs):
        ax.bar(
            x + (offset - 2) * width,
            values,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
    ax.axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(direction_labels)
    ax.set_xlabel("Selected REGAIN direction")
    ax.set_ylabel("Mean horizon value", labelpad=8)
    _style_regain_axis(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        frameon=False,
        fontsize=10,
        columnspacing=1.5,
        handlelength=1.5,
    )
    fig.tight_layout(rect=(0.04, 0.0, 1.0, 0.82))
    _save_regain_figure(fig, "figure_4_gain_decomposition", out_dir)


def _plot_regain_diagnostic_figure_5(panel, out_dir):
    u_matrix = np.asarray(panel["regain_U"], dtype=np.float64)
    labels = [str(label) for label in panel["bottom_labels"].tolist()]
    u_matrix = _standardize_columns(u_matrix)
    vmax = max(float(np.quantile(np.abs(u_matrix), 0.98)), 1e-6)

    display = u_matrix.T
    fig_width = max(12.0, 0.18 * u_matrix.shape[0])
    fig, ax = plt.subplots(figsize=(fig_width, 3.6 + 0.45 * display.shape[0]))
    sns.heatmap(
        display,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        xticklabels=labels,
        yticklabels=[f"u{idx + 1}" for idx in range(display.shape[0])],
        cbar_kws={"label": "Normalized loading"},
        ax=ax,
    )
    ax.set_xlabel("Bottom series", labelpad=8)
    ax.set_ylabel("Selected auxiliary direction", labelpad=8)
    ax.tick_params(axis="x", labelsize=6, rotation=90)
    ax.tick_params(axis="y", labelsize=11, rotation=0)
    fig.tight_layout(rect=(0.08, 0.0, 1.0, 1.0))
    _save_regain_figure(fig, "figure_5_direction_loadings_heatmap", out_dir)


def _plot_regain_diagnostic_figure_6(panel, out_dir, dataset):
    fig, ax_h = plt.subplots(1, 1, figsize=(8.6, 5.1))
    base_loss_key = "natural_only_reconciliation_test_per_origin_per_horizon_loss"
    if base_loss_key not in panel:
        available_loss_keys = sorted(key for key in panel.files if key.endswith("_test_per_origin_per_horizon_loss"))
        raise KeyError(
            f"{base_loss_key} is missing from the panel diagnostics npz. "
            "This panel was exported before MINT baseline horizon losses were included; "
            "rerun diagnostics for the representative seed, then rerun the plotting command. "
            f"Available horizon-loss keys: {available_loss_keys}"
        )
    base_loss = np.asarray(panel[base_loss_key], dtype=np.float64)
    horizons = np.arange(1, base_loss.shape[1] + 1)
    method_labels = dict(DIAGNOSTIC_METHOD_LABELS)
    method_labels["natural_only_reconciliation"] = _natural_display_label(dataset)

    for method_key in [
        "natural_only_reconciliation",
        "predictability_based_auxiliary_selection",
        "regain",
    ]:
        loss_key = f"{method_key}_test_per_origin_per_horizon_loss"
        losses = np.asarray(panel[loss_key], dtype=np.float64)
        gains = base_loss - losses
        mean, band = _stderr_band(gains)
        ax_h.plot(
            horizons,
            mean,
            marker="o",
            linewidth=2,
            color=DIAGNOSTIC_METHOD_COLORS[method_key],
            label=method_labels[method_key],
        )
        ax_h.fill_between(
            horizons,
            mean - band,
            mean + band,
            color=DIAGNOSTIC_METHOD_COLORS[method_key],
            alpha=0.24 if method_key == "predictability_based_auxiliary_selection" else 0.14,
        )

    ax_h.axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    ax_h.set_xlim(horizons[0] - 0.35, horizons[-1] + 0.35)
    ax_h.set_xticks(horizons)
    ax_h.set_xlabel("Forecast horizon")
    ax_h.set_ylabel(f"Gain vs {_gain_reference_label(dataset)}", labelpad=8)
    _style_regain_axis(ax_h)
    ax_h.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, fontsize=10)
    fig.tight_layout(rect=(0.05, 0.0, 0.98, 0.90))
    _save_regain_figure(fig, "figure_6_horizon_node_diagnostics", out_dir)



def _load_beijing_pm25_config(config_path):
    from regain.cli import build_regain_parser, parse_csv_ints, parse_csv_strings

    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    args = build_regain_parser().parse_args([])
    for key, value in config.items():
        setattr(args, key, value)
    if isinstance(args.regain_k_values, str):
        args.regain_k_values = parse_csv_ints(args.regain_k_values)
    else:
        args.regain_k_values = [int(value) for value in args.regain_k_values]
    if isinstance(args.regain_compare_methods, str):
        args.regain_compare_methods = parse_csv_strings(args.regain_compare_methods)
    else:
        args.regain_compare_methods = [str(value) for value in args.regain_compare_methods]
    return args


def _load_beijing_pm25_direction_payload(selected_npz, loading_source="V"):
    source = str(loading_source).strip().upper()
    if source not in {"U", "V"}:
        raise ValueError(f"loading_source must be U or V; got {loading_source!r}.")
    with np.load(selected_npz, allow_pickle=True) as payload:
        if any(payload[f"{key}_{source}"].shape[1] == 0 for key in ("regain_stagewise", "regain")):
            raise ValueError("This seed accepted no direction. Select a seed with k_effective > 0.")
        stagewise = np.asarray(payload[f"regain_stagewise_{source}"], dtype=np.float64)[:, 0]
        regain_jr = np.asarray(payload[f"regain_{source}"], dtype=np.float64)[:, 0]
    return stagewise, regain_jr


def _beijing_pm25_metric_cache_path(out_dir, loading_source="V"):
    source = str(loading_source).strip().lower()
    return os.path.join(out_dir, f"beijing_pm25_direction_station_rmse_{source}.csv")


def _compute_beijing_pm25_station_metrics(config_path, selected_npz, out_csv, loading_source="V"):
    import torch

    from regain.experiment import ExpRegain, FrozenPredictorForecaster
    from regain.formulation import RegainProblem
    from regain.data import denormalize_bottom

    args = _load_beijing_pm25_config(config_path)
    args.regain_compare_methods = ["NaturalOnly", "RegainStagewise", "Regain"]
    experiment = ExpRegain(args)
    bundle = experiment._prepare_bundle(args.dataset)
    full_bottom_orig = np.concatenate(
        [
            denormalize_bottom(bundle.train, bundle.norm_stats),
            denormalize_bottom(bundle.val, bundle.norm_stats),
            denormalize_bottom(bundle.test, bundle.norm_stats),
        ],
        axis=0,
    ).astype(np.float32)

    forecaster = FrozenPredictorForecaster(experiment, args.predictor)
    forecaster.preflight(bundle.meta["N"], args.seq_len)
    problem = RegainProblem(
        bottom_series=full_bottom_orig,
        s_matrix=bundle.S0.astype(np.float32),
        n_upper=bundle.meta["n_upper"],
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        forecaster=forecaster,
        split_cov_len=args.regain_split_cov_len,
        split_search_len=args.regain_split_search_len,
        split_bounds=experiment._build_problem_split_bounds(bundle, full_bottom_orig.shape[0]),
        reported_series_indices=bundle.meta.get("reported_channel_subset_indices", []),
        reported_series_label=bundle.meta.get("reported_channel_subset_name", "reported"),
        device=experiment.device,
        dtype=torch.float64,
    )
    problem.precompute()

    stagewise_loading, regain_jr_loading = _load_beijing_pm25_direction_payload(
        selected_npz, loading_source=loading_source
    )
    with np.load(selected_npz, allow_pickle=True) as payload:
        stagewise_v_np = np.asarray(payload["regain_stagewise_V"], dtype=np.float64)
        regain_jr_v_np = np.asarray(payload["regain_V"], dtype=np.float64)
    stagewise_v = torch.as_tensor(stagewise_v_np, dtype=problem.dtype, device=problem.device)
    regain_jr_v = torch.as_tensor(regain_jr_v_np, dtype=problem.dtype, device=problem.device)

    baseline = problem.evaluate_baseline_detailed("test")
    baseline_rmse = np.asarray(baseline["rmse"]["per_series_rmse"], dtype=np.float64)

    method_results = {}
    for key, v_matrix in [("stagewise", stagewise_v), ("regain_jr", regain_jr_v)]:
        fixed_stats = problem.estimate_augmented_stats(v_matrix=v_matrix, split_name="cov")
        detailed = problem.evaluate_candidate_detailed("test", fixed_stats=fixed_stats, v_matrix=v_matrix)
        method_results[key] = np.asarray(detailed["rmse"]["per_series_rmse"], dtype=np.float64)

    rows = []
    for idx, station in enumerate(BEIJING_PM25_STATIONS):
        rows.append(
            {
                "station": station,
                "baseline_rmse": float(baseline_rmse[idx]),
                "stagewise_rmse": float(method_results["stagewise"][idx]),
                "regain_jr_rmse": float(method_results["regain_jr"][idx]),
                "stagewise_delta_rmse": float(baseline_rmse[idx] - method_results["stagewise"][idx]),
                "regain_jr_delta_rmse": float(baseline_rmse[idx] - method_results["regain_jr"][idx]),
                "stagewise_loading": float(stagewise_loading[idx]),
                "regain_jr_loading": float(regain_jr_loading[idx]),
                "stagewise_abs_loading": float(abs(stagewise_loading[idx])),
                "regain_jr_abs_loading": float(abs(regain_jr_loading[idx])),
            }
        )
    frame = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    frame.to_csv(out_csv, index=False, float_format="%.8f")
    return frame


def _load_or_compute_beijing_pm25_station_metrics(
    config_path,
    selected_npz,
    out_dir,
    station_metric_csv="",
    refresh_metrics=False,
    loading_source="V",
):
    metric_csv = station_metric_csv or _beijing_pm25_metric_cache_path(out_dir, loading_source=loading_source)
    if os.path.exists(metric_csv) and not refresh_metrics:
        return pd.read_csv(metric_csv), metric_csv
    frame = _compute_beijing_pm25_station_metrics(
        config_path=config_path,
        selected_npz=selected_npz,
        out_csv=metric_csv,
        loading_source=loading_source,
    )
    return frame, metric_csv


def _station_abbr(station):
    return BEIJING_PM25_STATION_ABBR.get(str(station), str(station))


def _caption_below(axis, text, y=-0.18, fontsize=11):
    axis.text(
        0.5,
        y,
        text,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
    )


def _save_single_panel(fig, out_dir, stem):
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _plot_beijing_pm25_offset_stack(ax, data_csv, final_loading):
    frame = pd.read_csv(data_csv, parse_dates=["date"])
    loading_by_station = dict(zip(BEIJING_PM25_STATIONS, final_loading))
    selected = list(BEIJING_PM25_STATIONS)
    selected.sort(key=lambda name: abs(float(loading_by_station[name])), reverse=True)

    series_by_station = pd.DataFrame(
        {
            station: pd.to_numeric(frame[station], errors="coerce").astype(float)
            for station in selected
        }
    )
    robust_ranges = [
        float(values.quantile(0.99) - values.quantile(0.01))
        for _, values in series_by_station.items()
    ]
    offset_step = max(60.0, 1.05 * max(robust_ranges))
    offsets = np.arange(len(selected) - 1, -1, -1, dtype=np.float64) * offset_step
    colors = sns.color_palette("crest", n_colors=len(selected))

    for row_idx, (station, offset) in enumerate(zip(selected, offsets)):
        values = series_by_station[station]
        ax.plot(
            frame["date"],
            values + offset,
            linewidth=0.75,
            color=colors[row_idx],
            alpha=0.78,
        )
        ax.text(
            frame["date"].iloc[0],
            offset + float(values.median()),
            _station_abbr(station),
            ha="right",
            va="center",
            fontsize=9,
            color=NATURAL_ONLY_COLOR,
        )

    ax.set_xlabel("Time")
    ax.set_yticks([])
    ax.set_ylabel("")
    _caption_below(
        ax,
        "(a) Offset-stacked raw PM2.5 series for all 12 stations",
        y=-0.20,
    )
    ax.margins(x=0.01)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)


def _plot_beijing_pm25_weights(ax, stagewise_loading, regain_jr_loading, loading_source="V"):
    order = np.argsort(-np.abs(regain_jr_loading))
    stations = [_station_abbr(BEIJING_PM25_STATIONS[idx]) for idx in order]
    y = np.arange(len(stations))
    height = 0.36
    stage_vals = stagewise_loading[order]
    jr_vals = regain_jr_loading[order]

    ax.barh(y + height / 2.0, stage_vals, height=height, color=REGAIN_COLOR, label="REGAIN Stagewise")
    ax.barh(y - height / 2.0, jr_vals, height=height, color=REGAIN_JR_COLOR, label="REGAIN-JR")
    ax.axvline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(stations)
    ax.invert_yaxis()
    ax.set_xlabel(f"Accepted-direction loading ({loading_source})")
    limit = max(float(np.max(np.abs(stage_vals))), float(np.max(np.abs(jr_vals))), 1e-8) * 1.28
    ax.set_xlim(-limit, limit)
    fmt = "{:+.3f}" if str(loading_source).upper() == "V" else "{:+.4f}"
    pad = limit * 0.025
    for values, y_values in [(stage_vals, y + height / 2.0), (jr_vals, y - height / 2.0)]:
        for value, y_pos in zip(values, y_values):
            if value >= 0:
                ax.text(value + pad, y_pos, fmt.format(value), va="center", ha="left", fontsize=8)
            else:
                ax.text(value - pad, y_pos, fmt.format(value), va="center", ha="right", fontsize=8)
    ax.legend(frameon=False, loc="lower right")
    _caption_below(ax, "(b) Accepted direction weights", y=-0.16)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def _plot_beijing_pm25_loading_vs_improvement(ax, metrics):
    metrics = metrics.copy()
    metrics = metrics.sort_values("regain_jr_abs_loading", ascending=False).reset_index(drop=True)
    stations = [_station_abbr(station) for station in metrics["station"]]
    x = np.arange(len(metrics), dtype=np.float64)
    width = 0.38

    ax.axhline(0.0, color=NATURAL_ONLY_COLOR, linewidth=1.0, linestyle="--")
    ax.bar(
        x - width / 2.0,
        metrics["stagewise_delta_rmse"],
        width=width,
        color=REGAIN_COLOR,
        label="REGAIN Stagewise",
    )
    ax.bar(
        x + width / 2.0,
        metrics["regain_jr_delta_rmse"],
        width=width,
        color=REGAIN_JR_COLOR,
        label="REGAIN-JR",
    )

    y_values = metrics[["stagewise_delta_rmse", "regain_jr_delta_rmse"]].to_numpy(dtype=float).ravel()
    y_min = min(0.0, float(np.nanmin(y_values)))
    y_max = max(0.0, float(np.nanmax(y_values)))
    y_span = max(y_max - y_min, 1e-8)
    ax.set_ylim(y_min - 0.12 * y_span, y_max + 0.10 * y_span)
    ax.set_xticks(x)
    ax.set_xticklabels(stations, rotation=45, ha="right")
    ax.set_xlabel(r"Station (ordered by $|u_i^{final}|$)")
    ax.set_ylabel(r"$\Delta \mathrm{RMSE}_i$ (baseline - method)")
    _caption_below(ax, "(c) Station-wise RMSE improvement by station", y=-0.26)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def _plot_beijing_pm25_weights_and_rmse_combined(
    fig,
    stagewise_loading,
    regain_jr_loading,
    metrics,
    loading_source="V",
):
    order = np.argsort(-np.abs(regain_jr_loading))
    ordered_stations = [BEIJING_PM25_STATIONS[idx] for idx in order]
    labels = [_station_abbr(station) for station in ordered_stations]
    metrics_ordered = metrics.set_index("station").reindex(ordered_stations)

    stage_color = "#9CC7E2"
    jr_color = "#255F8F"
    stage_text = "#5F8FB0"
    jr_text = "#1F4F78"
    label_color = "#3A3A3A"

    y = np.arange(len(labels), dtype=np.float64)
    height = 0.28
    stage_y = y - height / 1.7
    jr_y = y + height / 1.7
    stage_vals = np.asarray(stagewise_loading[order], dtype=np.float64)
    jr_vals = np.asarray(regain_jr_loading[order], dtype=np.float64)
    stage_delta = metrics_ordered["stagewise_delta_rmse"].to_numpy(dtype=np.float64)
    jr_delta = metrics_ordered["regain_jr_delta_rmse"].to_numpy(dtype=np.float64)

    grid = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.13, 1.06], wspace=0.018)
    ax_left = fig.add_subplot(grid[0, 0])
    ax_mid = fig.add_subplot(grid[0, 1], sharey=ax_left)
    ax_right = fig.add_subplot(grid[0, 2], sharey=ax_left)

    left_stage = ax_left.barh(
        stage_y,
        stage_vals,
        height=height,
        color=stage_color,
        edgecolor="white",
        linewidth=0.4,
        label="REGAIN Stagewise",
        zorder=3,
    )
    left_jr = ax_left.barh(
        jr_y,
        jr_vals,
        height=height,
        color=jr_color,
        edgecolor="white",
        linewidth=0.4,
        label="REGAIN-JR",
        zorder=3,
    )
    ax_left.axvline(0.0, color="#8E8E8E", linewidth=0.8, zorder=5)
    ax_left.set_xlim(-0.85, 0.35)
    ax_left.set_xlabel(r"Loading $V_i$")
    ax_left.set_yticks(y)
    ax_left.set_yticklabels([])
    ax_left.invert_yaxis()
    ax_left.grid(axis="x", color=GRID_COLOR, linewidth=0.7, linestyle="--", alpha=0.30, zorder=1)

    loading_pad = 0.018
    for values, y_values, text_color in [
        (stage_vals, stage_y, stage_text),
        (jr_vals, jr_y, jr_text),
    ]:
        for value, y_pos in zip(values, y_values):
            ha = "left" if value >= 0 else "right"
            x_pos = value + loading_pad if value >= 0 else value - loading_pad
            ax_left.text(
                x_pos,
                y_pos,
                f"{value:+.3f}",
                ha=ha,
                va="center",
                fontsize=7.2,
                color=text_color,
            )

    ax_mid.set_xlim(0.0, 1.0)
    ax_mid.set_xticks([])
    ax_mid.set_yticks([])
    ax_mid.set_facecolor("white")
    ax_mid.grid(False, which="both")
    for spine in ax_mid.spines.values():
        spine.set_visible(False)
    for yi, label in zip(y, labels):
        ax_mid.text(
            0.5,
            yi,
            label,
            ha="center",
            va="center",
            fontsize=12.0,
            fontweight="bold",
            color=label_color,
            zorder=2,
        )

    right_stage = ax_right.barh(
        stage_y,
        stage_delta,
        height=height,
        color=stage_color,
        edgecolor="white",
        linewidth=0.4,
        label="REGAIN Stagewise",
        zorder=3,
    )
    right_jr = ax_right.barh(
        jr_y,
        jr_delta,
        height=height,
        color=jr_color,
        edgecolor="white",
        linewidth=0.4,
        label="REGAIN-JR",
        zorder=3,
    )
    ax_right.axvline(0.0, color="#8E8E8E", linewidth=0.8, zorder=5)
    ax_right.set_xlim(-0.18, 1.02)
    ax_right.set_xlabel(r"$\Delta RMSE_i$")
    ax_right.set_yticks(y)
    ax_right.set_yticklabels([])
    ax_right.grid(axis="x", color=GRID_COLOR, linewidth=0.7, linestyle="--", alpha=0.30, zorder=1)

    delta_pad = 0.018
    for values, y_values, text_color in [
        (stage_delta, stage_y, stage_text),
        (jr_delta, jr_y, jr_text),
    ]:
        for value, y_pos in zip(values, y_values):
            ha = "left" if value >= 0 else "right"
            x_pos = value + delta_pad if value >= 0 else value - delta_pad
            ax_right.text(
                x_pos,
                y_pos,
                f"{value:+.2f}",
                ha=ha,
                va="center",
                fontsize=7.2,
                color=text_color,
            )

    for axis in [ax_left, ax_right]:
        axis.tick_params(axis="y", length=0)
        axis.yaxis.grid(False, which="both")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)
        for boundary in np.arange(-0.5, len(labels) + 0.5, 1.0):
            axis.axhline(boundary, color="#E0E0E0", linewidth=0.6, alpha=0.75, zorder=0)

    ax_mid.set_ylim(ax_left.get_ylim())
    fig.legend(
        [left_stage, left_jr],
        ["REGAIN Stagewise", "REGAIN-JR"],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.935),
        fontsize=9,
        handlelength=1.45,
        handleheight=0.65,
        columnspacing=1.8,
        borderaxespad=0.0,
    )
    fig.text(
        0.5,
        0.018,
        "(b-c) Accepted-direction weights and station-wise RMSE improvements; positive $\\Delta RMSE_i$ means lower RMSE than baseline",
        ha="center",
        va="bottom",
        fontsize=10.5,
    )
    return ax_left, ax_mid, ax_right


def plot_beijing_pm25_direction_interpretation(
    data_csv,
    selected_npz,
    config_path,
    out_dir,
    station_metric_csv="",
    refresh_metrics=False,
    loading_source="V",
    stem="beijing_pm25_direction_interpretation",
):
    sns.set_theme(
        style="whitegrid",
        context="paper",
        rc={
            "font.family": "serif",
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
        },
    )
    os.makedirs(out_dir, exist_ok=True)
    loading_source = str(loading_source).strip().upper()
    stagewise_loading, regain_jr_loading = _load_beijing_pm25_direction_payload(
        selected_npz, loading_source=loading_source
    )
    metrics, metric_csv = _load_or_compute_beijing_pm25_station_metrics(
        config_path=config_path,
        selected_npz=selected_npz,
        out_dir=out_dir,
        station_metric_csv=station_metric_csv,
        refresh_metrics=refresh_metrics,
        loading_source=loading_source,
    )

    outputs = {"station_metrics": metric_csv}

    fig_a, ax_a = plt.subplots(figsize=(15.0, 4.6))
    _plot_beijing_pm25_offset_stack(ax_a, data_csv, regain_jr_loading)
    fig_a.subplots_adjust(left=0.08, right=0.985, bottom=0.26, top=0.96)
    outputs["series_png"], outputs["series_pdf"] = _save_single_panel(
        fig_a, out_dir, f"{stem}_panel_a_series"
    )

    fig_b, ax_b = plt.subplots(figsize=(7.5, 6.2))
    _plot_beijing_pm25_weights(ax_b, stagewise_loading, regain_jr_loading, loading_source=loading_source)
    fig_b.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.97)
    outputs["weights_png"], outputs["weights_pdf"] = _save_single_panel(
        fig_b, out_dir, f"{stem}_panel_b_weights"
    )

    fig_c, ax_c = plt.subplots(figsize=(8.2, 5.7))
    _plot_beijing_pm25_loading_vs_improvement(ax_c, metrics)
    fig_c.subplots_adjust(left=0.15, right=0.97, bottom=0.19, top=0.97)
    outputs["scatter_png"], outputs["scatter_pdf"] = _save_single_panel(
        fig_c, out_dir, f"{stem}_panel_c_loading_rmse"
    )

    fig_bc = plt.figure(figsize=(13.5, 6.6))
    _plot_beijing_pm25_weights_and_rmse_combined(
        fig_bc,
        stagewise_loading,
        regain_jr_loading,
        metrics,
        loading_source=loading_source,
    )
    fig_bc.subplots_adjust(left=0.055, right=0.985, bottom=0.135, top=0.895)
    outputs["weights_rmse_png"], outputs["weights_rmse_pdf"] = _save_single_panel(
        fig_bc, out_dir, f"{stem}_panel_bc_weights_rmse"
    )

    return outputs

def build_regain_visualization_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Render Regain visualization figures.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    k_parser = subparsers.add_parser("k_sweep", help="Plot gain/RMSE k-sweep panels.")
    k_parser.add_argument("--dataset", required=True)
    k_parser.add_argument("--results_dir", required=True)
    k_parser.add_argument("--out_dir", default="")
    k_parser.add_argument("--k_sweep_csv", default="")
    k_parser.add_argument(
        "--settings",
        default="",
        help="Comma-separated setting keys, optionally key=label. Example: Chronos2:series=Chronos2 indep.",
    )
    k_parser.add_argument(
        "--methods",
        default="",
        help="Comma-separated method names or display labels. Defaults to RAND/PRED/FLAP/REGAIN/REGAIN-JR.",
    )
    k_parser.add_argument("--band", default="std", choices=["std", "ci95", "none"])
    k_parser.add_argument("--stem", default="")
    k_parser.add_argument("--style", default="whitegrid")

    diag_parser = subparsers.add_parser("diagnostics", help="Plot exported diagnostic figures.")
    diag_parser.add_argument("--dataset", required=True)
    diag_parser.add_argument("--results_dir", required=True)
    diag_parser.add_argument("--out_dir", default="")
    diag_parser.add_argument("--predictor", default="Chronos2")
    diag_parser.add_argument("--panel_seed", type=int, default=42)
    diag_parser.add_argument("--prefix_csv", default="")
    diag_parser.add_argument("--candidate_csv", default="")
    diag_parser.add_argument("--panel_npz", default="")
    diag_parser.add_argument("--style", default="whitegrid")

    beijing_parser = subparsers.add_parser(
        "beijing_direction",
        help="Plot the accepted-direction interpretation figure for Beijing PM2.5.",
    )
    beijing_parser.add_argument("--data_csv", required=True)
    beijing_parser.add_argument("--selected_npz", required=True)
    beijing_parser.add_argument("--config_path", required=True)
    beijing_parser.add_argument("--out_dir", required=True)
    beijing_parser.add_argument("--station_metric_csv", default="")
    beijing_parser.add_argument("--refresh_metrics", action="store_true")
    beijing_parser.add_argument("--loading_source", default="V", choices=["U", "V"])
    beijing_parser.add_argument("--stem", default="beijing_pm25_direction_interpretation")
    return parser


def regain_visualization_main(argv=None):
    parser = build_regain_visualization_parser()
    args = parser.parse_args(argv)
    if args.command == "k_sweep":
        out_path = plot_regain_k_sweep_panel(
            results_dir=args.results_dir,
            dataset=args.dataset,
            out_dir=args.out_dir or None,
            k_sweep_csv=args.k_sweep_csv,
            settings=args.settings or None,
            methods=args.methods or None,
            band=args.band,
            stem=args.stem or None,
            style=args.style,
        )
        print(f"Wrote k-sweep figure to {out_path}")
        return
    if args.command == "diagnostics":
        out_dir = plot_regain_diagnostic_figures(
            results_dir=args.results_dir,
            dataset=args.dataset,
            out_dir=args.out_dir or None,
            predictor=args.predictor,
            panel_seed=args.panel_seed,
            prefix_csv=args.prefix_csv,
            candidate_csv=args.candidate_csv,
            panel_npz=args.panel_npz,
            style=args.style,
        )
        print(f"Wrote diagnostic figures to {out_dir}")
        return
    if args.command == "beijing_direction":
        outputs = plot_beijing_pm25_direction_interpretation(
            data_csv=args.data_csv,
            selected_npz=args.selected_npz,
            config_path=args.config_path,
            out_dir=args.out_dir,
            station_metric_csv=args.station_metric_csv,
            refresh_metrics=args.refresh_metrics,
            loading_source=args.loading_source,
            stem=args.stem,
        )
        print(f"Wrote panel (a) PNG to {outputs['series_png']}")
        print(f"Wrote panel (a) PDF to {outputs['series_pdf']}")
        print(f"Wrote panel (b) PNG to {outputs['weights_png']}")
        print(f"Wrote panel (b) PDF to {outputs['weights_pdf']}")
        print(f"Wrote panel (c) PNG to {outputs['scatter_png']}")
        print(f"Wrote panel (c) PDF to {outputs['scatter_pdf']}")
        print(f"Wrote combined panel (b-c) PNG to {outputs['weights_rmse_png']}")
        print(f"Wrote combined panel (b-c) PDF to {outputs['weights_rmse_pdf']}")
        print(f"Station metrics CSV: {outputs['station_metrics']}")
        return
    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    regain_visualization_main()
