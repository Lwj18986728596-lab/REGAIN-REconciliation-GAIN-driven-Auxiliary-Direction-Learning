import numpy as np


def row_normalize(matrix, eps=1e-8):
    matrix = np.asarray(matrix, dtype=np.float64)
    row_sum = matrix.sum(axis=1, keepdims=True)
    return (matrix / (row_sum + eps)).astype(np.float32)


def relative_shift(reference, current, normalize_rows=False, eps=1e-8):
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if normalize_rows:
        reference = row_normalize(reference, eps=eps).astype(np.float64)
        current = row_normalize(current, eps=eps).astype(np.float64)
    diff = current - reference
    fro = float(np.linalg.norm(diff))
    rel = fro / float(np.linalg.norm(reference) + eps)
    return fro, rel


def fit_coarse_map(observed_upper, latent_upper, ridge=1e-6):
    observed_upper = row_normalize(observed_upper).astype(np.float64)
    latent_upper = row_normalize(latent_upper).astype(np.float64)
    gram = latent_upper @ latent_upper.T + ridge * np.eye(latent_upper.shape[0], dtype=np.float64)
    mapping = observed_upper @ latent_upper.T @ np.linalg.pinv(gram)
    mapping = np.clip(mapping, 0.0, None)
    mapping = mapping / (mapping.sum(axis=1, keepdims=True) + 1e-8)
    return mapping.astype(np.float32)


def dominant_parent_assignments(latent_upper, observed_upper):
    latent_norm = row_normalize(latent_upper).astype(np.float64)
    observed_norm = row_normalize(observed_upper).astype(np.float64)
    scores = latent_norm @ observed_norm.T
    return scores.argmax(axis=1).astype(np.int32)


def mean_row_entropy(matrix, eps=1e-8):
    normalized = row_normalize(matrix, eps=eps).astype(np.float64)
    n_columns = max(2, normalized.shape[1])
    entropy = -(normalized * np.log(normalized + eps)).sum(axis=1) / np.log(n_columns)
    return float(entropy.mean())


def mean_effective_support(matrix, threshold=0.05, eps=1e-8):
    normalized = row_normalize(matrix, eps=eps)
    return float((normalized >= threshold).sum(axis=1).mean())


def summarize_structure(init_upper, learned_upper, observed_upper, round_history=None, support_threshold=0.05, coarse_map=None):
    raw_shift_fro, raw_shift_rel = relative_shift(init_upper, learned_upper, normalize_rows=False)
    norm_shift_fro, norm_shift_rel = relative_shift(init_upper, learned_upper, normalize_rows=True)

    coarse_map = fit_coarse_map(observed_upper, learned_upper) if coarse_map is None else np.asarray(coarse_map, dtype=np.float32)
    observed_norm = row_normalize(observed_upper)
    learned_norm = row_normalize(learned_upper)
    reconstructed_observed = coarse_map @ learned_norm
    compat_fro, compat_rel = relative_shift(observed_norm, reconstructed_observed, normalize_rows=False)

    init_parent = dominant_parent_assignments(init_upper, observed_upper)
    learned_parent = dominant_parent_assignments(learned_upper, observed_upper)
    parent_change_count = int((init_parent != learned_parent).sum())
    parent_change_ratio = parent_change_count / float(max(1, learned_parent.shape[0]))

    latent_gram = learned_norm @ learned_norm.T + 1e-6 * np.eye(learned_norm.shape[0], dtype=np.float32)
    latent_condition = float(np.linalg.cond(latent_gram))

    metrics = {
        "h_raw_shift_fro": raw_shift_fro,
        "h_raw_shift_rel": raw_shift_rel,
        "h_norm_shift_fro": norm_shift_fro,
        "h_norm_shift_rel": norm_shift_rel,
        "h_obs_compat_fro": compat_fro,
        "h_obs_compat_rel": compat_rel,
        "parent_change_count": parent_change_count,
        "parent_change_ratio": parent_change_ratio,
        "init_entropy_mean": mean_row_entropy(init_upper),
        "learned_entropy_mean": mean_row_entropy(learned_upper),
        "init_support_mean": mean_effective_support(init_upper, threshold=support_threshold),
        "learned_support_mean": mean_effective_support(learned_upper, threshold=support_threshold),
        "latent_condition": latent_condition,
    }

    if round_history:
        step_norm = np.array([row.get("h_step_norm_rel", np.nan) for row in round_history], dtype=np.float64)
        init_norm = np.array([row.get("h_init_norm_rel", np.nan) for row in round_history], dtype=np.float64)
        compat_values = np.array([row.get("compatibility", np.nan) for row in round_history], dtype=np.float64)
        parent_entropy = np.array([row.get("parent_entropy", np.nan) for row in round_history], dtype=np.float64)
        normal_cond = np.array([row.get("normal_cond", np.nan) for row in round_history], dtype=np.float64)
        valid_step = step_norm[~np.isnan(step_norm)]
        valid_init = init_norm[~np.isnan(init_norm)]
        valid_compat = compat_values[~np.isnan(compat_values)]
        valid_parent = parent_entropy[~np.isnan(parent_entropy)]
        valid_cond = normal_cond[~np.isnan(normal_cond)]
        metrics.update(
            {
                "h_step_norm_rel_mean": float(valid_step.mean()) if valid_step.size else np.nan,
                "h_step_norm_rel_max": float(valid_step.max()) if valid_step.size else np.nan,
                "h_init_norm_rel_final": float(valid_init[-1]) if valid_init.size else np.nan,
                "compatibility_final": float(valid_compat[-1]) if valid_compat.size else np.nan,
                "compatibility_mean": float(valid_compat.mean()) if valid_compat.size else np.nan,
                "parent_entropy_final": float(valid_parent[-1]) if valid_parent.size else np.nan,
                "normal_cond_final": float(valid_cond[-1]) if valid_cond.size else np.nan,
                "normal_cond_p95": float(np.percentile(valid_cond, 95)) if valid_cond.size else np.nan,
            }
        )

    artifacts = {
        "coarse_map": coarse_map,
        "observed_reconstruction": reconstructed_observed.astype(np.float32),
        "observed_normalized": observed_norm.astype(np.float32),
        "learned_normalized": learned_norm.astype(np.float32),
        "init_parent": init_parent,
        "learned_parent": learned_parent,
    }
    return metrics, artifacts
