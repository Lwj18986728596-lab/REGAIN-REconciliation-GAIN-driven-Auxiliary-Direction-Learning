import math

import numpy as np
import torch
import torch.nn as nn


class FlexS(nn.Module):
    def __init__(self, init_upper, n_bottom):
        super().__init__()
        k = init_upper.shape[0]
        clipped = np.maximum(init_upper.astype(np.float64), 1e-4)
        raw = np.log(np.exp(clipped) - 1.0)
        raw = np.nan_to_num(raw, nan=0.0, posinf=3.0, neginf=-3.0).astype(np.float32)

        self.k = k
        self.n_bottom = n_bottom
        self.raw = nn.Parameter(torch.tensor(raw))
        self.register_buffer("identity_bottom", torch.eye(n_bottom))

    def forward(self):
        return torch.cat([nn.functional.softplus(self.raw), self.identity_bottom], dim=0)

    def upper(self):
        return nn.functional.softplus(self.raw)

    def get_upper(self):
        with torch.no_grad():
            return nn.functional.softplus(self.raw).cpu().numpy()

    def l1_reg(self):
        return nn.functional.softplus(self.raw).mean()

    def orth_reg(self):
        s_upper = nn.functional.softplus(self.raw)
        normalized = s_upper / (s_upper.norm(dim=1, keepdim=True) + 1e-8)
        gram = normalized @ normalized.T
        return ((gram - torch.eye(self.k, device=gram.device)) ** 2).mean()


class IdempotentP(nn.Module):
    def __init__(self, k, n_bottom, s_upper_np):
        super().__init__()
        system = s_upper_np.T @ s_upper_np + np.eye(n_bottom, dtype=np.float64)
        init = np.linalg.solve(system, s_upper_np.T.astype(np.float64)).astype(np.float32)

        self.k = k
        self.n_bottom = n_bottom
        self.proj_upper = nn.Parameter(torch.tensor(init))
        self.register_buffer("identity_bottom", torch.eye(n_bottom))

    def forward(self, y_upper, y_bottom, s_upper):
        return y_bottom + (y_upper - y_bottom @ s_upper.T) @ self.proj_upper.T

    def get_full_projection(self, s_upper):
        with torch.no_grad():
            lower = self.identity_bottom - self.proj_upper @ s_upper
            return torch.cat([self.proj_upper, lower], dim=1).cpu().numpy()

    def get_upper_projection(self):
        with torch.no_grad():
            return self.proj_upper.cpu().numpy()


class EuclideanP(nn.Module):
    def __init__(self, n_all, n_bottom):
        super().__init__()
        del n_bottom
        self.raw_cholesky = nn.Parameter(torch.zeros(n_all, n_all))
        with torch.no_grad():
            self.raw_cholesky.fill_diagonal_(math.log(math.exp(1.0) - 1.0))

    def _chol(self):
        lower = torch.tril(self.raw_cholesky)
        diagonal = nn.functional.softplus(torch.diag(self.raw_cholesky))
        return lower - torch.diag(torch.diag(lower)) + torch.diag(diagonal)

    def _weight(self):
        chol = self._chol()
        return chol @ chol.T

    def _projection(self, s_matrix):
        weight = self._weight()
        s_trans_weight = s_matrix.T @ weight
        return torch.linalg.solve(s_trans_weight @ s_matrix, s_trans_weight)

    def forward(self, y_all, s_matrix):
        return y_all @ self._projection(s_matrix).T

    def get_full_projection(self, s_matrix):
        with torch.no_grad():
            return self._projection(s_matrix).cpu().numpy()


class LearnableSOrig(nn.Module):
    def __init__(self, s_matrix, n_bottom, delta_scale=0.5):
        super().__init__()
        n_upper = s_matrix.shape[0] - n_bottom
        self.delta = nn.Parameter(torch.zeros(n_upper, n_bottom))
        self.delta_scale = delta_scale
        self.register_buffer("s_upper_init", torch.tensor(s_matrix[:n_upper], dtype=torch.float32))
        self.register_buffer("identity_bottom", torch.eye(n_bottom))

    def forward(self):
        s_upper = torch.clamp(self.s_upper_init + self.delta_scale * torch.tanh(self.delta), min=0.0)
        return torch.cat([s_upper, self.identity_bottom], dim=0)

    def l1_delta(self):
        return self.delta.abs().mean()


class StaticHierarchy(nn.Module):
    """Learnable latent hierarchy with explicit constraints on H and G."""

    def __init__(self, h_init, g_init, block_indices):
        super().__init__()
        h_init = np.asarray(h_init, dtype=np.float32)
        g_init = np.asarray(g_init, dtype=np.float32)
        self.register_buffer("h_init_ref", torch.tensor(h_init, dtype=torch.float32))

        n_parents, n_bottom = g_init.shape[0], h_init.shape[1]
        mask = np.zeros((n_parents, n_bottom), dtype=np.float32)
        for parent_idx, block in enumerate(block_indices):
            if len(block):
                mask[parent_idx, np.asarray(block, dtype=np.int64)] = 1.0
        self.register_buffer("block_mask", torch.tensor(mask, dtype=torch.float32))
        self.register_buffer("neg_large", torch.tensor(-1e9, dtype=torch.float32))

        # Parameterize G and H with logits, so constraints are satisfied in forward.
        g_safe = np.maximum(g_init, 1e-12)
        g_safe = g_safe / np.maximum(g_safe.sum(axis=0, keepdims=True), 1e-12)
        h_safe = np.maximum(h_init, 1e-12)
        h_safe = h_safe / np.maximum(h_safe.sum(axis=1, keepdims=True), 1e-12)
        self.G = nn.Parameter(torch.tensor(np.log(g_safe), dtype=torch.float32))
        self.H = nn.Parameter(torch.tensor(np.log(h_safe), dtype=torch.float32))

    def _active_parent_per_latent(self):
        return torch.argmax(self.g_matrix(), dim=0)

    def _latent_mask(self):
        return self.block_mask[self._active_parent_per_latent()] > 0.5

    def upper(self):
        mask = self._latent_mask()
        masked_logits = self.H.masked_fill(~mask, self.neg_large.to(self.H.dtype))
        h = torch.softmax(masked_logits, dim=1)
        h = h * mask.to(h.dtype)
        return h / h.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def g_matrix(self):
        return torch.softmax(self.G, dim=0)

    def get_upper(self):
        with torch.no_grad():
            return self.upper().cpu().numpy()

    def get_init_upper(self):
        with torch.no_grad():
            return self.h_init_ref.cpu().numpy()

    def get_g(self):
        with torch.no_grad():
            return self.g_matrix().cpu().numpy()

    def support_projection(self):
        with torch.no_grad():
            # No hard projection is required anymore; keep logits centered for stability.
            self.G.data -= self.G.data.mean(dim=0, keepdim=True)
            self.H.data -= self.H.data.mean(dim=1, keepdim=True)

    def sparsity_regularizer(self):
        h = self.upper()
        l1 = h.abs().sum(dim=1)
        l2_sq = (h**2).sum(dim=1)
        return (l1 - l2_sq).sum()

    def entropy_regularizer(self):
        g = self.g_matrix().clamp_min(1e-12)
        return -(g * torch.log(g)).sum()

    def coupling_regularizer(self, h0):
        g = self.g_matrix()
        h = self.upper()
        return torch.norm(h0 - g @ h, p="fro") ** 2

    def support_violation(self):
        h = self.upper()
        mask = self._latent_mask().to(h.dtype)
        outside = torch.abs(h * (1.0 - mask))
        return torch.max(outside)


def _target_row_mass(s0_upper, default=1.0):
    matrix = np.maximum(np.asarray(s0_upper, dtype=np.float64), 0.0)
    if matrix.ndim != 2 or matrix.size == 0:
        return float(default)
    target = float(matrix.sum(axis=1).mean())
    return target if target > 1e-8 else float(default)


def _scale_rows_to_target(init, target_mass):
    init = np.asarray(init, dtype=np.float32)
    current = float(init.sum(axis=1).mean()) if init.size else 0.0
    if current <= 1e-8:
        return init.astype(np.float32)
    return (init * (float(target_mass) / (current + 1e-8))).astype(np.float32)


def _resolve_feature_matrix(s0_upper, n_bottom, series_features=None):
    n_bottom = int(max(n_bottom, 0))
    if n_bottom == 0:
        return np.zeros((0, 0), dtype=np.float64)

    features = None
    if series_features is not None:
        candidate = np.asarray(series_features, dtype=np.float64)
        if candidate.ndim == 1:
            if candidate.shape[0] == n_bottom:
                candidate = candidate.reshape(n_bottom, 1)
            else:
                candidate = candidate.reshape(1, -1)
        if candidate.ndim >= 2:
            if candidate.shape[0] == n_bottom:
                features = candidate.reshape(n_bottom, -1)
            elif candidate.shape[1] == n_bottom:
                features = candidate.T.reshape(n_bottom, -1)

    if features is None:
        fallback = np.asarray(s0_upper, dtype=np.float64)
        if fallback.ndim == 1:
            fallback = fallback.reshape(1, -1)
        if fallback.ndim != 2:
            fallback = fallback.reshape(fallback.shape[0], -1)
        features = fallback.T

    if features.shape[0] < n_bottom:
        pad = np.zeros((n_bottom - features.shape[0], features.shape[1]), dtype=np.float64)
        features = np.vstack([features, pad])
    elif features.shape[0] > n_bottom:
        features = features[:n_bottom]

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _run_kmeans(features, k, seed=42, max_iter=60):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        features = features.reshape(features.shape[0], -1)

    n_samples = int(features.shape[0])
    k = int(k)
    if n_samples <= 0 or k <= 0:
        return np.zeros((max(k, 0), features.shape[1] if features.ndim == 2 else 0), dtype=np.float64)

    rng = np.random.RandomState(seed)
    if k <= n_samples:
        centers = features[rng.choice(n_samples, size=k, replace=False)].copy()
    else:
        head = features[rng.permutation(n_samples)].copy()
        tail = features[rng.choice(n_samples, size=k - n_samples, replace=True)].copy()
        centers = np.vstack([head, tail])

    labels = np.zeros(n_samples, dtype=np.int64)
    for _ in range(max(1, int(max_iter))):
        dist2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dist2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster_idx in range(k):
            mask = labels == cluster_idx
            if np.any(mask):
                centers[cluster_idx] = features[mask].mean(axis=0)
            else:
                centers[cluster_idx] = features[rng.randint(0, n_samples)]
    return centers


def _row_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-12)


def init_nmf(s0_upper, k, n_bottom, seed=42, series_features=None):
    del series_features
    try:
        from sklearn.decomposition import NMF

        # sklearn only allows NNDSVD when k <= min(n_samples, n_features).
        # For wider latent settings, fall back to random initialization.
        n_samples, n_features = s0_upper.shape
        init_mode = "nndsvd" if int(k) <= min(int(n_samples), int(n_features)) else "random"
        model = NMF(n_components=k, init=init_mode, max_iter=500, random_state=seed)
        model.fit_transform(np.maximum(s0_upper, 0))
        init = model.components_.astype(np.float32)

        target_scale = s0_upper.sum(1).mean()
        current_scale = init.sum(1).mean() + 1e-8
        return init * (target_scale / current_scale)
    except Exception:
        return init_svd(s0_upper, k, n_bottom, seed=seed)


def init_svd(s0_upper, k, n_bottom, seed=42, series_features=None):
    del series_features
    del n_bottom
    _, singular_values, v_transpose = np.linalg.svd(s0_upper.astype(np.float64), full_matrices=False)
    rank = singular_values.shape[0]
    base = np.maximum((np.diag(singular_values[:rank]) @ v_transpose[:rank, :]).astype(np.float32), 0.0)

    if int(k) <= int(rank):
        init = base[: int(k)]
    else:
        rng = np.random.RandomState(seed)
        extra = int(k) - int(rank)
        sampled = base[rng.choice(rank, size=extra, replace=True)].copy()
        sampled *= rng.uniform(0.9, 1.1, size=(extra, 1)).astype(np.float32)
        sampled += rng.uniform(0.0, 1e-3, size=sampled.shape).astype(np.float32)
        init = np.vstack([base, np.maximum(sampled, 0.0)]).astype(np.float32)

    target_scale = s0_upper.sum(1).mean()
    current_scale = init.sum(1).mean() + 1e-8
    return init * (target_scale / current_scale)


def init_h0_perturb(
    s0_upper,
    k,
    n_bottom,
    seed=42,
    series_features=None,
    noise_std=0.03,
    scale_low=0.85,
    scale_high=1.15,
):
    del series_features
    k = int(max(k, 0))
    n_bottom = int(max(n_bottom, 0))
    if k == 0 or n_bottom == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    h0 = np.asarray(s0_upper, dtype=np.float32)
    if h0.ndim == 1:
        h0 = h0.reshape(1, -1)
    if h0.shape[1] < n_bottom:
        pad = np.zeros((h0.shape[0], n_bottom - h0.shape[1]), dtype=np.float32)
        h0 = np.hstack([h0, pad])
    elif h0.shape[1] > n_bottom:
        h0 = h0[:, :n_bottom]
    h0 = np.maximum(h0, 0.0)
    m = int(h0.shape[0])

    if m <= 0:
        return init_random_sparse(s0_upper, k, n_bottom, seed=seed)

    rng = np.random.RandomState(seed)
    if k <= m:
        mapping = rng.choice(m, size=k, replace=False).astype(np.int64)
    else:
        mapping = np.concatenate(
            [
                rng.permutation(m).astype(np.int64),
                rng.choice(m, size=k - m, replace=True).astype(np.int64),
            ],
            axis=0,
        )
    templates = h0[mapping].astype(np.float32)
    scales = rng.uniform(float(scale_low), float(scale_high), size=(k, n_bottom)).astype(np.float32)
    noise = rng.normal(loc=0.0, scale=float(noise_std), size=(k, n_bottom)).astype(np.float32)

    init = np.maximum(templates * scales + noise, 0.0)
    row_sum = init.sum(axis=1)
    empty_rows = row_sum <= 1e-8
    if np.any(empty_rows):
        init[empty_rows] = np.maximum(templates[empty_rows], 0.0)
    row_sum = init.sum(axis=1)
    empty_rows = row_sum <= 1e-8
    if np.any(empty_rows):
        init[empty_rows] = 1.0 / float(n_bottom)

    return _scale_rows_to_target(init, _target_row_mass(h0))


def init_random_sparse(s0_upper, k, n_bottom, seed=42, series_features=None, min_support=1, max_support=None):
    del series_features
    k = int(max(k, 0))
    n_bottom = int(max(n_bottom, 0))
    if k == 0 or n_bottom == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    rng = np.random.RandomState(seed)
    init = np.zeros((k, n_bottom), dtype=np.float32)
    default_max_support = max(2, n_bottom // 8)
    upper_support = int(min(n_bottom, max_support if max_support is not None else default_max_support))
    upper_support = max(1, upper_support)
    lower_support = int(max(1, min(min_support, upper_support)))

    for row in range(k):
        support_size = int(rng.randint(lower_support, upper_support + 1))
        columns = rng.choice(n_bottom, support_size, replace=False)
        init[row, columns] = rng.uniform(0.0, 1.0, support_size).astype(np.float32)
    return _scale_rows_to_target(init, _target_row_mass(s0_upper))


def init_soft_membership(s0_upper, k, n_bottom, seed=42, series_features=None, temperature=None):
    k = int(max(k, 0))
    n_bottom = int(max(n_bottom, 0))
    if k == 0 or n_bottom == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    features = _resolve_feature_matrix(s0_upper, n_bottom, series_features=series_features)
    centers = _run_kmeans(features, k, seed=seed, max_iter=80)
    if centers.size == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    dist2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    positive = dist2[dist2 > 1e-12]
    if temperature is None:
        tau = float(np.median(positive)) if positive.size else float(np.mean(dist2) + 1e-6)
    else:
        tau = float(temperature)
    tau = max(tau, 1e-6)

    memberships = _row_softmax(-dist2 / tau)
    init = memberships.T.astype(np.float32)
    return _scale_rows_to_target(init, _target_row_mass(s0_upper))


def init_kernel_prototype(s0_upper, k, n_bottom, seed=42, series_features=None, temperature=None):
    k = int(max(k, 0))
    n_bottom = int(max(n_bottom, 0))
    if k == 0 or n_bottom == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    features = _resolve_feature_matrix(s0_upper, n_bottom, series_features=series_features)
    centers = _run_kmeans(features, k, seed=seed, max_iter=80)
    if centers.size == 0:
        return np.zeros((k, n_bottom), dtype=np.float32)

    prototype_indices = []
    used = set()
    for center in centers:
        distances = ((features - center[None, :]) ** 2).sum(axis=1)
        order = np.argsort(distances)
        selected = None
        for index in order:
            index = int(index)
            if index not in used:
                selected = index
                used.add(index)
                break
        if selected is None:
            selected = int(order[0]) if order.size else 0
        prototype_indices.append(selected)

    prototypes = features[np.asarray(prototype_indices, dtype=np.int64)]
    dist2 = ((prototypes[:, None, :] - features[None, :, :]) ** 2).sum(axis=2)
    positive = dist2[dist2 > 1e-12]
    if temperature is None:
        tau = float(np.median(positive)) if positive.size else float(np.mean(dist2) + 1e-6)
    else:
        tau = float(temperature)
    tau = max(tau, 1e-6)

    init = np.exp(-dist2 / tau).astype(np.float32)
    return _scale_rows_to_target(init, _target_row_mass(s0_upper))


def build_parent_blocks(h0_upper, threshold=1e-6):
    blocks = []
    n_bottom = h0_upper.shape[1]
    fallback = np.arange(n_bottom, dtype=np.int64)
    for row in h0_upper:
        indices = np.where(row > threshold)[0].astype(np.int64)
        blocks.append(indices if len(indices) else fallback)
    return blocks


def allocate_latent_nodes(k, n_parents, seed=42):
    if k <= 0:
        raise ValueError("k must be positive.")
    if n_parents <= 0:
        raise ValueError("n_parents must be positive.")

    rng = np.random.RandomState(seed)
    if k < n_parents:
        # k < m: choose k distinct parents without replacement.
        parent_of_latent = rng.choice(n_parents, size=k, replace=False).astype(np.int64)
    else:
        # k >= m: first give each parent one latent node, then sample the rest.
        head = rng.permutation(n_parents).astype(np.int64)
        tail_size = k - n_parents
        if tail_size > 0:
            tail = rng.choice(n_parents, size=tail_size, replace=True).astype(np.int64)
            parent_of_latent = np.concatenate([head, tail], axis=0)
        else:
            parent_of_latent = head

    latent_groups = []
    for parent_idx in range(n_parents):
        group = np.where(parent_of_latent == parent_idx)[0].tolist()
        latent_groups.append(group)
    return parent_of_latent.astype(np.int64), latent_groups


def _row_normalize(matrix):
    matrix = np.maximum(matrix, 0.0).astype(np.float32)
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 1e-8] = 1.0
    return matrix / row_sum


def _cluster_block_init(block_values, rank, seed=42, smooth=1e-3, max_iter=40):
    block_size = int(block_values.shape[1])
    if block_size <= 0 or rank <= 0:
        return np.zeros((max(rank, 0), max(block_size, 0)), dtype=np.float32)

    if block_size == 1:
        return np.ones((rank, 1), dtype=np.float32)

    if rank >= block_size:
        init = np.full((rank, block_size), float(smooth), dtype=np.float32)
        for col_idx in range(block_size):
            init[col_idx, col_idx] += 1.0
        return _row_normalize(init)

    features = np.asarray(block_values.T, dtype=np.float64)
    rng = np.random.RandomState(seed)

    center_indices = rng.choice(block_size, rank, replace=False)
    centers = features[center_indices].copy()
    labels = np.zeros(block_size, dtype=np.int64)

    for _ in range(max(1, int(max_iter))):
        distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(distances, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for cluster_idx in range(rank):
            mask = labels == cluster_idx
            if np.any(mask):
                centers[cluster_idx] = features[mask].mean(axis=0)
            else:
                centers[cluster_idx] = features[rng.randint(0, block_size)]

    init = np.full((rank, block_size), float(smooth), dtype=np.float32)
    for col_idx, cluster_idx in enumerate(labels):
        init[int(cluster_idx), col_idx] += 1.0
    return _row_normalize(init)


def init_cluster(s0_upper, k, n_bottom, seed=42, series_features=None):
    features = _resolve_feature_matrix(s0_upper, n_bottom, series_features=series_features)
    if features.shape[0] <= 0:
        return np.zeros((k, n_bottom), dtype=np.float32)
    return _cluster_block_init(features.T, k, seed=seed, smooth=1e-3).astype(np.float32)


def init_static_hierarchy(
    h0_upper,
    train_bottom_orig,
    k,
    seed=42,
    init_name="NMF",
    nmf_max_iter=300,
    g_diagonal_mass=0.98,
    noisy_uniform=0.02,
):
    init_name = str(init_name).upper()
    m, n_bottom = h0_upper.shape
    rng = np.random.RandomState(seed)
    parent_blocks = build_parent_blocks(h0_upper)
    parent_of_latent, latent_groups = allocate_latent_nodes(k, m, seed=seed)

    h_init = np.zeros((k, n_bottom), dtype=np.float32)
    for parent_idx, latent_rows in enumerate(latent_groups):
        if not latent_rows:
            continue
        block = np.asarray(parent_blocks[parent_idx], dtype=np.int64)
        block_size = len(block)
        rank = len(latent_rows)
        if block_size == 0:
            continue

        block_values = np.maximum(train_bottom_orig[:, block], 0.0).astype(np.float64)
        init_block = None
        if init_name == "NMF" and block_values.shape[0] >= max(4, rank):
            try:
                from sklearn.decomposition import NMF

                model = NMF(
                    n_components=rank,
                    init="nndsvda",
                    random_state=seed + parent_idx,
                    max_iter=max(50, int(nmf_max_iter)),
                )
                model.fit_transform(block_values + 1e-6)
                init_block = model.components_.astype(np.float32)
            except Exception:
                init_block = None
        elif init_name in {"CLUSTER", "KMEANS"} and block_values.shape[0] >= 2:
            init_block = _cluster_block_init(block_values, rank, seed=seed + parent_idx, smooth=noisy_uniform + 1e-3)

        if init_block is None:
            init_block = np.ones((rank, block_size), dtype=np.float32)
            if noisy_uniform > 0:
                init_block += noisy_uniform * rng.uniform(0.0, 1.0, size=(rank, block_size)).astype(np.float32)

        init_block = _row_normalize(init_block)
        h_init[np.asarray(latent_rows, dtype=np.int64)[:, None], block] = init_block

    for row_idx in range(k):
        if float(h_init[row_idx].sum()) <= 1e-8:
            parent_idx = int(parent_of_latent[row_idx])
            block = np.asarray(parent_blocks[parent_idx], dtype=np.int64)
            if len(block):
                h_init[row_idx, block] = 1.0 / len(block)
            else:
                h_init[row_idx] = 1.0 / n_bottom
    h_init = _row_normalize(h_init)

    g_init = np.zeros((m, k), dtype=np.float32)
    if m == 1:
        g_init.fill(1.0)
    else:
        off_mass = (1.0 - g_diagonal_mass) / max(m - 1, 1)
        for latent_idx, parent_idx in enumerate(parent_of_latent):
            g_init[:, latent_idx] = off_mass
            g_init[parent_idx, latent_idx] = g_diagonal_mass
    g_init = np.maximum(g_init, 1e-8)
    g_init /= g_init.sum(axis=0, keepdims=True)

    return h_init.astype(np.float32), g_init.astype(np.float32), parent_blocks, parent_of_latent


def estimate_shrinkage_precision(errors, shrinkage_alpha=-1.0, ridge=1e-6):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2:
        errors = errors.reshape(errors.shape[0], -1)
    dimension = errors.shape[1]

    if errors.shape[0] <= 1:
        covariance = np.eye(dimension, dtype=np.float64)
    else:
        covariance = np.cov(errors, rowvar=False).astype(np.float64)
        if covariance.ndim == 0:
            covariance = np.array([[float(covariance)]], dtype=np.float64)

    alpha = float(shrinkage_alpha)
    if 0.0 <= alpha <= 1.0:
        diagonal = np.diag(np.diag(covariance))
        covariance = alpha * diagonal + (1.0 - alpha) * covariance
    else:
        try:
            from sklearn.covariance import LedoitWolf

            covariance = LedoitWolf().fit(errors).covariance_.astype(np.float64)
        except Exception:
            diagonal = np.diag(np.diag(covariance))
            covariance = 0.5 * diagonal + 0.5 * covariance

    covariance = covariance + float(max(ridge, 0.0)) * np.eye(covariance.shape[0], dtype=np.float64)
    covariance = 0.5 * (covariance + covariance.T)

    try:
        chol = np.linalg.cholesky(covariance)
        identity = np.eye(covariance.shape[0], dtype=np.float64)
        y = np.linalg.solve(chol, identity)
        precision = np.linalg.solve(chol.T, y)
        precision = 0.5 * (precision + precision.T)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(covariance)
        precision = 0.5 * (precision + precision.T)

    return precision.astype(np.float32), covariance.astype(np.float32)
