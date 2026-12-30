"""Stiefel geometry and random orthogonal directions."""

import torch


def tangent_dimension(n_bottom, k):
    return int(n_bottom * k - (k * (k + 1)) // 2)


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
    if not 0 <= int(k) <= int(n_bottom):
        raise ValueError(f"Cannot draw {k} orthogonal columns in dimension {n_bottom}.")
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
    if not 0 <= target_k <= n_bottom:
        raise ValueError(f"Cannot extend to {target_k} orthogonal columns in dimension {n_bottom}.")
    device = previous_v.device
    dtype = previous_v.dtype
    if previous_v.shape[1] >= target_k:
        truncated = previous_v[:, :target_k]
        return qr_retr(truncated, torch.zeros_like(truncated))

    current = previous_v
    attempts_left = 32 * (target_k - current.shape[1])
    while current.shape[1] < target_k:
        if attempts_left == 0:
            raise RuntimeError("Could not sample an orthogonal direction.")
        attempts_left -= 1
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
