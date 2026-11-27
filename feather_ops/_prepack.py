"""Shared K padding and layout permutation for the matmul weights."""

import torch


def prepack_b_for_mma(b: torch.Tensor, group: int) -> torch.Tensor:
    """`[K, N]` -> `[K_pad/group, N, group]`, with K zero-padded to a multiple of 128."""
    k, n = b.shape
    k_pad = -(-k // 128) * 128
    if k_pad != k:
        padded = torch.zeros((k_pad, n), device=b.device, dtype=b.dtype)
        padded[:k] = b
        b = padded
    return b.view(k_pad // group, group, n).permute(0, 2, 1).contiguous()
