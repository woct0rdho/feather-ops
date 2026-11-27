"""Pure fp16 matmul against a prepacked weight: `Y = X @ W^T + bias`.

`X` is fp16 `[M, K]` in the usual row-major layout, `W` is fp16 stored as `[K_pad/8, N, 8]`
(see `prepack_b_for_mm_fp16`), and `bias` is optional. The output is fp16. All shape handling
(M tails, N and K remainders) is inside the kernel, so any `M >= 1` works as long as `N` and `K`
are multiples of 16.

`mm_fp16_hip` picks the tile from the shape with the static heuristic below and hands it to the
kernel through an opaque op, so `torch.compile` sees one node regardless of the shape class and the
output allocation stays in the traced region.
"""

import torch
from torch.library import custom_op

from ._prepack import prepack_b_for_mma

# Aliases named by the (block_m x block_n) box of one `MM_FP16_TILES` row.
_TILE_16x16 = (1, 1, 2, 1, 1)
_TILE_16x256 = (1, 8, 2, 1, 2)
_TILE_32x64 = (1, 2, 2, 2, 2)
_TILE_32x128 = (1, 4, 2, 2, 2)
_TILE_64x64 = (2, 2, 2, 2, 2)
_TILE_128x64 = (2, 4, 2, 4, 1)
_TILE_128x128 = (2, 4, 2, 4, 2)
_TILE_128x192 = (2, 4, 2, 4, 3)
_TILE_128x256 = (1, 8, 2, 8, 2)
_TILE_256x128_TALL = (2, 4, 4, 8, 2)
_TILE_256x256 = (2, 8, 2, 8, 2)

# Weights up to this size remain L2-resident across M tiles.
_WEIGHT_L2_SMALL_BYTES = 32 << 20


def select_mm_fp16_config(M: int, N: int, K: int) -> tuple[int, int, int, int, int]:
    """Static tile choice for one fp16 shape."""
    weight_bytes = N * K * 2

    if M <= 16:
        return _TILE_16x256 if N >= 16384 else _TILE_16x16
    if M <= 32:
        return _TILE_32x128 if N >= 8192 else _TILE_16x16
    if M <= 128:
        return _TILE_128x64 if N >= 8192 else _TILE_16x16
    if M <= 224:
        return _TILE_256x128_TALL if N >= 8192 else _TILE_64x64
    if M <= 256:
        return _TILE_256x128_TALL if N >= 8192 else _TILE_128x128
    if M <= 512:
        if N >= 12288:
            return _TILE_256x256
        if 1152 <= N <= 4608 and 1152 <= K <= 2048:
            return _TILE_64x64
        return _TILE_128x128

    if N <= 1024 and K <= 4096:
        return _TILE_32x64
    if N <= 4608 and K <= 4608 and min(N, K) <= 1600 and max(N, K) >= 3456 and K >= 1152:
        return _TILE_64x64
    if N == 8192 and K < 4096:
        return _TILE_128x128
    if N >= 6144 and K >= 12000:
        return _TILE_256x256
    if N >= 8192:
        return _TILE_256x256
    if N >= 4608:
        if K >= 7000:
            return _TILE_128x192 if N % 192 == 0 else _TILE_256x256
        if M <= 1500 and N <= 6144 and K <= 6144:
            return _TILE_128x128
        if M <= 4112 and 5500 <= N <= 6144 and K <= 6144:
            return _TILE_128x256
        return _TILE_256x256
    if K >= 7000:
        if M >= 8192 and N >= 4096 and K >= 12000:
            return _TILE_256x256
        if M >= 8192 and N % 192 == 0:
            return _TILE_128x192
        return _TILE_128x256
    if weight_bytes < _WEIGHT_L2_SMALL_BYTES and M >= 4096 and N >= 3584 and K >= 3584:
        return _TILE_256x256
    return _TILE_128x128


@custom_op("feather_ops::mm_fp16_auto", mutates_args=("out",))
def _mm_fp16_auto(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """The heuristic behind an opaque boundary: `torch.compile` does not specialize on its branches."""
    tile = select_mm_fp16_config(a.shape[0], b_prepacked.shape[1], a.shape[1])
    torch.ops.feather_ops.mm_fp16.default(a, b_prepacked, bias, out, *tile)


def mm_fp16_hip(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`a @ b_prepacked^T + bias` for fp16 `a` and an fp16 prepacked weight."""
    out = torch.empty((a.shape[0], b_prepacked.shape[1]), device=a.device, dtype=torch.float16)
    _mm_fp16_auto(a, b_prepacked, bias, out)
    return out


def prepack_b_for_mm_fp16(b: torch.Tensor) -> torch.Tensor:
    """`[K, N]` fp16 -> `[K_pad/8, N, 8]`, the layout the kernel indexes.

    `K` is zero-padded to a multiple of 128, the widest K chunk a tile can ask for.
    """
    return prepack_b_for_mma(b, 8)
