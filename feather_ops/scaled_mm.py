"""Mixed-precision matmul against a prepacked fp8 weight: `Y = (X @ W^T) * scale + bias`.

`X` is fp16 or bf16, `W` is fp8e5m2 or fp8e4m3 stored as `[K_pad/16, N, 16]` (see
`prepack_b_for_scaled_mm`), `scale` is a per-tensor fp32 scalar and `bias` is optional. The output is
fp16 or bf16. All shape handling (M tails, N and K remainders) is inside the kernel, so any `M >= 1`
works as long as `N` and `K` are multiples of 16.

`scaled_mm_hip` picks the tile from the shape with the static heuristic below and hands it to the kernel
through an opaque op, so `torch.compile` sees one node regardless of the shape class and the output
allocation stays in the traced region.
"""

import torch
from torch.library import custom_op

from ._prepack import prepack_b_for_mma

# Aliases named by the (block_m x block_n) box. The last field is the register-prefetch flag.
_TILE_16x256 = (1, 8, 4, 1, 2, 0)
_TILE_16x64 = (1, 2, 4, 1, 2, 0)
_TILE_32x64 = (1, 2, 2, 2, 2, 0)
_TILE_64x128 = (1, 4, 2, 4, 2, 0)
_TILE_128x128 = (2, 2, 2, 4, 4, 0)
_TILE_128x256 = (1, 8, 4, 8, 2, 0)
_TILE_16x256_U2 = (1, 8, 2, 1, 2, 0)
_TILE_128x128_U4 = (2, 4, 4, 4, 2, 0)

# Weights up to this size remain L2-resident across M tiles.
_WEIGHT_L2_SMALL_BYTES = 8 << 20


def select_mm_fp8_config(M: int, N: int, K: int) -> tuple[int, int, int, int, int, int]:
    """Static tile choice for one shape."""
    if M <= 16:
        return _TILE_16x256 if N >= 16384 else _TILE_16x64
    if M <= 128:
        return _TILE_32x64 if N >= 8192 else _TILE_16x64
    if M <= 256:
        if N <= 4096 and K >= 8192:
            return _TILE_32x64
        if M > 224 and 2048 <= N <= 4096 and K <= 4096:
            return _TILE_16x256_U2
        return _TILE_64x128
    if M <= 512:
        if N <= 2560:
            return _TILE_128x256 if N >= 2048 else _TILE_64x128
        if N <= 6144:
            if K <= 8192:
                return _TILE_128x256 if N < 6144 else _TILE_64x128
            return _TILE_128x128 if K <= 16384 else _TILE_128x256
        return _TILE_64x128 if N <= 12288 else _TILE_128x256
    if N <= 1024:
        return _TILE_16x64
    if 1280 < N <= 1792 and M <= 4608:
        return _TILE_16x64
    if N <= 1280:
        return _TILE_64x128
    if N <= 2560 and K <= 2048 and M <= 4096:
        return _TILE_128x128_U4
    if N <= 4096 or N * K <= _WEIGHT_L2_SMALL_BYTES:
        return _TILE_64x128
    return _TILE_128x256


@custom_op("feather_ops::scaled_mm_auto", mutates_args=("out",))
def _scaled_mm_auto(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """The heuristic behind an opaque boundary: `torch.compile` does not specialize on its branches."""
    tile = select_mm_fp8_config(a.shape[0], b_prepacked.shape[1], a.shape[1])
    torch.ops.feather_ops.scaled_mm.default(a, b_prepacked, scale, bias, out, *tile)


def scaled_mm_hip(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """`(a @ b^T) * scale + bias` against the prepacked fp8 weight `b_prepacked`."""
    out = torch.empty((a.shape[0], b_prepacked.shape[1]), device=a.device, dtype=out_dtype)
    _scaled_mm_auto(a, b_prepacked, scale, bias, out)
    return out


def prepack_b_for_scaled_mm(b: torch.Tensor) -> torch.Tensor:
    """`[K, N]` fp8 -> `[K_pad/16, N, 16]`, the layout the kernel indexes.

    `K` is zero-padded to a multiple of 128, the widest K chunk a tile can ask for.
    """
    return prepack_b_for_mma(b, 16)
