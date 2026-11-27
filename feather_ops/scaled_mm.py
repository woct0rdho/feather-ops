"""Mixed-precision matmul against a prepacked fp8 weight: `Y = (X @ W^T) * scale + bias`.

`X` is fp16 or bf16, `W` is fp8e5m2 or fp8e4m3 stored as `[K_pad/16, N, 16]` (see
`prepack_b_for_scaled_mm`), `scale` is a per-tensor fp32 scalar and `bias` is optional. The output is
fp16 or bf16. All shape handling (M tails, N and K remainders) is inside the kernel, so any `M >= 1`
works as long as `N` and `K` are multiples of 16.

`scaled_mm_hip` picks the tile from the shape with the static heuristic below and hands it to the kernel
through an opaque op, so `torch.compile` sees one node regardless of the shape class and the output
allocation stays in the traced region. Pass `tile=` to pin it, which is what the benchmark sweeps and the
tests do.
"""

import torch
from torch.library import custom_op

from .tiles import gemm_block_sizes

# Tile shapes the heuristic can return, each an alias for one row of `SCALED_MM_TILES`, named by the
# (block_m x block_n) box it covers. The last field is the register-prefetch flag. The shipped heuristic
# uses the no-prefetch form on the short tiles because the prefetch path measured 30-50% slower there.
_TILE_16x256 = (1, 8, 4, 1, 2, 0)
_TILE_16x64 = (1, 2, 4, 1, 2, 0)
_TILE_32x64 = (1, 2, 2, 2, 2, 0)
_TILE_64x128 = (1, 4, 2, 4, 2, 0)
_TILE_128x128 = (2, 2, 2, 4, 4, 0)
_TILE_128x256 = (1, 8, 4, 8, 2, 0)
_TILE_16x256_U2 = (1, 8, 2, 1, 2, 0)
_TILE_128x128_U4 = (2, 4, 4, 4, 2, 0)

# Weights up to this size stay in L2 across M tiles, so the tile height stops being the throughput and
# the pick follows the output width and the grid instead.
_WEIGHT_L2_SMALL_BYTES = 8 << 20


def select_scaled_mm_config(
    M: int,
    N: int,
    K: int,
    a_dtype: torch.dtype = torch.float16,
    b_dtype: torch.dtype = torch.float8_e5m2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int, int]:
    """Static tile choice for one shape.

    Fitted on the shared grid in `bench/cells.py`. The tile height tracks the block count until M is large
    enough that the weight traffic binds: below 128 rows a 16-row tile is the throughput, 129-256 rows want
    64 columns x 128 rows, and above 512 rows the short 64x128 tile is the default, because the weight
    traffic it re-reads is what binds and a taller tile only helps once `N` is wide enough that the grid,
    not the traffic, would starve. The 1024-wide and 1281-1792-wide outputs are
    the exception, where a 16-row tile keeps enough blocks in flight to beat every taller one. At 512 rows
    the tile height is already bought (four M tiles), so the output width and the reduction length decide.
    The boundaries are measured, not derived: re-fit them with `python -m bench.benchmark_scaled_mm_hip
    --tiles` rather than reasoning about them.
    """
    del a_dtype, b_dtype, out_dtype

    if M <= 16:
        # A row or two: a 16-row tile is the only way to get enough blocks, and at that height the N panel has
        # to be narrow too (16x64 is 1.6-2.7x the 16x256 tile on every cell measured) unless the weight is so
        # wide that streaming it is the whole cost (`1 x 96768 x 2688`).
        return _TILE_16x256 if N >= 16384 else _TILE_16x64
    if M <= 128:
        # 1.2-2.4x the 64-wide tile: at these row counts the block count is the throughput, so the 64-row tile
        # buys nothing and the narrower one buys parallelism.
        return _TILE_32x64 if N >= 8192 else _TILE_16x64
    if M <= 256:
        # Past 128 rows the 64x128 tile is the pick (1.3-1.4x the 64-wide one), except over a long contraction
        # where the 32x64 tile's extra blocks still win, or a wide-enough N where the 128x256 tile has the
        # better block/weight-traffic balance.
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
        # The 1536-wide cells at up to 4608 rows: a 16-row tile is the only one that fills the machine
        # there. Past that the grid is already large and the tall tile's weight traffic wins.
        return _TILE_16x64
    if N <= 1280:
        return _TILE_64x128
    if N <= 2560 and K <= 2048 and M <= 4096:
        return _TILE_128x128_U4
    if N <= 4096 or N * K <= _WEIGHT_L2_SMALL_BYTES:
        return _TILE_64x128
    return _TILE_128x256


def _launch(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    tile: tuple[int, int, int, int, int, int],
) -> None:
    torch.ops.feather_ops.scaled_mm.default(a, b_prepacked, scale, bias, out, *tile)


@custom_op("feather_ops::scaled_mm_auto", mutates_args=("out",))
def _scaled_mm_auto(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """The heuristic behind an opaque boundary: `torch.compile` does not specialize on its branches."""
    tile = select_scaled_mm_config(a.shape[0], b_prepacked.shape[1], a.shape[1], a.dtype, b_prepacked.dtype, out.dtype)
    _launch(a, b_prepacked, scale, bias, out, tile)


def scaled_mm_hip(
    a: torch.Tensor,
    b_prepacked: torch.Tensor,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    tile: tuple[int, int, int, int, int, int] | None = None,
) -> torch.Tensor:
    """`(a @ b^T) * scale + bias` against the prepacked fp8 weight `b_prepacked`.

    `tile` defaults to the heuristic. It exists so a benchmark or a test can pin it.
    """
    out = torch.empty((a.shape[0], b_prepacked.shape[1]), device=a.device, dtype=out_dtype)
    if tile is None:
        _scaled_mm_auto(a, b_prepacked, scale, bias, out)
    else:
        _launch(a, b_prepacked, scale, bias, out, tile)
    return out


def prepack_b_for_scaled_mm(b: torch.Tensor) -> torch.Tensor:
    """`[K, N]` fp8 -> `[K_pad/16, N, 16]`, the layout the kernel indexes.

    `K` is zero-padded to a multiple of 128 (the widest K chunk a tile can ask for), which is what lets
    the kernel run a ragged K without a staging branch. `comfy_feather/quant.py::prepack_transpose` is
    the same permutation for a `[N, K]` weight and pads the same way.
    """
    k, n = b.shape
    k_pad = -(-k // 128) * 128
    if k_pad != k:
        padded = torch.zeros((k_pad, n), device=b.device, dtype=b.dtype)
        padded[:k] = b
        b = padded
    return b.view(k_pad // 16, 16, n).permute(0, 2, 1).contiguous()


def tile_shape(tile: tuple[int, int, int, int, int]) -> tuple[int, int, int]:
    """`(block_m, block_n, chunk_k)` of a tile."""
    return gemm_block_sizes(tile)
