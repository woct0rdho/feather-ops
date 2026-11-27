"""The kernel instantiations and the tile vocabulary the heuristics choose from.

This file is the single source of truth: `tools/gen_tiles.py` compiles these lists into
`csrc/feather_tiles.h`, which is what the `.cu` files use to instantiate and dispatch, so a tile that the
heuristics can return is always an instantiated kernel. Adding a tile is one line here plus a rebuild.
It must not import torch, because `setup.py` reads it before the extension exists.

Tile formats, all `(block_warps_m, block_warps_n, ...)`, i.e. `block_m = 16 * warps_m * repeat_m`:
- `SCALED_MM_TILES`: `(warps_m, warps_n, unroll_k, repeat_m, repeat_n, prefetch)`, with
  `chunk_k = 16 * unroll_k`. Shipped rows use `prefetch = 0`.
- `INT8_TILES`: `(warps_m, warps_n, unroll_k, repeat_m, repeat_n)`. The int8 kernel always double-buffers.
- `MM_FP16_TILES`: `(warps_m, warps_n, unroll_k, repeat_m, repeat_n)`. The fp16 kernel selects its A-WSGR
  and B-prefetch booleans from `M, N, K`, so they are not part of the tile row.
- `CONV_TILES`: `(warps_m, warps_n, repeat_m, repeat_n, rows)`, where `rows` is how many output rows one
  block computes. The conv kernel has no `unroll_k`: its k loop is the nine taps.
"""

Tile5 = tuple[int, int, int, int, int]
Tile6 = tuple[int, int, int, int, int, int]

CONV_TILES: list[Tile5] = [
    (4, 4, 2, 4, 1),
    (4, 4, 2, 3, 1),
    (4, 4, 2, 2, 1),
    (4, 2, 2, 3, 1),
    (8, 2, 1, 2, 1),
    (8, 1, 1, 2, 1),
    (3, 8, 2, 2, 1),
    (3, 4, 2, 3, 1),
    (3, 4, 2, 2, 1),
    (3, 3, 2, 2, 1),
    (3, 2, 2, 2, 1),
    (3, 1, 2, 2, 1),
    (2, 8, 2, 2, 1),
    (2, 4, 2, 3, 1),
    (2, 4, 2, 2, 1),
    (2, 2, 2, 3, 1),
    (2, 2, 2, 2, 1),
    (4, 1, 1, 2, 1),
    (1, 8, 3, 2, 1),
    (1, 4, 3, 3, 1),
    (1, 4, 3, 2, 1),
    (1, 2, 3, 3, 1),
    (1, 2, 3, 2, 1),
    (1, 1, 3, 2, 1),
    (2, 8, 1, 2, 1),
    (2, 4, 1, 3, 1),
    (2, 4, 1, 2, 1),
    (2, 3, 1, 2, 1),
    (2, 2, 1, 2, 1),
    (2, 1, 1, 2, 1),
    (1, 8, 1, 2, 1),
    (1, 4, 1, 3, 1),
    (1, 4, 1, 2, 1),
    (1, 3, 1, 2, 1),
    (1, 2, 1, 2, 1),
    (1, 1, 1, 2, 1),
    (4, 4, 2, 2, 2),
    (2, 8, 2, 2, 2),
]

INT8_TILES: list[Tile5] = [
    (1, 1, 2, 1, 2),
    (1, 2, 2, 1, 2),
    (1, 4, 2, 1, 2),
    (1, 8, 2, 1, 2),
    (1, 1, 4, 1, 2),
    (1, 2, 4, 1, 2),
    (1, 4, 4, 1, 2),
    (1, 8, 4, 1, 2),
    (1, 2, 2, 2, 2),
    (1, 4, 2, 2, 2),
    (2, 2, 2, 2, 2),
    (2, 4, 2, 2, 2),
    (1, 4, 2, 4, 2),
    (1, 8, 2, 4, 2),
    (2, 2, 2, 4, 4),
    (2, 4, 2, 4, 4),
    (4, 2, 2, 4, 4),
    (2, 4, 4, 4, 4),
    (2, 2, 4, 4, 2),
    (2, 4, 2, 4, 2),
    (2, 8, 2, 4, 2),
    (4, 4, 2, 4, 4),
]

SCALED_MM_TILES: list[Tile6] = [
    (1, 1, 2, 1, 2, 0),
    (1, 1, 4, 1, 2, 0),
    (1, 2, 2, 1, 2, 0),
    (1, 2, 4, 1, 2, 0),
    (1, 4, 2, 1, 2, 0),
    (1, 4, 4, 1, 2, 0),
    (1, 8, 2, 1, 2, 0),
    (1, 8, 4, 1, 2, 0),
    (1, 1, 2, 2, 2, 0),
    (1, 1, 4, 2, 2, 0),
    (1, 1, 2, 4, 4, 0),
    (1, 1, 4, 4, 4, 0),
    (1, 2, 2, 2, 2, 0),
    (1, 2, 4, 2, 2, 0),
    (2, 1, 2, 2, 2, 0),
    (2, 2, 2, 2, 2, 0),
    (2, 1, 4, 2, 2, 0),
    (1, 4, 2, 4, 2, 0),
    (1, 4, 4, 4, 2, 0),
    (1, 8, 2, 8, 2, 0),
    (1, 8, 4, 8, 2, 0),
    (2, 2, 2, 4, 4, 0),
    (2, 2, 4, 4, 4, 0),
    (2, 4, 2, 4, 2, 0),
    (2, 4, 4, 4, 2, 0),
    (2, 4, 2, 4, 4, 0),
    (2, 4, 4, 4, 4, 0),
    (4, 2, 2, 2, 4, 0),
    (4, 2, 4, 2, 4, 0),
    (4, 4, 2, 4, 2, 0),
    (4, 4, 2, 4, 4, 0),
]

# Pure fp16 geometry: (warps_m, warps_n, unroll_k, repeat_m, repeat_n). The scheduling booleans
# (`A-WSGR`, `B-prefetch`) are chosen in `hip_kernel_fp16.cu`.
MM_FP16_TILES: list[Tile5] = [
    (1, 1, 2, 1, 1),  # 16x16
    (2, 1, 2, 1, 1),  # 32x16
    (1, 2, 2, 2, 2),  # 32x64
    (1, 4, 2, 2, 2),  # 32x128
    (2, 2, 2, 2, 2),  # 64x64
    (2, 4, 2, 4, 1),  # 128x64
    (2, 4, 2, 4, 2),  # 128x128
    (4, 2, 2, 2, 4),  # 128x128, 8 warps
    (2, 4, 2, 4, 3),  # 128x192
    (2, 4, 2, 8, 2),  # 256x128
    (2, 4, 4, 8, 2),  # 256x128 u4
    (1, 4, 4, 4, 2),  # 64x128 u4
    (1, 8, 2, 1, 2),  # 16x256
    (1, 8, 2, 8, 2),  # 128x256
    (2, 8, 2, 8, 2),  # 256x256
]


def gemm_block_sizes(tile: tuple[int, ...]) -> tuple[int, int, int]:
    """`(block_m, block_n, chunk_k)` of a `SCALED_MM_TILES` / `MM_FP16_TILES` / `INT8_TILES` entry."""
    warps_m, warps_n, unroll_k, repeat_m, repeat_n = tile[:5]
    return 16 * warps_m * repeat_m, 16 * warps_n * repeat_n, 16 * unroll_k


def conv_block_sizes(tile: tuple[int, ...]) -> tuple[int, int, int]:
    """`(block_m, block_n, rows)` of a `CONV_TILES` entry."""
    warps_m, warps_n, repeat_m, repeat_n, rows = tile
    return 16 * warps_m * repeat_m, 16 * warps_n * repeat_n, rows


# Above this size the direct kernel is preferred to MIOpen's fp16 Winograd on shapes the kernel tiles.
MIOPEN_FP16_MAX_INPUT_ELEMS = 1 << 28
# Shapes with no kernel tile use im2col in torch. Delegate them to MIOpen instead. bf16 has no Winograd,
# but its implicit-GEMM path also degrades on very large inputs.
MIOPEN_BF16_FALLBACK_MAX_INPUT_ELEMS = 1 << 30
CONV_PREFETCH_MIN_C_IN = 128
