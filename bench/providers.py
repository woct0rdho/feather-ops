"""Low-level provider builders shared by the matmul benchmarks."""

from collections.abc import Sequence

import torch

from feather_ops.int8_convrot import prepack_int8_weight, select_mm_int8_config
from feather_ops.mm_fp16 import prepack_b_for_mm_fp16, select_mm_fp16_config
from feather_ops.scaled_mm import prepack_b_for_scaled_mm, select_mm_fp8_config
from feather_ops.tiles import Tile5, Tile6


def add_mm_control(
    providers: dict,
    name: str,
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    transpose_b: bool = True,
) -> None:
    rhs = weight.t() if transpose_b else weight

    def run() -> None:
        if bias is None:
            torch.mm(a, rhs, out=out)
        else:
            torch.addmm(bias, a, rhs, out=out)

    providers[name] = run


def add_fp16_providers(
    providers: dict,
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    tiles: Sequence[Tile5],
) -> None:
    b_prepacked = prepack_b_for_mm_fp16(b)
    out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float16)
    picked = select_mm_fp16_config(a.shape[0], b.shape[1], a.shape[1])
    providers["fp16"] = lambda: torch.ops.feather_ops.mm_fp16.default(a, b_prepacked, bias, out, *picked)
    for tile in tiles:
        providers[f"fp16 {tile}"] = lambda tile=tile: torch.ops.feather_ops.mm_fp16.default(a, b_prepacked, bias, out, *tile)


def add_fp8_providers(
    providers: dict,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    tiles: Sequence[Tile6],
) -> None:
    if b.dtype not in (torch.float8_e5m2, torch.float8_e4m3fn):
        b = b.to(torch.float8_e5m2)
    b_prepacked = prepack_b_for_scaled_mm(b)
    out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=out_dtype)
    picked = select_mm_fp8_config(a.shape[0], b.shape[1], a.shape[1])
    providers["fp8"] = lambda: torch.ops.feather_ops.scaled_mm.default(a, b_prepacked, scale, bias, out, *picked)
    for tile in tiles:
        providers[f"fp8 {tile}"] = lambda tile=tile: torch.ops.feather_ops.scaled_mm.default(a, b_prepacked, scale, bias, out, *tile)


def add_int8_providers(
    providers: dict,
    name: str,
    a: torch.Tensor,
    weight: torch.Tensor,
    a_scale: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    transposed_b: bool,
    tiles: Sequence[Tile5],
) -> None:
    packed = prepack_int8_weight(weight)
    contraction = a.shape[1]
    n_out = packed.numel() // contraction
    weight_out, weight_in = (contraction, n_out) if transposed_b else (n_out, contraction)
    out = torch.empty((a.shape[0], n_out), device=a.device, dtype=out_dtype)
    picked = select_mm_int8_config(a.shape[0], weight_out, weight_in, transposed_b)
    providers[name] = lambda: torch.ops.feather_ops.int8_scaled_mm.default(a, packed, a_scale, weight_scale, bias, out, transposed_b, *picked)
    for tile in tiles:
        providers[f"{name} {tile}"] = lambda tile=tile: torch.ops.feather_ops.int8_scaled_mm.default(a, packed, a_scale, weight_scale, bias, out, transposed_b, *tile)
