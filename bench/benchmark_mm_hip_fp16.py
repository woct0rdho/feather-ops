#!/usr/bin/env python3
"""Kernel-only benchmark of the pure-fp16 and fp16-fp8 matmuls on the shared grid.

Both kernels consume prepacked weights. The prepack and the output allocation happen before the timed
providers, so the TFLOPS columns are kernel time only. `fp16` and `fp8` are the public kernels with
their static heuristics. The `torch_mm_*` rows are controls with the same bias and preallocated output.
`--tiles` and `--fp8-tiles` add explicit tile providers.
"""

import argparse
from collections.abc import Sequence

import torch

from bench.protocol import Case, add_protocol_args, run_cases
from bench.providers import add_fp8_providers, add_fp16_providers, add_mm_control
from bench.shapes import add_shape_args, resolve_shapes
from bench.tiles import add_tile_arg, parse_tiles
from feather_ops.tiles import MM_FP16_TILES, SCALED_MM_TILES, Tile5, Tile6


def build_case(
    family: str,
    M: int,
    N: int,
    K: int,
    fp16_tiles: Sequence[Tile5],
    fp8_tiles: Sequence[Tile6],
) -> Case:
    a = torch.randn((M, K), device="cuda", dtype=torch.float32).to(torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32).to(torch.float16)
    bias = torch.randn(N, device="cuda", dtype=torch.float16)
    scale = torch.tensor(2.34, device="cuda", dtype=torch.float32)

    providers = {}
    add_mm_control(providers, "torch_mm_fp16", a, b.t().contiguous(), bias, torch.empty((M, N), device="cuda", dtype=torch.float16))
    b8 = b.to(torch.float8_e5m2)
    weight8 = (b8.t().contiguous().to(torch.float16).float() * scale).to(torch.float16)
    add_mm_control(providers, "torch_mm_fp8", a, weight8, bias, torch.empty((M, N), device="cuda", dtype=torch.float16))
    add_fp16_providers(providers, a, b, bias, fp16_tiles)
    add_fp8_providers(providers, a, b, scale, bias, torch.float16, fp8_tiles)

    return Case(f"{family} {M}x{N}x{K}", providers, scale=2.0 * M * N * K / 1e9)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_shape_args(parser)
    add_tile_arg(parser, "--tiles", "explicit fp16 tiles. No value means all")
    add_tile_arg(parser, "--fp8-tiles", "explicit fp8 control tiles. No value means all")
    add_protocol_args(parser)
    args = parser.parse_args()

    fp16_tiles = parse_tiles(args.tiles, MM_FP16_TILES)
    fp8_tiles = parse_tiles(args.fp8_tiles, SCALED_MM_TILES)
    cases = [build_case(label, m, n, k, fp16_tiles, fp8_tiles) for label, m, n, k in resolve_shapes(args)]
    run_cases(
        cases,
        unit="TFLOPS",
        control="torch_mm_fp16",
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
