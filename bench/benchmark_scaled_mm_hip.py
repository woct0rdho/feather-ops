#!/usr/bin/env python3
"""Kernel-only benchmark of the fp16/bf16 x fp8 prepacked matmul on the shared grid.

`torch_mm_bf16` is `torch.mm` on an already-dequantized bf16 weight with the same bias, i.e. the
optimistic control. `fp8` is the public kernel with its static heuristic. `--tiles` adds explicit
tile providers alongside the heuristic.
"""

import argparse
from collections.abc import Sequence

import torch

from bench.protocol import Case, add_protocol_args, run_cases
from bench.providers import add_fp8_providers, add_mm_control
from bench.shapes import add_shape_args, resolve_shapes
from bench.tiles import add_tile_arg, parse_tiles
from feather_ops.tiles import SCALED_MM_TILES, Tile6


def build_case(family: str, M: int, N: int, K: int, tiles: Sequence[Tile6]) -> Case:
    a = torch.randn((M, K), device="cuda", dtype=torch.float32).to(torch.bfloat16)
    b_kn = torch.randn((K, N), device="cuda", dtype=torch.float32).to(torch.float8_e5m2)
    scale = torch.tensor(2.34, device="cuda", dtype=torch.float32)
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    weight = (b_kn.t().contiguous().to(torch.bfloat16).float() * scale).to(torch.bfloat16)

    providers = {}
    add_mm_control(providers, "torch_mm_bf16", a, weight, bias, torch.empty((M, N), device="cuda", dtype=torch.bfloat16))
    add_fp8_providers(providers, a, b_kn, scale, bias, torch.bfloat16, tiles)
    return Case(f"{family} {M}x{N}x{K}", providers, scale=2.0 * M * N * K / 1e9)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_shape_args(parser)
    add_tile_arg(parser, "--tiles", "explicit fp8 tiles. No value means all")
    add_protocol_args(parser)
    args = parser.parse_args()

    tiles = parse_tiles(args.tiles, SCALED_MM_TILES)
    cases = [build_case(label, m, n, k, tiles) for label, m, n, k in resolve_shapes(args)]
    run_cases(
        cases,
        unit="TFLOPS",
        control="torch_mm_bf16",
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
