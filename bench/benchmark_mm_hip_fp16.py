#!/usr/bin/env python3
"""Kernel-only benchmark of the pure-fp16 and fp16-fp8 matmuls on the shared grid in `bench/cells.py`.

Both kernels consume prepacked weights. The prepack and the output allocation happen before the timed
providers, so the TFLOPS columns are kernel time only. `fp16` is the public fp16 entry point with its
static heuristic, `fp8` is the fp8 kernel with its static heuristic, and `torch_mm` is `torch.mm` on the
already-transposed fp16 weight. `--tiles` and `--fp8-tiles` add explicit tile providers so a sweep can
find the best tile on the same cell.

Usage:
    python -m bench.benchmark_mm_hip_fp16
    python -m bench.benchmark_mm_hip_fp16 --groups ladder-wide,krea2
    python -m bench.benchmark_mm_hip_fp16 --tiles                 # all fp16 tiles
    python -m bench.benchmark_mm_hip_fp16 --tiles 1,8,2,8,2       # one fp16 tile
    python -m bench.benchmark_mm_hip_fp16 --fp8-tiles             # all fp8 tiles as control candidates
    python -m bench.benchmark_mm_hip_fp16 --square                # N^3 regression guard
    python -m bench.benchmark_mm_hip_fp16 --cells "4112,6144,6144;512,2048,2048"
"""

import argparse

import torch

from bench.cells import cells
from bench.protocol import Case, add_protocol_args, run_cases
from feather_ops.mm_fp16 import prepack_b_for_mm_fp16, select_mm_fp16_config
from feather_ops.scaled_mm import prepack_b_for_scaled_mm, select_scaled_mm_config
from feather_ops.tiles import MM_FP16_TILES, SCALED_MM_TILES


def parse_fp16_tiles(text: str) -> list[tuple[int, int, int, int, int]]:
    if text == "":
        return list(MM_FP16_TILES)
    tiles = []
    for chunk in text.split(";"):
        values = [int(v) for v in chunk.split(",")]
        assert len(values) == 5, f"an fp16 tile is five ints, got {chunk!r}"
        tile = tuple(values)
        assert tile in MM_FP16_TILES, f"not instantiated: {tile}"
        tiles.append(tile)
    return tiles


def parse_fp8_tiles(text: str) -> list[tuple[int, int, int, int, int, int]]:
    if text == "":
        return list(SCALED_MM_TILES)
    tiles = []
    for chunk in text.split(";"):
        values = [int(v) for v in chunk.split(",")]
        assert len(values) == 6, f"an fp8 tile is six ints, got {chunk!r}"
        tile = tuple(values)
        assert tile in SCALED_MM_TILES, f"not instantiated: {tile}"
        tiles.append(tile)
    return tiles


def build_case(family: str, M: int, N: int, K: int, fp16_tiles, fp8_tiles) -> Case:
    a = torch.randn((M, K), device="cuda", dtype=torch.float32).to(torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32).to(torch.float16)
    bias = torch.randn(N, device="cuda", dtype=torch.float16)
    scale = torch.tensor(2.34, device="cuda", dtype=torch.float32)

    b16 = prepack_b_for_mm_fp16(b)
    b8 = prepack_b_for_scaled_mm(b.to(torch.float8_e5m2))
    out16 = torch.empty((M, N), device="cuda", dtype=torch.float16)
    out8 = torch.empty((M, N), device="cuda", dtype=torch.float16)
    weight = b.t().contiguous()

    providers = {
        "torch_mm": lambda: torch.mm(a, weight.t()),
        "fp16": lambda: torch.ops.feather_ops.mm_fp16.default(a, b16, bias, out16, *select_mm_fp16_config(M, N, K)),
        "fp8": lambda: torch.ops.feather_ops.scaled_mm.default(
            a, b8, scale, bias, out8, *select_scaled_mm_config(M, N, K, torch.float16, torch.float8_e5m2, torch.float16)
        ),
    }
    for tile in fp16_tiles:
        providers[f"fp16 {tile}"] = lambda tile=tile: torch.ops.feather_ops.mm_fp16.default(a, b16, bias, out16, *tile)
    for tile in fp8_tiles:
        providers[f"fp8 {tile}"] = lambda tile=tile: torch.ops.feather_ops.scaled_mm.default(
            a, b8, scale, bias, out8, *tile
        )

    gflop = 2.0 * M * N * K / 1e9
    return Case(f"{family} {M}x{N}x{K}", providers, scale=gflop)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default=None, help="M,N,K;M,N,K override")
    parser.add_argument("--groups", default="", help="comma separated grid groups (bench/cells.py)")
    parser.add_argument("--tiles", nargs="?", const="", default=None, help="add explicit fp16 tiles. Nothing means all")
    parser.add_argument("--fp8-tiles", nargs="?", const="", default=None, help="add explicit fp8 control tiles. Nothing means all")
    parser.add_argument("--square", action="store_true", help="run the N^3 sweep instead of the real cells")
    add_protocol_args(parser)
    args = parser.parse_args()

    fp16_tiles = parse_fp16_tiles(args.tiles) if args.tiles is not None else []
    fp8_tiles = parse_fp8_tiles(args.fp8_tiles) if args.fp8_tiles is not None else []

    shapes: list[tuple[int, int, int]] = []
    labels: list[str] = []
    if args.square:
        shapes = [(n, n, n) for n in (512, 1024, 2048, 4096, 8192)]
        labels = ["square"] * len(shapes)
    elif args.cells:
        for chunk in args.cells.split(";"):
            m, n, k = (int(v) for v in chunk.split(","))
            shapes.append((m, n, k))
            labels.append("custom")
    else:
        wanted = {value.strip() for value in args.groups.split(",") if value} or None
        for group, m, n, k in cells(wanted):
            shapes.append((m, n, k))
            labels.append(group)

    cases = [build_case(label, m, n, k, fp16_tiles, fp8_tiles) for label, (m, n, k) in zip(labels, shapes)]
    run_cases(
        cases,
        unit="TFLOPS",
        control="torch_mm",
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
