#!/usr/bin/env python3
"""Benchmark the 3x3 stride-1 conv2d kernel against the two torch paths.

`torch_im2col` and `torch_miopen` use `aten.convolution.out` with preallocated output and the same
bias. `hip <tile>` is this kernel with the weight prepacked once outside the timed region. The `rel`
column is the relative L2 error against a float64 `F.conv2d` of the same inputs.
"""

import argparse

import torch
import torch.nn.functional as F

from bench.protocol import Case, add_protocol_args, run_cases
from bench.tiles import add_tile_arg, parse_tiles
from feather_ops.conv2d import conv3x3_prefetch, prepack_conv2d_weight_3x3, select_conv3x3_config
from feather_ops.tiles import CONV_TILES, Tile5, conv_block_sizes

torch.set_grad_enabled(False)

# (C_out, K = 9 * C_in, N = H * W) for the 2D VAE 3x3 stride-1 shapes
DEFAULT_SHAPES = [
    (512, 4608, 65536),
    (384, 3456, 65536),
    (256, 2304, 65536),
    (192, 1728, 65536),
    (128, 1152, 65536),
    (96, 864, 65536),
    (1152, 10368, 16384),
    (288, 2592, 65536),
    (576, 5184, 65536),
    (144, 1296, 65536),
    (96, 864, 262144),
    (128, 1152, 262144),
    (384, 3456, 16384),
    (1152, 10368, 65536),
]


def build_case(
    c_out: int,
    k: int,
    n: int,
    dtype: torch.dtype,
    tiles: list[Tile5],
    variants: str,
) -> Case:
    c_in = k // 9
    side = round(n**0.5)
    h = w = side
    assert h * w == n, (h, w, n)
    x = torch.randn((1, c_in, h, w), device="cuda", dtype=torch.float32).to(dtype)
    weight = (torch.randn((c_out, c_in, 3, 3), device="cuda", dtype=torch.float32) * 0.05).to(dtype)
    bias = (torch.randn((c_out,), device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    packed = prepack_conv2d_weight_3x3(weight)
    out_torch = torch.empty((1, c_out, h, w), device="cuda", dtype=dtype)
    out_hip = torch.empty((1, c_out, h, w), device="cuda", dtype=dtype)

    def torch_conv(use_miopen: bool):
        def run() -> None:
            torch.backends.cudnn.enabled = use_miopen
            torch.ops.aten.convolution.out(x, weight, bias, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, out=out_torch)

        return run

    def hip(tile: Tile5, prefetch: bool | None = None):
        enabled = conv3x3_prefetch(tile, c_in) if prefetch is None else prefetch
        return lambda: torch.ops.feather_ops.conv2d_3x3.default(x, packed, bias, out_hip, *tile, enabled)

    providers = {"torch_im2col": torch_conv(False), "torch_miopen": torch_conv(True)}
    for tile in tiles:
        name = f"hip {conv_block_sizes(tile)}"
        providers[name] = hip(tile)
        if variants == "both":
            providers[f"{name} prefetch=off"] = hip(tile, False)
            providers[f"{name} prefetch=on"] = hip(tile, True)
    return Case(f"C_out={c_out} C_in={c_in} {h}x{w}", providers, scale=2.0 * c_in * c_out * 9 * h * w / 1e9)


def check(c_out: int, k: int, n: int, dtype: torch.dtype, tiles: list[Tile5], variants: str) -> None:
    """Print the relative L2 error of each requested hip tile against a float64 conv2d."""
    c_in = k // 9
    side = round(n**0.5)
    x = torch.randn((1, c_in, side, side), device="cuda", dtype=torch.float32).to(dtype)
    weight = (torch.randn((c_out, c_in, 3, 3), device="cuda", dtype=torch.float32) * 0.05).to(dtype)
    bias = (torch.randn((c_out,), device="cuda", dtype=torch.float32) * 0.1).to(dtype)
    ref = F.conv2d(x.double(), weight.double(), bias.double(), 1, 1)
    packed = prepack_conv2d_weight_3x3(weight)
    for tile in tiles:
        prefetches = [("", None)]
        if variants == "both":
            prefetches = [(" prefetch=off", False), (" prefetch=on", True)]
        for suffix, prefetch in prefetches:
            enabled = conv3x3_prefetch(tile, c_in) if prefetch is None else prefetch
            out = torch.empty((1, c_out, side, side), device="cuda", dtype=dtype)
            torch.ops.feather_ops.conv2d_3x3.default(x, packed, bias, out, *tile, enabled)
            rel = float((out.double() - ref).norm() / ref.norm())
            print(f"    hip {conv_block_sizes(tile)}{suffix:16s} rel={rel:.1e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--shapes", default="")
    parser.add_argument("--variants", choices=["auto", "both"], default="auto", help="'both' adds prefetch=off/on per tile")
    parser.add_argument("--check", action="store_true", help="also print the float64 relative error per shape")
    add_tile_arg(parser, "--tiles", "explicit tiles. No value means every tile")
    add_protocol_args(parser)
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    shapes = [(m, k, n) for m, k, n in (tuple(int(v) for v in token.split("x")) for token in args.shapes.split(","))] if args.shapes else DEFAULT_SHAPES
    explicit: list[Tile5] | None = parse_tiles(args.tiles, CONV_TILES) if args.tiles is not None else None

    cases = []
    case_tiles: list[list[Tile5]] = []
    for c_out, k, n in shapes:
        tiles = explicit
        if tiles is None:
            tile = select_conv3x3_config(c_out, round(n**0.5))
            assert tile is not None, f"C_out={c_out} W={round(n**0.5)} has no tile"
            tiles = [tile]
        case_tiles.append(tiles)
        cases.append(build_case(c_out, k, n, dtype, tiles, args.variants))
    if args.check:
        for case, (c_out, k, n), tiles in zip(cases, shapes, case_tiles):
            print(f"== {case.label}")
            check(c_out, k, n, dtype, tiles, args.variants)
    records = run_cases(
        cases,
        unit="TFLOPS",
        control="torch_im2col",
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )
    torch.backends.cudnn.enabled = False

    # Totals over the cell table: the sum of the per-case times, which is what a VAE decode pays.
    totals = {"torch_im2col": 0.0, "torch_miopen": 0.0, "hip (best tile)": 0.0}
    for record in records:
        for name, provider in record["providers"].items():
            if name in ("torch_im2col", "torch_miopen"):
                totals[name] += provider["median_ms"]
        hip = [provider["median_ms"] for name, provider in record["providers"].items() if name.startswith("hip")]
        if hip:
            totals["hip (best tile)"] += min(hip)
    gflop = sum(case.scale for case in cases)
    print(f"\nsum over {len(cases)} shapes:")
    for name, ms in sorted(totals.items(), key=lambda item: item[1]):
        print(f"  {name:22s} {ms:.3f} ms  {gflop / ms:.3f} TFLOPS")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
