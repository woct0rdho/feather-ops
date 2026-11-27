#!/usr/bin/env python3
"""Kernel-only benchmark of `feather_ops.int8_scaled_mm` over the shared grid.

Every cell is (M, N_w, K_w) where N_w/K_w are the weight's output/input axes. The forward contracts K_w
(out = N_w) and the backward contracts N_w (out = K_w), so one cell covers both directions of the same
weight. `int8_fwd` and `int8_bwd` use the static heuristic. `--tiles` adds explicit schedules. The
`bf16` row is a dequantized control with a preallocated output. The forward also uses a bias.
"""

import argparse
from collections.abc import Sequence

import torch

from bench.protocol import Case, add_protocol_args, run_cases
from bench.providers import add_int8_providers, add_mm_control
from bench.shapes import add_shape_args, resolve_shapes
from bench.tiles import add_tile_arg, parse_tiles
from feather_ops.tiles import INT8_TILES, Tile5

DEV = "cuda"
DTYPE = torch.bfloat16


def build_case(
    group: str,
    M: int,
    N_w: int,
    K_w: int,
    transposed_b: bool,
    tiles: Sequence[Tile5],
    bf16: bool,
) -> Case:
    direction = "bwd" if transposed_b else "fwd"
    contraction, n_out = (N_w, K_w) if transposed_b else (K_w, N_w)
    gen = torch.Generator(device=DEV).manual_seed(0)
    wq = torch.randint(-127, 128, (N_w, K_w), device=DEV, dtype=torch.int8, generator=gen)
    a = torch.randint(-127, 128, (M, contraction), device=DEV, dtype=torch.int8, generator=gen)
    a_scale = torch.rand(M, device=DEV, dtype=torch.float32, generator=gen) * 0.02 + 1e-4
    b_scale = None if transposed_b else torch.rand(n_out, device=DEV, dtype=torch.float32, generator=gen) * 0.02 + 1e-4
    bias = None if transposed_b else torch.randn(n_out, device=DEV, dtype=DTYPE)

    providers = {}
    add_int8_providers(
        providers,
        f"int8_{direction}",
        a,
        wq,
        a_scale,
        b_scale,
        bias,
        DTYPE,
        transposed_b,
        tiles,
    )
    if bf16:
        weight = wq.to(DTYPE)
        if b_scale is not None:
            weight = weight * b_scale.to(DTYPE)[:, None]
        activation = a.to(DTYPE) * a_scale.to(DTYPE)[:, None]
        add_mm_control(
            providers,
            "bf16",
            activation,
            weight,
            bias,
            torch.empty((M, n_out), device=DEV, dtype=DTYPE),
            transpose_b=not transposed_b,
        )

    return Case(f"{group} {direction} {M}x{n_out}x{contraction}", providers, scale=2 * M * n_out * contraction / 1e9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", choices=["fwd", "bwd", "both"], default="fwd")
    parser.add_argument("--no-bf16", action="store_true", help="do not time the bf16 control")
    add_shape_args(parser)
    add_tile_arg(parser, "--tiles", "explicit int8 schedules. No value means all")
    add_protocol_args(parser)
    args = parser.parse_args()

    tiles = parse_tiles(args.tiles, INT8_TILES)
    directions = {"fwd": [False], "bwd": [True], "both": [False, True]}[args.dir]
    cases = [build_case(label, M, N_w, K_w, transposed_b, tiles, not args.no_bf16) for transposed_b in directions for label, M, N_w, K_w in resolve_shapes(args)]
    run_cases(
        cases,
        unit="TFLOPS",
        control="bf16" if not args.no_bf16 else None,
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
