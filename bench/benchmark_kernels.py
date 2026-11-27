#!/usr/bin/env python3
"""Compare the kernels this repo ships on the shared grid.

One cell per row, every requested backend interleaved inside it, so the columns are paired. Providers
use a bias where the native operator supports it and a preallocated output. `bf16` is a shape-only
`torch.mm` control: the backends do different arithmetic, so compare throughput per backend, not
numerical equivalence.
"""

import argparse

import torch

from bench.protocol import Case, add_protocol_args, run_cases
from bench.providers import add_fp8_providers, add_fp16_providers, add_int8_providers, add_mm_control
from bench.shapes import add_shape_args, resolve_shapes

DEV = "cuda"
DTYPE = torch.bfloat16

BACKENDS = {
    "fp16": "feather_ops.mm_fp16_hip, fp16 activations against an fp16 weight",
    "fp8": "feather_ops.scaled_mm_hip, bf16 activations against an fp8e5m2 weight",
    "int8_fwd": "feather_ops.int8_scaled_mm forward: int8 x int8, output N_w",
    "int8_bwd": "feather_ops.int8_scaled_mm backward: int8 x int8, output K_w",
    "bf16": "torch.mm on a bf16 weight",
}


def build_case(group: str, M: int, N_w: int, K_w: int, backends: set[str]) -> Case:
    gen = torch.Generator(device=DEV).manual_seed(0)
    providers = {}
    b16 = torch.randn((K_w, N_w), device=DEV, dtype=torch.float16)
    a16 = torch.randn((M, K_w), device=DEV, dtype=torch.float16)

    if "fp16" in backends:
        add_fp16_providers(providers, a16, b16, torch.randn(N_w, device=DEV, dtype=torch.float16), [])

    if "fp8" in backends:
        add_fp8_providers(
            providers,
            a16.to(DTYPE),
            b16,
            torch.tensor(2.34, device=DEV, dtype=torch.float32),
            torch.randn(N_w, device=DEV, dtype=DTYPE),
            DTYPE,
            [],
        )

    if "int8_fwd" in backends or "int8_bwd" in backends:
        wq = torch.randint(-127, 128, (N_w, K_w), device=DEV, dtype=torch.int8, generator=gen)
        for name, transposed_b in (("int8_fwd", False), ("int8_bwd", True)):
            if name not in backends:
                continue
            contraction, n_out = (N_w, K_w) if transposed_b else (K_w, N_w)
            a8 = torch.randint(-127, 128, (M, contraction), device=DEV, dtype=torch.int8, generator=gen)
            a_scale = torch.rand(M, device=DEV, dtype=torch.float32, generator=gen) * 0.02 + 1e-4
            b_scale = None if transposed_b else torch.rand(n_out, device=DEV, dtype=torch.float32, generator=gen) * 0.02 + 1e-4
            add_int8_providers(
                providers,
                name,
                a8,
                wq,
                a_scale,
                b_scale,
                None if transposed_b else torch.randn(n_out, device=DEV, dtype=DTYPE),
                DTYPE,
                transposed_b,
                [],
            )

    if "bf16" in backends:
        add_mm_control(
            providers,
            "bf16",
            a16.to(DTYPE),
            torch.randn((N_w, K_w), device=DEV, dtype=DTYPE),
            torch.randn(N_w, device=DEV, dtype=DTYPE),
            torch.empty((M, N_w), device=DEV, dtype=DTYPE),
        )

    return Case(f"{group} {M}x{N_w}x{K_w}", providers, scale=2.0 * M * N_w * K_w / 1e9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", default=",".join(BACKENDS), help=f"comma separated: {', '.join(BACKENDS)}")
    add_shape_args(parser)
    add_protocol_args(parser)
    args = parser.parse_args()

    wanted = {value.strip() for value in args.backends.split(",") if value}
    unknown = wanted - set(BACKENDS)
    assert not unknown, f"unknown backend(s) {sorted(unknown)}. Known: {sorted(BACKENDS)}"

    cases = [build_case(label, m, n, k, wanted) for label, m, n, k in resolve_shapes(args)]
    run_cases(
        cases,
        unit="TFLOPS",
        control="bf16" if "bf16" in wanted else None,
        warmup=args.warmup,
        rounds=args.rounds,
        target_ms=args.target_ms,
        cold=args.cold,
        json_path=args.json_path,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
