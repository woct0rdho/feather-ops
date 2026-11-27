#!/usr/bin/env python3

import argparse

import torch

from feather_ops.scaled_mm import prepack_b_for_scaled_mm


def main():
    # Disable compile workers because they can keep profilers alive.
    torch._inductor.config.compile_threads = 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-scale", action="store_true")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("-N", type=int, default=8192, help="Matrix size (N x N)")
    parser.add_argument("--iters", type=int, default=10, help="Number of iterations to profile")
    parser.add_argument("--config", type=str, default="1,8,4,8,2,0", help="Tile: warps_m,warps_n,unroll_k,repeat_m,repeat_n,prefetch")
    args = parser.parse_args()

    device = "cuda"
    m = n = k = args.N

    print(f"Allocating tensors (N={args.N})...")
    a = torch.randn((m, k), device=device, dtype=torch.float32).to(torch.float16)
    b = torch.randn((k, n), device=device, dtype=torch.float32).to(torch.float8_e5m2)
    b_prepacked = prepack_b_for_scaled_mm(b)
    scale = None if args.no_scale else torch.tensor(2.34, device=device, dtype=torch.float32)
    bias = None if args.no_bias else torch.randn(n, device=device, dtype=torch.float16)

    values = [int(x.strip()) for x in args.config.split(",")]
    assert len(values) == 6, "--config is warps_m,warps_n,unroll_k,repeat_m,repeat_n,prefetch"
    cfg = (values[0], values[1], values[2], values[3], values[4], values[5])
    out = torch.empty((m, n), device=device, dtype=torch.float16)

    def run_fn():
        torch.ops.feather_ops.scaled_mm.default(a, b_prepacked, scale, bias, out, *cfg)
        return out

    print("Warming up...")
    for _ in range(3):
        _ = run_fn()
    torch.cuda.synchronize()

    print(f"Profiling {args.iters} iterations...")
    for _ in range(args.iters):
        _ = run_fn()
    torch.cuda.synchronize()
    print("Done")


if __name__ == "__main__":
    main()
