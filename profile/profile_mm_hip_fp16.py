#!/usr/bin/env python3

import argparse

import torch

from feather_ops.mm_fp16 import prepack_b_for_mm_fp16


def main():
    # Disable compile workers because they can keep profilers alive.
    torch._inductor.config.compile_threads = 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("-N", type=int, default=8192, help="Matrix size (N x N)")
    parser.add_argument("--iters", type=int, default=10, help="Number of iterations to profile")
    parser.add_argument("--config", type=str, default="2,8,2,8,2", help="Tile to use: warps_m,warps_n,unroll_k,repeat_m,repeat_n")
    args = parser.parse_args()

    device = "cuda"
    m = n = k = args.N

    print(f"Allocating tensors (N={args.N})...")
    a = torch.randn((m, k), device=device, dtype=torch.float32).to(torch.float16)
    b = torch.randn((k, n), device=device, dtype=torch.float32).to(torch.float16)
    b_prepacked = prepack_b_for_mm_fp16(b)
    bias = None if args.no_bias else torch.randn(n, device=device, dtype=torch.float16)

    cfg = tuple(int(x.strip()) for x in args.config.split(","))
    assert len(cfg) == 5, "--config is warps_m,warps_n,unroll_k,repeat_m,repeat_n"
    out = torch.empty((m, n), device=device, dtype=torch.float16)

    def run_fn():
        torch.ops.feather_ops.mm_fp16.default(a, b_prepacked, bias, out, *cfg)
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
