import pytest
import torch

from feather_ops.mm_fp16 import mm_fp16_hip, prepack_b_for_mm_fp16
from feather_ops.naive import scaled_mm_naive

SHAPES = [(4112, 1152, 1152), (512, 1024, 5120), (67, 272, 304)]


def _inputs(M, N, K):
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float32).to(torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32).to(torch.float16)
    bias = torch.randn(N, device="cuda", dtype=torch.float16)
    return a, prepack_b_for_mm_fp16(b), b, bias


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_compile_matches_eager(dynamic, shape):
    M, N, K = shape
    a, b_prepacked, b, bias = _inputs(M, N, K)

    def run(a, b_prepacked, bias):
        return mm_fp16_hip(a, b_prepacked, bias, torch.float16)

    eager = run(a, b_prepacked, bias)
    compiled = torch.compile(run, fullgraph=True, dynamic=dynamic)(a, b_prepacked, bias)
    ref = scaled_mm_naive(a, b, None, bias, torch.float16)
    assert torch.allclose(compiled, eager, atol=1e-2, rtol=1e-2)
    rel = ((compiled.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel <= 0.01, f"rel={rel:.3g}"
