import pytest
import torch

from feather_ops.int8_convrot import int8_scaled_mm, prepack_int8_weight

SHAPES = [(4112, 1152, 1152), (512, 1024, 5120), (67, 272, 304)]


def _inputs(M, N, K):
    torch.manual_seed(0)
    packed = prepack_int8_weight(torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8))
    a = torch.randint(-127, 128, (M, K), device="cuda", dtype=torch.int8)
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02
    w_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02
    return a, packed, a_scale, w_scale


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_compile_matches_eager(dynamic, shape):
    M, N, K = shape
    a, packed, a_scale, w_scale = _inputs(M, N, K)

    def run(a, a_scale):
        return int8_scaled_mm(a, packed, a_scale, w_scale, None, torch.bfloat16, False)

    eager = run(a, a_scale)
    compiled = torch.compile(run, fullgraph=True, dynamic=dynamic)(a, a_scale)
    assert torch.equal(compiled, eager)
