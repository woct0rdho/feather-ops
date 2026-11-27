import pytest
import torch

from feather_ops.mm_fp16 import mm_fp16_hip, prepack_b_for_mm_fp16, select_mm_fp16_config
from feather_ops.naive import scaled_mm_naive
from feather_ops.tiles import MM_FP16_TILES

RTOL = 0.01
ATOL = 1.0

# Model cells plus the tail shapes the kernel now owns: odd M, M smaller than a tile, and N/K that
# are 16-aligned but not tile-aligned.
SHAPES = [
    (1, 128, 128),
    (16, 96, 64),
    (17, 96, 64),
    (67, 272, 304),
    (128, 128, 128),
    (129, 512, 256),
    (256, 256, 256),
    (512, 1024, 5120),
    (4111, 512, 256),
    (4112, 1152, 1152),
    (4304, 4304, 1152),
    (5376, 512, 3072),
    (2048, 1024, 5120),
]

# One shape with a tail in every axis, cheap enough to sweep the whole tile list.
TAIL_SHAPE = (67, 272, 304)


def _tensor(shape, dtype, seed=0):
    torch.manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype)


def _check(a, b, bias, tile=None, out=None):
    b_prepacked = prepack_b_for_mm_fp16(b)
    out = mm_fp16_hip(a, b_prepacked, bias, torch.float16, tile=tile, out=out)
    ref = scaled_mm_naive(a, b, None, bias, torch.float16)
    diff = (out.float() - ref.float()).abs()
    rel = (diff.norm() / ref.float().norm().clamp(min=1e-6)).item()
    return rel, diff.max().item()


@pytest.mark.parametrize("shape", SHAPES)
def test_shapes(shape):
    M, N, K = shape
    a = _tensor((M, K), torch.float16)
    b = _tensor((K, N), torch.float16)
    bias = _tensor((N,), torch.float16)
    rel, max_abs = _check(a, b, bias)
    assert rel <= RTOL, f"rel={rel:.3g}"
    assert max_abs <= ATOL, f"max_abs={max_abs:.3g}"


@pytest.mark.parametrize("tile", MM_FP16_TILES)
def test_every_tile(tile):
    M, N, K = TAIL_SHAPE
    a = _tensor((M, K), torch.float16)
    b = _tensor((K, N), torch.float16)
    bias = _tensor((N,), torch.float16)
    rel, max_abs = _check(a, b, bias, tile=tile)
    assert rel <= RTOL, f"tile={tile} rel={rel:.3g}"
    assert max_abs <= ATOL, f"tile={tile} max_abs={max_abs:.3g}"


def test_bias_optional_and_output_preallocated():
    M, N, K = 96, 64, 128
    a = _tensor((M, K), torch.float16)
    b = _tensor((K, N), torch.float16)
    b_prepacked = prepack_b_for_mm_fp16(b)
    out = torch.empty((M, N), device="cuda", dtype=torch.float16)
    returned = mm_fp16_hip(a, b_prepacked, None, torch.float16, out=out)
    assert returned.data_ptr() == out.data_ptr()
    ref = scaled_mm_naive(a, b, None, None, torch.float16)
    diff = (out.float() - ref.float()).abs()
    rel = (diff.norm() / ref.float().norm().clamp(min=1e-6)).item()
    assert rel <= RTOL, f"rel={rel:.3g}"
    assert diff.max().item() <= ATOL


def test_heuristic_tiles_are_instantiated():
    for shape in SHAPES:
        tile = select_mm_fp16_config(*shape)
        assert tile in MM_FP16_TILES, f"{shape} -> {tile} is not instantiated"
