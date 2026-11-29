import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
torch.backends.cuda.matmul.allow_tf32 = False

import fused_kernels as fk  # noqa: E402

TOL = {torch.float32: dict(rtol=1e-5, atol=1e-5), torch.float16: dict(rtol=1e-2, atol=1e-2)}

SHAPES = [(1, 1), (7, 33), (64, 1000), (5, 4097), (3, 2, 129), (1000, 31), (2, 32768)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_softmax_matches_reference(shape, dtype, scale):
    x = (torch.randn(shape, device="cuda") * scale).to(dtype)  # scale=30 checks the max-subtract
    y = fk.softmax(x)
    assert y.shape == x.shape and y.dtype == dtype
    torch.testing.assert_close(y.float(), torch.softmax(x.float(), dim=-1), **TOL[dtype])
    assert torch.isfinite(y).all()


def test_softmax_masked_entries():
    x = torch.randn(16, 100, device="cuda")
    x[:, 50:] = float("-inf")
    torch.testing.assert_close(fk.softmax(x), torch.softmax(x, dim=-1))
