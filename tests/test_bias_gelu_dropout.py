import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
torch.backends.cuda.matmul.allow_tf32 = False

import torch.nn.functional as F  # noqa: E402

import fused_kernels as fk  # noqa: E402

TOL = {torch.float32: dict(rtol=1e-5, atol=1e-5), torch.float16: dict(rtol=1e-2, atol=1e-2)}

SHAPES = [(1, 1), (3, 7), (33, 1000), (128, 1024), (2, 5, 64), (17, 4104)]
DTYPES = [torch.float32, torch.float16]


def make(shape, dtype, offset=0):
    n = torch.Size(shape).numel()
    # offset > 0 gives a contiguous tensor that is not 16-byte aligned, forcing the scalar path
    x = torch.randn(n + offset, device="cuda", dtype=dtype)[offset:].view(shape)
    b = torch.randn(shape[-1], device="cuda", dtype=dtype)
    return x, b


def ref(x, b):
    return F.gelu(x.float() + b.float(), approximate="tanh")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("offset", [0, 1])
def test_no_dropout_matches_reference(shape, dtype, offset):
    x, b = make(shape, dtype, offset)
    y = fk.bias_gelu_dropout(x, b, p=0.0)
    assert y.shape == x.shape and y.dtype == dtype
    torch.testing.assert_close(y.float(), ref(x, b), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [0.1, 0.5])
def test_dropout_values_and_rate(dtype, p):
    x, b = make((512, 1024), dtype)
    y = fk.bias_gelu_dropout(x, b, p=p, seed=123).float()
    full = ref(x, b) / (1 - p)
    kept = y != 0
    # every kept element is the scaled activation
    torch.testing.assert_close(y[kept], full[kept], **TOL[dtype])
    # drop rate within a few standard deviations of p (gelu itself is never exactly 0 for randn input)
    n = y.numel()
    sigma = (p * (1 - p) / n) ** 0.5
    assert abs((~kept).float().mean().item() - p) < 6 * sigma


@pytest.mark.parametrize("dtype", DTYPES)
def test_seed_reproducible(dtype):
    x, b = make((64, 1000), dtype)
    a1 = fk.bias_gelu_dropout(x, b, p=0.3, seed=7)
    a2 = fk.bias_gelu_dropout(x, b, p=0.3, seed=7)
    a3 = fk.bias_gelu_dropout(x, b, p=0.3, seed=8)
    assert torch.equal(a1, a2)
    assert not torch.equal(a1 != 0, a3 != 0)


def test_mask_same_for_vector_and_scalar_paths():
    x, b = make((64, 1024), torch.float32)
    xs, _ = make((64, 1024), torch.float32, offset=1)
    xs.copy_(x)
    m_vec = fk.bias_gelu_dropout(x, b, p=0.5, seed=1) != 0
    m_scalar = fk.bias_gelu_dropout(xs, b, p=0.5, seed=1) != 0
    assert torch.equal(m_vec, m_scalar)


def test_bad_p_rejected():
    x, b = make((4, 8), torch.float32)
    with pytest.raises(RuntimeError):
        fk.bias_gelu_dropout(x, b, p=1.0)
