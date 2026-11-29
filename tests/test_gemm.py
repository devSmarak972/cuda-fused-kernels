import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
torch.backends.cuda.matmul.allow_tf32 = False

import fused_kernels as fk  # noqa: E402


SHAPES = [(1, 1, 1), (5, 4, 3), (17, 33, 9), (64, 64, 64), (127, 129, 65), (256, 512, 128), (100, 256, 1000)]
TOL = {torch.float32: dict(rtol=1e-4, atol=1e-4), torch.float16: dict(rtol=1e-2, atol=5e-2)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("mkn", SHAPES)
def test_gemm_matches_reference(mkn, dtype):
    m, k, n = mkn
    a = torch.randn(m, k, device="cuda").to(dtype)
    b = torch.randn(k, n, device="cuda").to(dtype)
    c = fk.gemm(a, b)
    assert c.shape == (m, n) and c.dtype == dtype
    ref = a.double() @ b.double()
    tol = dict(TOL[dtype])
    tol["atol"] *= max(1.0, k ** 0.5 / 8)  # error grows with the reduction length
    torch.testing.assert_close(c.double(), ref, **tol)


def test_gemm_non_contiguous_input():
    a = torch.randn(96, 80, device="cuda").t()  # 80 x 96, transposed view
    b = torch.randn(96, 40, device="cuda")
    torch.testing.assert_close(fk.gemm(a, b).double(), a.double() @ b.double(), rtol=1e-4, atol=1e-4)


def test_gemm_unaligned_scalar_path():
    a = torch.randn(32 * 64 + 1, device="cuda")[1:].view(32, 64)
    b = torch.randn(64, 48, device="cuda")
    torch.testing.assert_close(fk.gemm(a, b).double(), a.double() @ b.double(), rtol=1e-4, atol=1e-4)
