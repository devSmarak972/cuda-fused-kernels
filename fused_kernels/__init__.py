"""Python entry points for the CUDA kernels in csrc/fused_kernels.cu.

Uses the extension built by setup.py if it is installed. Otherwise JIT-compiles
the same source with load_inline (first call takes a minute, then it is cached).
"""
from pathlib import Path

try:
    import fused_kernels_ext as _ext
except ImportError:
    from torch.utils.cpp_extension import load_inline

    # shortcut: the fallback reads csrc/ from a repo checkout, so it only works when running from the repo
    _src = (Path(__file__).resolve().parent.parent / "csrc" / "fused_kernels.cu").read_text()
    _ext = load_inline(
        name="fused_kernels_jit",
        cpp_sources="",  # the .cu file carries its own PYBIND11_MODULE
        cuda_sources=_src,
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=False,
    )


def bias_gelu_dropout(x, bias, p=0.0, seed=0):
    """dropout(gelu(x + bias, approximate='tanh'), p). Same seed gives the same mask."""
    return _ext.bias_gelu_dropout(x, bias, float(p), int(seed))


def gemm(a, b):
    """a @ b for 2-D float32 or float16 tensors (fp32 accumulation)."""
    return _ext.gemm(a, b)


def softmax(x):
    """Softmax over the last dim."""
    return _ext.softmax(x)
