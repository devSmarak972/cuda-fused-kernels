from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fused_kernels",
    version="0.1.0",
    packages=["fused_kernels"],
    ext_modules=[
        CUDAExtension(
            name="fused_kernels_ext",
            sources=["csrc/fused_kernels.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
