# cuda-fused-kernels

Three CUDA kernels written from scratch and exposed to PyTorch as a C++ extension. Each one is checked against the PyTorch reference and timed against the PyTorch path it replaces.

| kernel | replaces | idea |
|---|---|---|
| `bias_gelu_dropout` | `F.dropout(F.gelu(x + b, approximate="tanh"))` | one pass over memory instead of three |
| `softmax` | `F.softmax(x, dim=-1)` | one warp per row, online max and sum, warp shuffles |
| `gemm` | `torch.matmul` (cuBLAS) | shared memory tiles, 4x4 register blocking, XOR swizzle |

All kernels support float32 and float16. Math runs in fp32. fp16 values are converted on load and rounded once on store.

All the CUDA code is in `csrc/fused_kernels.cu`.

## Kernels

### Fused bias + GELU + dropout

The eager chain launches three kernels. Each reads a full tensor from global memory and writes a full tensor back, and dropout also writes a mask. These ops are memory bound, so time tracks bytes moved. The fused kernel reads `x` once and writes `y` once.

- Vectorized access. fp32 uses `float4` (16 bytes per thread per load). fp16 loads 8 halves as one `uint4` and processes them as four `half2`. The vector path is used when the last dim is a multiple of 4 (fp32) or 8 (fp16) and the pointers are 16 byte aligned. Otherwise a scalar grid-stride loop handles any shape.
- GELU uses the tanh form, the same formula as `F.gelu(..., approximate="tanh")`.
- Dropout uses a counter-based hash (a splitmix64 finalizer) of `(seed, flat element index)`. No RNG state is kept. The mask depends only on the seed and the element position, so the same seed gives the same mask on any GPU and with either the vector or scalar path. Kept values are scaled by `1 / (1 - p)`, as in PyTorch.
- The mask is not written out. A backward pass can recompute it from the seed.

### Row-wise softmax

- One warp handles one row, 4 rows per 128-thread block. There is no shared memory and no `__syncthreads`.
- Online softmax. Each lane keeps a running max `m` and a running sum `s` of `exp(x - m)`, rescaling `s` when the max grows. The first pass reads the row once to get both values, instead of separate max and sum passes.
- The 32 lane partials are combined with a `__shfl_xor_sync` butterfly. After 5 steps every lane holds the row max and sum, so no broadcast step is needed.
- Subtracting the max keeps large inputs finite. Rows with `-inf` entries (attention masks) work. A lane that saw no elements is skipped in the merge so it cannot turn into `NaN`.
- The second pass writes `exp(x - m) / s`. For typical row sizes the row is still in L2.

### Tiled GEMM

`C[M,N] = A[M,K] @ B[K,N]`, row-major, fp32 accumulation. Written to be correct first.

- 64x64 output tile per block, K stepped 16 at a time. 256 threads, each computing a 4x4 block of outputs in registers. Per k step a thread does 2 shared memory `float4` reads for 16 FMAs.
- `A` is stored transposed in shared memory (`As[k][m]`) so a thread reads its 4 rows of A as one `float4`.
- XOR swizzle. The transposed store is a 4-way bank conflict without it. The 4 threads that load one row of A write the same `m` column at 4 different `k`, and the row stride of 64 floats maps every `k` row onto the same banks. The kernel stores element `(k, m)` at column `m ^ (((k >> 2) & 3) << 3)`. That spreads one warp's 32 stores over 32 banks. Only bits 3 and 4 of `m` change, so aligned groups of 4 stay contiguous and the `float4` reads in the inner loop still work. The read side uses the same mapping.
- Global loads are `float4` (fp32) or 4 halves (fp16) when `K` and `N` are multiples of 4. Otherwise a bounds-checked scalar path pads partial tiles with zeros, so any `M`, `N`, `K` works.
- Not done yet: double buffering, `cp.async`, tensor cores. cuBLAS is expected to stay ahead, especially for fp16 where it uses tensor cores. The GEMM is here to show the tiling and swizzle work, and `bench.py` reports the gap.

## Build

Needs a CUDA GPU, the CUDA toolkit (nvcc) and PyTorch built with CUDA.

```bash
python setup.py build_ext --inplace
```

If the built extension is not found, `import fused_kernels` compiles `csrc/fused_kernels.cu` with `torch.utils.cpp_extension.load_inline` on first use, so running from a repo checkout works without a build step.

```python
import torch, fused_kernels as fk

x = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
b = torch.randn(4096, device="cuda", dtype=torch.half)
y = fk.bias_gelu_dropout(x, b, p=0.1, seed=0)
s = fk.softmax(x)
c = fk.gemm(x, x)
```

## Test

```bash
pip install pytest
python -m pytest -q tests
```

The tests compare against PyTorch with per-dtype tolerances. They cover odd shapes, sizes that are not multiples of the tile or vector width, unaligned inputs that force the scalar paths, non-contiguous inputs, large-magnitude softmax inputs and `-inf` masks. Dropout is checked by value (kept elements equal the scaled activation), by drop rate, by seed reproducibility, and by checking that the vector and scalar paths give the same mask.

## Benchmark

```bash
python bench.py
```

Each op is timed with CUDA events after 20 warmup runs and the median of 100 runs is reported. Baselines are the PyTorch eager chain for bias+GELU+dropout, `F.softmax` for softmax, and `torch.matmul` (cuBLAS, TF32 off) for GEMM. Bandwidth numbers count one read of the input and one write of the output. The script prints a markdown table and writes `results/results_<gpu>.json`.

No local GPU with nvcc? `notebooks/run_on_colab.ipynb` builds, tests and benchmarks on a free Colab T4.

## Results

Measured on a free Colab Tesla T4 (torch 2.14.1, CUDA 13.0), 20 warmup and 100 timed iterations per row, with `bench.py`. All 77 correctness tests passed on the same run. Raw numbers: `results/results_Tesla_T4.json`.

| op | shape | dtype | ours (ms) | baseline | baseline (ms) | speedup |
|---|---|---|---|---|---|---|
| bias+gelu+dropout | 4096x4096 | float32 | 0.582 | eager add+gelu+dropout | 1.861 | 3.20x |
| bias+gelu+dropout | 16384x4096 | float32 | 2.344 | eager add+gelu+dropout | 7.290 | 3.11x |
| bias+gelu+dropout | 4096x4096 | float16 | 0.336 | eager add+gelu+dropout | 1.076 | 3.20x |
| bias+gelu+dropout | 16384x4096 | float16 | 1.507 | eager add+gelu+dropout | 4.145 | 2.75x |
| softmax | 8192x1024 | float32 | 0.446 | F.softmax | 0.349 | 0.78x |
| softmax | 4096x4096 | float32 | 0.888 | F.softmax | 0.587 | 0.66x |
| softmax | 1024x16384 | float32 | 0.891 | F.softmax | 0.824 | 0.93x |
| softmax | 8192x1024 | float16 | 0.196 | F.softmax | 0.169 | 0.86x |
| softmax | 4096x4096 | float16 | 0.471 | F.softmax | 0.532 | 1.13x |
| softmax | 1024x16384 | float16 | 0.484 | F.softmax | 0.332 | 0.69x |
| gemm | 1024^3 | float32 | 0.686 | torch.matmul (cuBLAS) | 0.475 | 0.69x |
| gemm | 2048^3 | float32 | 6.183 | torch.matmul (cuBLAS) | 4.476 | 0.72x |
| gemm | 4096^3 | float32 | 52.47 | torch.matmul (cuBLAS) | 35.33 | 0.67x |
| gemm | 1024^3 | float16 | 0.698 | torch.matmul (cuBLAS) | 0.075 | 0.11x |
| gemm | 4096^3 | float16 | 49.47 | torch.matmul (cuBLAS) | 6.266 | 0.13x |

What the numbers say:

- The fused bias, GELU and dropout kernel is the win: about 3x faster than PyTorch eager because it reads and writes the tensor once instead of three times. It reaches about 230 GB/s in fp32 on a card with a 320 GB/s peak.
- The warp-per-row softmax lands between 0.66x and 1.13x of `F.softmax`. It tops out near 150 GB/s, so the next steps are vectorized loads and a block-per-row path for long rows.
- The tiled fp32 GEMM reaches about 70% of cuBLAS with plain FMA instructions. In fp16 cuBLAS uses tensor cores and this kernel does not, which explains the 8x gap. A WMMA or mma.sync version is the obvious next step.

## Layout

```
csrc/fused_kernels.cu        kernels, launchers, pybind module
fused_kernels/__init__.py    Python API, load_inline fallback
setup.py                     extension build
tests/                       pytest correctness checks
bench.py                     timing against PyTorch
notebooks/run_on_colab.ipynb Colab build, test and bench
results/                     bench.py output
```

## About the author

I'm Smarak Kanjilal, an ML and CUDA engineer (M.Tech CSE, IIT Kharagpur, former Applied Scientist intern at Amazon). I build GPU kernels, LLM systems and AI automation for clients, and this repo is one of my public demos.

- Freelancer: https://www.freelancer.com/u/smarakkanjilal
- Fiverr: https://www.fiverr.com/smarakkanjilal
- LinkedIn: https://www.linkedin.com/in/smarak-kanjilal-105474222/
- GitHub: https://github.com/devSmarak972

## License

MIT, see `LICENSE`.
