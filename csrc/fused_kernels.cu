// Fused CUDA kernels exposed as a PyTorch extension.
//   bias_gelu_dropout : y = dropout(gelu_tanh(x + bias)) in one pass
//   gemm              : C = A @ B, shared memory tiles, 4x4 register blocking, XOR swizzle
//   softmax           : row-wise softmax over the last dim, one warp per row, online max/sum
// All math is done in fp32. fp16 tensors are converted on load and rounded on store.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// fp32 / fp16 load and store helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

// Four consecutive elements as a float4. Caller guarantees alignment (16 B for float, 8 B for half).
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const __half* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ void store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void store4(__half* p, float4 v) {
    uint2 u;
    *reinterpret_cast<__half2*>(&u.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2*>(&u.y) = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = u;
}

// ---------------------------------------------------------------------------
// 1. bias + GELU(tanh) + dropout
// ---------------------------------------------------------------------------

// Counter-based hash: the keep/drop decision depends only on (seed, flat index),
// so a given seed always gives the same mask regardless of launch config.
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float gelu_dropout(float v, uint64_t idx, uint64_t seed_mix,
                                              uint32_t thresh, float scale) {
    const float k0 = 0.7978845608028654f;  // sqrt(2/pi)
    const float k1 = 0.044715f;
    float g = 0.5f * v * (1.0f + tanhf(k0 * (v + k1 * v * v * v)));
    uint32_t r = static_cast<uint32_t>(mix64(idx ^ seed_mix) >> 32);
    return r >= thresh ? g * scale : 0.0f;
}

// VEC = true: each thread handles 4 floats (float4) or 8 halves (four half2 in a uint4).
// Requires cols % VEC_WIDTH == 0 and 16 B aligned pointers, checked on the host.
template <bool VEC>
__global__ void bias_gelu_dropout_f32_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                             float* __restrict__ y, int64_t n, int64_t cols,
                                             uint64_t seed_mix, uint32_t thresh, float scale) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (VEC) {
        const int64_t nv = n / 4;
        for (int64_t v = tid; v < nv; v += stride) {
            const int64_t base = v * 4;
            float4 a = reinterpret_cast<const float4*>(x)[v];
            float4 b = *reinterpret_cast<const float4*>(bias + base % cols);
            a.x = gelu_dropout(a.x + b.x, base + 0, seed_mix, thresh, scale);
            a.y = gelu_dropout(a.y + b.y, base + 1, seed_mix, thresh, scale);
            a.z = gelu_dropout(a.z + b.z, base + 2, seed_mix, thresh, scale);
            a.w = gelu_dropout(a.w + b.w, base + 3, seed_mix, thresh, scale);
            reinterpret_cast<float4*>(y)[v] = a;
        }
    } else {
        for (int64_t i = tid; i < n; i += stride)
            y[i] = gelu_dropout(x[i] + bias[i % cols], i, seed_mix, thresh, scale);
    }
}

template <bool VEC>
__global__ void bias_gelu_dropout_f16_kernel(const __half* __restrict__ x, const __half* __restrict__ bias,
                                             __half* __restrict__ y, int64_t n, int64_t cols,
                                             uint64_t seed_mix, uint32_t thresh, float scale) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (VEC) {
        const int64_t nv = n / 8;
        for (int64_t v = tid; v < nv; v += stride) {
            const int64_t base = v * 8;
            uint4 xa = reinterpret_cast<const uint4*>(x)[v];
            uint4 ba = *reinterpret_cast<const uint4*>(bias + base % cols);
            __half2* xh = reinterpret_cast<__half2*>(&xa);
            const __half2* bh = reinterpret_cast<const __half2*>(&ba);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(xh[k]);
                float2 fb = __half22float2(bh[k]);
                float lo = gelu_dropout(f.x + fb.x, base + 2 * k, seed_mix, thresh, scale);
                float hi = gelu_dropout(f.y + fb.y, base + 2 * k + 1, seed_mix, thresh, scale);
                xh[k] = __floats2half2_rn(lo, hi);
            }
            reinterpret_cast<uint4*>(y)[v] = xa;
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            float v = __half2float(x[i]) + __half2float(bias[i % cols]);
            y[i] = __float2half_rn(gelu_dropout(v, i, seed_mix, thresh, scale));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Tiled GEMM: C[M,N] = A[M,K] @ B[K,N], row-major, fp32 accumulate
// ---------------------------------------------------------------------------
constexpr int BM = 64, BN = 64, BK = 16;  // block tile
constexpr int TM = 4, TN = 4;             // per-thread register tile
constexpr int GEMM_THREADS = (BM / TM) * (BN / TN);  // 256
static_assert(GEMM_THREADS == 256, "load mapping below assumes 256 threads");
static_assert(BM * BK == GEMM_THREADS * 4 && BK * BN == GEMM_THREADS * 4, "one 4-wide load per thread per tile");

// As is stored transposed (As[k][m]) so the compute loop reads 4 consecutive m as one float4.
// Without a swizzle the transposed store is a 4-way bank conflict: the 4 threads that load one
// row of A (different k groups) write the same m column, and the row stride (64 floats) is a
// multiple of 32 banks. XOR-ing bits 3..4 of m with the k group spreads them over 32 banks.
// Bits 0..1 are untouched, so 4-aligned groups of m stay contiguous for float4 reads.
__device__ __forceinline__ int swz(int k, int m) { return m ^ (((k >> 2) & 3) << 3); }

template <typename T, bool VEC>
__global__ void __launch_bounds__(GEMM_THREADS)
gemm_kernel(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];

    const int t = threadIdx.x;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int ty = t / (BN / TN);  // 0..15, output row group
    const int tx = t % (BN / TN);  // 0..15, output col group

    // Global -> shared mapping: A tile is 64 rows x 16 k (4 threads per row),
    // B tile is 16 k x 64 cols (16 threads per k row). Each thread moves 4 elements.
    const int a_row = t / (BK / 4), a_k = (t % (BK / 4)) * 4;
    const int b_k = t / (BN / 4), b_col = (t % (BN / 4)) * 4;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile
        {
            const int gr = bm + a_row, gk = k0 + a_k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (VEC) {
                // K % 4 == 0 and gk % 4 == 0, so the 4 elements are all in or all out.
                if (gr < M && gk < K) v = load4(A + static_cast<int64_t>(gr) * K + gk);
            } else if (gr < M) {
                const T* p = A + static_cast<int64_t>(gr) * K;
                if (gk + 0 < K) v.x = to_f32(p[gk + 0]);
                if (gk + 1 < K) v.y = to_f32(p[gk + 1]);
                if (gk + 2 < K) v.z = to_f32(p[gk + 2]);
                if (gk + 3 < K) v.w = to_f32(p[gk + 3]);
            }
            As[a_k + 0][swz(a_k + 0, a_row)] = v.x;
            As[a_k + 1][swz(a_k + 1, a_row)] = v.y;
            As[a_k + 2][swz(a_k + 2, a_row)] = v.z;
            As[a_k + 3][swz(a_k + 3, a_row)] = v.w;
        }
        // B tile
        {
            const int gk = k0 + b_k, gc = bn + b_col;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (VEC) {
                if (gk < K && gc < N) v = load4(B + static_cast<int64_t>(gk) * N + gc);
            } else if (gk < K) {
                const T* p = B + static_cast<int64_t>(gk) * N;
                if (gc + 0 < N) v.x = to_f32(p[gc + 0]);
                if (gc + 1 < N) v.y = to_f32(p[gc + 1]);
                if (gc + 2 < N) v.z = to_f32(p[gc + 2]);
                if (gc + 3 < N) v.w = to_f32(p[gc + 3]);
            }
            *reinterpret_cast<float4*>(&Bs[b_k][b_col]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 av = *reinterpret_cast<const float4*>(&As[k][swz(k, ty * TM)]);
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tx * TN]);
            const float a[TM] = {av.x, av.y, av.z, av.w};
            const float b[TN] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();  // tile is overwritten by the next iteration
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = bm + ty * TM + i;
        if (r >= M) continue;
        const int c = bn + tx * TN;
        T* p = C + static_cast<int64_t>(r) * N;
        if (VEC) {
            if (c < N) store4(p + c, make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]));
        } else {
#pragma unroll
            for (int j = 0; j < TN; ++j)
                if (c + j < N) p[c + j] = from_f32<T>(acc[i][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Row-wise softmax, one warp per row
// ---------------------------------------------------------------------------
constexpr int SOFTMAX_WARPS = 4;

// Merge running (max, sum) with (m2, s2). The early return keeps empty lanes
// (max = -inf, sum = 0) from producing exp(-inf - -inf) = NaN.
__device__ __forceinline__ void online_merge(float& m, float& s, float m2, float s2) {
    const float nm = fmaxf(m, m2);
    if (nm == -INFINITY) return;
    s = s * expf(m - nm) + s2 * expf(m2 - nm);
    m = nm;
}

template <typename T>
__global__ void __launch_bounds__(SOFTMAX_WARPS * 32)
softmax_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * SOFTMAX_WARPS + (threadIdx.x >> 5);
    if (row >= rows) return;  // whole warp exits together, no block-level sync below
    const T* xr = x + row * cols;
    T* yr = y + row * cols;

    // Pass 1: single read computes max and sum together (online softmax).
    float m = -INFINITY, s = 0.0f;
    for (int c = lane; c < cols; c += 32) online_merge(m, s, to_f32(xr[c]), 1.0f);

    // Butterfly reduction: after this every lane holds the row's (max, sum).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, off);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, off);
        online_merge(m, s, m2, s2);
    }

    // Pass 2: normalize. Row is usually still in L2 from pass 1.
    const float inv = 1.0f / s;
    for (int c = lane; c < cols; c += 32) yr[c] = from_f32<T>(expf(to_f32(xr[c]) - m) * inv);
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
inline bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

inline void check_input(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf,
                name, " must be float32 or float16");
}

inline int grid_stride_blocks(int64_t work, int threads) {
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t want = (work + threads - 1) / threads;
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(want, int64_t(sms) * 16)));
}

}  // namespace

torch::Tensor bias_gelu_dropout_cuda(torch::Tensor x, torch::Tensor bias, double p, int64_t seed) {
    check_input(x, "x");
    check_input(bias, "bias");
    TORCH_CHECK(x.scalar_type() == bias.scalar_type(), "x and bias must have the same dtype");
    TORCH_CHECK(x.device() == bias.device(), "x and bias must be on the same device");
    TORCH_CHECK(bias.dim() == 1 && x.dim() >= 1 && x.size(-1) == bias.size(0),
                "bias must be 1-D with size equal to x.size(-1)");
    TORCH_CHECK(p >= 0.0 && p < 1.0, "p must be in [0, 1)");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    bias = bias.contiguous();
    auto y = torch::empty_like(x);
    const int64_t n = x.numel(), cols = bias.size(0);
    if (n == 0) return y;

    // keep iff hash >= p * 2^32. p < 1 so the threshold fits in uint32.
    const uint32_t thresh = static_cast<uint32_t>(p * 4294967296.0);
    const float scale = static_cast<float>(1.0 / (1.0 - p));
    // mix the seed on the host so the per-element hash input is idx ^ mixed_seed
    uint64_t z = static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    const uint64_t seed_mix = z ^ (z >> 31);

    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool ptr_ok = aligned16(x.data_ptr()) && aligned16(bias.data_ptr()) && aligned16(y.data_ptr());
    if (x.scalar_type() == at::kFloat) {
        const float* xp = x.data_ptr<float>();
        const float* bp = bias.data_ptr<float>();
        float* yp = y.data_ptr<float>();
        if (ptr_ok && cols % 4 == 0)
            bias_gelu_dropout_f32_kernel<true><<<grid_stride_blocks(n / 4, threads), threads, 0, stream>>>(
                xp, bp, yp, n, cols, seed_mix, thresh, scale);
        else
            bias_gelu_dropout_f32_kernel<false><<<grid_stride_blocks(n, threads), threads, 0, stream>>>(
                xp, bp, yp, n, cols, seed_mix, thresh, scale);
    } else {
        const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        const __half* bp = reinterpret_cast<const __half*>(bias.data_ptr<at::Half>());
        __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
        if (ptr_ok && cols % 8 == 0)
            bias_gelu_dropout_f16_kernel<true><<<grid_stride_blocks(n / 8, threads), threads, 0, stream>>>(
                xp, bp, yp, n, cols, seed_mix, thresh, scale);
        else
            bias_gelu_dropout_f16_kernel<false><<<grid_stride_blocks(n, threads), threads, 0, stream>>>(
                xp, bp, yp, n, cols, seed_mix, thresh, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <typename T>
static void launch_gemm(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c, bool vec) {
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    auto stream = at::cuda::getCurrentCUDAStream();
    const T* ap = reinterpret_cast<const T*>(a.data_ptr());
    const T* bp = reinterpret_cast<const T*>(b.data_ptr());
    T* cp = reinterpret_cast<T*>(c.data_ptr());
    if (vec) gemm_kernel<T, true><<<grid, GEMM_THREADS, 0, stream>>>(ap, bp, cp, M, N, K);
    else gemm_kernel<T, false><<<grid, GEMM_THREADS, 0, stream>>>(ap, bp, cp, M, N, K);
}

torch::Tensor gemm_cuda(torch::Tensor a, torch::Tensor b) {
    check_input(a, "a");
    check_input(b, "b");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "expected a[M,K] @ b[K,N]");
    TORCH_CHECK(a.size(0) <= INT32_MAX && a.size(1) <= INT32_MAX && b.size(1) <= INT32_MAX, "dims must fit in int32");
    TORCH_CHECK((a.size(0) + BM - 1) / BM <= 65535, "M too large for gridDim.y");
    const c10::cuda::CUDAGuard guard(a.device());
    a = a.contiguous();
    b = b.contiguous();
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    if (c.numel() == 0) return c;
    if (a.size(1) == 0) return c.zero_();
    // float4 path needs K and N to be multiples of 4 so a 4-wide access never straddles a row.
    const bool vec = a.size(1) % 4 == 0 && b.size(1) % 4 == 0 &&
                     aligned16(a.data_ptr()) && aligned16(b.data_ptr()) && aligned16(c.data_ptr());
    if (a.scalar_type() == at::kFloat) launch_gemm<float>(a, b, c, vec);
    else launch_gemm<__half>(a, b, c, vec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    check_input(x, "x");
    TORCH_CHECK(x.dim() >= 1, "x must have at least one dim");
    TORCH_CHECK(x.size(-1) <= INT32_MAX, "last dim must fit in int32");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    auto y = torch::empty_like(x);
    if (x.numel() == 0) return y;
    const int cols = x.size(-1);
    const int64_t rows = x.numel() / cols;
    const int64_t blocks = (rows + SOFTMAX_WARPS - 1) / SOFTMAX_WARPS;
    TORCH_CHECK(blocks <= INT32_MAX, "too many rows");
    auto stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == at::kFloat)
        softmax_kernel<float><<<static_cast<unsigned>(blocks), SOFTMAX_WARPS * 32, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    else
        softmax_kernel<__half><<<static_cast<unsigned>(blocks), SOFTMAX_WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bias_gelu_dropout", &bias_gelu_dropout_cuda, "dropout(gelu_tanh(x + bias))",
          py::arg("x"), py::arg("bias"), py::arg("p") = 0.0, py::arg("seed") = 0);
    m.def("gemm", &gemm_cuda, "a @ b (2-D, row-major)", py::arg("a"), py::arg("b"));
    m.def("softmax", &softmax_cuda, "softmax over the last dim", py::arg("x"));
}
