// SPDX-License-Identifier: MIT
// gfx936 device backend for the DeepGEMM dense NT operator boundary.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {
using F4 = float __attribute__((ext_vector_type(4)));
using I4 = int __attribute__((ext_vector_type(4)));
using S4 = short __attribute__((ext_vector_type(4)));
using C8 = char __attribute__((ext_vector_type(8)));
using U64 = unsigned long long;
static_assert(sizeof(U64) == 8 && sizeof(long) == 8);

__device__ inline float bf16_to_f32(uint16_t value) {
    return __uint_as_float(uint32_t(value) << 16);
}

__device__ inline uint16_t to_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((bits >> 16) | 0x40U);
    return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__device__ inline float scale_acc(int acc, float row, float col, int order) {
    const float x = float(acc);
    if (order == 0) return (x * row) * col;
    if (order == 1) return (x * col) * row;
    return x * (row * col);
}

// Transpose the LDS panels at fragment granularity. A wave reads the same
// packed K word for 16 adjacent output rows or columns.
template<int Rows, int Words>
struct Panel {
    static constexpr int Loads = (Rows * Words + 255) / 256;
    U64 registers[Loads];

    __device__ void fetch(const U64* src, int rows, int ld,
                          int row_start, int k_start, int k_words) {
#pragma unroll
        for (int i = 0; i < Loads; ++i) {
            const int index = int(threadIdx.x) + i * 256;
            const int row = row_start + index / Words;
            const int col = k_start + index % Words;
            registers[i] = index < Rows * Words && row < rows && col < k_words
                ? src[int64_t(row) * ld + col] : U64(0);
        }
    }

    __device__ void publish(U64* buf) const {
#pragma unroll
        for (int i = 0; i < Loads; ++i) {
            const int index = int(threadIdx.x) + i * 256;
            if (index < Rows * Words)
                buf[(index % Words) * Rows + index / Words] = registers[i];
        }
    }
};

template<bool Int8, bool Pipeline, int TileN>
__global__ __launch_bounds__(256) void dense_nt(
    const U64* lhs, const U64* rhs, const float* sa, const float* sb,
    void* output, int m, int n, int k_words, int lda, int ldb, int ldd,
    int out_kind, int order) {
    constexpr int TM = 32, TN = TileN, KW = 16, TilesPerWave = TN / 32;
    constexpr int Banks = Pipeline ? 2 : 1;
    __shared__ __align__(16) U64 left[Banks][TM * KW];
    __shared__ __align__(16) U64 right[Banks][TN * KW];
    const int m0 = int(blockIdx.y) * TM, n0 = int(blockIdx.x) * TN;
    const int wave = int(threadIdx.x) / 64;
    const int lane = int(threadIdx.x) & 63;
    const int intra = lane & 15, phase = lane >> 4;
    const int wm = (wave >> 1) * 16, wn = (wave & 1) * (TN / 2);

    Panel<TM, KW> a;
    Panel<TN, KW> b;
    a.fetch(lhs, m, lda, m0, 0, k_words);
    b.fetch(rhs, n, ldb, n0, 0, k_words);
    a.publish(left[0]);
    b.publish(right[0]);
    __syncthreads();

    using Acc = std::conditional_t<Int8, I4, F4>;
    Acc acc[TilesPerWave] = {};
    for (int panel = 0; panel * KW < k_words; ++panel) {
        const int bank = Pipeline ? (panel & 1) : 0;
        const int next = (panel + 1) * KW;
        if (Pipeline && next < k_words) {
            a.fetch(lhs, m, lda, m0, next, k_words);
            b.fetch(rhs, n, ldb, n0, next, k_words);
        }
#pragma unroll
        for (int k = 0; k < KW; k += 4) {
            const int word = k + phase;
            const U64 x = left[bank][word * TM + wm + intra];
#pragma unroll
            for (int tile = 0; tile < TilesPerWave; ++tile) {
                const U64 w = right[bank][word * TN + wn + tile * 16 + intra];
                if constexpr (Int8) {
                    acc[tile] = __builtin_hcu_mmac_i32_16x16x32_i8(
                        __builtin_bit_cast(C8, w), __builtin_bit_cast(C8, x), acc[tile]);
                } else {
                    acc[tile] = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        __builtin_bit_cast(S4, w), __builtin_bit_cast(S4, x), acc[tile]);
                }
            }
        }
        if (next < k_words) {
            if constexpr (!Pipeline) {
                __syncthreads();
                a.fetch(lhs, m, lda, m0, next, k_words);
                b.fetch(rhs, n, ldb, n0, next, k_words);
            }
            const int dst = Pipeline ? (bank ^ 1) : 0;
            a.publish(left[dst]);
            b.publish(right[dst]);
            __syncthreads();
        }
    }
#pragma unroll
    for (int tile = 0; tile < TilesPerWave; ++tile) {
        const int col = n0 + wn + tile * 16 + intra;
        if (col >= n) continue;
        const float ws = Int8 && out_kind != 3 ? sb[col] : 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m0 + wm + i * 4 + phase;
            if (row >= m) continue;
            const int64_t index = int64_t(row) * ldd + col;
            if constexpr (Int8) {
                if (out_kind == 3) {
                    static_cast<int*>(output)[index] = acc[tile][i];
                } else {
                    float value = scale_acc(acc[tile][i], sa[row], ws, order);
                    if (out_kind == 1) static_cast<float*>(output)[index] = value;
                    else static_cast<uint16_t*>(output)[index] = to_bf16(value);
                }
            } else {
                const float value = acc[tile][i];
                const uint16_t bits = to_bf16(value);
                if (out_kind == 0) static_cast<uint16_t*>(output)[index] = bits;
                else static_cast<float*>(output)[index] = out_kind == 2 ? bf16_to_f32(bits) : value;
            }
        }
    }
    return;
}

// Single-token LM head. Keep a full wave on one vocabulary item and reduce
// signed INT32 products within that wave.
__global__ __launch_bounds__(256) void int8_vector_nt(
    const int32_t* x, const int32_t* weights, const float* sx, const float* sw,
    void* output, int n, int words, int ldb, int out_kind, int order) {
    const int lane = int(threadIdx.x) & 63;
    const int col = int(blockIdx.x) * 4 + int(threadIdx.x) / 64;
    if (col >= n) return;
    const auto* w = weights + int64_t(col) * ldb;
    int acc = 0;
    for (int i = lane; i < words; i += 64) {
        const int a = x[i], b = w[i];
#if __has_builtin(__builtin_amdgcn_sdot4)
        acc = __builtin_amdgcn_sdot4(a, b, acc, false);
#else
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc += int(int8_t(a >> (8 * j))) * int(int8_t(b >> (8 * j)));
#endif
    }
    for (int mask = 32; mask > 0; mask >>= 1)
        acc += __shfl_xor(acc, mask, 64);
    if (lane != 0) return;
    if (out_kind == 3) static_cast<int*>(output)[col] = acc;
    else {
        const float result = scale_acc(acc, sx[0], sw[col], order);
        if (out_kind == 1) static_cast<float*>(output)[col] = result;
        else static_cast<uint16_t*>(output)[col] = to_bf16(result);
    }
    return;
}

__global__ void quantize_row(const uint16_t* x, int8_t* out, float* scales,
                             int k, int stride) {
    __shared__ float max_r[4];
    const auto* row = x + int64_t(blockIdx.x) * stride;
    float maximum = 0.0f;
    for (int c = int(threadIdx.x); c < k; c += 256)
        maximum = fmaxf(maximum, fabsf(bf16_to_f32(row[c])));
    const int lane = int(threadIdx.x) & 63;
    for (int offset = 32; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    if (lane == 0) max_r[int(threadIdx.x) / 64] = maximum;
    __syncthreads();
    maximum = fmaxf(fmaxf(max_r[0], max_r[1]), fmaxf(max_r[2], max_r[3]));
    maximum = fmaxf(maximum, 1.0e-10f);
    if (threadIdx.x == 0) scales[blockIdx.x] = maximum * (1.0f / 127.0f);
    const float multiplier = 127.0f / maximum;
    auto* y = out + int64_t(blockIdx.x) * k;
    for (int c = int(threadIdx.x); c < k; c += 256)
        y[c] = int8_t(nearbyintf(bf16_to_f32(row[c]) * multiplier));
    return;
}
}  // namespace

extern "C" int dg936_dense_nt(
    const void* a, const void* b, const float* sa, const float* sb, void* d,
    int m, int n, int k, int lda, int ldb, int ldd,
    int int8, int out_kind, int order, int variant, void* stream) {
    const int frag = int8 ? 8 : 4;
    if (!a || !b || !d || m <= 0 || n <= 0 || k <= 0 || ldd < n
        || lda < k || ldb < k || k % frag || lda % frag || ldb % frag
        || (uintptr_t(a) & 7) || (uintptr_t(b) & 7)
        || out_kind < 0 || out_kind > 3 || order < 0 || order > 2
        || variant < 0 || variant > 3 || (!int8 && out_kind == 3)
        || (int8 && out_kind == 2) || (int8 && out_kind != 3 && (!sa || !sb)))
        return int(hipErrorInvalidValue);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    if (int8 && m == 1 && variant == 3) {
        int8_vector_nt<<<(n + 3) / 4, 256, 0, s>>>(
            static_cast<const int32_t*>(a), static_cast<const int32_t*>(b),
            sa, sb, d, n, k / 4, ldb / 4, out_kind, order);
    } else {
#define RUN(I, P, N) dense_nt<I, P, N><<<dim3((n + N - 1) / N, (m + 31) / 32), 256, 0, s>>>( \
        static_cast<const U64*>(a), static_cast<const U64*>(b), sa, sb, d, \
        m, n, k / frag, lda / frag, ldb / frag, ldd, out_kind, order)
        if (int8) {
            if (variant == 0) RUN(true, false, 64);
            else if (variant == 2) RUN(true, true, 128);
            else RUN(true, true, 64);
        } else {
            if (variant == 0) RUN(false, false, 64);
            else if (variant == 2) RUN(false, true, 128);
            else RUN(false, true, 64);
        }
#undef RUN
    }
    return int(hipGetLastError());
}

extern "C" int dg936_quantize_bf16(
    const void* x, void* q, float* scales, int m, int k, int stride, void* stream) {
    if (!x || !q || !scales || m <= 0 || k <= 0 || stride < k)
        return int(hipErrorInvalidValue);
    quantize_row<<<m, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        static_cast<const uint16_t*>(x), static_cast<int8_t*>(q), scales, k, stride);
    return int(hipGetLastError());
}
