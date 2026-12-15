#include "shuyi_nnue/simd.h"

#include <cstddef>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define SHUYI_NNUE_X86 1
#include <immintrin.h>
#endif

namespace shuyi::nnue::simd {
namespace {

float dotF32Scalar(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void gemvF32Scalar(float* y, const float* W, const float* x, const float* bias, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* w = W + static_cast<std::size_t>(r) * cols;
        float s = bias ? bias[r] : 0.0f;
        for (int c = 0; c < cols; ++c) s += w[c] * x[c];
        y[r] = s;
    }
}

std::int32_t dotI16Scalar(const std::int16_t* a, const std::int16_t* b, int n) {
    std::int32_t s = 0;
    for (int i = 0; i < n; ++i) s += static_cast<std::int32_t>(a[i]) * b[i];
    return s;
}

#if defined(SHUYI_NNUE_X86)

__attribute__((target("avx2,fma"))) float dotF32Avx2(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < n; ++i) out += a[i] * b[i];
    return out;
}

// Four rows at a time: one load of x feeds four weight vectors, which is where
// most of the win over a naive dot-per-row comes from.
__attribute__((target("avx2,fma"))) void gemvF32Avx2(float* y, const float* W, const float* x,
                                                    const float* bias, int rows, int cols) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* w0 = W + static_cast<std::size_t>(r + 0) * cols;
        const float* w1 = W + static_cast<std::size_t>(r + 1) * cols;
        const float* w2 = W + static_cast<std::size_t>(r + 2) * cols;
        const float* w3 = W + static_cast<std::size_t>(r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
        }
        __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
        __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
        const __m128 h01 = _mm_hadd_ps(s0, s1);
        const __m128 h23 = _mm_hadd_ps(s2, s3);
        const __m128 total = _mm_hadd_ps(h01, h23);  // [y0 y1 y2 y3]
        float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (; c < cols; ++c) {
            tail[0] += w0[c] * x[c];
            tail[1] += w1[c] * x[c];
            tail[2] += w2[c] * x[c];
            tail[3] += w3[c] * x[c];
        }
        _mm_storeu_ps(y + r, _mm_add_ps(total, _mm_loadu_ps(tail)));
        if (bias) {
            y[r + 0] += bias[r + 0];
            y[r + 1] += bias[r + 1];
            y[r + 2] += bias[r + 2];
            y[r + 3] += bias[r + 3];
        }
    }
    for (; r < rows; ++r) {
        const float* w = W + static_cast<std::size_t>(r) * cols;
        float s = bias ? bias[r] : 0.0f;
        s += dotF32Avx2(w, x, cols);
        y[r] = s;
    }
}

__attribute__((target("avx2"))) std::int32_t dotI16Avx2(const std::int16_t* a, const std::int16_t* b,
                                                        int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    std::int32_t out = _mm_cvtsi128_si32(s);
    for (; i < n; ++i) out += static_cast<std::int32_t>(a[i]) * b[i];
    return out;
}

void axpyF32Scalar(float* acc, const float* x, const float* w, int n) {
    for (int i = 0; i < n; ++i) acc[i] += x[i] * w[i];
}

__attribute__((target("avx2,fma"))) void axpyF32Avx2(float* acc, const float* x, const float* w,
                                                    int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i),
                                                  _mm256_loadu_ps(w + i),
                                                  _mm256_loadu_ps(acc + i)));
    for (; i < n; ++i) acc[i] += x[i] * w[i];
}

void affineF32Scalar(float* dst, const float* src, const float* mul, const float* add, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] * mul[i] + add[i];
}

__attribute__((target("avx2,fma"))) void affineF32Avx2(float* dst, const float* src,
                                                      const float* mul, const float* add,
                                                      int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i),
                                                  _mm256_loadu_ps(mul + i),
                                                  _mm256_loadu_ps(add + i)));
    for (; i < n; ++i) dst[i] = src[i] * mul[i] + add[i];
}

void addF32Scalar(float* dst, const float* src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += src[i];
}

__attribute__((target("avx2"))) void addF32Avx2(float* dst, const float* src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                                _mm256_loadu_ps(src + i)));
    for (; i < n; ++i) dst[i] += src[i];
}

void maxF32Scalar(float* dst, const float* src, int n) {
    for (int i = 0; i < n; ++i)
        if (src[i] > dst[i]) dst[i] = src[i];
}

__attribute__((target("avx2"))) void maxF32Avx2(float* dst, const float* src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_max_ps(_mm256_loadu_ps(dst + i),
                                                _mm256_loadu_ps(src + i)));
    for (; i < n; ++i)
        if (src[i] > dst[i]) dst[i] = src[i];
}

#endif  // SHUYI_NNUE_X86

bool detectAvx2() {
#if defined(SHUYI_NNUE_X86)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

const bool gAvx2 = detectAvx2();

using GemvFn = void (*)(float*, const float*, const float*, const float*, int, int);
using DotF32Fn = float (*)(const float*, const float*, int);
using DotI16Fn = std::int32_t (*)(const std::int16_t*, const std::int16_t*, int);
using AxpyFn = void (*)(float*, const float*, const float*, int);
using AffineFn = void (*)(float*, const float*, const float*, const float*, int);
using AddFn = void (*)(float*, const float*, int);
using MaxFn = void (*)(float*, const float*, int);

#if defined(SHUYI_NNUE_X86)
const GemvFn kGemv = gAvx2 ? gemvF32Avx2 : gemvF32Scalar;
const DotF32Fn kDotF32 = gAvx2 ? dotF32Avx2 : dotF32Scalar;
const DotI16Fn kDotI16 = gAvx2 ? dotI16Avx2 : dotI16Scalar;
const AxpyFn kAxpy = gAvx2 ? axpyF32Avx2 : axpyF32Scalar;
const AffineFn kAffine = gAvx2 ? affineF32Avx2 : affineF32Scalar;
const AddFn kAdd = gAvx2 ? addF32Avx2 : addF32Scalar;
const MaxFn kMax = gAvx2 ? maxF32Avx2 : maxF32Scalar;
#else
const GemvFn kGemv = gemvF32Scalar;
const DotF32Fn kDotF32 = dotF32Scalar;
const DotI16Fn kDotI16 = dotI16Scalar;
const AxpyFn kAxpy = axpyF32Scalar;
const AffineFn kAffine = affineF32Scalar;
const AddFn kAdd = addF32Scalar;
const MaxFn kMax = maxF32Scalar;
#endif

}  // namespace

void gemvF32(float* y, const float* W, const float* x, const float* bias, int rows, int cols) {
    kGemv(y, W, x, bias, rows, cols);
}

float dotF32(const float* a, const float* b, int n) { return kDotF32(a, b, n); }

void axpyF32(float* acc, const float* x, const float* w, int n) { kAxpy(acc, x, w, n); }

void affineF32(float* dst, const float* src, const float* mul, const float* add, int n) {
    kAffine(dst, src, mul, add, n);
}

void addF32(float* dst, const float* src, int n) { kAdd(dst, src, n); }

void maxF32(float* dst, const float* src, int n) { kMax(dst, src, n); }

std::int32_t dotI16(const std::int16_t* a, const std::int16_t* b, int n) {
    return kDotI16(a, b, n);
}

const char* backend() { return gAvx2 ? "avx2+fma" : "scalar"; }

}  // namespace shuyi::nnue::simd
