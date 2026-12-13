// Small, hot kernels with a runtime AVX2/FMA dispatch.
//
// The repository's engine builds with plain -O2 and no -march=native on purpose
// (AVX-512 downclocking).  Rather than force a global ISA, the handful of loops
// that dominate the NNUE forward have an AVX2 variant compiled with a function
// target attribute and chosen once at startup.  Everything else stays scalar and
// portable.  `simd::backend()` reports what was picked (bench prints it).
#pragma once

#include <cstdint>

namespace shuyi::nnue::simd {

// y[row] = bias[row] + sum_col W[row][col] * x[col]
void gemvF32(float* y, const float* W, const float* x, const float* bias, int rows, int cols);

// sum a[i]*b[i]
float dotF32(const float* a, const float* b, int n);

// sum a[i]*b[i] in int32 (int16 inputs, exact).
std::int32_t dotI16(const std::int16_t* a, const std::int16_t* b, int n);

// Which backend the dispatch picked: "avx2" or "scalar".
const char* backend();

}  // namespace shuyi::nnue::simd
