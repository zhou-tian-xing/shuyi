// CUDA inference backend for the v5 trunk.
//
// Same shape as nn_cuda.cu: convolutions are im2col + cuBLAS GEMM (cuBLAS is
// tuned per architecture and uses TF32 tensor cores on Ampere and newer), and the
// rest are small purpose-built kernels.  Activations live as [channel][n] with
// n = batch * 81, which is the column-major layout a GEMM produces with ld = n;
// the attention blocks need token-major rows, so those transposes are explicit.
//
// Four things are specific to v5 and are why this is a separate file rather than
// a branch in the old backend: a 5x5 stem (so im2col takes the kernel size as a
// parameter), bottleneck convolutions at half width, relative-bias attention with
// a row softmax between two batched GEMMs, and five value pools with a folded
// BatchNorm before each head.
#include "shuyi/nn_cuda_v5.h"

#include "shuyi/nn_v5.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace shuyi {
namespace {

constexpr int kBlock = 256;
constexpr float kScoreScale = 30.0f;
constexpr int kMaxChannels = 768;

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void checkBlas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

void copyAsync(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind direction,
               cudaStream_t stream) {
    checkCuda(cudaMemcpyAsync(destination, source, bytes, direction, stream), "cudaMemcpyAsync");
}

void finishForward(cudaStream_t stream) {
    checkCuda(cudaGetLastError(), "CUDA kernel launch");
    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

__device__ __forceinline__ float mishf(float x) {
    if (x > 20.0f) return x;
    return x * tanhf(log1pf(expf(x)));
}

__global__ void mishKernel(float* __restrict__ y, long long total) {
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        y[idx] = mishf(y[idx]);
    }
}

// [batch][plane][81] -> [plane][batch*81]
__global__ void transposeInKernel(const float* __restrict__ in, float* __restrict__ out,
                                  int planes, int n) {
    const long long total = static_cast<long long>(planes) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int plane = static_cast<int>(idx / n);
        const int j = static_cast<int>(idx % n);
        const int b = j / kCells;
        const int cell = j % kCells;
        out[idx] = in[(static_cast<long long>(b) * planes + plane) * kCells + cell];
    }
}

// [cin][n] -> [n][cin*k*k], zero padded.  Token-major because that is the
// column-major (K x n) matrix cuBLAS wants as the left operand of the GEMM.
__global__ void im2colKernel(const float* __restrict__ x, float* __restrict__ col,
                             int cin, int n, int k) {
    const int kk = k * k;
    const int K = cin * kk;
    const int off = (k - 1) / 2;
    const long long total = static_cast<long long>(n) * K;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int j = static_cast<int>(idx / K);
        const int feature = static_cast<int>(idx % K);
        const int ic = feature / kk;
        const int t = feature % kk;
        const int ky = t / k;
        const int kx = t % k;
        const int b = j / kCells;
        const int cell = j % kCells;
        const int sy = cell / 9 + ky - off;
        const int sx = cell % 9 + kx - off;
        float value = 0.0f;
        if (sy >= 0 && sy < 9 && sx >= 0 && sx < 9) {
            value = x[static_cast<long long>(ic) * n + b * kCells + sy * 9 + sx];
        }
        col[idx] = value;
    }
}

// y = act(y + bias); act 0 none, 1 mish.  This one is for a *channel-major*
// buffer [cout][n] (a convolution output), where the flat index is c*n + t, so
// the channel is idx / n.
__global__ void biasActKernel(float* __restrict__ y, const float* __restrict__ bias,
                              int cout, int n, int act) {
    const long long total = static_cast<long long>(cout) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float value = y[idx] + bias[idx / n];
        y[idx] = act ? mishf(value) : value;
    }
}

// The same, for a buffer a GEMM wrote: `gemm` is column-major, so its result is
// token-major [t][cout] and the channel is idx % cout.
//
// Using the channel-major version here is not a small mistake: it added channel
// (idx / n) to token (idx % n), i.e. the wrong bias to most elements, which is
// what made the CUDA attention blocks disagree with PyTorch/the CPU by 1.4 policy
// logits on the shipped model (measured 2026-12-07).  The convolution blocks were
// unaffected, which is why conv-only trunks agreed to 1e-7 and any model with an
// attention block did not.
__global__ void biasActTokenKernel(float* __restrict__ y, const float* __restrict__ bias,
                                   int cout, int n, int act) {
    const long long total = static_cast<long long>(cout) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float value = y[idx] + bias[idx % cout];
        y[idx] = act ? mishf(value) : value;
    }
}

// The value MLP hidden layer is a (batch x hidden) GEMM result, which cuBLAS
// writes column-major: element (b, h) lives at b + h*batch.  Both this kernel and
// the output reduction have to read it that way -- indexing it as [b][h] happens
// to be right at batch 1 and wrong for every batch after that.
__global__ void biasFeatureKernel(float* __restrict__ y, const float* __restrict__ bias,
                                  int rows, int features, int act) {
    const long long total = static_cast<long long>(rows) * features;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int feature = static_cast<int>(idx / rows);   // idx = row + feature * rows
        const float value = y[idx] + bias[feature];
        y[idx] = act ? mishf(value) : value;
    }
}

// Folded BatchNorm followed by Mish, per channel.
__global__ void affineMishKernel(float* __restrict__ y, const float* __restrict__ scale,
                                 const float* __restrict__ bias, int c, int n) {
    const long long total = static_cast<long long>(c) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int ch = static_cast<int>(idx / n);
        y[idx] = mishf(y[idx] * scale[ch] + bias[ch]);
    }
}

// y[c][b*81+i] += bias[c] + W[c][g] . globals[g][b].
//
// One kernel rather than project-then-add: the projection is a handful of
// multiply-adds per (channel, position), and at self-play batch sizes two
// launches cost more than the arithmetic.  It runs at the stem, at every
// attention block and in the policy head, so it is worth fusing.
__global__ void addProjFromGlobalsKernel(float* __restrict__ y, const float* __restrict__ w,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ gt, int cout, int gwidth,
                                         int batch, int n) {
    const long long total = static_cast<long long>(cout) * batch;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx / batch);
        const int b = static_cast<int>(idx % batch);
        float value = bias[c];
        const float* row = w + static_cast<long long>(c) * gwidth;
        for (int g = 0; g < gwidth; ++g) {
            value += row[g] * gt[static_cast<long long>(g) * batch + b];
        }
        float* base = y + static_cast<long long>(c) * n + static_cast<long long>(b) * kCells;
        for (int i = 0; i < kCells; ++i) base[i] += value;
    }
}

// proj[c][b] = bias[c] + W[c][g] . globals[g][b]
__global__ void projectKernel(float* __restrict__ proj, const float* __restrict__ w,
                              const float* __restrict__ bias, const float* __restrict__ gt,
                              int cout, int gwidth, int batch) {
    const long long total = static_cast<long long>(cout) * batch;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx / batch);
        const int b = static_cast<int>(idx % batch);
        float sum = bias[c];
        const float* row = w + static_cast<long long>(c) * gwidth;
        for (int g = 0; g < gwidth; ++g) sum += row[g] * gt[static_cast<long long>(g) * batch + b];
        proj[idx] = sum;
    }
}

__global__ void addInPlaceKernel(float* __restrict__ a, const float* __restrict__ b,
                                 long long total) {
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        a[idx] += b[idx];
    }
}

__global__ void toTokensKernel(const float* __restrict__ a, float* __restrict__ t, int c, int n) {
    const long long total = static_cast<long long>(c) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int ch = static_cast<int>(idx / n);
        const int j = static_cast<int>(idx % n);
        t[static_cast<long long>(j) * c + ch] = a[idx];
    }
}

__global__ void fromTokensKernel(const float* __restrict__ t, float* __restrict__ a, int c, int n) {
    const long long total = static_cast<long long>(c) * n;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int ch = static_cast<int>(idx / n);
        const int j = static_cast<int>(idx % n);
        a[idx] = t[static_cast<long long>(j) * c + ch];
    }
}

__device__ __forceinline__ void blockSum(float* scratch, float value, float* result) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    *result = scratch[0];
    // Barrier before returning: the caller will reuse `scratch` for the next
    // reduction, and without this a thread that got here first can overwrite
    // scratch[0] while another is still reading it.  That race is what made the
    // LayerNorm variance occasionally come out as the mean.
    __syncthreads();
}

// LayerNorm over one token.  One block per row, blockDim must be 256 (kBlock).
__global__ void layerNormKernel(float* __restrict__ t, const float* __restrict__ gamma,
                                const float* __restrict__ beta, int c) {
    const int row = blockIdx.x;
    float* x = t + static_cast<long long>(row) * c;
    __shared__ float scratch[kBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < c; i += blockDim.x) sum += x[i];
    float total = 0.0f;
    blockSum(scratch, sum, &total);
    const float mean = total / static_cast<float>(c);
    float var = 0.0f;
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const float d = x[i] - mean;
        var += d * d;
    }
    float varSum = 0.0f;
    blockSum(scratch, var, &varSum);
    const float inv = 1.0f / sqrtf(varSum / static_cast<float>(c) + 1e-5f);
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        x[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
    }
}

// One block per board cell. The strides also cover token-major attention rows.
__global__ void rmsNormKernel(const float* src, float* dst, const float* scale,
                              int channels, int stride, bool silu) {
    const int cell = blockIdx.x;
    const long long base = silu ? cell : static_cast<long long>(cell) * channels;
    __shared__ float scratch[kBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        const float x = src[base + static_cast<long long>(c) * stride];
        sum += x * x;
    }
    float total;
    blockSum(scratch, sum, &total);
    const float inv = rsqrtf(total / channels + 1e-5f);
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        const auto index = base + static_cast<long long>(c) * stride;
        const float x = src[index] * inv * scale[c];
        dst[index] = silu ? x / (1.0f + expf(-x)) : x;
    }
}

__global__ void swiGluKernel(float* up, const float* gate, const float* upBias,
                             const float* gateBias, int width, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int c = i % width;
        const float g = gate[i] + gateBias[c];
        up[i] = (up[i] + upBias[c]) * g / (1.0f + expf(-g));
    }
}

// QKV [n][c] -> per (batch, head) contiguous [81][unit].
__global__ void splitHeadsKernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v, float* __restrict__ qh,
                                 float* __restrict__ kh, float* __restrict__ vh,
                                 int batch, int heads, int unit) {
    const int c = heads * unit;
    const long long total = static_cast<long long>(batch) * kCells * c;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(idx % c);
        const long long t = idx / c;
        const int cell = static_cast<int>(t % kCells);
        const int b = static_cast<int>(t / kCells);
        const int h = o / unit;
        const long long dst = ((static_cast<long long>(b) * heads + h) * kCells + cell) * unit +
                              (o % unit);
        const long long src = t * c + o;
        qh[dst] = q[src];
        kh[dst] = k[src];
        vh[dst] = v[src];
    }
}

__global__ void unpackQkvKernel(const float* packed, const float* bias, float* q, float* k,
                                float* v, int cells, int heads, int unit) {
    const int channels = heads * unit;
    const long long count = static_cast<long long>(cells) * channels;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int c = i % channels;
        const long long token = i / channels;
        const long long dst = ((token / kCells * heads + c / unit) * kCells +
                               token % kCells) * unit + c % unit;
        const long long src = token * 3 * channels + c;
        q[dst] = packed[src] + bias[c];
        k[dst] = packed[src + channels] + bias[c + channels];
        v[dst] = packed[src + 2 * channels] + bias[c + 2 * channels];
    }
}

__global__ void addTokenGlobalsKernel(float* tokens, const float* projection,
                                      int channels, int batch, long long count) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        tokens[i] += projection[i % channels * batch + i / channels / kCells];
    }
}

__global__ void mergeHeadsKernel(const float* __restrict__ att, float* __restrict__ t,
                                 int batch, int heads, int unit) {
    const int c = heads * unit;
    const long long total = static_cast<long long>(batch) * kCells * c;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(idx % c);
        const long long j = idx / c;
        const int cell = static_cast<int>(j % kCells);
        const int b = static_cast<int>(j / kCells);
        const int h = o / unit;
        t[idx] = att[((static_cast<long long>(b) * heads + h) * kCells + cell) * unit + (o % unit)];
    }
}

// Scores [batch*heads][81][81] += relative bias, then row softmax.
__global__ void biasSoftmaxKernel(float* __restrict__ scores, const float* __restrict__ bias,
                                  int heads) {
    const long long row = blockIdx.x;                 // (batch*heads)*81 + query
    const int query = static_cast<int>(row % kCells);
    const int head = static_cast<int>((row / kCells) % heads);
    float* s = scores + row * kCells;
    const float* table = bias + static_cast<long long>(head) * 17 * 17;
    const int qy = query / 9;
    const int qx = query % 9;
    for (int j = threadIdx.x; j < kCells; j += blockDim.x) {
        s[j] += table[(qy - j / 9 + 8) * 17 + (qx - j % 9 + 8)];
    }
    __syncthreads();
    __shared__ float scratch[128];
    float peak = -1e30f;
    for (int j = threadIdx.x; j < kCells; j += blockDim.x) peak = fmaxf(peak, s[j]);
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float top = scratch[0];
    float total = 0.0f;
    for (int j = threadIdx.x; j < kCells; j += blockDim.x) {
        const float e = expf(s[j] - top);
        s[j] = e;
        total += e;
    }
    __syncthreads();
    float sum = 0.0f;
    blockSum(scratch, total, &sum);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < kCells; j += blockDim.x) s[j] *= inv;
}

__global__ void cellMassKernel(const float* __restrict__ perCell, float* __restrict__ mass,
                               long long n) {
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n; j += static_cast<long long>(gridDim.x) * blockDim.x) {
        float sum = 0.0f;
        for (int d = 0; d < 9; ++d) sum += perCell[static_cast<long long>(d) * n + j];
        mass[j] = sum;
    }
}

__global__ void softmaxCellsKernel(float* __restrict__ mass, int batch) {
    float* m = mass + static_cast<long long>(blockIdx.x) * kCells;
    __shared__ float scratch[128];
    float peak = -1e30f;
    for (int i = threadIdx.x; i < kCells; i += blockDim.x) peak = fmaxf(peak, m[i]);
    scratch[threadIdx.x] = peak;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float top = scratch[0];
    float total = 0.0f;
    for (int i = threadIdx.x; i < kCells; i += blockDim.x) {
        const float e = expf(m[i] - top);
        m[i] = e;
        total += e;
    }
    __syncthreads();
    float sum = 0.0f;
    blockSum(scratch, total, &sum);
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < kCells; i += blockDim.x) m[i] *= inv;
    (void)batch;
}

// The value head's pool: `pools` is 1 for format 6 (mean only, KataGo's shape)
// and 5 for format 5 (mean/max/min/std/policy-weighted through a folded affine).
// Old models have to keep playing at the strength they were rated at, so both
// paths live here; only the mean one is written by the trainer now.
__global__ void poolKernel(const float* __restrict__ v, const float* __restrict__ mass,
                           const float* __restrict__ gt, const float* __restrict__ znScale,
                           const float* __restrict__ znBias, float* __restrict__ z, int batch,
                           int vc, int g, int pools) {
    const int b = blockIdx.x;
    const int c = threadIdx.x;
    const long long n = static_cast<long long>(batch) * kCells;
    const int width = pools * vc + g;
    float* row = z + static_cast<long long>(b) * width;
    if (c < vc) {
        const float* base = v + static_cast<long long>(c) * n + static_cast<long long>(b) * kCells;
        float sum = 0.0f;
        for (int i = 0; i < kCells; ++i) sum += base[i];
        if (pools == 1) {
            row[c] = sum / static_cast<float>(kCells);
        } else {
            const float* weights = mass + static_cast<long long>(b) * kCells;
            float peak = -1e30f, trough = 1e30f, weighted = 0.0f;
            for (int i = 0; i < kCells; ++i) {
                const float value = base[i];
                peak = fmaxf(peak, value);
                trough = fminf(trough, value);
                weighted += weights[i] * value;
            }
            const float mean = sum / static_cast<float>(kCells);
            float variance = 0.0f;
            for (int i = 0; i < kCells; ++i) {
                const float d = base[i] - mean;
                variance += d * d;
            }
            row[c] = mean;
            row[vc + c] = peak;
            row[2 * vc + c] = trough;
            row[3 * vc + c] = sqrtf(variance / static_cast<float>(kCells));
            row[4 * vc + c] = weighted;
        }
    }
    if (c < g) row[pools * vc + c] = gt[static_cast<long long>(c) * batch + b];
    if (pools > 1) {
        // The folded affine covered the whole width, globals included, so it runs
        // after they are written.
        __syncthreads();
        for (int i = c; i < width; i += blockDim.x) row[i] = row[i] * znScale[i] + znBias[i];
    }
}

// Format 7 pools the full activated trunk and its nonlinear projection.
__global__ void dualPoolKernel(const float* trunk, const float* projected, const float* globals,
                               float* z, int batch, int channels, int projectedWidth, int g) {
    const int b = blockIdx.x;
    const int width = channels + projectedWidth + g;
    float* row = z + static_cast<long long>(b) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        if (c >= channels + projectedWidth) {
            row[c] = globals[(c - channels - projectedWidth) * batch + b];
        } else {
            const bool direct = c < channels;
            const int channel = direct ? c : c - channels;
            const float* source = (direct ? trunk : projected) +
                                  (static_cast<long long>(channel) * batch + b) * kCells;
            float sum = 0.0f;
            for (int i = 0; i < kCells; ++i) sum += source[i];
            row[c] = sum / kCells;
        }
    }
}

// hidden [H][batch] -> value / score.  One block per position, H threads.
__global__ void valueOutKernel(const float* __restrict__ hidden, const float* __restrict__ wOut,
                               float bOut, const float* __restrict__ wScore, float bScore,
                               float* __restrict__ value, float* __restrict__ score,
                               int batch, const float* scoreHidden) {
    const int b = blockIdx.x;
    const int h = threadIdx.x;
    extern __shared__ float scratch[];
    const float hv = hidden[static_cast<long long>(h) * batch + b];
    __syncthreads();
    scratch[h] = hv * wOut[h];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (h < stride) scratch[h] += scratch[h + stride];
        __syncthreads();
    }
    const float v = scratch[0];
    __syncthreads();
    scratch[h] = (scoreHidden ? scoreHidden[static_cast<long long>(h) * batch + b] : hv) * wScore[h];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (h < stride) scratch[h] += scratch[h + stride];
        __syncthreads();
    }
    const float s = scratch[0];
    if (h == 0) {
        value[b] = 1.0f / (1.0f + expf(-(v + bOut)));
        score[b] = tanhf(s + bScore) * kScoreScale;
    }
}

// Policy logits: per-cell digits plus the globals-dependent digit bias.
__global__ void digitBiasKernel(const float* __restrict__ perCell, const float* __restrict__ digit,
                                float* __restrict__ logits, long long n) {
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n; j += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(j / kCells);
        const int cell = static_cast<int>(j % kCells);
        for (int d = 0; d < 9; ++d) {
            logits[static_cast<long long>(b) * 729 + cell * 9 + d] =
                perCell[static_cast<long long>(d) * n + j] + digit[b * 9 + d];
        }
    }
}

} // namespace

// Ownership: the head's three classes per cell are channel-major ([class][cell]),
// so one thread reads them with a stride of `cells` and writes the expected
// score of that cell.  Class 0 is the opponent, 1 neutral, 2 the side to move;
// the padded rows the file carries are zero weights and take no part.
__global__ void ownershipValueKernel(const float* __restrict__ logits,
                                     float* __restrict__ out, long long cells) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < cells;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float theirs = logits[i];
        const float neutral = logits[cells + i];
        const float mine = logits[2 * cells + i];
        const float peak = fmaxf(mine, fmaxf(theirs, neutral));
        const float eMine = expf(mine - peak);
        const float eNeutral = expf(neutral - peak);
        const float eTheirs = expf(theirs - peak);
        out[i] = (eMine - eTheirs) / (eMine + eNeutral + eTheirs);
    }
}

struct CudaNbtftNet::Impl {
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    bool ready = false;
    // SHUYI_LEGACY_ATTN=1 reproduces the attention block as it was before the
    // 2026-12-07 bias fix (q/k/v biases dropped, bias added channel-major), so a
    // match can measure what that bug cost without keeping a second binary.
    bool legacyAttn = false;
    std::string device;

    int planes = 37;
    int globals = 24;
    int channels = 256;
    int mid = 128;
    int heads = 8;
    int unit = 32;
    int stemKernel = 5;
    std::vector<std::uint8_t> kinds;
    int nbtCount = 0;
    int attnCount = 0;
    NbtftWeights w;   // host copy

    float* dZero = nullptr;
    float *dStemW = nullptr, *dStemScale = nullptr, *dStemBias = nullptr;
    float *dStemGlobW = nullptr, *dStemGlobB = nullptr;
    struct DNbt {
        float *downW, *downB, *conv1W, *conv1B, *conv2W, *conv2B, *upW, *upB;
        float *downNorm, *upNorm;
    };
    struct DAttn {
        float *globW, *globB, *ln1G, *ln1B, *ln2G, *ln2B;
        float *qW, *qB, *kW, *kB, *vW, *vB, *outW, *outB, *ff1W, *ff1B, *ff2W, *ff2B;
        float *relBias, *gateW, *gateB, *qkvW, *qkvB;
    };
    std::vector<DNbt> dNbt;
    std::vector<DAttn> dAttn;
    float *dPolScale = nullptr, *dPolBias = nullptr, *dPolCellW = nullptr, *dPolCellB = nullptr;
    float *dPolGlobW = nullptr, *dPolGlobB = nullptr, *dPolMixScale = nullptr;
    float *dPolMixBias = nullptr, *dPolOutW = nullptr, *dPolOutB = nullptr;
    float *dPolDigitW = nullptr, *dPolDigitB = nullptr;
    float *dValScale = nullptr, *dValBias = nullptr, *dValConvW = nullptr, *dValConvB = nullptr;
    float *dValZnScale = nullptr, *dValZnBias = nullptr;
    float *dValFc1W = nullptr, *dValFc1B = nullptr;
    float *dScoreFc1W = nullptr, *dScoreFc1B = nullptr;
    float* dSearchErrorW = nullptr;
    float *dValOutW = nullptr, *dValOutB = nullptr, *dValScoreW = nullptr, *dValScoreB = nullptr;
    // Ownership head (3 classes stored in kOwnFileRows rows).
    float *dOwnScale = nullptr, *dOwnBias = nullptr, *dOwnW = nullptr, *dOwnB = nullptr;
    float* dOwnCell = nullptr;    // [kOwnFileRows * n]
    float* dOwnValue = nullptr;   // [n]
    float* hOwnValue = nullptr;   // [batch * 81]

    int batch = 0;
    int batchCapacity = 0;
    long long n = 0;
    float *dIn = nullptr, *dGlobalsT = nullptr, *dProj = nullptr;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dWide = nullptr;
    float *dMid = nullptr;   // bottleneck activation, kept for the nested kind
    float *dCol = nullptr;
    float *dTok = nullptr, *dTok2 = nullptr, *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    float *dQh = nullptr, *dKh = nullptr, *dVh = nullptr, *dScores = nullptr, *dAtt = nullptr;
    float *dPerCell = nullptr, *dMass = nullptr, *dValueMap = nullptr;
    float *dZ = nullptr, *dHidden = nullptr, *dScoreHidden = nullptr;
    int valueWidth() const { return (w.wideHeads ? channels : 0) + w.valuePools * w.poolChannels() + globals; }
    void runValueMlp();
    float *dLogits = nullptr, *dValue = nullptr, *dScore = nullptr;
    float *hLogits = nullptr, *hValue = nullptr, *hScore = nullptr;
    std::vector<float> hSearchError;
    std::vector<float> hGlobalsT, hDigit;

    void release();
    bool allocateFor(int batch, std::string* error);
    void gemm(int m, int n_, int k, const float* a, int lda, const float* b, int ldb, float* c,
              int ldc);
    // Same product without the A transpose, for callers whose left operand is
    // already (m x k) in memory.
    void gemmNoTranspose(int m, int n_, int k, const float* a, int lda, const float* b, int ldb,
                         float* c, int ldc);
    void conv(const float* x, int cin, int cout, int k, const float* wgt, const float* bias,
              float* y, int act);
    void runBlockNbt(const DNbt& block, bool nested);
    void runBlockAttn(const DAttn& block, float* spatial, int channels, bool tokens = false);
    void runBlockNestedTf(const DNbt& block, int firstLayer);
};

namespace {
constexpr int kScratchCount = 40;

template <typename T>
void pushUnique(std::vector<void*>& seen, T*& pointer) {
    if (pointer) {
        bool found = false;
        for (void* p : seen) found = found || (p == reinterpret_cast<void*>(pointer));
        if (!found) seen.push_back(reinterpret_cast<void*>(pointer));
    }
    pointer = nullptr;
}
} // namespace

void CudaNbtftNet::Impl::release() {
    std::vector<void*> seen;
    pushUnique(seen, dZero);
    pushUnique(seen, dStemW);
    pushUnique(seen, dStemScale);
    pushUnique(seen, dStemBias);
    pushUnique(seen, dStemGlobW);
    pushUnique(seen, dStemGlobB);
    for (auto& b : dNbt) {
        pushUnique(seen, b.downNorm);
        pushUnique(seen, b.upNorm);
        pushUnique(seen, b.downW);
        pushUnique(seen, b.downB);
        pushUnique(seen, b.conv1W);
        pushUnique(seen, b.conv1B);
        pushUnique(seen, b.conv2W);
        pushUnique(seen, b.conv2B);
        pushUnique(seen, b.upW);
        pushUnique(seen, b.upB);
    }
    dNbt.clear();
    for (auto& b : dAttn) {
        pushUnique(seen, b.globW);
        pushUnique(seen, b.globB);
        pushUnique(seen, b.ln1G);
        pushUnique(seen, b.ln1B);
        pushUnique(seen, b.ln2G);
        pushUnique(seen, b.ln2B);
        pushUnique(seen, b.qW);
        pushUnique(seen, b.qB);
        pushUnique(seen, b.kW);
        pushUnique(seen, b.kB);
        pushUnique(seen, b.vW);
        pushUnique(seen, b.vB);
        pushUnique(seen, b.outW);
        pushUnique(seen, b.outB);
        pushUnique(seen, b.ff1W);
        pushUnique(seen, b.ff1B);
        pushUnique(seen, b.ff2W);
        pushUnique(seen, b.ff2B);
        pushUnique(seen, b.gateW);
        pushUnique(seen, b.gateB);
        pushUnique(seen, b.qkvW);
        pushUnique(seen, b.qkvB);
        pushUnique(seen, b.relBias);
    }
    dAttn.clear();
    pushUnique(seen, dPolScale);
    pushUnique(seen, dPolBias);
    pushUnique(seen, dPolCellW);
    pushUnique(seen, dPolCellB);
    pushUnique(seen, dPolGlobW);
    pushUnique(seen, dPolGlobB);
    pushUnique(seen, dPolMixScale);
    pushUnique(seen, dPolMixBias);
    pushUnique(seen, dPolOutW);
    pushUnique(seen, dPolOutB);
    pushUnique(seen, dPolDigitW);
    pushUnique(seen, dPolDigitB);
    pushUnique(seen, dValScale);
    pushUnique(seen, dValBias);
    pushUnique(seen, dValConvW);
    pushUnique(seen, dValConvB);
    pushUnique(seen, dValZnScale);
    pushUnique(seen, dValZnBias);
    pushUnique(seen, dValFc1W);
    pushUnique(seen, dValFc1B);
    pushUnique(seen, dSearchErrorW);
    pushUnique(seen, dValOutW);
    pushUnique(seen, dValOutB);
    pushUnique(seen, dValScoreW);
    pushUnique(seen, dValScoreB);
    pushUnique(seen, dIn);
    pushUnique(seen, dGlobalsT);
    pushUnique(seen, dProj);
    pushUnique(seen, dA);
    pushUnique(seen, dB);
    pushUnique(seen, dC);
    pushUnique(seen, dD);
    pushUnique(seen, dWide);
    pushUnique(seen, dCol);
    pushUnique(seen, dTok);
    pushUnique(seen, dTok2);
    pushUnique(seen, dQ);
    pushUnique(seen, dK);
    pushUnique(seen, dV);
    pushUnique(seen, dQh);
    pushUnique(seen, dKh);
    pushUnique(seen, dVh);
    pushUnique(seen, dScores);
    pushUnique(seen, dAtt);
    pushUnique(seen, dPerCell);
    pushUnique(seen, dMass);
    pushUnique(seen, dValueMap);
    pushUnique(seen, dZ);
    pushUnique(seen, dHidden);
    pushUnique(seen, dScoreHidden);
    pushUnique(seen, dScoreFc1W);
    pushUnique(seen, dScoreFc1B);
    pushUnique(seen, dLogits);
    pushUnique(seen, dValue);
    pushUnique(seen, dScore);
    pushUnique(seen, dOwnScale);
    pushUnique(seen, dOwnBias);
    pushUnique(seen, dOwnW);
    pushUnique(seen, dOwnB);
    pushUnique(seen, dOwnCell);
    pushUnique(seen, dOwnValue);
    for (void* p : seen) cudaFree(p);
    delete[] hLogits;
    delete[] hValue;
    delete[] hScore;
    delete[] hOwnValue;
    hLogits = hValue = hScore = nullptr;
    hOwnValue = nullptr;
    batch = 0;
    batchCapacity = 0;
    n = 0;
}

namespace {
void upload(float*& destination, const std::vector<float>& values, const char* name) {
    if (values.empty()) return;
    const std::size_t bytes = values.size() * sizeof(float);
    checkCuda(cudaMalloc(&destination, bytes), name);
    checkCuda(cudaMemcpy(destination, values.data(), bytes, cudaMemcpyHostToDevice), name);
}
} // namespace

bool CudaNbtftNet::Impl::allocateFor(int requestedBatch, std::string* error) {
    batch = requestedBatch;
    n = static_cast<long long>(batch) * kCells;
    // The live batch shrinks and grows as games terminate or fork. Keep the
    // allocation for the largest batch, but use the live size as the stride.
    if (batch <= batchCapacity) return true;
    batchCapacity = 0;
    std::vector<void*> old;
    float* scratch[] = {dIn, dGlobalsT, dProj, dA, dB, dC, dD, dWide, dCol, dTok, dTok2,
                        dQ, dK, dV, dQh, dKh, dVh, dScores, dAtt, dPerCell, dMass,
                        dValueMap, dZ, dHidden, dScoreHidden, dLogits, dValue, dScore, dMid, dOwnCell,
                        dOwnValue};
    for (float* p : scratch) {
        if (p) old.push_back(p);
    }
    for (void* p : old) cudaFree(p);
    dIn = dGlobalsT = dProj = dA = dB = dC = dD = dWide = dCol = nullptr;
    dTok = dTok2 = dQ = dK = dV = dQh = dKh = dVh = dScores = dAtt = nullptr;
    dPerCell = dMass = dValueMap = dZ = dHidden = dScoreHidden = dLogits = dValue = dScore = nullptr;
    dMid = nullptr;
    dOwnCell = dOwnValue = nullptr;
    delete[] hLogits;
    delete[] hValue;
    delete[] hScore;
    delete[] hOwnValue;
    hLogits = hValue = hScore = hOwnValue = nullptr;

    const long long nc = n * channels;
    const long long nm = n * mid;
    const long long maxCol = std::max<long long>(
        static_cast<long long>(planes) * stemKernel * stemKernel * n,
        static_cast<long long>(mid) * 9 * n);
    auto alloc = [&](float** p, long long count) {
        if (const cudaError_t status = cudaMalloc(p, count * sizeof(float)); status != cudaSuccess) {
            if (error) *error = std::string("cudaMalloc scratch: ") + cudaGetErrorString(status);
            return false;
        }
        return true;
    };
    bool ok = alloc(&dIn, static_cast<long long>(planes) * n) &&
              alloc(&dGlobalsT, static_cast<long long>(globals) * batch) &&
              alloc(&dProj, static_cast<long long>(channels) * batch) &&
              alloc(&dA, nc) && alloc(&dB, nc) && alloc(&dC, nm) && alloc(&dD, nm) &&
              alloc(&dMid, nm) &&
              alloc(&dWide, 3 * nc) && alloc(&dCol, maxCol) &&
              // The stem also uses dTok for transposed input, even on narrow test networks.
              alloc(&dTok, n * std::max(planes, channels)) &&
              alloc(&dTok2, nc) && alloc(&dQ, nc) && alloc(&dK, nc) &&
              alloc(&dV, nc) && alloc(&dQh, nc) && alloc(&dKh, nc) && alloc(&dVh, nc) &&
              alloc(&dAtt, nc) &&
              alloc(&dScores, static_cast<long long>(batch) * heads * kCells * kCells) &&
              alloc(&dPerCell, 9 * n) && alloc(&dMass, n) &&
              alloc(&dValueMap, static_cast<long long>(w.poolChannels()) * n) &&
              alloc(&dZ, static_cast<long long>(batch) * valueWidth()) &&
              alloc(&dHidden, static_cast<long long>(batch) * w.hiddenWidth()) &&
              (!w.wideHeads || alloc(&dScoreHidden, static_cast<long long>(batch) * w.hiddenWidth())) &&
              alloc(&dLogits, static_cast<long long>(batch) * 729) &&
              alloc(&dValue, batch) && alloc(&dScore, batch) &&
              alloc(&dOwnCell, static_cast<long long>(kOwnFileRows) * n) &&
              alloc(&dOwnValue, n);
    if (!ok) {
        batch = 0;
        n = 0;
        return false;
    }
    hLogits = new float[static_cast<std::size_t>(batch) * 729];
    hValue = new float[batch];
    hScore = new float[batch];
    hOwnValue = new float[static_cast<std::size_t>(batch) * kCells];
    batchCapacity = batch;
    return true;
}

void CudaNbtftNet::Impl::gemm(int m, int n_, int k, const float* a, int lda, const float* b,
                              int ldb, float* c, int ldc) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status =
        cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n_, k, &alpha, a, lda, b, ldb, &beta, c,
                    ldc);
    checkBlas(status, "cublasSgemm");
}

void CudaNbtftNet::Impl::gemmNoTranspose(int m, int n_, int k, const float* a, int lda,
                                         const float* b, int ldb, float* c, int ldc) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status =
        cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n_, k, &alpha, a, lda, b, ldb, &beta, c,
                    ldc);
    checkBlas(status, "cublasSgemm");
}

// y[cout][n] = W . x + bias, optionally followed by mish.  W is [cout][cin*k*k].
void CudaNbtftNet::Impl::conv(const float* x, int cin, int cout, int k, const float* wgt,
                              const float* bias, float* y, int act) {
    const int kk = k * k;
    if (k == 1) {
        // A 1x1 convolution is a plain GEMM on the activation buffer.  x is
        // [cin][n], which as a column-major matrix is (n x cin) with ld = n --
        // already the (m x k) the product needs, so the im2col copy would only
        // duplicate several megabytes.  Eleven of the fifteen convolutions per
        // evaluation are 1x1, and the copy was measurable.
        gemmNoTranspose(static_cast<int>(n), cout, cin, x, static_cast<int>(n), wgt, cin, y,
                        static_cast<int>(n));
    } else {
        const long long work = static_cast<long long>(cin) * kk * n;
        im2colKernel<<<static_cast<int>(std::min<long long>((work + kBlock - 1) / kBlock, 4096)),
                       kBlock, 0, stream>>>(x, dCol, cin, static_cast<int>(n), k);
        gemm(static_cast<int>(n), cout, cin * kk, dCol, cin * kk, wgt, cin * kk, y,
             static_cast<int>(n));
    }
    if (bias || act) {
        const long long total = static_cast<long long>(cout) * n;
        biasActKernel<<<static_cast<int>((total + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            y, bias ? bias : dZero, cout, static_cast<int>(n), act);
    }
}

void CudaNbtftNet::Impl::runBlockNbt(const DNbt& b, bool nested) {
    const int C = channels;
    const int M = mid;
    const long long nc = static_cast<long long>(C) * n;
    const long long nm = static_cast<long long>(M) * n;
    // mish on the block input, then the bottleneck.
    copyAsync(dB, dA, nc * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    mishKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(dB, nc);
    conv(dB, C, M, 1, b.downW, b.downB, nested ? dMid : dC, 1);
    conv(nested ? dMid : dC, M, M, 3, b.conv1W, b.conv1B, dD, 1);
    conv(dD, M, M, 3, b.conv2W, b.conv2B, dC, 1);
    if (nested) {
        // The inner residual: kind 1 adds the bottleneck activation back before
        // the up-projection (see NestedNbtBlock in training/arch_nbtft.py).
        addInPlaceKernel<<<static_cast<int>((nm + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            dC, dMid, nm);
    }
    conv(dC, M, C, 1, b.upW, b.upB, dTok2, 0);
    addInPlaceKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(dA, dTok2,
                                                                                         nc);
    (void)nm;
}

void CudaNbtftNet::Impl::runBlockAttn(const DAttn& b, float* spatial, int C, bool tokens) {
    const int unit = C / heads;
    const bool gated = b.gateW != nullptr;
    const bool legacy = legacyAttn && !gated;
    const long long nc = static_cast<long long>(C) * n;
    const int cells = static_cast<int>(n);
    const int blocks = static_cast<int>((nc + kBlock - 1) / kBlock);
    const int globalBlocks = (C * batch + kBlock - 1) / kBlock;
    if (tokens) {
        projectKernel<<<globalBlocks, kBlock, 0, stream>>>(
            dProj, b.globW, b.globB, dGlobalsT, C, globals, batch);
        addTokenGlobalsKernel<<<blocks, kBlock, 0, stream>>>(dTok, dProj, C, batch, nc);
        rmsNormKernel<<<cells, kBlock, 0, stream>>>(dTok, dTok2, b.ln1G, C, 1, false);
    } else {
        addProjFromGlobalsKernel<<<globalBlocks, kBlock, 0, stream>>>(
            spatial, b.globW, b.globB, dGlobalsT, C, globals, batch, cells);
        toTokensKernel<<<blocks, kBlock, 0, stream>>>(spatial, dTok, C, cells);
        toTokensKernel<<<blocks, kBlock, 0, stream>>>(spatial, dTok2, C, cells);
        layerNormKernel<<<cells, kBlock, 0, stream>>>(dTok2, b.ln1G, b.ln1B, C);
    }
    if (b.qkvW) {
        gemm(3 * C, cells, C, b.qkvW, C, dTok2, C, dWide, 3 * C);
        unpackQkvKernel<<<blocks, kBlock, 0, stream>>>(
            dWide, b.qkvB, dQh, dKh, dVh, cells, heads, unit);
    } else {
        gemm(C, cells, C, b.qW, C, dTok2, C, dQ, C);
        gemm(C, cells, C, b.kW, C, dTok2, C, dK, C);
        gemm(C, cells, C, b.vW, C, dTok2, C, dV, C);
        const int qkvBlocks = static_cast<int>(((static_cast<long long>(C) * cells) + kBlock - 1) / kBlock);
        if (!legacy) {
            biasActTokenKernel<<<qkvBlocks, kBlock, 0, stream>>>(dQ, b.qB, C, cells, 0);
            biasActTokenKernel<<<qkvBlocks, kBlock, 0, stream>>>(dK, b.kB, C, cells, 0);
            biasActTokenKernel<<<qkvBlocks, kBlock, 0, stream>>>(dV, b.vB, C, cells, 0);
        }
        splitHeadsKernel<<<static_cast<int>(((static_cast<long long>(batch) * kCells * C) + kBlock - 1) / kBlock),
                           kBlock, 0, stream>>>(dQ, dK, dV, dQh, dKh, dVh, batch, heads, unit);
    }
    // scores per (batch, head)
    const float beta = 0.0f;
    const long long stride = static_cast<long long>(kCells) * unit;
    // S^T = K^T Q, not Q^T K: cuBLAS writes column-major, and with the operands
    // this way round one query's 81 key scores are contiguous, which is what the
    // bias+softmax kernel walks.  alpha carries the 1/sqrt(unit) scaling -- the
    // CPU divides the dot products by it, and a missing factor here peaks the
    // softmax without changing any single dot product, which is why it looks like
    // a plausible network rather than a bug.
    const float scoreScale = 1.0f / std::sqrt(static_cast<float>(unit));
    const long long strideScores = static_cast<long long>(kCells) * kCells;
    {
        const cublasStatus_t st = cublasSgemmStridedBatched(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, kCells, kCells, unit, &scoreScale, dKh, unit, stride,
            dQh, unit, stride, &beta, dScores, kCells, strideScores, batch * heads);
        checkBlas(st, "scores cublasSgemmStridedBatched");
    }
    biasSoftmaxKernel<<<static_cast<long long>(batch) * heads * kCells, 128, 0, stream>>>(
        dScores, b.relBias, heads);
    const float one = 1.0f;
    {
        // attended = P * V.  dScores already holds P as (keys x queries), which is
        // the shape op(B) needs with no transpose; asking for OP_T here would
        // multiply by P^T and quietly attend to the wrong axis.
        const cublasStatus_t st = cublasSgemmStridedBatched(
            blas, CUBLAS_OP_N, CUBLAS_OP_N, unit, kCells, kCells, &one, dVh, unit, stride,
            dScores, kCells, strideScores, &beta, dAtt, unit, stride, batch * heads);
        checkBlas(st, "attend cublasSgemmStridedBatched");
    }
    mergeHeadsKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        dAtt, dTok2, batch, heads, unit);
    // tokens += out(attended)
    gemm(C, cells, C, b.outW, C, dTok2, C, dQ, C);
    if (legacy) {
        biasActKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            dQ, b.outB, C, cells, 0);
    } else {
        biasActTokenKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            dQ, b.outB, C, cells, 0);
    }
    addInPlaceKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(dTok, dQ,
                                                                                         nc);
    // FFN on LN2(tokens)
    if (gated) {
        rmsNormKernel<<<cells, kBlock, 0, stream>>>(dTok, dTok2, b.ln2G, C, 1, false);
    } else {
        copyAsync(dTok2, dTok, nc * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        layerNormKernel<<<cells, kBlock, 0, stream>>>(dTok2, b.ln2G, b.ln2B, C);
    }
    const int width = (gated ? 3 : 2) * C;
    const int elements = width * cells;
    const int wideBlocks = (elements + kBlock - 1) / kBlock;
    gemm(width, cells, C, b.ff1W, C, dTok2, C, dWide, width);
    if (gated) {
        float* gate = dWide + elements;
        gemm(width, cells, C, b.gateW, C, dTok2, C, gate, width);
        swiGluKernel<<<wideBlocks, kBlock, 0, stream>>>(dWide, gate, b.ff1B, b.gateB, width, elements);
    } else if (legacy) {
        biasActKernel<<<wideBlocks, kBlock, 0, stream>>>(dWide, b.ff1B, width, cells, 1);
    } else {
        biasActTokenKernel<<<wideBlocks, kBlock, 0, stream>>>(dWide, b.ff1B, width, cells, 1);
    }
    gemm(C, cells, width, b.ff2W, width, dWide, width, dQ, C);
    if (legacy) {
        biasActKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            dQ, b.ff2B, C, cells, 0);
    } else {
        biasActTokenKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            dQ, b.ff2B, C, cells, 0);
    }
    addInPlaceKernel<<<static_cast<int>((nc + kBlock - 1) / kBlock), kBlock, 0, stream>>>(dTok, dQ,
                                                                                         nc);
    if (!tokens)
        fromTokensKernel<<<blocks, kBlock, 0, stream>>>(dTok, spatial, C, cells);
}

void CudaNbtftNet::Impl::runBlockNestedTf(const DNbt& block, int firstLayer) {
    const int cells = static_cast<int>(n);
    rmsNormKernel<<<cells, kBlock, 0, stream>>>(dA, dB, block.downNorm, channels, cells, true);
    conv(dB, channels, mid, 1, block.downW, block.downB, dMid, 0);
    const int tokenBlocks = (cells * mid + kBlock - 1) / kBlock;
    toTokensKernel<<<tokenBlocks, kBlock, 0, stream>>>(dMid, dTok, mid, cells);
    for (int layer = 0; layer < 3; ++layer)
        runBlockAttn(dAttn[firstLayer + layer], nullptr, mid, true);
    fromTokensKernel<<<tokenBlocks, kBlock, 0, stream>>>(dTok, dMid, mid, cells);
    rmsNormKernel<<<cells, kBlock, 0, stream>>>(dMid, dC, block.upNorm, mid, cells, true);
    conv(dC, mid, channels, 1, block.upW, block.upB, dB, 0);
    const long long count = n * channels;
    addInPlaceKernel<<<(count + kBlock - 1) / kBlock, kBlock, 0, stream>>>(dA, dB, count);
}

CudaNbtftNet::CudaNbtftNet() : impl_(new Impl()) {}
CudaNbtftNet::~CudaNbtftNet() {
    if (impl_) {
        impl_->release();
        if (impl_->blas) cublasDestroy(impl_->blas);
        if (impl_->stream) cudaStreamDestroy(impl_->stream);
    }
}

bool CudaNbtftNet::available(std::string* reason) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        if (reason) *reason = "no CUDA device";
        return false;
    }
    return true;
}

bool CudaNbtftNet::loaded() const { return impl_ && impl_->ready; }
int CudaNbtftNet::inputPlanes() const { return impl_->planes; }
int CudaNbtftNet::globalFeatures() const { return impl_->globals; }
int CudaNbtftNet::channels() const { return impl_->channels; }
const std::string& CudaNbtftNet::deviceName() const { return impl_->device; }

bool CudaNbtftNet::load(const std::string& path, std::string* error) try {
    NbtftNet cpu;
    if (!cpu.load(path, error)) return false;
    // Construct the replacement separately so a failed upload leaves the old model usable.
    CudaNbtftNet replacement;
    Impl& d = *replacement.impl_;
    d.planes = cpu.inputPlanes();
    d.globals = cpu.globalFeatures();
    d.channels = cpu.channels();
    d.mid = cpu.middle();
    d.heads = cpu.heads();
    d.unit = d.channels / d.heads;
    d.stemKernel = cpu.stemKernel();
    const char* legacy = std::getenv("SHUYI_LEGACY_ATTN");
    d.legacyAttn = legacy != nullptr && std::strcmp(legacy, "1") == 0;
    d.kinds = cpu.blockKinds();
    d.nbtCount = static_cast<int>(cpu.nbtCount());
    d.attnCount = static_cast<int>(cpu.attnCount());
    d.w = cpu.weights();

    checkBlas(cublasCreate(&d.blas), "cublasCreate");
    checkCuda(cudaStreamCreate(&d.stream), "cudaStreamCreate");
    checkBlas(cublasSetStream(d.blas, d.stream), "cublasSetStream");
    // TF32 tensor cores keep 10 mantissa bits.  The attention block is where that
    // shows: a conv-only 12-block 336-wide trunk agrees with the CPU to 1e-7, while
    // adding one attention block moves policy logits by ~2e-2 and the score by
    // ~0.15 (measured 2026-12-07, same weights, 52 real positions).  The CPU path is
    // the one PyTorch agrees with (5e-5), so SHUYI_TF32=0 tells a real difference
    // from a tensor-core artefact.
    const char* tf32 = std::getenv("SHUYI_TF32");
    checkBlas(cublasSetMathMode(d.blas, (tf32 != nullptr && std::strcmp(tf32, "0") == 0)
                                           ? CUBLAS_DEFAULT_MATH
                                           : CUBLAS_TF32_TENSOR_OP_MATH),
              "cublasSetMathMode");
    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp props{};
    checkCuda(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    d.device = props.name;
    {
        std::vector<float> zeros(kMaxChannels, 0.0f);
        upload(d.dZero, zeros, "upload dZero");
    }

    upload(d.dStemW, d.w.stemW, "upload dStemW");
    upload(d.dStemScale, d.w.stemScale, "upload dStemScale");
    upload(d.dStemBias, d.w.stemBias, "upload dStemBias");
    upload(d.dStemGlobW, d.w.stemGlobalW, "upload dStemGlobW");
    upload(d.dStemGlobB, d.w.stemGlobalB, "upload dStemGlobB");
    for (const auto& block : d.w.nbt) {
        auto& copy = d.dNbt.emplace_back(Impl::DNbt{});
        upload(copy.downNorm, block.downNorm, "upload downNorm");
        upload(copy.upNorm, block.upNorm, "upload upNorm");
        upload(copy.downW, block.downW, "upload downW");
        upload(copy.downB, block.downB, "upload downB");
        upload(copy.conv1W, block.conv1W, "upload conv1W");
        upload(copy.conv1B, block.conv1B, "upload conv1B");
        upload(copy.conv2W, block.conv2W, "upload conv2W");
        upload(copy.conv2B, block.conv2B, "upload conv2B");
        upload(copy.upW, block.upW, "upload upW");
        upload(copy.upB, block.upB, "upload upB");
    }
    for (const auto& block : d.w.attn) {
        auto& copy = d.dAttn.emplace_back(Impl::DAttn{});
        upload(copy.globW, block.globW, "upload globW");
        upload(copy.globB, block.globB, "upload globB");
        upload(copy.ln1G, block.ln1G, "upload ln1G");
        upload(copy.ln1B, block.ln1B, "upload ln1B");
        upload(copy.ln2G, block.ln2G, "upload ln2G");
        upload(copy.ln2B, block.ln2B, "upload ln2B");
        if (d.legacyAttn && block.gateW.empty()) {
            upload(copy.qW, block.qW, "upload qW");
            upload(copy.qB, block.qB, "upload qB");
            upload(copy.kW, block.kW, "upload kW");
            upload(copy.kB, block.kB, "upload kB");
            upload(copy.vW, block.vW, "upload vW");
            upload(copy.vB, block.vB, "upload vB");
        } else {
            auto pack = [](const auto& q, const auto& k, const auto& v) {
                std::vector<float> packed;
                packed.reserve(q.size() + k.size() + v.size());
                for (const auto* part : {&q, &k, &v})
                    packed.insert(packed.end(), part->begin(), part->end());
                return packed;
            };
            upload(copy.qkvW, pack(block.qW, block.kW, block.vW), "upload QKV weights");
            upload(copy.qkvB, pack(block.qB, block.kB, block.vB), "upload QKV biases");
        }
        upload(copy.outW, block.outW, "upload outW");
        upload(copy.outB, block.outB, "upload outB");
        upload(copy.ff1W, block.ff1W, "upload ff1W");
        upload(copy.ff1B, block.ff1B, "upload ff1B");
        upload(copy.ff2W, block.ff2W, "upload ff2W");
        upload(copy.ff2B, block.ff2B, "upload ff2B");
        upload(copy.gateW, block.gateW, "upload gateW");
        upload(copy.gateB, block.gateB, "upload gateB");
        upload(copy.relBias, block.relBias, "upload relBias");
    }
    upload(d.dPolScale, d.w.polScale, "upload dPolScale");
    upload(d.dPolBias, d.w.polBias, "upload dPolBias");
    upload(d.dPolCellW, d.w.polCellW, "upload dPolCellW");
    upload(d.dPolCellB, d.w.polCellB, "upload dPolCellB");
    upload(d.dPolGlobW, d.w.polGlobW, "upload dPolGlobW");
    upload(d.dPolGlobB, d.w.polGlobB, "upload dPolGlobB");
    upload(d.dPolMixScale, d.w.polMixScale, "upload dPolMixScale");
    upload(d.dPolMixBias, d.w.polMixBias, "upload dPolMixBias");
    upload(d.dPolOutW, d.w.polOutW, "upload dPolOutW");
    upload(d.dPolOutB, d.w.polOutB, "upload dPolOutB");
    upload(d.dPolDigitW, d.w.polDigitW, "upload dPolDigitW");
    upload(d.dPolDigitB, d.w.polDigitB, "upload dPolDigitB");
    upload(d.dValScale, d.w.valScale, "upload dValScale");
    upload(d.dValBias, d.w.valBias, "upload dValBias");
    upload(d.dValZnScale, d.w.valZnScale, "upload dValZnScale");   // empty for format 6: nullptr
    upload(d.dValZnBias, d.w.valZnBias, "upload dValZnBias");
    upload(d.dValConvW, d.w.valConvW, "upload dValConvW");
    upload(d.dValConvB, d.w.valConvB, "upload dValConvB");
    upload(d.dValFc1W, d.w.valFc1W, "upload dValFc1W");
    upload(d.dValFc1B, d.w.valFc1B, "upload dValFc1B");
    upload(d.dScoreFc1W, d.w.scoreFc1W, "upload dScoreFc1W");
    upload(d.dScoreFc1B, d.w.scoreFc1B, "upload dScoreFc1B");
    upload(d.dSearchErrorW, d.w.searchErrorW, "upload search error weights");
    upload(d.dValOutW, d.w.valOutW, "upload dValOutW");
    upload(d.dValOutB, d.w.valOutB, "upload dValOutB");
    upload(d.dValScoreW, d.w.valScoreW, "upload dValScoreW");
    upload(d.dValScoreB, d.w.valScoreB, "upload dValScoreB");
    if (d.w.hasOwnership) {
        upload(d.dOwnScale, d.w.ownScale, "upload dOwnScale");
        upload(d.dOwnBias, d.w.ownBias, "upload dOwnBias");
        upload(d.dOwnW, d.w.ownW, "upload dOwnW");
        upload(d.dOwnB, d.w.ownB, "upload dOwnB");
    }
    d.ready = true;
    impl_.swap(replacement.impl_);
    return true;
} catch (const std::exception& failure) {
    if (error) *error = failure.what();
    return false;
}

bool CudaNbtftNet::hasOwnership() const { return impl_ && impl_->ready && impl_->w.hasOwnership; }

bool CudaNbtftNet::ownership(const float* x, const float* globals, int batch, float* ownershipOut,
                             std::string* error) {
    Impl& d = *impl_;
    if (!d.ready || batch <= 0 || !d.w.hasOwnership || !ownershipOut) return false;
    // The ordinary forward with the head attached to it; `evaluate` saves the
    // trunk before the heads normalise dA in place, and the ownership head reads
    // that copy.
    std::vector<float> logits(static_cast<std::size_t>(batch) * 729);
    std::vector<float> value(static_cast<std::size_t>(batch));
    std::vector<float> score(static_cast<std::size_t>(batch));
    return evaluate(x, globals, batch, logits.data(), value.data(), score.data(), ownershipOut,
                    error);
}

bool CudaNbtftNet::evaluate(const float* x, const float* globals, int batch, float* logitsOut,
                            float* valueOut, float* scoreOut, float* ownershipOut,
                            std::string* error, float* searchErrorOut) try {
    Impl& d = *impl_;
    if (!d.ready || batch <= 0 || !x || !globals || !logitsOut || !valueOut) {
        if (error) *error = "CUDA v5 evaluation requires a loaded model and valid batch buffers";
        return false;
    }
    if (!d.allocateFor(batch, error)) return false;
    const int C = d.channels;
    const int cells = static_cast<int>(d.n);

    d.hGlobalsT.resize(static_cast<std::size_t>(d.globals) * batch);
    for (int b = 0; b < batch; ++b) {
        for (int g = 0; g < d.globals; ++g) {
            d.hGlobalsT[static_cast<std::size_t>(g) * batch + b] =
                globals[static_cast<std::size_t>(b) * d.globals + g];
        }
    }
    copyAsync(d.dGlobalsT, d.hGlobalsT.data(), d.hGlobalsT.size() * sizeof(float),
                    cudaMemcpyHostToDevice, d.stream);
    copyAsync(d.dIn, x,
                    static_cast<std::size_t>(batch) * d.planes * kCells * sizeof(float),
                    cudaMemcpyHostToDevice, d.stream);

    transposeInKernel<<<static_cast<int>(std::min<long long>(
                            (static_cast<long long>(d.planes) * cells + kBlock - 1) / kBlock, 4096)),
                        kBlock, 0, d.stream>>>(d.dIn, d.dTok, d.planes, cells);
    d.conv(d.dTok, d.planes, C, d.stemKernel, d.dStemW, nullptr, d.dA, 0);
    affineMishKernel<<<static_cast<int>((static_cast<long long>(C) * cells + kBlock - 1) / kBlock),
                       kBlock, 0, d.stream>>>(d.dA, d.dStemScale, d.dStemBias, C, cells);
    addProjFromGlobalsKernel<<<static_cast<int>(((static_cast<long long>(C) * batch) + kBlock - 1) /
                                                kBlock),
                               kBlock, 0, d.stream>>>(d.dA, d.dStemGlobW, d.dStemGlobB,
                                                      d.dGlobalsT, C, d.globals, batch, cells);

    int seenNbt = 0, seenAttn = 0;
    for (std::uint8_t kind : d.kinds) {
        if (kind == 0 || kind == 1) {
            d.runBlockNbt(d.dNbt[seenNbt++], kind == 1);
        } else if (kind == 3) {
            d.runBlockNestedTf(d.dNbt[seenNbt++], seenAttn);
            seenAttn += 3;
        } else {
            d.runBlockAttn(d.dAttn[seenAttn++], d.dA, C);
        }
    }
    // The heads normalise dA in place, so the trunk has to be saved before they
    // run or trunkOutput would hand back mish(bn(trunk)) instead of the trunk.
    copyAsync(d.dTok, d.dA, static_cast<std::size_t>(C) * cells * sizeof(float),
                    cudaMemcpyDeviceToDevice, d.stream);

    const int policyWidth = d.w.policyWidth();
    // ---- policy head -------------------------------------------------------
    affineMishKernel<<<static_cast<int>((static_cast<long long>(C) * cells + kBlock - 1) / kBlock),
                       kBlock, 0, d.stream>>>(d.dA, d.dPolScale, d.dPolBias, C, cells);
    d.conv(d.dA, C, policyWidth, 1, d.dPolCellW, d.dPolCellB, d.dTok2, 1);
    addProjFromGlobalsKernel<<<static_cast<int>(((static_cast<long long>(policyWidth) * batch) +
                                                 kBlock - 1) / kBlock),
                               kBlock, 0, d.stream>>>(d.dTok2, d.dPolGlobW, d.dPolGlobB,
                                                      d.dGlobalsT, policyWidth, d.globals,
                                                      batch, cells);
    affineMishKernel<<<static_cast<int>((static_cast<long long>(policyWidth) * cells +
                                         kBlock - 1) / kBlock), kBlock, 0, d.stream>>>(
        d.dTok2, d.dPolMixScale, d.dPolMixBias, policyWidth, cells);
    d.conv(d.dTok2, policyWidth, 9, 1, d.dPolOutW, d.dPolOutB, d.dPerCell, 0);
    d.hDigit.resize(static_cast<std::size_t>(batch) * 9);
    for (int b = 0; b < batch; ++b) {
        for (int digit = 0; digit < 9; ++digit) {
            float sum = d.w.polDigitB[digit];
            for (int g = 0; g < d.globals; ++g) {
                sum += d.w.polDigitW[static_cast<std::size_t>(digit) * d.globals + g] *
                       globals[static_cast<std::size_t>(b) * d.globals + g];
            }
            d.hDigit[static_cast<std::size_t>(b) * 9 + digit] = sum;
        }
    }
    copyAsync(d.dProj, d.hDigit.data(), d.hDigit.size() * sizeof(float),
                    cudaMemcpyHostToDevice, d.stream);
    digitBiasKernel<<<static_cast<int>((cells + kBlock - 1) / kBlock), kBlock, 0, d.stream>>>(
        d.dPerCell, d.dProj, d.dLogits, cells);

    // ---- value head --------------------------------------------------------
    // Both heads read the same trunk and each normalises it with its own folded
    // BatchNorm, and the policy head normalised dA in place.  Restore the saved
    // copy first, or the value head would normalise mush(bn_policy(h)).
    copyAsync(d.dA, d.dTok, static_cast<std::size_t>(C) * cells * sizeof(float),
                    cudaMemcpyDeviceToDevice, d.stream);
    affineMishKernel<<<static_cast<int>((static_cast<long long>(C) * cells + kBlock - 1) / kBlock),
                       kBlock, 0, d.stream>>>(d.dA, d.dValScale, d.dValBias, C, cells);
    const int poolChannels = d.w.poolChannels();
    d.conv(d.dA, C, poolChannels, 1, d.dValConvW, d.dValConvB, d.dValueMap, d.w.wideHeads);
    if (d.w.wideHeads) {
        dualPoolKernel<<<batch, kBlock, 0, d.stream>>>(d.dA, d.dValueMap, d.dGlobalsT, d.dZ,
                                                      batch, C, poolChannels, d.globals);
    } else {
        const int pools = d.w.valuePools;
        if (pools > 1) {
            cellMassKernel<<<static_cast<int>((cells + kBlock - 1) / kBlock), kBlock, 0, d.stream>>>(
                d.dPerCell, d.dMass, cells);
            softmaxCellsKernel<<<batch, 128, 0, d.stream>>>(d.dMass, batch);
        }
        poolKernel<<<batch, 128, 0, d.stream>>>(d.dValueMap, d.dMass, d.dGlobalsT, d.dValZnScale,
                                                d.dValZnBias, d.dZ, batch, poolChannels, d.globals, pools);
    }
    d.runValueMlp();

    // ---- ownership head ----------------------------------------------------
    // Also on the saved trunk, so the map arrives with the value instead of for a
    // second forward: the search keeps one per node and averages them by visits.
    // Skipped entirely when nobody asked, which is what keeps a model with the
    // head as cheap to search with as one without it.
    if (ownershipOut && d.w.hasOwnership) {
        copyAsync(d.dA, d.dTok, static_cast<std::size_t>(C) * cells * sizeof(float),
                        cudaMemcpyDeviceToDevice, d.stream);
        affineMishKernel<<<static_cast<int>((static_cast<long long>(C) * cells + kBlock - 1) /
                                            kBlock),
                           kBlock, 0, d.stream>>>(d.dA, d.dOwnScale, d.dOwnBias, C, cells);
        d.conv(d.dA, C, kOwnFileRows, 1, d.dOwnW, d.dOwnB, d.dOwnCell, 0);
        ownershipValueKernel<<<static_cast<int>((cells + kBlock - 1) / kBlock), kBlock, 0,
                               d.stream>>>(d.dOwnCell, d.dOwnValue, cells);
        copyAsync(d.hOwnValue, d.dOwnValue,
                        static_cast<std::size_t>(batch) * kCells * sizeof(float),
                        cudaMemcpyDeviceToHost, d.stream);
    }

    copyAsync(d.hLogits, d.dLogits, static_cast<std::size_t>(batch) * 729 * sizeof(float),
                    cudaMemcpyDeviceToHost, d.stream);
    copyAsync(d.hValue, d.dValue, static_cast<std::size_t>(batch) * sizeof(float),
                    cudaMemcpyDeviceToHost, d.stream);
    copyAsync(d.hScore, d.dScore, static_cast<std::size_t>(batch) * sizeof(float),
                    cudaMemcpyDeviceToHost, d.stream);
    // Reuse the policy scratch after its device-to-host copy has been queued.
    if (searchErrorOut && d.dSearchErrorW) {
        d.hSearchError.resize(batch);
        const int width = d.w.hiddenWidth();
        d.gemmNoTranspose(batch, 1, width, d.dHidden, batch, d.dSearchErrorW, width,
                          d.dLogits, batch);
        copyAsync(d.hSearchError.data(), d.dLogits,
                  static_cast<std::size_t>(batch) * sizeof(float), cudaMemcpyDeviceToHost, d.stream);
    }
    finishForward(d.stream);
    std::memcpy(logitsOut, d.hLogits, static_cast<std::size_t>(batch) * 729 * sizeof(float));
    std::memcpy(valueOut, d.hValue, static_cast<std::size_t>(batch) * sizeof(float));
    if (scoreOut) std::memcpy(scoreOut, d.hScore, static_cast<std::size_t>(batch) * sizeof(float));
    if (searchErrorOut) {
        for (int i = 0; i < batch; ++i)
            searchErrorOut[i] = d.dSearchErrorW ?
                1.0f / (1.0f + std::exp(-(d.hSearchError[i] + d.w.searchErrorB[0]))) : -1.0f;
    }
    if (ownershipOut && d.w.hasOwnership) {
        std::memcpy(ownershipOut, d.hOwnValue,
                    static_cast<std::size_t>(batch) * kCells * sizeof(float));
    }
    return true;
} catch (const std::exception& failure) {
    // Drain work already queued on this stream before returning to the caller.
    cudaStreamSynchronize(impl_->stream);
    if (error) *error = failure.what();
    return false;
}

// Debug hook: evaluate() leaves the trunk activation in dA, so running a full
// forward and copying that buffer is the whole job.  The heads run for nothing
// and that is the right trade for a hook whose only caller is the parity bench.
void CudaNbtftNet::trunkOutput(const float* x, const float* globals, int batch, float* out) {
    if (!impl_->ready || batch <= 0) return;
    // Plain locals: a thread_local object with a destructor is destroyed inside
    // the thread's exit path, and that path handed the heap a pointer it never
    // allocated on this toolchain (see nn_v5.h).  This is a debugging entry
    // point, so the allocation is not worth the risk.
    std::vector<float> logits(static_cast<std::size_t>(batch) * 729);
    std::vector<float> value(static_cast<std::size_t>(batch));
    std::vector<float> score(static_cast<std::size_t>(batch));
    std::string error;
    if (!evaluate(x, globals, batch, logits.data(), value.data(), score.data(), nullptr, &error)) {
        throw std::runtime_error(error);
    }
    copyAsync(out, impl_->dTok,
                    static_cast<std::size_t>(batch) * impl_->channels * kCells * sizeof(float),
                    cudaMemcpyDeviceToHost, impl_->stream);
    finishForward(impl_->stream);
}

void CudaNbtftNet::zOutput(const float* x, const float* globals, int batch, float* out) {
    if (!impl_->ready || batch <= 0) return;
    thread_local std::vector<float> logits;
    thread_local std::vector<float> value;
    thread_local std::vector<float> score;
    logits.resize(static_cast<std::size_t>(batch) * 729);
    value.resize(static_cast<std::size_t>(batch));
    score.resize(static_cast<std::size_t>(batch));
    std::string error;
    if (!evaluate(x, globals, batch, logits.data(), value.data(), score.data(), nullptr, &error)) {
        throw std::runtime_error(error);
    }
    const int width = impl_->valueWidth();
    copyAsync(out, impl_->dZ, static_cast<std::size_t>(batch) * width * sizeof(float),
                    cudaMemcpyDeviceToHost, impl_->stream);
    finishForward(impl_->stream);
}

void CudaNbtftNet::Impl::runValueMlp() {
    const int width = valueWidth();
    const int hiddenWidth = w.hiddenWidth();
    const auto project = [&](const float* weights, const float* bias, float* hidden) {
        gemm(batch, hiddenWidth, width, dZ, width, weights, width, hidden, batch);
        const int elements = batch * hiddenWidth;
        biasFeatureKernel<<<(elements + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            hidden, bias, batch, hiddenWidth, 1);
    };
    project(dValFc1W, dValFc1B, dHidden);
    if (w.wideHeads) project(dScoreFc1W, dScoreFc1B, dScoreHidden);
    valueOutKernel<<<batch, hiddenWidth, hiddenWidth * sizeof(float), stream>>>(
        dHidden, dValOutW, w.valOutB[0], dValScoreW, w.valScoreB[0],
        dValue, dScore, batch, dScoreHidden);
}

void CudaNbtftNet::mlpOnly(const float* z, int batch, float* valueOut, float* scoreOut) {
    Impl& d = *impl_;
    if (!d.ready || batch <= 0) return;
    std::string error;
    if (!d.allocateFor(batch, &error)) return;
    const int width = d.valueWidth();
    copyAsync(d.dZ, z, static_cast<std::size_t>(batch) * width * sizeof(float),
              cudaMemcpyHostToDevice, d.stream);
    d.runValueMlp();
    copyAsync(valueOut, d.dValue, static_cast<std::size_t>(batch) * sizeof(float),
                    cudaMemcpyDeviceToHost, d.stream);
    copyAsync(scoreOut, d.dScore, static_cast<std::size_t>(batch) * sizeof(float),
                    cudaMemcpyDeviceToHost, d.stream);
    finishForward(d.stream);
}

} // namespace shuyi
