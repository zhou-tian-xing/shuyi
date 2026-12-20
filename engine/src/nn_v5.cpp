#include "shuyi/nn_v5.h"

#include "shuyi/engine.h"   // NnOverride
#include "shuyi/io.h"
#include "shuyi/nn.h"       // kScoreScale: the two architectures share the score convention

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace shuyi {
#if defined(_MSC_VER)
#define SHUYI_RESTRICT __restrict
#else
#define SHUYI_RESTRICT __restrict__
#endif

namespace {

// SHUYINN5.  Fixed 48-byte header: a variable-length block list is the kind of
// thing that reads correctly until the day someone adds a block.
constexpr char kMagicV5[8] = {'S', 'H', 'U', 'Y', 'I', 'N', 'N', '5'};
// 6 dropped the value head's five pools and the folded BatchNorm over them for
// KataGo's mean pool.  Both layouts are read: a 5 runs the head it was trained
// with (the buffers below keep its pools), and only 6 is written.
constexpr std::uint32_t kVersionMeanPool = 6;
constexpr std::uint32_t kVersionWideHeads = 7;
constexpr std::uint32_t kVersionNestedTransformer = 8;
constexpr std::uint32_t kVersionSearchError = 9;
constexpr std::uint32_t kVersionWideSearchError = 10;
constexpr std::uint32_t kVersionFivePool = 5;
// Pools in the five-pool head: mean, max, min, std, policy-weighted mean.
constexpr int kValuePoolsFive = 5;
constexpr std::uint32_t kFlagScoreHead = 1u << 0;
constexpr std::uint32_t kFlagOwnership = 1u << 1;
// The ownership head behind kFlagOwnership is the 3-class one (opponent /
// neutral / mover, `Position::evaluateCell`'s control).  Without it the head is
// the older 19-class final board, which says nothing about ownership.
constexpr std::uint32_t kFlagTerritory = 1u << 2;
constexpr std::uint8_t kKindNbt = 0;
// A bottleneck whose forward keeps the bottleneck activation as an inner
// residual.  The weights are the same four convolutions as kKindNbt (their
// BatchNorm folded in), so only the forward pass differs.
constexpr std::uint8_t kKindNbtNested = 1;
constexpr std::uint8_t kKindAttention = 2;
constexpr std::uint8_t kFeatureVersion = 1;
constexpr int kHeaderSize = 48;

constexpr int kMaxChannelsV5 = 512;
constexpr int kMaxTrunkChannels = 768;
constexpr int kMaxBlocksV5 = 16;
constexpr int kRelWidth = 17;   // 9 rows + 9 rows - 1
// Head widths.  They are constants here rather than header fields because the
// file already pins them by length: a mismatch shows up as "truncated weights"
// or "trailing bytes", and the parity test names the layer.
constexpr int kPolicyChannelsV5 = 64;
constexpr int kValueChannelsV5 = 128;
constexpr int kValueHiddenV5 = 128;
constexpr int kStemKernelMax = 9;

constexpr int kPlane = kCells;

inline float mish(float x) {
    // x * tanh(softplus(x)).  For x > 20 the softplus saturates at x and exp(x)
    // would overflow before it got there.
    if (x > 20.0f) return x;
    return x * std::tanh(std::log1p(std::exp(x)));
}

void conv1x1(const float* input, int inChannels, int outChannels, const float* weights,
             const float* bias, float* output) {
    for (int oc = 0; oc < outChannels; ++oc) {
        float* SHUYI_RESTRICT out = output + static_cast<std::size_t>(oc) * kPlane;
        const float base = bias ? bias[oc] : 0.0f;
        for (int i = 0; i < kPlane; ++i) out[i] = base;
        const float* w = weights + static_cast<std::size_t>(oc) * inChannels;
        for (int ic = 0; ic < inChannels; ++ic) {
            const float weight = w[ic];
            const float* SHUYI_RESTRICT in = input + static_cast<std::size_t>(ic) * kPlane;
            for (int i = 0; i < kPlane; ++i) out[i] += weight * in[i];
        }
    }
}

// Square convolution of any odd kernel size.  The stem is 5x5 (Go's models open
// with a 5x5 for the same reason: one layer of local pattern, not one cell) and
// the bottleneck blocks are 3x3, so the kernel is a parameter rather than a
// second copy of this loop.
void convKxK(NbtftScratch& s, const float* input, int inChannels, int outChannels, int kernel,
             const float* weights, const float* bias, float* output) {
    const int pad = kSize + kernel - 1;
    const int offset = (kernel - 1) / 2;
    s.padded.assign(static_cast<std::size_t>(inChannels) * pad * pad, 0.0f);
    for (int ic = 0; ic < inChannels; ++ic) {
        const float* src = input + static_cast<std::size_t>(ic) * kPlane;
        float* dst = s.padded.data() + static_cast<std::size_t>(ic) * pad * pad;
        for (int y = 0; y < kSize; ++y) {
            const float* row = src + y * kSize;
            float* out = dst + (y + offset) * pad + offset;
            for (int x = 0; x < kSize; ++x) out[x] = row[x];
        }
    }
    const float* padded = s.padded.data();
    for (int oc = 0; oc < outChannels; ++oc) {
        float* SHUYI_RESTRICT out = output + static_cast<std::size_t>(oc) * kPlane;
        const float base = bias ? bias[oc] : 0.0f;
        for (int i = 0; i < kPlane; ++i) out[i] = base;
        const float* w = weights + static_cast<std::size_t>(oc) * inChannels * kernel * kernel;
        for (int ic = 0; ic < inChannels; ++ic) {
            const float* SHUYI_RESTRICT in = padded + static_cast<std::size_t>(ic) * pad * pad;
            const float* SHUYI_RESTRICT tap = w + ic * kernel * kernel;
            for (int ky = 0; ky < kernel; ++ky) {
                for (int kx = 0; kx < kernel; ++kx) {
                    const float weight = tap[ky * kernel + kx];
                    const float* SHUYI_RESTRICT src = in + ky * pad + kx;
                    for (int y = 0; y < kSize; ++y) {
                        const float* SHUYI_RESTRICT srcRow = src + y * pad;
                        float* SHUYI_RESTRICT dstRow = out + y * kSize;
                        for (int x = 0; x < kSize; ++x) dstRow[x] += weight * srcRow[x];
                    }
                }
            }
        }
    }
}

// Folded BatchNorm: y = scale * x + bias, one per channel.  Applied by every
// caller in the same loop that produces the layer output, so there is no
// standalone pass over the activations.
void layerNormRow(float* row, int channels, const std::vector<float>& gamma,
                  const std::vector<float>& beta, float eps = 1e-5f) {
    double sum = 0.0;
    for (int i = 0; i < channels; ++i) sum += row[i];
    const float mean = static_cast<float>(sum / channels);
    double var = 0.0;
    for (int i = 0; i < channels; ++i) {
        const double d = static_cast<double>(row[i]) - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(var / channels) + eps);
    for (int i = 0; i < channels; ++i) {
        row[i] = (row[i] - mean) * inv * gamma[i] + beta[i];
    }
}

void normalizeRow(float* row, int channels, const std::vector<float>& scale,
                  const std::vector<float>& bias) {
    if (!bias.empty()) {
        layerNormRow(row, channels, scale, bias);
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < channels; ++i) sum += row[i] * row[i];
    const float inv = 1.0f / std::sqrt(sum / channels + 1e-5f);
    for (int i = 0; i < channels; ++i) row[i] *= inv * scale[i];
}

void rmsSiluSpatial(const float* from, float* to, int channels,
                    const std::vector<float>& scale) {
    for (int t = 0; t < kPlane; ++t) {
        float sum = 0.0f;
        for (int c = 0; c < channels; ++c) {
            const float x = from[c * kPlane + t];
            sum += x * x;
        }
        const float inv = 1.0f / std::sqrt(sum / channels + 1e-5f);
        for (int c = 0; c < channels; ++c) {
            const float x = from[c * kPlane + t] * inv * scale[c];
            to[c * kPlane + t] = x / (1.0f + std::exp(-x));
        }
    }
}

} // namespace

void NbtftNet::clear() {
    kinds_.clear();
    nbt_.clear();
    attn_.clear();
    nbtIndex_.clear();
    attnIndex_.clear();
    hasOwnership_ = false;
    searchErrorW_.clear();
    searchErrorB_.clear();
    ownScale_.clear();
    ownBias_.clear();
    ownW_.clear();
    ownB_.clear();
    loaded_ = false;
    modelName_.clear();
}

bool NbtftNet::load(const std::string& path, std::string* error) {
    std::ifstream in = openInUtf8(path);
    if (!in) {
        if (error) *error = "cannot open model: " + path;
        return false;
    }
    char magic[8]{};
    in.read(magic, sizeof(magic));
    if (!in || !std::equal(std::begin(kMagicV5), std::end(kMagicV5), magic)) {
        if (error) *error = "not a SHUYINN5 model: " + path;
        return false;
    }
    std::uint32_t version = 0, planes = 0, globals = 0, channels = 0, mid = 0;
    std::uint32_t blocks = 0, attention = 0, kindBits = 0, flags = 0;
    std::uint8_t ruleset = 0, features = 0;
    std::uint16_t heads = 0;
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&planes), 4);
    in.read(reinterpret_cast<char*>(&globals), 4);
    in.read(reinterpret_cast<char*>(&channels), 4);
    in.read(reinterpret_cast<char*>(&mid), 4);
    in.read(reinterpret_cast<char*>(&blocks), 4);
    in.read(reinterpret_cast<char*>(&attention), 4);
    in.read(reinterpret_cast<char*>(&kindBits), 4);
    in.read(reinterpret_cast<char*>(&flags), 4);
    in.read(reinterpret_cast<char*>(&ruleset), 1);
    in.read(reinterpret_cast<char*>(&features), 1);
    in.read(reinterpret_cast<char*>(&heads), 2);
    if (!in) {
        if (error) *error = "truncated header: " + path;
        return false;
    }
    if (version != kVersionSearchError && version != kVersionWideSearchError &&
        version != kVersionNestedTransformer && version != kVersionWideHeads &&
        version != kVersionMeanPool && version != kVersionFivePool) {
        if (error) *error = "unsupported v5 file version " + std::to_string(version);
        return false;
    }
    const bool absoluteBalance = planes == kAbsoluteBalanceInputPlanes &&
                                 globals == kAbsoluteOwnershipGlobalFeatures;
    const int expectedFeatures = absoluteBalance ? 5 : planes == kAbsoluteOwnershipInputPlanes ? 4 :
                                 planes == kLegacyAbsoluteOwnershipInputPlanes ? 3 :
                                 planes == kControlInputPlanes ? 2 : kFeatureVersion;
    if (features != expectedFeatures) {
        if (error) *error = "unsupported feature layout " + std::to_string(features);
        return false;
    }
    if (ruleset >= kRulesetCount) {
        if (error) *error = "model ruleset out of range: " + path;
        return false;
    }
    const bool nestedTf = version == kVersionNestedTransformer || version == kVersionSearchError;
    const bool globalOwnership = planes == kAbsoluteOwnershipInputPlanes || absoluteBalance;
    if (nestedTf && (channels != 768 || mid != 256 || heads != 8 ||
                     blocks != 8 || attention != 24 || kindBits != 0xffff ||
                     (planes < kControlInputPlanes || planes > kLegacyAbsoluteOwnershipInputPlanes) ||
                     (!globalOwnership && globals != kResGlobalFeatures) ||
                     (flags & (kFlagOwnership | kFlagTerritory)) != (kFlagOwnership | kFlagTerritory))) {
        if (error) *error = "unsupported nested Transformer shape: " + path;
        return false;
    }
    if (channels < 1 || channels > (nestedTf ? kMaxTrunkChannels : kMaxChannelsV5) || mid < 1 || mid > kMaxChannelsV5 ||
        blocks < 1 || blocks > kMaxBlocksV5 || (!nestedTf && attention > blocks)) {
        if (error) *error = "unsupported v5 shape: " + path;
        return false;
    }
    if ((planes != kResInputPlanes && planes != kResInputPlanesV3 &&
         (planes < kControlInputPlanes || planes > kLegacyAbsoluteOwnershipInputPlanes)) ||
        (globalOwnership ? globals != kAbsoluteOwnershipGlobalFeatures :
         globals < kResGlobalFeaturesV3 || globals > kResGlobalFeatures)) {
        if (error) *error = "unsupported v5 input shape: " + path;
        return false;
    }
    if (heads < 1 || channels % heads != 0) {
        if (error) *error = "v5 head count does not divide the channel width: " + path;
        return false;
    }

    clear();
    valuePools_ = version == kVersionFivePool ? kValuePoolsFive : 1;
    wideHeads_ = version == kVersionWideHeads || version == kVersionWideSearchError || nestedTf;
    scoreFc1W_.clear();
    scoreFc1B_.clear();
    channels_ = static_cast<int>(channels);
    mid_ = static_cast<int>(mid);
    inputPlanes_ = static_cast<int>(planes);
    globals_ = static_cast<int>(globals);
    heads_ = static_cast<int>(heads);
    attention_ = static_cast<int>(attention);
    ruleset_ = static_cast<Ruleset>(ruleset);
    // bit 0 is the score head (always present in v5); bits 8..15 carry the stem
    // kernel size, which changes the length of the first tensor.
    stemKernel_ = static_cast<int>((flags >> 8) & 0xFFu);
    if (stemKernel_ < 1 || stemKernel_ > kStemKernelMax || stemKernel_ % 2 == 0) {
        if (error) *error = "bad v5 stem kernel size " + std::to_string(stemKernel_) + ": " + path;
        clear();
        return false;
    }
    const int C = channels_;
    const int M = mid_;

    for (int index = 0; index < static_cast<int>(blocks); ++index) {
        const std::uint8_t kind = static_cast<std::uint8_t>((kindBits >> (2 * index)) & 0b11);
        kinds_.push_back(kind);
        if (kind == kKindNbt || kind == kKindNbtNested) {
            nbtIndex_.push_back(static_cast<int>(nbt_.size()));
            attnIndex_.push_back(-1);
            nbt_.emplace_back();
        } else if (nestedTf) {
            nbtIndex_.push_back(static_cast<int>(nbt_.size()));
            attnIndex_.push_back(static_cast<int>(attn_.size()));
            nbt_.emplace_back();
            attn_.resize(attn_.size() + 3);
        } else if (kind == kKindAttention) {
            nbtIndex_.push_back(-1);
            attnIndex_.push_back(static_cast<int>(attn_.size()));
            attn_.emplace_back();
        } else {
            if (error) *error = "unknown v5 block kind " + std::to_string(kind);
            clear();
            return false;
        }
    }

    bool ok = true;
    const auto readFloats = [&](std::vector<float>& values, std::size_t count) {
        if (!ok) return;
        values.resize(count);
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(count * sizeof(float)));
        ok = static_cast<bool>(in);
    };

    readFloats(stemW_, static_cast<std::size_t>(C) * inputPlanes_ * stemKernel_ * stemKernel_);
    readFloats(stemScale_, C);
    readFloats(stemBias_, C);
    readFloats(stemGlobalW_, static_cast<std::size_t>(C) * globals_);
    readFloats(stemGlobalB_, C);
    const auto readAttention = [&](AttentionBlock& block, int C, bool gated) {
        const int width = (gated ? 3 : 2) * C;
        readFloats(block.globProjW, static_cast<std::size_t>(C) * globals_);
        readFloats(block.globProjB, C);
        readFloats(block.ln1Gamma, C);
        if (!gated) readFloats(block.ln1Beta, C);
        readFloats(block.ln2Gamma, C);
        if (!gated) readFloats(block.ln2Beta, C);
        readFloats(block.qW, static_cast<std::size_t>(C) * C);
        readFloats(block.qB, C);
        readFloats(block.kW, static_cast<std::size_t>(C) * C);
        readFloats(block.kB, C);
        readFloats(block.vW, static_cast<std::size_t>(C) * C);
        readFloats(block.vB, C);
        readFloats(block.outW, static_cast<std::size_t>(C) * C);
        readFloats(block.outB, C);
        readFloats(block.ff1W, static_cast<std::size_t>(width) * C);
        readFloats(block.ff1B, width);
        readFloats(block.ff2W, static_cast<std::size_t>(C) * width);
        readFloats(block.ff2B, C);
        if (gated) {
            readFloats(block.gateW, static_cast<std::size_t>(width) * C);
            readFloats(block.gateB, width);
        }
        readFloats(block.relBias, static_cast<std::size_t>(heads_) * kRelWidth * kRelWidth);
    };
    for (int index = 0; index < static_cast<int>(blocks); ++index) {
        if (kinds_[index] == kKindNbt || kinds_[index] == kKindNbtNested) {
            NbtBlock& block = nbt_[nbtIndex_[index]];
            readFloats(block.downW, static_cast<std::size_t>(M) * C);
            readFloats(block.downB, M);
            readFloats(block.conv1W, static_cast<std::size_t>(M) * M * 9);
            readFloats(block.conv1B, M);
            readFloats(block.conv2W, static_cast<std::size_t>(M) * M * 9);
            readFloats(block.conv2B, M);
            readFloats(block.upW, static_cast<std::size_t>(C) * M);
            readFloats(block.upB, C);
        } else if (nestedTf) {
            NbtBlock& block = nbt_[nbtIndex_[index]];
            readFloats(block.downNorm, C);
            readFloats(block.downW, static_cast<std::size_t>(M) * C);
            readFloats(block.downB, M);
            readFloats(block.upNorm, M);
            readFloats(block.upW, static_cast<std::size_t>(C) * M);
            readFloats(block.upB, C);
            for (int layer = 0; layer < 3; ++layer)
                readAttention(attn_[attnIndex_[index] + layer], M, true);
        } else {
            readAttention(attn_[attnIndex_[index]], C, false);
        }
    }
    const int P = wideHeads_ ? 128 : kPolicyChannelsV5;
    const int V = wideHeads_ ? 256 : kValueChannelsV5;
    const int H = wideHeads_ ? 512 : kValueHiddenV5;
    const int poolWidth = (wideHeads_ ? C : 0) + valuePools_ * V + globals_;
    readFloats(policyScale_, C);
    readFloats(policyBias_, C);
    readFloats(policyCellW_, static_cast<std::size_t>(P) * C);
    readFloats(policyCellB_, P);
    readFloats(policyGlobInW_, static_cast<std::size_t>(P) * globals_);
    readFloats(policyGlobInB_, P);
    readFloats(policyMixScale_, P);
    readFloats(policyMixBias_, P);
    readFloats(policyOutW_, static_cast<std::size_t>(9) * P);
    readFloats(policyOutB_, 9);
    readFloats(policyDigitW_, static_cast<std::size_t>(9) * globals_);
    readFloats(policyDigitB_, 9);
    readFloats(valueScale_, C);
    readFloats(valueBias_, C);
    readFloats(valueConvW_, static_cast<std::size_t>(V) * C);
    readFloats(valueConvB_, V);
    if (valuePools_ > 1) {
        readFloats(valueZnScale_, poolWidth);
        readFloats(valueZnBias_, poolWidth);
    }
    readFloats(valueFc1W_, static_cast<std::size_t>(H) * poolWidth);
    readFloats(valueFc1B_, H);
    readFloats(valueOutW_, H);
    readFloats(valueOutB_, 1);
    if (wideHeads_) {
        readFloats(scoreFc1W_, static_cast<std::size_t>(H) * poolWidth);
        readFloats(scoreFc1B_, H);
    }
    readFloats(valueScoreW_, H);
    readFloats(valueScoreB_, 1);
    if (flags & kFlagOwnership) {
        // The file always stores kOwnFileRows rows per cell.  A 3-class head is
        // padded with zero rows to that length (training/arch_nbtft.py,
        // `v5_tensors`), so the offset after the head is the same for both.
        hasOwnership_ = (flags & kFlagTerritory) != 0;
        readFloats(ownScale_, C);
        readFloats(ownBias_, C);
        readFloats(ownW_, static_cast<std::size_t>(kOwnFileRows) * C);
        readFloats(ownB_, kOwnFileRows);
    }
    if (version == kVersionSearchError || version == kVersionWideSearchError) {
        std::vector<float> searchValue;
        readFloats(searchValue, H + 1);
        readFloats(searchErrorW_, H);
        readFloats(searchErrorB_, 1);
    }
    if (!ok) {
        clear();
        if (error) *error = "truncated weights: " + path;
        return false;
    }
    // Anything after the last tensor means the writer and this reader disagree
    // about a shape; say so instead of ignoring the tail.
    char extra = 0;
    if (in.read(&extra, 1)) {
        clear();
        if (error) *error = "trailing bytes after the last tensor: " + path;
        return false;
    }
    loaded_ = true;
    modelName_ = std::filesystem::path(path).filename().u8string();
    return true;
}

NbtftWeights NbtftNet::weights() const {
    NbtftWeights out;
    out.stemW = stemW_;
    out.stemScale = stemScale_;
    out.stemBias = stemBias_;
    out.stemGlobalW = stemGlobalW_;
    out.stemGlobalB = stemGlobalB_;
    for (const NbtBlock& block : nbt_) {
        NbtftWeights::Nbt copy;
        copy.downNorm = block.downNorm; copy.upNorm = block.upNorm;
        copy.downW = block.downW; copy.downB = block.downB;
        copy.conv1W = block.conv1W; copy.conv1B = block.conv1B;
        copy.conv2W = block.conv2W; copy.conv2B = block.conv2B;
        copy.upW = block.upW; copy.upB = block.upB;
        out.nbt.push_back(std::move(copy));
    }
    for (const AttentionBlock& block : attn_) {
        NbtftWeights::Attn copy;
        copy.globW = block.globProjW; copy.globB = block.globProjB;
        copy.ln1G = block.ln1Gamma; copy.ln1B = block.ln1Beta;
        copy.ln2G = block.ln2Gamma; copy.ln2B = block.ln2Beta;
        copy.qW = block.qW; copy.qB = block.qB;
        copy.kW = block.kW; copy.kB = block.kB;
        copy.vW = block.vW; copy.vB = block.vB;
        copy.outW = block.outW; copy.outB = block.outB;
        copy.ff1W = block.ff1W; copy.ff1B = block.ff1B;
        copy.ff2W = block.ff2W; copy.ff2B = block.ff2B;
        copy.gateW = block.gateW; copy.gateB = block.gateB;
        copy.relBias = block.relBias;
        out.attn.push_back(std::move(copy));
    }
    out.polScale = policyScale_; out.polBias = policyBias_;
    out.polCellW = policyCellW_; out.polCellB = policyCellB_;
    out.polGlobW = policyGlobInW_; out.polGlobB = policyGlobInB_;
    out.polMixScale = policyMixScale_; out.polMixBias = policyMixBias_;
    out.polOutW = policyOutW_; out.polOutB = policyOutB_;
    out.polDigitW = policyDigitW_; out.polDigitB = policyDigitB_;
    out.valScale = valueScale_; out.valBias = valueBias_;
    out.valConvW = valueConvW_; out.valConvB = valueConvB_;
    out.valuePools = valuePools_;
    out.wideHeads = wideHeads_;
    out.searchErrorW = searchErrorW_;
    out.searchErrorB = searchErrorB_;
    out.scoreFc1W = scoreFc1W_;
    out.scoreFc1B = scoreFc1B_;
    out.valZnScale = valueZnScale_; out.valZnBias = valueZnBias_;
    out.valFc1W = valueFc1W_; out.valFc1B = valueFc1B_;
    out.valOutW = valueOutW_; out.valOutB = valueOutB_;
    out.valScoreW = valueScoreW_; out.valScoreB = valueScoreB_;
    out.hasOwnership = hasOwnership_;
    out.ownScale = ownScale_; out.ownBias = ownBias_;
    out.ownW = ownW_; out.ownB = ownB_;
    return out;
}

void NbtftNet::trunkFeatures(const float* planes, const float* globals, float* out) const {
    if (!loaded_) return;
    std::lock_guard<std::mutex> lock(evalMutex_);
    trunkFeaturesLocked(planes, globals, out);
}

void NbtftNet::trunkFeaturesLocked(const float* planes, const float* globals, float* out) const {
    if (!loaded_) return;
    NbtftScratch& s = scratch_;
    const int C = channels_;
    const int M = mid_;

    s.a.resize(static_cast<std::size_t>(C) * kPlane);
    s.b.resize(static_cast<std::size_t>(C) * kPlane);
    s.tokens.resize(static_cast<std::size_t>(C) * kPlane);

    // Stem: 5x5 conv, folded BatchNorm, Mish, then the globals as an additive
    // per-channel term.  The globals reach the trunk at layer 0, not only at the
    // heads -- that was the point of the change.
    convKxK(s, planes, inputPlanes_, C, stemKernel_, stemW_.data(), nullptr, s.a.data());
    for (int c = 0; c < C; ++c) {
        const float* w = stemGlobalW_.data() + static_cast<std::size_t>(c) * globals_;
        float g = stemGlobalB_[c];
        for (int i = 0; i < globals_; ++i) g += w[i] * globals[i];
        float* row = s.a.data() + static_cast<std::size_t>(c) * kPlane;
        const float scale = stemScale_[c];
        const float bias = stemBias_[c];
        for (int i = 0; i < kPlane; ++i) row[i] = mish(row[i] * scale + bias) + g;
    }

    const auto attention = [&](float* spatial, const AttentionBlock& block, int C) {
        const int unit = C / heads_;
        const bool gated = !block.gateW.empty();
        const int width = (gated ? 3 : 2) * C;
        s.tokens.resize(static_cast<std::size_t>(C) * kPlane);
        // Re-inject the globals here, the way Go's pooling blocks do: the
        // hand constraint is not a one-time context.
        for (int c = 0; c < C; ++c) {
            float g = block.globProjB[c];
            const float* w = block.globProjW.data() + static_cast<std::size_t>(c) * globals_;
            for (int i = 0; i < globals_; ++i) g += w[i] * globals[i];
            float* row = spatial + static_cast<std::size_t>(c) * kPlane;
            for (int t = 0; t < kPlane; ++t) row[t] += g;
        }
        // Channel-major -> token-major, so each cell is one contiguous row.
        for (int c = 0; c < C; ++c) {
            const float* src = spatial + static_cast<std::size_t>(c) * kPlane;
            for (int t = 0; t < kPlane; ++t) s.tokens[t * C + c] = src[t];
        }
        // Normalise a copy: s.tokens is the residual and must survive.
        s.normed.resize(s.tokens.size());
        std::copy(s.tokens.begin(), s.tokens.end(), s.normed.begin());
        for (int t = 0; t < kPlane; ++t) {
            normalizeRow(s.normed.data() + static_cast<std::size_t>(t) * C, C,
                         block.ln1Gamma, block.ln1Beta);
        }
        s.q.resize(s.tokens.size());
        s.k.resize(s.tokens.size());
        s.v.resize(s.tokens.size());
        for (int t = 0; t < kPlane; ++t) {
            const float* in = s.normed.data() + static_cast<std::size_t>(t) * C;
            float* q = s.q.data() + static_cast<std::size_t>(t) * C;
            float* k = s.k.data() + static_cast<std::size_t>(t) * C;
            float* v = s.v.data() + static_cast<std::size_t>(t) * C;
            for (int o = 0; o < C; ++o) {
                q[o] = block.qB[o];
                k[o] = block.kB[o];
                v[o] = block.vB[o];
            }
            for (int o = 0; o < C; ++o) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                for (int i = 0; i < C; ++i) {
                    sq += block.qW[static_cast<std::size_t>(o) * C + i] * in[i];
                    sk += block.kW[static_cast<std::size_t>(o) * C + i] * in[i];
                    sv += block.vW[static_cast<std::size_t>(o) * C + i] * in[i];
                }
                q[o] += sq;
                k[o] += sk;
                v[o] += sv;
            }
        }
        s.attended.assign(s.tokens.size(), 0.0f);
        s.scores.resize(static_cast<std::size_t>(kPlane) * kPlane);
        const float scale = 1.0f / std::sqrt(static_cast<float>(unit));
        for (int h = 0; h < heads_; ++h) {
            const float* bias = block.relBias.data() +
                                static_cast<std::size_t>(h) * kRelWidth * kRelWidth;
            for (int i = 0; i < kPlane; ++i) {
                const int ri = i / kSize, ci = i % kSize;
                float* row = s.scores.data() + static_cast<std::size_t>(i) * kPlane;
                float peak = -1e30f;
                for (int j = 0; j < kPlane; ++j) {
                    const int rj = j / kSize, cj = j % kSize;
                    const float* qi = s.q.data() + static_cast<std::size_t>(i) * C + h * unit;
                    const float* kj = s.k.data() + static_cast<std::size_t>(j) * C + h * unit;
                    float dot = 0.0f;
                    for (int u = 0; u < unit; ++u) dot += qi[u] * kj[u];
                    const float b = bias[(ri - rj + 8) * kRelWidth + (ci - cj + 8)];
                    const float value = dot * scale + b;
                    row[j] = value;
                    peak = std::max(peak, value);
                }
                float total = 0.0f;
                for (int j = 0; j < kPlane; ++j) {
                    row[j] = std::exp(row[j] - peak);
                    total += row[j];
                }
                const float inv = 1.0f / total;
                float* dst = s.attended.data() + static_cast<std::size_t>(i) * C + h * unit;
                for (int u = 0; u < unit; ++u) dst[u] = 0.0f;
                for (int j = 0; j < kPlane; ++j) {
                    const float p = row[j] * inv;
                    const float* vj = s.v.data() + static_cast<std::size_t>(j) * C + h * unit;
                    for (int u = 0; u < unit; ++u) dst[u] += p * vj[u];
                }
            }
        }
        // Pre-LN on both branches, no trailing norm:
        //   x += out(attention(ln1(x)))
        //   x += ff2(mish(ff1(ln2(x))))
        // ln2 normalises the *sum*, and its result feeds only the FFN -- the
        // residual keeps the un-normalised values.
        for (int t = 0; t < kPlane; ++t) {
            const float* in = s.attended.data() + static_cast<std::size_t>(t) * C;
            float* dst = s.tokens.data() + static_cast<std::size_t>(t) * C;
            for (int o = 0; o < C; ++o) {
                float sum = block.outB[o];
                for (int i = 0; i < C; ++i) {
                    sum += block.outW[static_cast<std::size_t>(o) * C + i] * in[i];
                }
                dst[o] += sum;
            }
        }
        s.head.resize(static_cast<std::size_t>(kPlane) * width);
        for (int t = 0; t < kPlane; ++t) {
            const float* row = s.tokens.data() + static_cast<std::size_t>(t) * C;
            float* normed = s.attended.data() + static_cast<std::size_t>(t) * C;
            for (int i = 0; i < C; ++i) normed[i] = row[i];
            normalizeRow(normed, C, block.ln2Gamma, block.ln2Beta);
            float* wide = s.head.data() + static_cast<std::size_t>(t) * width;
            for (int o = 0; o < width; ++o) {
                float sum = block.ff1B[o];
                for (int i = 0; i < C; ++i) {
                    sum += block.ff1W[static_cast<std::size_t>(o) * C + i] * normed[i];
                }
                if (gated) {
                    float gate = block.gateB[o];
                    for (int i = 0; i < C; ++i)
                        gate += block.gateW[static_cast<std::size_t>(o) * C + i] * normed[i];
                    wide[o] = sum * gate / (1.0f + std::exp(-gate));
                } else {
                    wide[o] = mish(sum);
                }
            }
        }
        for (int t = 0; t < kPlane; ++t) {
            const float* wide = s.head.data() + static_cast<std::size_t>(t) * width;
            float* row = s.tokens.data() + static_cast<std::size_t>(t) * C;
            for (int o = 0; o < C; ++o) {
                float sum = block.ff2B[o];
                for (int i = 0; i < width; ++i) {
                    sum += block.ff2W[static_cast<std::size_t>(o) * width + i] * wide[i];
                }
                row[o] += sum;
            }
        }
        // Back to channel-major.
        for (int c = 0; c < C; ++c) {
            float* dst = spatial + static_cast<std::size_t>(c) * kPlane;
            for (int t = 0; t < kPlane; ++t) dst[t] = s.tokens[t * C + c];
        }
    };

    for (int index = 0; index < blockCount(); ++index) {
        if (kinds_[index] == kKindNbt || kinds_[index] == kKindNbtNested) {
            const NbtBlock& block = nbt_[nbtIndex_[index]];
            const bool nested = kinds_[index] == kKindNbtNested;
            // Mish on the block input (pre-activation), then down, two 3x3, up.
            for (int i = 0; i < C * kPlane; ++i) s.b[i] = mish(s.a[i]);
            s.head.resize(static_cast<std::size_t>(M) * kPlane);
            s.mid.resize(static_cast<std::size_t>(M) * kPlane);
            // `mid` keeps the bottleneck activation, which is what the nested
            // variant adds back before the up-projection.
            float* down = nested ? s.mid.data() : s.head.data();
            conv1x1(s.b.data(), C, M, block.downW.data(), block.downB.data(), down);
            for (int i = 0; i < M * kPlane; ++i) down[i] = mish(down[i]);
            s.c.resize(static_cast<std::size_t>(M) * kPlane);
            convKxK(s, down, M, M, 3, block.conv1W.data(), block.conv1B.data(), s.c.data());
            for (int i = 0; i < M * kPlane; ++i) s.c[i] = mish(s.c[i]);
            convKxK(s, s.c.data(), M, M, 3, block.conv2W.data(), block.conv2B.data(), s.head.data());
            for (int i = 0; i < M * kPlane; ++i) s.head[i] = mish(s.head[i]);
            if (nested) {
                for (int i = 0; i < M * kPlane; ++i) s.head[i] += s.mid[i];
            }
            conv1x1(s.head.data(), M, C, block.upW.data(), block.upB.data(), s.b.data());
            for (int i = 0; i < C * kPlane; ++i) s.a[i] += s.b[i];
        } else if (kinds_[index] == 3) {
            const NbtBlock& block = nbt_[nbtIndex_[index]];
            rmsSiluSpatial(s.a.data(), s.b.data(), C, block.downNorm);
            s.mid.resize(static_cast<std::size_t>(M) * kPlane);
            s.c.resize(s.mid.size());
            conv1x1(s.b.data(), C, M, block.downW.data(), block.downB.data(), s.mid.data());
            for (int layer = 0; layer < 3; ++layer)
                attention(s.mid.data(), attn_[attnIndex_[index] + layer], M);
            rmsSiluSpatial(s.mid.data(), s.c.data(), M, block.upNorm);
            conv1x1(s.c.data(), M, C, block.upW.data(), block.upB.data(), s.b.data());
            for (int i = 0; i < C * kPlane; ++i) s.a[i] += s.b[i];
        } else {
            attention(s.a.data(), attn_[attnIndex_[index]], C);
        }
    }
    std::copy(s.a.begin(), s.a.begin() + static_cast<std::size_t>(C) * kPlane, out);
}

NbtftOutput NbtftNet::evaluate(const float* planes, const float* globals) const {
    if (!loaded_) return NbtftOutput{};
    std::lock_guard<std::mutex> lock(evalMutex_);
    return evaluateLocked(planes, globals);
}

NbtftOutput NbtftNet::evaluateLocked(const float* planes, const float* globals) const {
    NbtftOutput out;
    if (!loaded_) return out;
    NbtftScratch& s = scratch_;
    const int C = channels_;
    s.trunk.resize(static_cast<std::size_t>(C) * kPlane);
    trunkFeaturesLocked(planes, globals, s.trunk.data());
    std::copy(s.trunk.begin(), s.trunk.end(), s.a.begin());

    // ---- policy head -------------------------------------------------------
    s.b.resize(static_cast<std::size_t>(C) * kPlane);
    for (int c = 0; c < C; ++c) {
        const float* src = s.a.data() + static_cast<std::size_t>(c) * kPlane;
        float* dst = s.b.data() + static_cast<std::size_t>(c) * kPlane;
        const float scale = policyScale_[c], bias = policyBias_[c];
        for (int i = 0; i < kPlane; ++i) dst[i] = mish(src[i] * scale + bias);
    }
    const int kPolicyChannels = wideHeads_ ? 128 : kPolicyChannelsV5;
    std::vector<float> cell(static_cast<std::size_t>(kPolicyChannels) * kPlane);
    conv1x1(s.b.data(), C, kPolicyChannels, policyCellW_.data(), policyCellB_.data(), cell.data());
    for (int i = 0; i < kPolicyChannels * kPlane; ++i) cell[i] = mish(cell[i]);

    // Combine the pooled globals into the cell features, then normalise and
    // activate: adding them straight to the logits would make the global context
    // a constant offset per digit that can never change the cell preference.
    std::vector<float> pooled(static_cast<std::size_t>(kPolicyChannels));
    for (int o = 0; o < kPolicyChannels; ++o) {
        float sum = policyGlobInB_[o];
        for (int g = 0; g < globals_; ++g) {
            sum += policyGlobInW_[static_cast<std::size_t>(o) * globals_ + g] * globals[g];
        }
        pooled[o] = sum;
    }
    for (int o = 0; o < kPolicyChannels; ++o) {
        float* row = cell.data() + static_cast<std::size_t>(o) * kPlane;
        const float add = pooled[o];
        const float scale = policyMixScale_[o], bias = policyMixBias_[o];
        for (int t = 0; t < kPlane; ++t) row[t] = mish((row[t] + add) * scale + bias);
    }
    std::vector<float> perCell(static_cast<std::size_t>(9) * kPlane);
    conv1x1(cell.data(), kPolicyChannels, 9, policyOutW_.data(), policyOutB_.data(), perCell.data());

    std::array<float, 9> digit{};
    for (int d = 0; d < 9; ++d) {
        float bias = policyDigitB_[d];
        for (int g = 0; g < globals_; ++g) {
            bias += policyDigitW_[static_cast<std::size_t>(d) * globals_ + g] * globals[g];
        }
        digit[d] = bias;
    }
    for (int d = 0; d < 9; ++d) {
        const float* row = perCell.data() + static_cast<std::size_t>(d) * kPlane;
        for (int c = 0; c < kPlane; ++c) out.policy[c * 9 + d] = row[c] + digit[d];
    }

    // ---- value head --------------------------------------------------------
    const int kValueChannels = wideHeads_ ? 256 : kValueChannelsV5;
    s.valueMap.resize(static_cast<std::size_t>(kValueChannels) * kPlane);
    for (int c = 0; c < C; ++c) {
        const float* src = s.a.data() + static_cast<std::size_t>(c) * kPlane;
        float* dst = s.b.data() + static_cast<std::size_t>(c) * kPlane;
        const float scale = valueScale_[c], bias = valueBias_[c];
        for (int i = 0; i < kPlane; ++i) dst[i] = mish(src[i] * scale + bias);
    }
    conv1x1(s.b.data(), C, kValueChannels, valueConvW_.data(), valueConvB_.data(),
            s.valueMap.data());

    // Mean pool, then the globals: KataGo's head.  The five pools this replaced
    // (max, min, std and a policy-weighted mean on top of the mean) made 84% of
    // the child-value variance on a measured position -- a max over 81 cells
    // answers "what is the sharpest corner of this board", so the search
    // averaged children whose corners disagreed instead of children whose
    // positions did.
    const int direct = wideHeads_ ? C : 0;
    const int globalOffset = direct + valuePools_ * kValueChannels;
    const int zn = globalOffset + globals_;
    std::array<float, kMaxTrunkChannels + 256 + kAbsoluteOwnershipGlobalFeatures> z{};
    for (int c = 0; c < direct; ++c) {
        const float* row = s.b.data() + static_cast<std::size_t>(c) * kPlane;
        float sum = 0.0f;
        for (int i = 0; i < kPlane; ++i) sum += row[i];
        z[c] = sum / static_cast<float>(kPlane);
    }
    if (valuePools_ == 1) {
        for (int oc = 0; oc < kValueChannels; ++oc) {
            const float* row = s.valueMap.data() + static_cast<std::size_t>(oc) * kPlane;
            float sum = 0.0f;
            for (int i = 0; i < kPlane; ++i) sum += wideHeads_ ? mish(row[i]) : row[i];
            z[direct + oc] = sum / static_cast<float>(kPlane);
        }
    } else {
        // Format 5: the head this model was trained with.  Reproduced exactly so
        // an old file still plays at the strength it was rated at.
        s.cellMass.resize(kPlane);
        for (int c = 0; c < kPlane; ++c) s.cellMass[c] = 0.0f;
        for (int d = 0; d < 9; ++d) {
            const float* row = perCell.data() + static_cast<std::size_t>(d) * kPlane;
            for (int c = 0; c < kPlane; ++c) s.cellMass[c] += row[c];
        }
        float massPeak = s.cellMass[0];
        for (int c = 1; c < kPlane; ++c) massPeak = std::max(massPeak, s.cellMass[c]);
        float massTotal = 0.0f;
        for (int c = 0; c < kPlane; ++c) {
            s.cellMass[c] = std::exp(s.cellMass[c] - massPeak);
            massTotal += s.cellMass[c];
        }
        for (int c = 0; c < kPlane; ++c) s.cellMass[c] /= massTotal;
        for (int oc = 0; oc < kValueChannels; ++oc) {
            const float* row = s.valueMap.data() + static_cast<std::size_t>(oc) * kPlane;
            float sum = 0.0f, big = row[0], small = row[0], acc = 0.0f;
            for (int i = 0; i < kPlane; ++i) {
                sum += row[i];
                big = std::max(big, row[i]);
                small = std::min(small, row[i]);
                acc += s.cellMass[i] * row[i];
            }
            const float average = sum / static_cast<float>(kPlane);
            float variance = 0.0f;
            for (int i = 0; i < kPlane; ++i) {
                const float dd = row[i] - average;
                variance += dd * dd;
            }
            z[oc] = average;
            z[kValueChannels + oc] = big;
            z[2 * kValueChannels + oc] = small;
            z[3 * kValueChannels + oc] = std::sqrt(variance / static_cast<float>(kPlane));
            z[4 * kValueChannels + oc] = acc;
        }
    }
    for (int g = 0; g < globals_; ++g) z[globalOffset + g] = globals[g];
    if (valuePools_ > 1) {
        // The folded affine covered the whole width, globals included; applying
        // it to the pools only would move every format-5 model's value.
        for (int i = 0; i < zn; ++i) z[i] = z[i] * valueZnScale_[i] + valueZnBias_[i];
    }
    float v = valueOutB_[0];
    float sc = valueScoreB_[0];
    float errorLogit = searchErrorB_.empty() ? 0.0f : searchErrorB_[0];
    const int hiddenWidth = wideHeads_ ? 512 : kValueHiddenV5;
    for (int h = 0; h < hiddenWidth; ++h) {
        const auto offset = static_cast<std::size_t>(h) * zn;
        float sum = valueFc1B_[h];
        for (int i = 0; i < zn; ++i) sum += valueFc1W_[offset + i] * z[i];
        const float hidden = mish(sum);
        v += valueOutW_[h] * hidden;
        if (!searchErrorW_.empty()) errorLogit += searchErrorW_[h] * hidden;
        if (wideHeads_) {
            float scoreSum = scoreFc1B_[h];
            for (int i = 0; i < zn; ++i) scoreSum += scoreFc1W_[offset + i] * z[i];
            sc += valueScoreW_[h] * mish(scoreSum);
        } else {
            sc += valueScoreW_[h] * hidden;
        }
    }
    out.value = 1.0f / (1.0f + std::exp(-v));
    out.expectedScore = std::tanh(sc) * kScoreScale;
    if (!searchErrorW_.empty()) out.searchError = 1.0f / (1.0f + std::exp(-errorLogit));

    // ---- ownership head ----------------------------------------------------
    // The search keeps this map per node and averages it by visits, so it has to
    // come with the value: a separate forward per node would cost a whole trunk
    // for a head that is one convolution on the trunk already in `s.trunk`.
    if (hasOwnership_) {
        ownershipHeadLocked(s.trunk.data(), out.ownership);
        out.hasOwnership = true;
    }
    return out;
}

NnOutput NbtftNet::evaluate(const Position& position, double aValue) const {
    NnOutput out;
    if (!loaded_) return out;
    std::array<std::int8_t, kCells> board{};
    for (int cell = 0; cell < kCells; ++cell) {
        board[cell] = static_cast<std::int8_t>(position.stoneAt(cell));
    }
    std::lock_guard<std::mutex> lock(evalMutex_);
    NbtftScratch& s = scratch_;
    s.planes.resize(static_cast<std::size_t>(inputPlanes_) * kCells);
    s.globals.resize(static_cast<std::size_t>(globals_));
    buildNbtftInputs(board, position.ply(), position.rawScore(), aValue, inputPlanes_, globals_,
                     s.planes.data(), s.globals.data(), position.ruleset());
    const NbtftOutput result = evaluateLocked(s.planes.data(), s.globals.data());
    out.policy = result.policy;
    out.value = result.value;
    out.expectedScore = result.expectedScore;
    out.searchError = result.searchError;
    out.ownership = result.ownership;
    out.hasOwnership = result.hasOwnership;
    return out;
}

bool NbtftNet::ownership(const float* planes, const float* globals,
                         std::array<float, kCells>& out) const {
    if (!loaded_ || !hasOwnership_) return false;
    std::lock_guard<std::mutex> lock(evalMutex_);
    return ownershipLocked(planes, globals, out);
}

bool NbtftNet::ownershipLocked(const float* planes, const float* globals,
                               std::array<float, kCells>& out) const {
    if (!hasOwnership_) return false;
    NbtftScratch& s = scratch_;
    s.trunk.resize(static_cast<std::size_t>(channels_) * kPlane);
    trunkFeaturesLocked(planes, globals, s.trunk.data());
    ownershipHeadLocked(s.trunk.data(), out);
    return true;
}

void NbtftNet::ownershipHeadLocked(const float* trunk, std::array<float, kCells>& out) const {
    NbtftScratch& s = scratch_;
    const int C = channels_;
    // The head normalises the trunk with its own folded BatchNorm and applies
    // Mish, exactly as the policy and value heads do.
    s.b.resize(static_cast<std::size_t>(C) * kPlane);
    for (int c = 0; c < C; ++c) {
        const float* src = trunk + static_cast<std::size_t>(c) * kPlane;
        float* dst = s.b.data() + static_cast<std::size_t>(c) * kPlane;
        const float scale = ownScale_[c], bias = ownBias_[c];
        for (int i = 0; i < kPlane; ++i) dst[i] = mish(src[i] * scale + bias);
    }
    // One class row per cell, then the three that carry meaning.  The padded
    // rows are zero weights and a zero bias, so they are not part of the softmax.
    s.ownLogits.resize(static_cast<std::size_t>(kOwnFileRows) * kPlane);
    conv1x1(s.b.data(), C, kOwnFileRows, ownW_.data(), ownB_.data(), s.ownLogits.data());
    for (int cell = 0; cell < kPlane; ++cell) {
        const float theirs = s.ownLogits[static_cast<std::size_t>(0) * kPlane + cell];
        const float neutral = s.ownLogits[static_cast<std::size_t>(1) * kPlane + cell];
        const float mine = s.ownLogits[static_cast<std::size_t>(2) * kPlane + cell];
        const float peak = std::max(mine, std::max(theirs, neutral));
        const float eMine = std::exp(mine - peak);
        const float eNeutral = std::exp(neutral - peak);
        const float eTheirs = std::exp(theirs - peak);
        out[cell] = (eMine - eTheirs) / (eMine + eNeutral + eTheirs);
    }
}

bool NbtftNet::ownership(const Position& position, double aValue,
                         std::array<float, kCells>& out) const {
    if (!loaded_ || !hasOwnership_) return false;
    std::array<std::int8_t, kCells> board{};
    for (int cell = 0; cell < kCells; ++cell) {
        board[cell] = static_cast<std::int8_t>(position.stoneAt(cell));
    }
    std::lock_guard<std::mutex> lock(evalMutex_);
    NbtftScratch& s = scratch_;
    s.planes.resize(static_cast<std::size_t>(inputPlanes_) * kCells);
    s.globals.resize(static_cast<std::size_t>(globals_));
    buildNbtftInputs(board, position.ply(), position.rawScore(), aValue, inputPlanes_, globals_,
                     s.planes.data(), s.globals.data(), position.ruleset());
    return ownershipLocked(s.planes.data(), s.globals.data(), out);
}

std::shared_ptr<NnOverride> nbtftOverride(const std::string& path, std::string* error) {
    // Peek at the magic before loading: "this file is not v5" is not an error,
    // it just means the caller keeps using PolicyValueNet.
    {
        std::ifstream in = openInUtf8(path);
        if (!in) return nullptr;
        char magic[8]{};
        in.read(magic, sizeof(magic));
        if (!in || !std::equal(std::begin(kMagicV5), std::end(kMagicV5), magic)) return nullptr;
    }
    auto net = std::make_shared<NbtftNet>();
    std::string message;
    if (!net->load(path, &message)) {
        if (error) *error = message;
        return nullptr;
    }
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [net](const Position& position, double aValue) {
        return net->evaluate(position, aValue);
    };
    // Ownership rides on the same seam but not on the same call: the node's map
    // comes back from `evaluate` (the head is a convolution on the trunk it just
    // computed), and `ownership` answers for the positions the search never
    // reached -- a hover over a move nobody has played.
    hook->hasOwnership = [net] { return net->hasOwnership(); };
    hook->ownership = [net](const Position& position, double aValue,
                            std::array<float, kCells>& out) {
        return net->ownership(position, aValue, out);
    };
    // v5 always carries a score head, and it reads A: the two flags the search
    // asks about are constants for this architecture, not load-dependent.
    hook->hasScoreHead = [] { return true; };
    hook->aInput = [] { return true; };
    hook->ruleset = [net] { return net->ruleset(); };
    hook->modelName = [net] { return net->modelName(); };
    return hook;
}

} // namespace shuyi
