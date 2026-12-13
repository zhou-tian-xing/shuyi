#include "shuyi_nnue/net.h"

#include "shuyi/io.h"
#include "shuyi_nnue/simd.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace shuyi::nnue {
namespace {

constexpr char kMagic[8] = {'S', 'H', 'U', 'Y', 'I', 'N', 'U', 'E'};
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kHeaderSize = 64;
constexpr std::uint32_t kFlagWinHead = 1u;

inline float featureUnit() { return 1.0f / kFeatureScale; }
inline float policyUnit() { return 1.0f / (kFeatureScale * 1024.0f); }

struct Header {
    std::uint32_t version = 0;
    std::uint32_t channels = 0;
    std::uint32_t codebookSize = 0;
    std::uint32_t groups = 0;
    std::uint32_t hidden1 = 0;
    std::uint32_t hidden2 = 0;
    std::uint32_t globals = 0;
    std::uint32_t flags = 0;
    float featureScale = 0.0f;
    float policyScale = 0.0f;
};

}  // namespace

void buildGlobals(const Board& board, int a2, float* out) {
    const int side = board.side();
    for (int n = 1; n <= 9; ++n) {
        out[n - 1] = static_cast<float>(board.remaining(0, n)) * (1.0f / 3.0f);
        out[9 + n - 1] = static_cast<float>(board.remaining(1, n)) * (1.0f / 3.0f);
    }
    out[18] = side == 0 ? 1.0f : -1.0f;
    out[19] = static_cast<float>(board.ply()) * (1.0f / 54.0f);
    out[20] = static_cast<float>(board.emptyCount()) * (1.0f / 81.0f);
    out[21] = static_cast<float>(board.rawScore()) * (1.0f / 30.0f);
    const float a = static_cast<float>(a2) * 0.5f;
    out[22] = a * 0.1f;
    out[23] = std::fabs(a) * 0.1f;
}

bool Net::load(const std::string& path, std::string* error) {
    std::FILE* file = shuyi::fopenUtf8(path, "rb");
    if (!file) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    char magic[8];
    std::uint8_t headerBytes[kHeaderSize]{};
    bool ok = std::fread(magic, 1, 8, file) == 8 &&
              std::fread(headerBytes + 8, 1, kHeaderSize - 8, file) == kHeaderSize - 8;
    if (!ok || std::memcmp(magic, kMagic, 8) != 0) {
        if (error) *error = "not a SHUYINUE model: " + path;
        std::fclose(file);
        return false;
    }
    Header h;
    std::memcpy(&h.version, headerBytes + 8, 4);
    std::memcpy(&h.channels, headerBytes + 12, 4);
    std::memcpy(&h.codebookSize, headerBytes + 16, 4);
    std::memcpy(&h.groups, headerBytes + 20, 4);
    std::memcpy(&h.hidden1, headerBytes + 24, 4);
    std::memcpy(&h.hidden2, headerBytes + 28, 4);
    std::memcpy(&h.globals, headerBytes + 32, 4);
    std::memcpy(&h.flags, headerBytes + 36, 4);
    std::memcpy(&h.featureScale, headerBytes + 40, 4);
    std::memcpy(&h.policyScale, headerBytes + 44, 4);

    auto fail = [&](const char* why) {
        if (error) *error = std::string(why) + " (" + path + ")";
        std::fclose(file);
        return false;
    };
    if (h.version != kVersion) return fail("unsupported model version");
    if (h.channels != static_cast<std::uint32_t>(kChannels))
        return fail("model width does not match this build (rebuild with the same kChannels)");
    if (h.codebookSize != static_cast<std::uint32_t>(pattern::kCodebookSize))
        return fail("model codebook size does not match the pattern encoding");
    if (h.groups != static_cast<std::uint32_t>(kGroups)) return fail("unexpected group count");
    if (h.hidden1 != static_cast<std::uint32_t>(kHidden1) ||
        h.hidden2 != static_cast<std::uint32_t>(kHidden2))
        return fail("unexpected value-head width");
    if (h.globals != static_cast<std::uint32_t>(kGlobals)) return fail("unexpected global width");
    if (std::fabs(h.featureScale - kFeatureScale) > 1e-3f) return fail("unexpected feature scale");

    codebook_.resize(static_cast<std::size_t>(h.codebookSize) * kChannels);
    cellW_.resize(kChannels);
    numW_.resize(9 * kChannels);
    numG_.resize(9 * kGlobals);
    vW1_.resize(static_cast<std::size_t>(kHidden1) * kValueInput);
    vB1_.resize(kHidden1);
    vW2_.resize(static_cast<std::size_t>(kHidden2) * kHidden1);
    vB2_.resize(kHidden2);
    vW3_.resize(kHidden2);
    vW4_.resize(kHidden2);

    auto read = [&](void* dst, std::size_t bytes) {
        return std::fread(dst, 1, bytes, file) == bytes;
    };
    if (!read(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) ||
        !read(cellW_.data(), cellW_.size() * sizeof(std::int16_t)) ||
        !read(&cellB_, sizeof(float)) ||
        !read(numW_.data(), numW_.size() * sizeof(std::int16_t)) ||
        !read(numB_, sizeof(numB_)) || !read(numG_.data(), numG_.size() * sizeof(float)) ||
        !read(vW1_.data(), vW1_.size() * sizeof(float)) ||
        !read(vB1_.data(), vB1_.size() * sizeof(float)) ||
        !read(vW2_.data(), vW2_.size() * sizeof(float)) ||
        !read(vB2_.data(), vB2_.size() * sizeof(float)) ||
        !read(vW3_.data(), vW3_.size() * sizeof(float)) || !read(&vB3_, sizeof(float)) ||
        !read(vW4_.data(), vW4_.size() * sizeof(float)) || !read(&vB4_, sizeof(float))) {
        return fail("truncated model file");
    }
    std::fclose(file);
    loaded_ = true;
    rebuildDerived();
    return true;
}

void Net::rebuildDerived() {
    cellScore_.resize(codebookEntries());
    for (std::size_t i = 0; i < cellScore_.size(); ++i) {
        cellScore_[i] = simd::dotI16(codebook_.data() + i * kChannels, cellW_.data(), kChannels);
    }
}

bool Net::save(const std::string& path, std::string* error) const {
    if (!loaded_) {
        if (error) *error = "model is not loaded";
        return false;
    }
    std::FILE* file = shuyi::fopenUtf8(path, "wb");
    if (!file) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    std::uint8_t header[kHeaderSize]{};
    std::memcpy(header, kMagic, 8);
    const std::uint32_t version = kVersion;
    const std::uint32_t channels = kChannels;
    const std::uint32_t codebookSize = static_cast<std::uint32_t>(codebook_.size() / kChannels);
    const std::uint32_t groups = kGroups;
    const std::uint32_t hidden1 = kHidden1;
    const std::uint32_t hidden2 = kHidden2;
    const std::uint32_t globals = kGlobals;
    const std::uint32_t flags = kFlagWinHead;
    const float featureScale = kFeatureScale;
    const float policyScale = kFeatureScale * 1024.0f;
    std::memcpy(header + 8, &version, 4);
    std::memcpy(header + 12, &channels, 4);
    std::memcpy(header + 16, &codebookSize, 4);
    std::memcpy(header + 20, &groups, 4);
    std::memcpy(header + 24, &hidden1, 4);
    std::memcpy(header + 28, &hidden2, 4);
    std::memcpy(header + 32, &globals, 4);
    std::memcpy(header + 36, &flags, 4);
    std::memcpy(header + 40, &featureScale, 4);
    std::memcpy(header + 44, &policyScale, 4);

    bool ok = std::fwrite(header, 1, kHeaderSize, file) == kHeaderSize;
    auto write = [&](const void* src, std::size_t bytes) {
        return std::fwrite(src, 1, bytes, file) == bytes;
    };
    ok = ok && write(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
         write(cellW_.data(), cellW_.size() * sizeof(std::int16_t)) &&
         write(&cellB_, sizeof(float)) &&
         write(numW_.data(), numW_.size() * sizeof(std::int16_t)) &&
         write(numB_, sizeof(numB_)) && write(numG_.data(), numG_.size() * sizeof(float)) &&
         write(vW1_.data(), vW1_.size() * sizeof(float)) &&
         write(vB1_.data(), vB1_.size() * sizeof(float)) &&
         write(vW2_.data(), vW2_.size() * sizeof(float)) &&
         write(vB2_.data(), vB2_.size() * sizeof(float)) &&
         write(vW3_.data(), vW3_.size() * sizeof(float)) && write(&vB3_, sizeof(float)) &&
         write(vW4_.data(), vW4_.size() * sizeof(float)) && write(&vB4_, sizeof(float));
    std::fclose(file);
    if (!ok) {
        if (error) *error = "short write to " + path;
        return false;
    }
    return true;
}

void Net::initRandom(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    // Codebook rows live in [-512, 512] so that the int32 accumulators cannot
    // overflow and play/undo stays exact.
    auto codeValue = [&]() { return static_cast<std::int16_t>(static_cast<int>(rng() % 1025) - 512); };
    codebook_.resize(static_cast<std::size_t>(pattern::kCodebookSize) * kChannels);
    for (auto& v : codebook_) v = codeValue();
    cellW_.resize(kChannels);
    for (auto& v : cellW_) v = static_cast<std::int16_t>(static_cast<int>(rng() % 1025) - 512);
    numW_.resize(9 * kChannels);
    for (auto& v : numW_) v = static_cast<std::int16_t>(static_cast<int>(rng() % 1025) - 512);
    numG_.resize(9 * kGlobals);
    const auto uniform = [&](float scale) {
        return (static_cast<float>(rng() % 10001) / 10000.0f - 0.5f) * 2.0f * scale;
    };
    for (auto& v : numG_) v = uniform(0.05f);
    cellB_ = uniform(0.05f);
    for (int i = 0; i < 9; ++i) numB_[i] = uniform(0.05f);

    // A tiny, non-degenerate value head: random weights scaled by 1/sqrt(fan-in),
    // which is what keeps the output in a sane range so search tests are stable.
    vW1_.assign(static_cast<std::size_t>(kHidden1) * kValueInput, 0.0f);
    const float scale1 = 1.0f / std::sqrt(static_cast<float>(kValueInput));
    for (auto& v : vW1_) v = uniform(scale1 * 3.0f);
    vB1_.assign(kHidden1, 0.0f);
    vW2_.assign(static_cast<std::size_t>(kHidden2) * kHidden1, 0.0f);
    const float scale2 = 1.0f / std::sqrt(static_cast<float>(kHidden1));
    for (auto& v : vW2_) v = uniform(scale2 * 3.0f);
    vB2_.assign(kHidden2, 0.0f);
    vW3_.assign(kHidden2, 0.0f);
    for (auto& v : vW3_) v = uniform(scale2);
    vW4_.assign(kHidden2, 0.0f);
    for (auto& v : vW4_) v = uniform(scale2);
    vB3_ = 0.0f;
    vB4_ = 0.0f;
    loaded_ = true;
    rebuildDerived();
}

void Net::initZero() {
    codebook_.assign(static_cast<std::size_t>(pattern::kCodebookSize) * kChannels, 0);
    cellW_.assign(kChannels, 0);
    numW_.assign(9 * kChannels, 0);
    numG_.assign(9 * kGlobals, 0.0f);
    cellB_ = 0.0f;
    for (int i = 0; i < 9; ++i) numB_[i] = 0.0f;
    vW1_.assign(static_cast<std::size_t>(kHidden1) * kValueInput, 0.0f);
    vB1_.assign(kHidden1, 0.0f);
    vW2_.assign(static_cast<std::size_t>(kHidden2) * kHidden1, 0.0f);
    vB2_.assign(kHidden2, 0.0f);
    vW3_.assign(kHidden2, 0.0f);
    vW4_.assign(kHidden2, 0.0f);
    vB3_ = 0.0f;
    vB4_ = 0.0f;
    loaded_ = true;
    rebuildDerived();
}

void Net::value(const Features& features, const float* globals, NetOut& out) const {
    alignas(32) float x[kValueInput];
    const float unit = featureUnit();
    const float invCell = unit * (1.0f / 81.0f);
    const float invGroup = unit * (1.0f / 9.0f);
    const std::int32_t* sum = features.sum();
    for (int k = 0; k < kChannels; ++k) x[k] = static_cast<float>(sum[k]) * invCell;
    for (int g = 0; g < kGroups; ++g) {
        const std::int32_t* grp = features.group(g);
        float* dst = x + kChannels + g * kChannels;
        for (int k = 0; k < kChannels; ++k) dst[k] = static_cast<float>(grp[k]) * invGroup;
    }
    std::memcpy(x + 10 * kChannels, globals, sizeof(float) * kGlobals);

    alignas(32) float h1[kHidden1];
    simd::gemvF32(h1, vW1_.data(), x, vB1_.data(), kHidden1, kValueInput);
    for (int i = 0; i < kHidden1; ++i) h1[i] = h1[i] > 0.0f ? h1[i] : 0.0f;

    alignas(32) float h2[kHidden2];
    simd::gemvF32(h2, vW2_.data(), h1, vB2_.data(), kHidden2, kHidden1);
    for (int i = 0; i < kHidden2; ++i) h2[i] = h2[i] > 0.0f ? h2[i] : 0.0f;

    out.score = vB3_ + simd::dotF32(h2, vW3_.data(), kHidden2);
    const float winLogit = vB4_ + simd::dotF32(h2, vW4_.data(), kHidden2);
    out.win = 1.0f / (1.0f + std::exp(-winLogit));
}

void Net::cellLogits(const Features& features, float* out) const {
    const float unit = policyUnit();
    for (int c = 0; c < kCells; ++c) {
        out[c] = cellB_ + static_cast<float>(cellScore_[static_cast<std::size_t>(features.pattern(c))]) * unit;
    }
}

void Net::numberLogits(const Features& features, const float* globals, int cell, float* out) const {
    const float unit = policyUnit();
    const std::int16_t* feat = features.cell(cell);
    for (int n = 0; n < 9; ++n) {
        float v = numB_[n];
        v += static_cast<float>(simd::dotI16(feat, numW_.data() + static_cast<std::size_t>(n) * kChannels,
                                             kChannels)) * unit;
        v += simd::dotF32(globals, numG_.data() + static_cast<std::size_t>(n) * kGlobals, kGlobals);
        out[n] = v;
    }
}

}  // namespace shuyi::nnue
