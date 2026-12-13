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
constexpr std::uint32_t kVersion = 2;
constexpr std::uint32_t kVersionSpatial = 4;  // rows, columns and the number ledger
constexpr std::uint32_t kVersionCellId = 3;  // appends cellId/cellKey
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

inline std::uint32_t packFlags(int context, int cellIdDim) {
    return kFlagWinHead | (static_cast<std::uint32_t>(context) << 8) |
           (static_cast<std::uint32_t>(cellIdDim) << 16);
}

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

void Net::buildContext(const Features& features, const float* globals, float* ctx) const {
    const float invCell = featureUnit() * (1.0f / 81.0f);
    const float invGroup = featureUnit() * (1.0f / 9.0f);
    const std::int32_t* sum = features.sum();
    for (int k = 0; k < kChannels; ++k) ctx[k] = static_cast<float>(sum[k]) * invCell;
    for (int g = 0; g < kGroups; ++g) {
        const std::int32_t* grp = features.group(g);
        float* dst = ctx + kChannels + g * kChannels;
        for (int k = 0; k < kChannels; ++k) dst[k] = static_cast<float>(grp[k]) * invGroup;
    }
    if (!spatial_) {
        std::memcpy(ctx + 10 * kChannels, globals, sizeof(float) * kGlobals);
        return;
    }
    // v4: the same pooling along rows and columns, so the head can tell "which
    // line" apart instead of only "how much".
    for (int r = 0; r < 9; ++r) {
        const std::int32_t* row = features.row(r);
        float* dst = ctx + kRowOffset + r * kChannels;
        for (int k = 0; k < kChannels; ++k) dst[k] = static_cast<float>(row[k]) * invGroup;
    }
    for (int c = 0; c < 9; ++c) {
        const std::int32_t* col = features.col(c);
        float* dst = ctx + kColOffset + c * kChannels;
        for (int k = 0; k < kChannels; ++k) dst[k] = static_cast<float>(col[k]) * invGroup;
    }
    // Number ledger: for each side and number, how many empty cells it can take
    // with that number (legal by the blocking rule, and winning the cell).  A
    // number with no copies left takes nothing.
    for (int s = 0; s < 2; ++s) {
        for (int n = 1; n <= 9; ++n) {
            const int remaining = static_cast<int>(globals[s * 9 + n - 1] * 3.0f + 0.5f);
            int cells = 0;
            if (remaining > 0) {
                for (int m = 0; m < n; ++m) cells += features.bucket(s, m);
            }
            ctx[kContestOffset + s * 9 + n - 1] = static_cast<float>(cells) * (1.0f / 81.0f);
        }
    }
    std::memcpy(ctx + kGlobalsOffset, globals, sizeof(float) * kGlobals);
}

void Net::valueFromContext(const float* ctx, NetOut& out) const {
    alignas(32) float h1[kHidden1];
    simd::gemvF32(h1, vW1_.data(), ctx, vB1_.data(), kHidden1, valueInput_);
    for (int i = 0; i < kHidden1; ++i) h1[i] = h1[i] > 0.0f ? h1[i] : 0.0f;
    alignas(32) float h2[kHidden2];
    simd::gemvF32(h2, vW2_.data(), h1, vB2_.data(), kHidden2, kHidden1);
    for (int i = 0; i < kHidden2; ++i) h2[i] = h2[i] > 0.0f ? h2[i] : 0.0f;
    out.score = vB3_ + simd::dotF32(h2, vW3_.data(), kHidden2);
    const float winLogit = vB4_ + simd::dotF32(h2, vW4_.data(), kHidden2);
    out.win = 1.0f / (1.0f + std::exp(-winLogit));
}

void Net::prepare(const Features& features, const float* globals, NodeEval& node) const {
    buildContext(features, globals, node.ctx);
    NetOut out;
    valueFromContext(node.ctx, out);
    node.score = out.score;
    node.win = out.win;

    // Global modulation of the cell weights: w_node = cellW + modW*tanh(modH*ctx).
    alignas(32) float hctxRaw[kContextMax];
    simd::gemvF32(hctxRaw, modHW_.data(), node.ctx, modHB_.data(), context_, valueInput_);
    for (int j = 0; j < context_; ++j) node.h8[j] = std::tanh(hctxRaw[j]);
    for (int k = 0; k < kChannels; ++k) {
        // modW is stored context-major (context, channels), like the file.
        float delta = 0.0f;
        for (int j = 0; j < context_; ++j)
            delta += static_cast<float>(modW_[static_cast<std::size_t>(j) * kChannels + k]) *
                     node.h8[j];
        const long long quantised = cellW_[k] + std::llround(delta);
        node.wNode[k] = static_cast<std::int16_t>(
            quantised > 32767 ? 32767 : (quantised < -32768 ? -32768 : quantised));
    }

    // Region scores: one dot product per 3x3 block.
    const float invGroup = featureUnit() * (1.0f / 9.0f);
    for (int g = 0; g < kGroups; ++g) {
        const std::int32_t* grp = features.group(g);
        alignas(32) float scaled[kChannels];
        for (int k = 0; k < kChannels; ++k) scaled[k] = static_cast<float>(grp[k]) * invGroup;
        node.regionScore[g] = simd::dotF32(scaled, regionW_.data(), kChannels);
    }

    // The per-number global prior: nine dot products per node.
    for (int n = 0; n < 9; ++n)
        node.numCtx[n] = simd::dotF32(
            node.ctx, numCtx_.data() + static_cast<std::size_t>(n) * valueInput_, valueInput_);

    const float unit = policyUnit();
    for (int c = 0; c < kCells; ++c) {
        const float local =
            static_cast<float>(simd::dotI16(features.cell(c), node.wNode, kChannels)) * unit;
        node.cell[c] = local + cellB_ + cellPos_[c] + node.regionScore[pattern::groupOf(c)];
    }

    if (cellIdDim_ > 0) {
        // Per-cell identity query: cell(c) += <cellId[c], cellKey * ctx> / 1024.  The
        // pattern embedding aliases every cell whose cross looks the same, so this
        // table is what lets the head prefer one of them over another.
        alignas(32) float key[kCellIdMax];
        simd::gemvF32(key, cellKey_.data(), node.ctx, nullptr, cellIdDim_, valueInput_);
        for (int c = 0; c < kCells; ++c)
            node.cell[c] += simd::dotF32(cellIdF_.data() + static_cast<std::size_t>(c) * cellIdDim_,
                                         key, cellIdDim_) * (1.0f / 1024.0f);
    }
}

void Net::valueOnly(const Features& features, const float* globals, NetOut& out) const {
    alignas(32) float ctx[kValueInput];
    buildContext(features, globals, ctx);
    valueFromContext(ctx, out);
}

void Net::numberLogits(const Features& features, const NodeEval& node, int cell,
                       float* out) const {
    const float unit = policyUnit();
    const std::int32_t* row =
        numTable_.data() + static_cast<std::size_t>(features.pattern(cell)) * 9;
    const float cellScore = node.cell[cell];
    const int base = cell * 9;
    for (int n = 0; n < 9; ++n) {
        out[n] = static_cast<float>(row[n]) * unit + numB_[n] + numPos_[base + n] +
                 node.numCtx[n] + cellScore;
    }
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
    std::uint32_t valueInput = 0;
    std::memcpy(&valueInput, headerBytes + 48, 4);

    auto fail = [&](const char* why) {
        if (error) *error = std::string(why) + " (" + path + ")";
        std::fclose(file);
        return false;
    };
    if (h.version != kVersion && h.version != kVersionCellId && h.version != kVersionSpatial)
        return fail("unsupported model version (this build reads v2, v3 and v4)");
    if (h.channels != static_cast<std::uint32_t>(kChannels))
        return fail("model width does not match this build");
    if (h.codebookSize != static_cast<std::uint32_t>(pattern::kCodebookSize))
        return fail("model codebook size does not match the pattern encoding");
    if (h.groups != static_cast<std::uint32_t>(kGroups)) return fail("unexpected group count");
    if (h.hidden1 != static_cast<std::uint32_t>(kHidden1) ||
        h.hidden2 != static_cast<std::uint32_t>(kHidden2))
        return fail("unexpected value-head width");
    if (h.globals != static_cast<std::uint32_t>(kGlobals)) return fail("unexpected global width");
    const int context = static_cast<int>((h.flags >> 8) & 0xFF);
    if (context < 1 || context > kContextMax) return fail("unexpected context width");
    const int cellIdDim = static_cast<int>((h.flags >> 16) & 0xFF);
    if (cellIdDim < 0 || cellIdDim > kCellIdMax) return fail("unexpected cell-id width");
    if (cellIdDim != 0 && h.version < kVersionCellId) return fail("cell-id tensors missing");
    if (std::fabs(h.featureScale - kFeatureScale) > 1e-3f) return fail("unexpected feature scale");
    const bool spatial = h.version == kVersionSpatial;
    const int expectInput = spatial ? kValueInput : kValueInputLegacy;
    if (valueInput != 0 && static_cast<int>(valueInput) != expectInput)
        return fail("value-head input width does not match the version");
    if (!spatial && valueInput != 0 && static_cast<int>(valueInput) != kValueInputLegacy)
        return fail("unexpected value-head input width");

    codebook_.resize(static_cast<std::size_t>(h.codebookSize) * kChannels);
    cellW_.resize(kChannels);
    cellPos_.resize(kCells);
    numW_.resize(9 * kChannels);
    numPos_.resize(kCells * 9);
    regionW_.resize(kChannels);
    modW_.resize(static_cast<std::size_t>(context) * kChannels);
    modHW_.resize(static_cast<std::size_t>(context) * static_cast<std::size_t>(expectInput));
    modHB_.resize(context);
    numCtx_.resize(static_cast<std::size_t>(9) * static_cast<std::size_t>(expectInput));
    vW1_.resize(static_cast<std::size_t>(kHidden1) * static_cast<std::size_t>(expectInput));
    vB1_.resize(kHidden1);
    vW2_.resize(static_cast<std::size_t>(kHidden2) * kHidden1);
    vB2_.resize(kHidden2);
    vW3_.resize(kHidden2);
    vW4_.resize(kHidden2);
    context_ = context;
    cellIdDim_ = cellIdDim;
    cellId_.assign(static_cast<std::size_t>(kCells) * cellIdDim, 0);
    cellIdF_.assign(static_cast<std::size_t>(kCells) * cellIdDim, 0.0f);
    cellKey_.assign(static_cast<std::size_t>(cellIdDim) * static_cast<std::size_t>(expectInput),
                    0.0f);

    auto read = [&](void* dst, std::size_t bytes) {
        return std::fread(dst, 1, bytes, file) == bytes;
    };
    bool good = read(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
                read(cellW_.data(), cellW_.size() * sizeof(std::int16_t)) &&
                read(&cellB_, sizeof(float)) &&
                read(cellPos_.data(), cellPos_.size() * sizeof(float)) &&
                read(numW_.data(), numW_.size() * sizeof(std::int16_t)) &&
                read(numB_, sizeof(numB_)) &&
                read(numPos_.data(), numPos_.size() * sizeof(float)) &&
                read(regionW_.data(), regionW_.size() * sizeof(float)) &&
                read(modW_.data(), modW_.size() * sizeof(std::int16_t)) &&
                read(modHW_.data(), modHW_.size() * sizeof(float)) &&
                read(modHB_.data(), modHB_.size() * sizeof(float)) &&
                read(numCtx_.data(), numCtx_.size() * sizeof(float)) &&
                read(vW1_.data(), vW1_.size() * sizeof(float)) &&
                read(vB1_.data(), vB1_.size() * sizeof(float)) &&
                read(vW2_.data(), vW2_.size() * sizeof(float)) &&
                read(vB2_.data(), vB2_.size() * sizeof(float)) &&
                read(vW3_.data(), vW3_.size() * sizeof(float)) && read(&vB3_, sizeof(float)) &&
                read(vW4_.data(), vW4_.size() * sizeof(float)) && read(&vB4_, sizeof(float));
    if (good && cellIdDim > 0)
        good = read(cellId_.data(), cellId_.size() * sizeof(std::int16_t)) &&
               read(cellKey_.data(), cellKey_.size() * sizeof(float));
    if (!good) return fail("truncated model file");
    for (std::size_t i = 0; i < cellIdF_.size(); ++i)
        cellIdF_[i] = static_cast<float>(cellId_[i]);
    spatial_ = spatial;
    valueInput_ = expectInput;
    std::fclose(file);
    loaded_ = true;
    rebuildDerived();
    return true;
}

void Net::rebuildDerived() {
    numTable_.resize(codebookEntries() * 9);
    for (std::size_t i = 0; i < codebookEntries(); ++i) {
        const std::int16_t* row = codebook_.data() + i * kChannels;
        std::int32_t* dst = numTable_.data() + i * 9;
        for (int n = 0; n < 9; ++n)
            dst[n] = simd::dotI16(row, numW_.data() + static_cast<std::size_t>(n) * kChannels,
                                  kChannels);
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
    const std::uint32_t version =
        spatial_ ? kVersionSpatial : (cellIdDim_ > 0 ? kVersionCellId : kVersion);
    const std::uint32_t channels = kChannels;
    const std::uint32_t codebookSize = static_cast<std::uint32_t>(codebook_.size() / kChannels);
    const std::uint32_t groups = kGroups;
    const std::uint32_t hidden1 = kHidden1;
    const std::uint32_t hidden2 = kHidden2;
    const std::uint32_t globals = kGlobals;
    const std::uint32_t flags = packFlags(context_, cellIdDim_);
    const float featureScale = kFeatureScale;
    const float policyScale = kFeatureScale * 1024.0f;
    const std::uint32_t valueInput = static_cast<std::uint32_t>(valueInput_);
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
    std::memcpy(header + 48, &valueInput, 4);

    bool ok = std::fwrite(header, 1, kHeaderSize, file) == kHeaderSize;
    auto write = [&](const void* src, std::size_t bytes) {
        return std::fwrite(src, 1, bytes, file) == bytes;
    };
    ok = ok && write(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
         write(cellW_.data(), cellW_.size() * sizeof(std::int16_t)) &&
         write(&cellB_, sizeof(float)) &&
         write(cellPos_.data(), cellPos_.size() * sizeof(float)) &&
         write(numW_.data(), numW_.size() * sizeof(std::int16_t)) &&
         write(numB_, sizeof(numB_)) && write(numPos_.data(), numPos_.size() * sizeof(float)) &&
         write(regionW_.data(), regionW_.size() * sizeof(float)) &&
         write(modW_.data(), modW_.size() * sizeof(std::int16_t)) &&
         write(modHW_.data(), modHW_.size() * sizeof(float)) &&
         write(modHB_.data(), modHB_.size() * sizeof(float)) &&
         write(numCtx_.data(), numCtx_.size() * sizeof(float)) &&
         write(vW1_.data(), vW1_.size() * sizeof(float)) &&
         write(vB1_.data(), vB1_.size() * sizeof(float)) &&
         write(vW2_.data(), vW2_.size() * sizeof(float)) &&
         write(vB2_.data(), vB2_.size() * sizeof(float)) &&
         write(vW3_.data(), vW3_.size() * sizeof(float)) && write(&vB3_, sizeof(float)) &&
         write(vW4_.data(), vW4_.size() * sizeof(float)) && write(&vB4_, sizeof(float)) &&
         (cellIdDim_ == 0 ||
          (write(cellId_.data(), cellId_.size() * sizeof(std::int16_t)) &&
           write(cellKey_.data(), cellKey_.size() * sizeof(float))));
    std::fclose(file);
    if (!ok) {
        if (error) *error = "short write to " + path;
        return false;
    }
    return true;
}

void Net::initRandom(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto uniform = [&](float scale) {
        return (static_cast<float>(rng() % 10001) / 10000.0f - 0.5f) * 2.0f * scale;
    };
    const auto quant = [&]() { return static_cast<std::int16_t>(static_cast<int>(rng() % 1025) - 512); };
    codebook_.resize(static_cast<std::size_t>(pattern::kCodebookSize) * kChannels);
    for (auto& v : codebook_) v = quant();
    cellW_.resize(kChannels);
    for (auto& v : cellW_) v = quant();
    numW_.resize(9 * kChannels);
    for (auto& v : numW_) v = quant();
    cellPos_.resize(kCells);
    for (auto& v : cellPos_) v = uniform(0.05f);
    numPos_.resize(kCells * 9);
    for (auto& v : numPos_) v = uniform(0.05f);
    regionW_.resize(kChannels);
    for (auto& v : regionW_) v = uniform(0.05f);
    modW_.resize(static_cast<std::size_t>(kContext) * kChannels);
    for (auto& v : modW_) v = static_cast<std::int16_t>(static_cast<int>(rng() % 33) - 16);
    modHW_.assign(static_cast<std::size_t>(kContext) * kValueInput, 0.0f);
    const float modScale = 1.0f / std::sqrt(static_cast<float>(kValueInput));
    for (auto& v : modHW_) v = uniform(modScale);
    modHB_.assign(kContext, 0.0f);
    numCtx_.assign(static_cast<std::size_t>(9) * kValueInput, 0.0f);
    for (auto& v : numCtx_) v = uniform(modScale);
    cellB_ = uniform(0.05f);
    for (int i = 0; i < 9; ++i) numB_[i] = uniform(0.05f);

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
    context_ = kContext;
    cellIdDim_ = 0;
    spatial_ = true;
    valueInput_ = kValueInput;
    cellId_.clear();
    cellIdF_.clear();
    cellKey_.clear();
    loaded_ = true;
    rebuildDerived();
}

void Net::initZero() {
    codebook_.assign(static_cast<std::size_t>(pattern::kCodebookSize) * kChannels, 0);
    cellW_.assign(kChannels, 0);
    cellPos_.assign(kCells, 0.0f);
    numW_.assign(9 * kChannels, 0);
    numPos_.assign(kCells * 9, 0.0f);
    regionW_.assign(kChannels, 0.0f);
    modW_.assign(static_cast<std::size_t>(kContext) * kChannels, 0);
    modHW_.assign(static_cast<std::size_t>(kContext) * kValueInput, 0.0f);
    modHB_.assign(kContext, 0.0f);
    numCtx_.assign(static_cast<std::size_t>(9) * kValueInput, 0.0f);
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
    context_ = kContext;
    cellIdDim_ = 0;
    spatial_ = true;
    valueInput_ = kValueInput;
    cellId_.clear();
    cellIdF_.clear();
    cellKey_.clear();
    loaded_ = true;
    rebuildDerived();
}

}  // namespace shuyi::nnue
