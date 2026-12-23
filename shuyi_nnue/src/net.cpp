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
constexpr std::uint32_t kVersionTrunk = 5;  // depthwise-separable spatial trunk
constexpr std::uint32_t kVersionTrunkNoHands = 6;  // v6: the value path drops the hand globals
constexpr std::uint32_t kVersionTrunkValue = 7;  // v7: value-only film + content-weighted pools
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
    alignas(32) float h1[kHidden1Max];
    simd::gemvF32(h1, vW1_.data(), ctx, vB1_.data(), hidden1_, valueInput_);
    for (int i = 0; i < hidden1_; ++i) h1[i] = h1[i] > 0.0f ? h1[i] : 0.0f;
    alignas(32) float h2[kHidden2Max];
    simd::gemvF32(h2, vW2_.data(), h1, vB2_.data(), hidden2_, hidden1_);
    for (int i = 0; i < hidden2_; ++i) h2[i] = h2[i] > 0.0f ? h2[i] : 0.0f;
    out.score = vB3_ + simd::dotF32(h2, vW3_.data(), hidden2_);
    const float winLogit = vB4_ + simd::dotF32(h2, vW4_.data(), hidden2_);
    out.win = 1.0f / (1.0f + std::exp(-winLogit));
}

void Net::prepare(const Features& features, const float* globals, NodeEval& node) const {
    if (trunkBlocks_ > 0) {
        prepareTrunk(features, globals, node);
        return;
    }
    buildContext(features, globals, node.ctx);
    NetOut out;
    valueFromContext(node.ctx, out);
    node.score = out.score;
    node.win = out.win;

    // Global modulation of the cell weights: w_node = cellW + modW*tanh(modH*ctx).
    alignas(32) float hctxRaw[kContextMax];
    simd::gemvF32(hctxRaw, modHW_.data(), node.ctx, modHB_.data(), context_, policyInput_);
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
            node.ctx, numCtx_.data() + static_cast<std::size_t>(n) * policyInput_, policyInput_);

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
        simd::gemvF32(key, cellKey_.data(), node.ctx, nullptr, cellIdDim_, policyInput_);
        for (int c = 0; c < kCells; ++c)
            node.cell[c] += simd::dotF32(cellIdF_.data() + static_cast<std::size_t>(c) * cellIdDim_,
                                         key, cellIdDim_) * (1.0f / 1024.0f);
    }
}

void Net::valueOnly(const Features& features, const float* globals, NetOut& out) const {
    if (trunkBlocks_ > 0) {
        alignas(32) float ctx[kValueInput];
        syncTrunk(features, globals, false);
        buildTrunkContext(globals, ctx, valueGlobalsSkip_, true);
        valueFromContext(ctx, out);
        return;
    }
    alignas(32) float ctx[kValueInput];
    buildContext(features, globals, ctx);
    valueFromContext(ctx, out);
}

void Net::numberLogits(const Features& features, const NodeEval& node, int cell,
                       float* out) const {
    if (trunkBlocks_ > 0) {
        // v5: the number logits read the spatial feature of the cell, so they
        // cannot come from a per-pattern table; nine dot products on 32 floats
        // are paid only for the cells the search actually shortlists.
        const float* row = feat_[cell];
        const float cellScore = node.cell[cell];
        const int base = cell * 9;
        for (int n = 0; n < 9; ++n) {
            out[n] = simd::dotF32(row, numWf_.data() + static_cast<std::size_t>(n) * kChannels,
                                  kChannels) +
                     numB_[n] + numPos_[base + n] + node.numCtx[n] + cellScore;
        }
        return;
    }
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
    std::uint32_t trunkBlocks = 0;
    std::uint32_t trunkFilm = 0;
    std::uint32_t policyInputField = 0;
    std::memcpy(&trunkBlocks, headerBytes + 52, 4);
    std::memcpy(&trunkFilm, headerBytes + 56, 4);
    std::memcpy(&policyInputField, headerBytes + 60, 4);

    auto fail = [&](const char* why) {
        if (error) *error = std::string(why) + " (" + path + ")";
        std::fclose(file);
        return false;
    };
    const bool trunkV7 = h.version == kVersionTrunkValue;
    const bool trunk = h.version == kVersionTrunk || h.version == kVersionTrunkNoHands || trunkV7;
    const bool trunkNoHands = h.version == kVersionTrunkNoHands;
    if (h.version != kVersion && h.version != kVersionCellId && h.version != kVersionSpatial &&
        !trunk)
        return fail("unsupported model version (this build reads v2, v3, v4, v5, v6 and v7)");
    if (h.channels != static_cast<std::uint32_t>(kChannels))
        return fail("model width does not match this build");
    if (h.codebookSize != static_cast<std::uint32_t>(pattern::kCodebookSize))
        return fail("model codebook size does not match the pattern encoding");
    if (h.groups != static_cast<std::uint32_t>(kGroups)) return fail("unexpected group count");
    if (h.globals != static_cast<std::uint32_t>(kGlobals)) return fail("unexpected global width");
    const int context = static_cast<int>((h.flags >> 8) & 0xFF);
    if (context < 1 || context > kContextMax) return fail("unexpected context width");
    const int cellIdDim = static_cast<int>((h.flags >> 16) & 0xFF);
    if (cellIdDim < 0 || cellIdDim > kCellIdMax) return fail("unexpected cell-id width");
    if (trunk) {
        if (h.featureScale < 1.0f || h.featureScale > 4096.0f)
            return fail("unexpected feature scale");
    } else if (std::fabs(h.featureScale - kFeatureScale) > 1e-3f) {
        return fail("unexpected feature scale");
    }
    const bool spatial = h.version == kVersionSpatial;
    // v7 packs three bytes into the old film word: policy film, value film,
    // and the number of appended value pools.  Older versions keep using the
    // whole word as one shared film code.
    int policyFilm = static_cast<int>(trunkFilm);
    int valueFilm = static_cast<int>(trunkFilm);
    int valuePool = 0;
    if (trunkV7) {
        if (trunkFilm >> 24) return fail("unexpected v7 film flags");
        policyFilm = static_cast<int>(trunkFilm & 0xFFu);
        valueFilm = static_cast<int>((trunkFilm >> 8) & 0xFFu);
        valuePool = static_cast<int>((trunkFilm >> 16) & 0xFFu);
    }
    const int hidden1 = static_cast<int>(h.hidden1);
    const int hidden2 = static_cast<int>(h.hidden2);
    if (trunk) {
        if (cellIdDim != 0) return fail("v5+ carry no cell-id table");
        if (hidden1 < 1 || hidden1 > kHidden1Max || hidden2 < 1 || hidden2 > kHidden2Max)
            return fail("unexpected value-head width");
        if (trunkBlocks < 1 || trunkBlocks > static_cast<std::uint32_t>(kTrunkMax))
            return fail("unexpected trunk depth");
        if (policyFilm != 0 && policyFilm != 2)
            return fail("v5/v6 support no film or a post-trunk film");
        if (trunkV7) {
            if (policyFilm != 2) return fail("v7 needs the policy's post-trunk film");
            if (valueFilm != 0 && valueFilm != 2)
                return fail("v7 value film must be off or the shared post-trunk film");
            if (valuePool < 0 || valuePool > kValuePoolMax)
                return fail("unexpected v7 value-pool count");
            if (valuePool == 0 && valueFilm == 2)
                return fail("v7 with the shared value film needs at least one value pool");
        } else if (valueFilm != policyFilm || valuePool != 0) {
            return fail("unexpected value film/pool on an old trunk format");
        }
        const std::uint32_t expectValue = static_cast<std::uint32_t>(
            trunkNoHands ? kValueInputTrunkNoHands : kValueInputTrunk + valuePool * kChannels);
        if (valueInput != expectValue) return fail("value-head input width mismatch");
        if (trunkNoHands || trunkV7) {
            if (policyInputField != static_cast<std::uint32_t>(kPolicyInputTrunk))
                return fail("v6/v7 policy input width mismatch");
        } else if (policyInputField != 0 &&
                   policyInputField != static_cast<std::uint32_t>(kPolicyInputTrunk)) {
            return fail("v5 policy input width mismatch");
        }
    } else {
        if (hidden1 != kHidden1 || hidden2 != kHidden2)
            return fail("unexpected value-head width");
        if (cellIdDim != 0 && h.version < kVersionCellId) return fail("cell-id tensors missing");
        const int expectInput = spatial ? kValueInput : kValueInputLegacy;
        if (valueInput != 0 && static_cast<int>(valueInput) != expectInput)
            return fail("value-head input width does not match the version");
        if (!spatial && valueInput != 0 && static_cast<int>(valueInput) != kValueInputLegacy)
            return fail("unexpected value-head input width");
    }
    const int valueWidth = trunk
        ? (trunkNoHands ? kValueInputTrunkNoHands : kValueInputTrunk + valuePool * kChannels)
        : (spatial ? kValueInput : kValueInputLegacy);
    const int policyWidth = trunk ? kPolicyInputTrunk : valueWidth;

    codebook_.resize(static_cast<std::size_t>(h.codebookSize) * kChannels);
    hidden1_ = hidden1;
    hidden2_ = hidden2;
    codebookUnit_ = trunk ? 1.0f / h.featureScale : 1.0f / kFeatureScale;
    trunkBlocks_ = trunk ? static_cast<int>(trunkBlocks) : 0;
    trunkFilm_ = trunk ? policyFilm : 0;
    valueFilm_ = trunk ? valueFilm : 0;
    valuePool_ = trunkV7 ? valuePool : 0;
    valuePoolQ_.assign(static_cast<std::size_t>(valuePool_) * kChannels, 0.0f);
    trunkInit_ = false;
    cellW_.resize(kChannels);
    cellPos_.resize(kCells);
    numW_.resize(9 * kChannels);
    numPos_.resize(kCells * 9);
    regionW_.resize(kChannels);
    modW_.resize(static_cast<std::size_t>(context) * kChannels);
    modHW_.resize(static_cast<std::size_t>(context) * static_cast<std::size_t>(policyWidth));
    modHB_.resize(context);
    numCtx_.resize(static_cast<std::size_t>(9) * static_cast<std::size_t>(policyWidth));
    vW1_.resize(static_cast<std::size_t>(hidden1_) * static_cast<std::size_t>(valueWidth));
    vB1_.resize(hidden1_);
    vW2_.resize(static_cast<std::size_t>(hidden2_) * hidden1_);
    vB2_.resize(hidden2_);
    vW3_.resize(hidden2_);
    vW4_.resize(hidden2_);
    context_ = context;
    cellIdDim_ = cellIdDim;
    cellId_.assign(static_cast<std::size_t>(kCells) * cellIdDim, 0);
    cellIdF_.assign(static_cast<std::size_t>(kCells) * cellIdDim, 0.0f);
    cellKey_.assign(static_cast<std::size_t>(cellIdDim) * static_cast<std::size_t>(policyWidth),
                    0.0f);

    auto read = [&](void* dst, std::size_t bytes) {
        return std::fread(dst, 1, bytes, file) == bytes;
    };
    bool good = false;
    if (trunk) {
        cellWf_.resize(kChannels);
        numWf_.resize(static_cast<std::size_t>(9) * kChannels);
        modWf_.resize(static_cast<std::size_t>(context) * kChannels);
        good = read(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
               read(cellWf_.data(), cellWf_.size() * sizeof(float)) &&
               read(&cellB_, sizeof(float)) &&
               read(cellPos_.data(), cellPos_.size() * sizeof(float)) &&
               read(numWf_.data(), numWf_.size() * sizeof(float)) &&
               read(numB_, sizeof(numB_)) &&
               read(numPos_.data(), numPos_.size() * sizeof(float)) &&
               read(regionW_.data(), regionW_.size() * sizeof(float)) &&
               read(modWf_.data(), modWf_.size() * sizeof(float)) &&
               read(modHW_.data(), modHW_.size() * sizeof(float)) &&
               read(modHB_.data(), modHB_.size() * sizeof(float)) &&
               read(numCtx_.data(), numCtx_.size() * sizeof(float)) &&
               read(vW1_.data(), vW1_.size() * sizeof(float)) &&
               read(vB1_.data(), vB1_.size() * sizeof(float)) &&
               read(vW2_.data(), vW2_.size() * sizeof(float)) &&
               read(vB2_.data(), vB2_.size() * sizeof(float)) &&
               read(vW3_.data(), vW3_.size() * sizeof(float)) && read(&vB3_, sizeof(float)) &&
               read(vW4_.data(), vW4_.size() * sizeof(float)) && read(&vB4_, sizeof(float));
        if (good && trunkFilm_ != 0) {
            filmW_.resize(static_cast<std::size_t>(2 * kChannels) *
                          static_cast<std::size_t>(policyWidth));
            filmB_.resize(2 * kChannels);
            good = read(filmW_.data(), filmW_.size() * sizeof(float)) &&
                   read(filmB_.data(), filmB_.size() * sizeof(float));
        }
        if (good) {
            const std::size_t blocks = static_cast<std::size_t>(trunkBlocks_);
            trunkDw_.resize(blocks * 9 * kChannels);
            trunkDwB_.resize(blocks * kChannels);
            trunkPw_.resize(blocks * kChannels * kChannels);
            trunkPwB_.resize(blocks * kChannels);
            good = read(trunkDw_.data(), trunkDw_.size() * sizeof(float)) &&
                   read(trunkDwB_.data(), trunkDwB_.size() * sizeof(float)) &&
                   read(trunkPw_.data(), trunkPw_.size() * sizeof(float)) &&
                   read(trunkPwB_.data(), trunkPwB_.size() * sizeof(float));
        }
        if (good && trunkV7 && valuePool_ > 0)
            good = read(valuePoolQ_.data(), valuePoolQ_.size() * sizeof(float));
    } else {
        cellWf_.clear();
        numWf_.clear();
        modWf_.clear();
        filmW_.clear();
        filmB_.clear();
        trunkDw_.clear();
        trunkDwB_.clear();
        trunkPw_.clear();
        trunkPwB_.clear();
        good = read(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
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
    }
    if (good && cellIdDim > 0)
        good = read(cellId_.data(), cellId_.size() * sizeof(std::int16_t)) &&
               read(cellKey_.data(), cellKey_.size() * sizeof(float));
    if (!good) return fail("truncated model file");
    for (std::size_t i = 0; i < cellIdF_.size(); ++i)
        cellIdF_[i] = static_cast<float>(cellId_[i]);
    spatial_ = spatial;
    valueInput_ = valueWidth;
    policyInput_ = policyWidth;
    valueGlobalsSkip_ = trunkNoHands ? kHandGlobals : 0;
    std::fclose(file);
    loaded_ = true;
    rebuildDerived();
    return true;
}

void Net::rebuildDerived() {
    if (trunkBlocks_ > 0) {
        numTable_.clear();  // the spatial features are not codebook rows
        return;
    }
    numTable_.resize(codebookEntries() * 9);
    for (std::size_t i = 0; i < codebookEntries(); ++i) {
        const std::int16_t* row = codebook_.data() + i * kChannels;
        std::int32_t* dst = numTable_.data() + i * 9;
        for (int n = 0; n < 9; ++n)
            dst[n] = simd::dotI16(row, numW_.data() + static_cast<std::size_t>(n) * kChannels,
                                  kChannels);
    }
}

namespace {

// 3x3 neighbourhood offsets in row-major order; the depthwise weights are
// stored offset-major ([offset][channel]) so the inner channel loop is
// contiguous.
constexpr int kOffsets[9][2] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {0, 0},
                                {1, 0},  {-1, 1}, {0, 1},  {1, 1}};

}  // namespace

void Net::convBlock(int block, int cell, const float* in, float* out) const {
    const std::size_t dwBase = static_cast<std::size_t>(block) * 9 * kChannels;
    const std::size_t dwBBase = static_cast<std::size_t>(block) * kChannels;
    const std::size_t pwBase = static_cast<std::size_t>(block) * kChannels * kChannels;
    const std::size_t pwBBase = static_cast<std::size_t>(block) * kChannels;
    alignas(32) float dw[kChannels];
    for (int k = 0; k < kChannels; ++k) dw[k] = trunkDwB_[dwBBase + k];
    const int cx = cell % 9;
    const int cy = cell / 9;
    for (int off = 0; off < 9; ++off) {
        const int nx = cx + kOffsets[off][0];
        const int ny = cy + kOffsets[off][1];
        if (nx < 0 || nx >= 9 || ny < 0 || ny >= 9) continue;
        const float* src = in + static_cast<std::size_t>(ny * 9 + nx) * kChannels;
        const float* w = trunkDw_.data() + dwBase + static_cast<std::size_t>(off) * kChannels;
        simd::axpyF32(dw, src, w, kChannels);
    }
    for (int k = 0; k < kChannels; ++k) dw[k] = dw[k] > 0.0f ? dw[k] : 0.0f;
    const float* pwW = trunkPw_.data() + pwBase;
    // out = in[cell] + relu(pointwise(relu(depthwise(in))))
    alignas(32) float pw[kChannels];
    simd::gemvF32(pw, pwW, dw, trunkPwB_.data() + pwBBase, kChannels, kChannels);
    const float* residual = in + static_cast<std::size_t>(cell) * kChannels;
    float* dst = out + static_cast<std::size_t>(cell) * kChannels;
    for (int k = 0; k < kChannels; ++k)
        dst[k] = residual[k] + (pw[k] > 0.0f ? pw[k] : 0.0f);
}

void Net::updateConv(const Features& features) const {
    const float unit = codebookUnit_;
    int changed[kCells];
    int n = 0;
    const bool full = !trunkInit_;
    for (int c = 0; c < kCells; ++c) {
        const int idx = features.pattern(c);
        if (full || idx != lastPattern_[c]) {
            if (!full) changed[n++] = c;
            lastPattern_[c] = idx;
        }
    }
    if (full || n > 8) {
        for (int c = 0; c < kCells; ++c) {
            const std::int16_t* src = codebook_.data() +
                                      static_cast<std::size_t>(features.pattern(c)) * kChannels;
            for (int k = 0; k < kChannels; ++k)
                eGrid_[c][k] = static_cast<float>(src[k]) * unit;
        }
        for (int c = 0; c < kCells; ++c) convBlock(0, c, eGrid_[0], h1_[0]);
        if (trunkBlocks_ >= 2)
            for (int c = 0; c < kCells; ++c) convBlock(1, c, h1_[0], h2_[0]);
        trunkInit_ = true;
    } else if (n > 0) {
        for (int i = 0; i < n; ++i) {
            const int c = changed[i];
            const std::int16_t* src = codebook_.data() +
                                      static_cast<std::size_t>(features.pattern(c)) * kChannels;
            for (int k = 0; k < kChannels; ++k)
                eGrid_[c][k] = static_cast<float>(src[k]) * unit;
        }
        bool mark1[kCells] = {};
        for (int i = 0; i < n; ++i) {
            const int cx = changed[i] % 9;
            const int cy = changed[i] / 9;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = cx + dx;
                    const int y = cy + dy;
                    if (x >= 0 && x < 9 && y >= 0 && y < 9) mark1[y * 9 + x] = true;
                }
        }
        for (int c = 0; c < kCells; ++c)
            if (mark1[c]) convBlock(0, c, eGrid_[0], h1_[0]);
        if (trunkBlocks_ >= 2) {
            bool mark2[kCells] = {};
            for (int c = 0; c < kCells; ++c) {
                if (!mark1[c]) continue;
                const int cx = c % 9;
                const int cy = c / 9;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int x = cx + dx;
                        const int y = cy + dy;
                        if (x >= 0 && x < 9 && y >= 0 && y < 9) mark2[y * 9 + x] = true;
                    }
            }
            for (int c = 0; c < kCells; ++c)
                if (mark2[c]) convBlock(1, c, h1_[0], h2_[0]);
        }
    }
}

void Net::applyChanged(const Features& features, const int* changed, int n) const {
    const float unit = codebookUnit_;
    for (int i = 0; i < n; ++i) {
        const int c = changed[i];
        const std::int16_t* src = codebook_.data() +
                                  static_cast<std::size_t>(features.pattern(c)) * kChannels;
        for (int k = 0; k < kChannels; ++k) eGrid_[c][k] = static_cast<float>(src[k]) * unit;
    }
    bool mark1[kCells] = {};
    for (int i = 0; i < n; ++i) {
        const int cx = changed[i] % 9;
        const int cy = changed[i] / 9;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = cx + dx;
                const int y = cy + dy;
                if (x >= 0 && x < 9 && y >= 0 && y < 9) mark1[y * 9 + x] = true;
            }
    }
    for (int c = 0; c < kCells; ++c)
        if (mark1[c]) convBlock(0, c, eGrid_[0], h1_[0]);
    if (trunkBlocks_ >= 2) {
        bool mark2[kCells] = {};
        for (int c = 0; c < kCells; ++c) {
            if (!mark1[c]) continue;
            const int cx = c % 9;
            const int cy = c / 9;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = cx + dx;
                    const int y = cy + dy;
                    if (x >= 0 && x < 9 && y >= 0 && y < 9) mark2[y * 9 + x] = true;
                }
        }
        for (int c = 0; c < kCells; ++c)
            if (mark2[c]) convBlock(1, c, h1_[0], h2_[0]);
    }
}

void Net::pushTrunk(const Features& features) const {
    if (trunkBlocks_ == 0) return;
    int changed[5];
    int n = 0;
    for (int c = 0; c < kCells; ++c) {
        const int idx = features.pattern(c);
        if (idx != lastPattern_[c]) {
            if (n < 5) changed[n] = c;
            ++n;
        }
    }
    TrunkUndo snap;
    if (!trunkInit_ || n == 0 || n > 5) {
        // Not a single-stone change we can snapshot; keep the state usable now
        // and let the next prepare rebuild from scratch after the undo.
        trunkUndo_.push_back(snap);
        updateConv(features);
        return;
    }
    bool mark1[kCells] = {};
    for (int i = 0; i < n; ++i) {
        const int cx = changed[i] % 9;
        const int cy = changed[i] / 9;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = cx + dx;
                const int y = cy + dy;
                if (x >= 0 && x < 9 && y >= 0 && y < 9) mark1[y * 9 + x] = true;
            }
    }
    bool mark2[kCells] = {};
    if (trunkBlocks_ >= 2) {
        for (int c = 0; c < kCells; ++c) {
            if (!mark1[c]) continue;
            const int cx = c % 9;
            const int cy = c / 9;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = cx + dx;
                    const int y = cy + dy;
                    if (x >= 0 && x < 9 && y >= 0 && y < 9) mark2[y * 9 + x] = true;
                }
        }
    }
    int m1 = 0;
    int m2 = 0;
    for (int c = 0; c < kCells; ++c) {
        if (mark1[c]) ++m1;
        if (mark2[c]) ++m2;
    }
    if (m1 > 21 || m2 > 45) {
        trunkUndo_.push_back(snap);
        updateConv(features);
        return;
    }
    snap.restore = true;
    snap.nChanged = n;
    for (int i = 0; i < n; ++i) snap.changed[i] = changed[i];
    snap.nH1 = 0;
    for (int c = 0; c < kCells; ++c) {
        if (!mark1[c]) continue;
        snap.h1Cells[snap.nH1] = c;
        std::memcpy(snap.oldH1[snap.nH1], h1_[c], sizeof(float) * kChannels);
        ++snap.nH1;
    }
    snap.nH2 = 0;
    for (int c = 0; c < kCells; ++c) {
        if (!mark2[c]) continue;
        snap.h2Cells[snap.nH2] = c;
        std::memcpy(snap.oldH2[snap.nH2], h2_[c], sizeof(float) * kChannels);
        ++snap.nH2;
    }
    trunkUndo_.push_back(snap);
    for (int i = 0; i < n; ++i) lastPattern_[changed[i]] = features.pattern(changed[i]);
    applyChanged(features, changed, n);
}

void Net::popTrunk(const Features& features) const {
    if (trunkBlocks_ == 0 || trunkUndo_.empty()) return;
    TrunkUndo snap = std::move(trunkUndo_.back());
    trunkUndo_.pop_back();
    if (!snap.restore) {
        trunkInit_ = false;
        return;
    }
    const float unit = codebookUnit_;
    for (int i = 0; i < snap.nChanged; ++i) {
        const int c = snap.changed[i];
        lastPattern_[c] = features.pattern(c);
        const std::int16_t* src = codebook_.data() +
                                  static_cast<std::size_t>(features.pattern(c)) * kChannels;
        for (int k = 0; k < kChannels; ++k) eGrid_[c][k] = static_cast<float>(src[k]) * unit;
    }
    for (int i = 0; i < snap.nH1; ++i)
        std::memcpy(h1_[snap.h1Cells[i]], snap.oldH1[i], sizeof(float) * kChannels);
    for (int i = 0; i < snap.nH2; ++i)
        std::memcpy(h2_[snap.h2Cells[i]], snap.oldH2[i], sizeof(float) * kChannels);
}

void Net::resetTrunkState() const {
    trunkInit_ = false;
    trunkUndo_.clear();
}

void Net::syncTrunk(const Features& features, const float* globals, bool needPolicy) const {
    updateConv(features);
    const float(*trunk)[kChannels] = (trunkBlocks_ >= 2) ? h2_ : h1_;
    const float unit = codebookUnit_;
    // v7 may switch the value's use of the film off while the policy keeps it.
    // A leaf (`needPolicy == false`) then skips the film GEMV altogether.
    const bool policyFilm = trunkFilm_ == 2 && needPolicy;
    const bool valueFilm = valueFilm_ == 2;
    if (policyFilm || valueFilm) {
        // Global gain/shift on the trunk output.  The film input is the pooled
        // view of E (mean, regions, max, globals), which the incremental feature
        // sums already provide.  v6 keeps the policy on the true hands and gives
        // the value the same film weights with the 18 hand columns subtracted
        // (exactly the film evaluated with those globals zeroed).
        alignas(32) float base[kValueInput];
        float* mean = base;
        float* regions = base + kChannels;
        float* peak = regions + kGroups * kChannels;
        float* globs = peak + kChannels;
        const float invCell = unit * (1.0f / 81.0f);
        const float invGroup = unit * (1.0f / 9.0f);
        const std::int32_t* sum = features.sum();
        for (int k = 0; k < kChannels; ++k) mean[k] = static_cast<float>(sum[k]) * invCell;
        for (int g = 0; g < kGroups; ++g) {
            const std::int32_t* grp = features.group(g);
            for (int k = 0; k < kChannels; ++k)
                regions[g * kChannels + k] = static_cast<float>(grp[k]) * invGroup;
        }
        for (int k = 0; k < kChannels; ++k) peak[k] = -1e30f;
        for (int c = 0; c < kCells; ++c) simd::maxF32(peak, eGrid_[c], kChannels);
        std::memcpy(globs, globals, sizeof(float) * kGlobals);
        alignas(32) float filmOut[2 * kChannels];
        simd::gemvF32(filmOut, filmW_.data(), base, filmB_.data(), 2 * kChannels, policyInput_);
        if (valueFilm) {
            alignas(32) float valueOut[2 * kChannels];
            for (int k = 0; k < 2 * kChannels; ++k) valueOut[k] = filmOut[k];
            if (valueGlobalsSkip_ > 0) {
                // v6: subtract the hand columns so the same film weights are
                // evaluated with those globals zeroed.  v7 uses full globals or
                // no film at all, never this legacy path.
                const int handBase = 11 * kChannels;
                for (int j = 0; j < valueGlobalsSkip_; ++j) {
                    const float g = globals[j];
                    for (int r = 0; r < 2 * kChannels; ++r)
                        valueOut[r] -= filmW_[static_cast<std::size_t>(r) * policyInput_ +
                                              handBase + j] * g;
                }
            }
            alignas(32) float mul[kChannels];
            for (int k = 0; k < kChannels; ++k) mul[k] = 1.0f + valueOut[k];
            const float* valueAdd = valueOut + kChannels;
            for (int c = 0; c < kCells; ++c)
                simd::affineF32(vfeat_[c], trunk[c], mul, valueAdd, kChannels);
        } else {
            for (int c = 0; c < kCells; ++c)
                for (int k = 0; k < kChannels; ++k) vfeat_[c][k] = trunk[c][k];
        }
        if (policyFilm) {
            alignas(32) float mul[kChannels];
            for (int k = 0; k < kChannels; ++k) mul[k] = 1.0f + filmOut[k];
            const float* policyAdd = filmOut + kChannels;
            for (int c = 0; c < kCells; ++c)
                simd::affineF32(feat_[c], trunk[c], mul, policyAdd, kChannels);
        } else if (needPolicy) {
            for (int c = 0; c < kCells; ++c)
                for (int k = 0; k < kChannels; ++k) feat_[c][k] = trunk[c][k];
        }
    } else {
        for (int c = 0; c < kCells; ++c)
            for (int k = 0; k < kChannels; ++k) vfeat_[c][k] = trunk[c][k];
        if (needPolicy) {
            for (int c = 0; c < kCells; ++c)
                for (int k = 0; k < kChannels; ++k) feat_[c][k] = trunk[c][k];
        }
    }
}

void Net::buildTrunkContext(const float* globals, float* ctx, int globalsSkip,
                           bool valueGrid) const {
    const float(*grid)[kChannels] = valueGrid ? vfeat_ : feat_;
    float* mean = ctx;
    float* regions = ctx + kChannels;
    float* peak = regions + kGroups * kChannels;
    float* globs = peak + kChannels;
    std::memset(mean, 0, sizeof(float) * kChannels);
    std::memset(regions, 0, sizeof(float) * kGroups * kChannels);
    for (int k = 0; k < kChannels; ++k) peak[k] = -1e30f;
    for (int c = 0; c < kCells; ++c) {
        const int g = pattern::groupOf(c);
        simd::addF32(mean, grid[c], kChannels);
        simd::addF32(regions + g * kChannels, grid[c], kChannels);
        simd::maxF32(peak, grid[c], kChannels);
    }
    for (int k = 0; k < kChannels; ++k) mean[k] *= 1.0f / 81.0f;
    for (int g = 0; g < kGroups; ++g)
        for (int k = 0; k < kChannels; ++k) regions[g * kChannels + k] *= 1.0f / 9.0f;
    std::memcpy(globs, globals + globalsSkip,
                sizeof(float) * (kGlobals - globalsSkip));
    if (valueGrid && valuePool_ > 0) {
        // v7 content-weighted averages: each learned 32-wide query scores all
        // 81 cells, a softmax turns the scores into weights, and the weighted
        // mean of the value features is appended after the 376 old inputs.
        // Nothing here is cached: it always reads the current vfeat_ grid, so
        // play/undo correctness follows the existing trunk state.
        const float safeMax = 1e30f;
        for (int q = 0; q < valuePool_; ++q) {
            const float* query = valuePoolQ_.data() + static_cast<std::size_t>(q) * kChannels;
            float score[kCells];
            float peakScore = -safeMax;
            for (int c = 0; c < kCells; ++c) {
                score[c] = simd::dotF32(grid[c], query, kChannels);
                peakScore = score[c] > peakScore ? score[c] : peakScore;
            }
            float* dst = ctx + kValueInputTrunk + static_cast<std::size_t>(q) * kChannels;
            std::memset(dst, 0, sizeof(float) * kChannels);
            float total = 0.0f;
            for (int c = 0; c < kCells; ++c) {
                const float wgt = std::exp(score[c] - peakScore);
                total += wgt;
                for (int k = 0; k < kChannels; ++k) dst[k] += wgt * grid[c][k];
            }
            const float inv = 1.0f / total;
            for (int k = 0; k < kChannels; ++k) dst[k] *= inv;
        }
    }
}

void Net::prepareTrunk(const Features& features, const float* globals, NodeEval& node) const {
    syncTrunk(features, globals, true);
    alignas(32) float valueCtx[kValueInput];
    buildTrunkContext(globals, valueCtx, valueGlobalsSkip_, true);
    NetOut out;
    valueFromContext(valueCtx, out);
    node.score = out.score;
    node.win = out.win;

    // The policy head keeps the true hands in its context and its own film
    // map (v6); the value head above used the hand-free pair.
    buildTrunkContext(globals, node.ctx, 0, false);
    alignas(32) float hctxRaw[kContextMax];
    simd::gemvF32(hctxRaw, modHW_.data(), node.ctx, modHB_.data(), context_, policyInput_);
    for (int j = 0; j < context_; ++j) node.h8[j] = std::tanh(hctxRaw[j]);
    alignas(32) float wNode[kChannels];
    for (int k = 0; k < kChannels; ++k) {
        float delta = 0.0f;
        for (int j = 0; j < context_; ++j)
            delta += modWf_[static_cast<std::size_t>(j) * kChannels + k] * node.h8[j];
        wNode[k] = cellWf_[k] + delta;
    }
    for (int g = 0; g < kGroups; ++g) {
        alignas(32) float acc[kChannels];
        std::memset(acc, 0, sizeof(acc));
        for (int c = 0; c < kCells; ++c) {
            if (pattern::groupOf(c) != g) continue;
            simd::addF32(acc, feat_[c], kChannels);
        }
        for (int k = 0; k < kChannels; ++k) acc[k] *= 1.0f / 9.0f;
        node.regionScore[g] = simd::dotF32(acc, regionW_.data(), kChannels);
    }
    for (int n = 0; n < 9; ++n)
        node.numCtx[n] = simd::dotF32(
            node.ctx, numCtx_.data() + static_cast<std::size_t>(n) * policyInput_, policyInput_);
    for (int c = 0; c < kCells; ++c)
        node.cell[c] = simd::dotF32(feat_[c], wNode, kChannels) + cellB_ + cellPos_[c] +
                       node.regionScore[pattern::groupOf(c)];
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
    const bool v7 = trunkBlocks_ > 0 && valueGlobalsSkip_ == 0 &&
                    (valuePool_ > 0 || valueFilm_ != trunkFilm_);
    const std::uint32_t version =
        trunkBlocks_ > 0 ? (v7 ? kVersionTrunkValue
                               : (valueGlobalsSkip_ > 0 ? kVersionTrunkNoHands : kVersionTrunk))
                         : (spatial_ ? kVersionSpatial : (cellIdDim_ > 0 ? kVersionCellId : kVersion));
    const std::uint32_t channels = kChannels;
    const std::uint32_t codebookSize = static_cast<std::uint32_t>(codebook_.size() / kChannels);
    const std::uint32_t groups = kGroups;
    const std::uint32_t hidden1 = static_cast<std::uint32_t>(hidden1_);
    const std::uint32_t hidden2 = static_cast<std::uint32_t>(hidden2_);
    const std::uint32_t globals = kGlobals;
    const std::uint32_t flags = packFlags(context_, cellIdDim_);
    const float featureScale = trunkBlocks_ > 0 ? 1.0f / codebookUnit_ : kFeatureScale;
    const float policyScale = featureScale * 1024.0f;
    const std::uint32_t valueInput = static_cast<std::uint32_t>(valueInput_);
    const std::uint32_t trunkBlocks = static_cast<std::uint32_t>(trunkBlocks_);
    const std::uint32_t trunkFilm = v7
        ? (static_cast<std::uint32_t>(trunkFilm_) |
           (static_cast<std::uint32_t>(valueFilm_) << 8) |
           (static_cast<std::uint32_t>(valuePool_) << 16))
        : static_cast<std::uint32_t>(trunkFilm_);
    const std::uint32_t policyInput =
        (trunkBlocks_ > 0 && (valueGlobalsSkip_ > 0 || v7))
            ? static_cast<std::uint32_t>(policyInput_)
            : 0u;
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
    std::memcpy(header + 52, &trunkBlocks, 4);
    std::memcpy(header + 56, &trunkFilm, 4);
    std::memcpy(header + 60, &policyInput, 4);

    bool ok = std::fwrite(header, 1, kHeaderSize, file) == kHeaderSize;
    auto write = [&](const void* src, std::size_t bytes) {
        return std::fwrite(src, 1, bytes, file) == bytes;
    };
    if (trunkBlocks_ > 0) {
        ok = ok && write(codebook_.data(), codebook_.size() * sizeof(std::int16_t)) &&
             write(cellWf_.data(), cellWf_.size() * sizeof(float)) &&
             write(&cellB_, sizeof(float)) &&
             write(cellPos_.data(), cellPos_.size() * sizeof(float)) &&
             write(numWf_.data(), numWf_.size() * sizeof(float)) &&
             write(numB_, sizeof(numB_)) && write(numPos_.data(), numPos_.size() * sizeof(float)) &&
             write(regionW_.data(), regionW_.size() * sizeof(float)) &&
             write(modWf_.data(), modWf_.size() * sizeof(float)) &&
             write(modHW_.data(), modHW_.size() * sizeof(float)) &&
             write(modHB_.data(), modHB_.size() * sizeof(float)) &&
             write(numCtx_.data(), numCtx_.size() * sizeof(float)) &&
             write(vW1_.data(), vW1_.size() * sizeof(float)) &&
             write(vB1_.data(), vB1_.size() * sizeof(float)) &&
             write(vW2_.data(), vW2_.size() * sizeof(float)) &&
             write(vB2_.data(), vB2_.size() * sizeof(float)) &&
             write(vW3_.data(), vW3_.size() * sizeof(float)) && write(&vB3_, sizeof(float)) &&
             write(vW4_.data(), vW4_.size() * sizeof(float)) && write(&vB4_, sizeof(float)) &&
             (trunkFilm_ == 0 ||
              (write(filmW_.data(), filmW_.size() * sizeof(float)) &&
               write(filmB_.data(), filmB_.size() * sizeof(float)))) &&
             write(trunkDw_.data(), trunkDw_.size() * sizeof(float)) &&
             write(trunkDwB_.data(), trunkDwB_.size() * sizeof(float)) &&
             write(trunkPw_.data(), trunkPw_.size() * sizeof(float)) &&
             write(trunkPwB_.data(), trunkPwB_.size() * sizeof(float)) &&
             (!v7 || valuePool_ == 0 ||
              write(valuePoolQ_.data(), valuePoolQ_.size() * sizeof(float)));
        std::fclose(file);
        if (!ok) {
            if (error) *error = "short write to " + path;
            return false;
        }
        return true;
    }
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
    hidden1_ = kHidden1;
    hidden2_ = kHidden2;
    trunkBlocks_ = 0;
    trunkFilm_ = 0;
    filmW_.clear();
    filmB_.clear();
    trunkDw_.clear();
    trunkDwB_.clear();
    trunkPw_.clear();
    trunkPwB_.clear();
    cellWf_.clear();
    numWf_.clear();
    modWf_.clear();
    trunkInit_ = false;
    context_ = kContext;
    cellIdDim_ = 0;
    spatial_ = true;
    valueInput_ = kValueInput;
    policyInput_ = kValueInput;
    valueGlobalsSkip_ = 0;
    valueFilm_ = 0;
    valuePool_ = 0;
    valuePoolQ_.clear();
    cellId_.clear();
    cellIdF_.clear();
    cellKey_.clear();
    loaded_ = true;
    rebuildDerived();
}

void Net::initRandomTrunk(std::uint64_t seed, int blocks, int film, bool noHands,
                          int valuePool, int valueFilm) {
    initRandom(seed);
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ull);
    const auto uniform = [&](float scale) {
        return (static_cast<float>(rng() % 10001) / 10000.0f - 0.5f) * 2.0f * scale;
    };
    hidden1_ = kHidden1;
    hidden2_ = kHidden2;
    trunkBlocks_ = blocks;
    trunkFilm_ = film;
    valueFilm_ = valueFilm < 0 ? film : valueFilm;
    valuePool_ = valuePool;
    policyInput_ = kPolicyInputTrunk;
    valueGlobalsSkip_ = noHands ? kHandGlobals : 0;
    valueInput_ = noHands ? kValueInputTrunkNoHands : kValueInputTrunk + valuePool * kChannels;
    spatial_ = false;
    context_ = kContext;
    cellIdDim_ = 0;
    cellWf_.assign(kChannels, 0.0f);
    for (auto& v : cellWf_) v = uniform(0.05f);
    numWf_.assign(static_cast<std::size_t>(9) * kChannels, 0.0f);
    for (auto& v : numWf_) v = uniform(0.05f);
    modWf_.assign(static_cast<std::size_t>(context_) * kChannels, 0.0f);
    for (auto& v : modWf_) v = uniform(0.02f);
    modHW_.assign(static_cast<std::size_t>(context_) * policyInput_, 0.0f);
    for (auto& v : modHW_) v = uniform(0.02f);
    modHB_.assign(context_, 0.0f);
    numCtx_.assign(static_cast<std::size_t>(9) * policyInput_, 0.0f);
    for (auto& v : numCtx_) v = uniform(0.01f);
    vW1_.assign(static_cast<std::size_t>(hidden1_) * valueInput_, 0.0f);
    for (auto& v : vW1_) v = uniform(0.05f);
    vB1_.assign(hidden1_, 0.0f);
    vW2_.assign(static_cast<std::size_t>(hidden2_) * hidden1_, 0.0f);
    for (auto& v : vW2_) v = uniform(0.1f);
    vB2_.assign(hidden2_, 0.0f);
    vW3_.assign(hidden2_, 0.0f);
    for (auto& v : vW3_) v = uniform(0.1f);
    vW4_.assign(hidden2_, 0.0f);
    for (auto& v : vW4_) v = uniform(0.1f);
    vB3_ = 0.0f;
    vB4_ = 0.0f;
    filmW_.assign(static_cast<std::size_t>(2 * kChannels) * policyInput_, 0.0f);
    for (auto& v : filmW_) v = uniform(0.03f);
    filmB_.assign(2 * kChannels, 0.0f);
    for (auto& v : filmB_) v = uniform(0.05f);
    const std::size_t nBlocks = static_cast<std::size_t>(blocks);
    trunkDw_.assign(nBlocks * 9 * kChannels, 0.0f);
    for (auto& v : trunkDw_) v = uniform(0.2f);
    trunkDwB_.assign(nBlocks * kChannels, 0.0f);
    for (auto& v : trunkDwB_) v = uniform(0.1f);
    trunkPw_.assign(nBlocks * kChannels * kChannels, 0.0f);
    for (auto& v : trunkPw_) v = uniform(0.08f);
    trunkPwB_.assign(nBlocks * kChannels, 0.0f);
    for (auto& v : trunkPwB_) v = uniform(0.1f);
    valuePoolQ_.assign(static_cast<std::size_t>(valuePool_) * kChannels, 0.0f);
    for (auto& v : valuePoolQ_) v = uniform(0.05f);
    trunkInit_ = false;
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
    hidden1_ = kHidden1;
    hidden2_ = kHidden2;
    trunkBlocks_ = 0;
    trunkFilm_ = 0;
    filmW_.clear();
    filmB_.clear();
    trunkDw_.clear();
    trunkDwB_.clear();
    trunkPw_.clear();
    trunkPwB_.clear();
    cellWf_.clear();
    numWf_.clear();
    modWf_.clear();
    trunkInit_ = false;
    context_ = kContext;
    cellIdDim_ = 0;
    spatial_ = true;
    valueInput_ = kValueInput;
    policyInput_ = kValueInput;
    valueGlobalsSkip_ = 0;
    valueFilm_ = 0;
    valuePool_ = 0;
    valuePoolQ_.clear();
    cellId_.clear();
    cellIdF_.clear();
    cellKey_.clear();
    loaded_ = true;
    rebuildDerived();
}

}  // namespace shuyi::nnue
