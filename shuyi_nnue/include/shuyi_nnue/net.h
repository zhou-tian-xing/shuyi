// The distilled pattern-codebook network ("ShuyiNNUE"), file format v2.
//
// It is deliberately *not* a convolutional network.  A move changes at most five
// crosses, so the features of the other 76 cells are still valid: the expensive
// pattern extractor is trained as a table and looked up, following Rapfi
// (arXiv:2503.13178).
//
// Layout:
//
//   features   E[c] = codebook[crossIndex(c)]                  int16 x 32 / cell
//   pooling    mean over 81 cells, mean over each 3x3 region   (10 x 32 values)
//   ctx        [pooled, 24 globals]
//   value      ctx -> 64 ReLU -> 32 ReLU -> {score, win}
//   policy     cell:   dot(E[c], cellW + modW*tanh(modH*ctx))
//                      + cellBias + cellPos[c] + regionScore[group(c)]
//              number: dot(E[c], numW[n]) + numBias[n] + numPos[c][n]
//                      + ctx.numCtx[n] + cell(c)
//
// The three position-aware terms exist because the codebook alone is translation
// invariant: two empty cells with the same cross would otherwise get the same
// policy logit, while a search values them differently (the centre is worth more
// than a corner, and a shape is worth more in the region where the fight is).
// Without them the policy head cannot even fit a few hundred positions -- the
// overfit test in docs/PLAN_TRAINING.zh-CN.md records that measurement.
//
// The value head predicts the *final total score* (P + A) from the side to move,
// in points: that is the quantity alpha-beta maximises in this game (there is no
// mate, and a win is a positive score).  A win head rides along for display and
// for MCTS.
//
// File format ("SHUYINUE", little-endian, 64-byte header):
//
//   0  magic[8]
//   8  u32 version            (2)
//  12  u32 channels
//  16  u32 codebookSize
//  20  u32 groups
//  24  u32 hidden1
//  28  u32 hidden2
//  32  u32 globals
//  36  u32 flags              bit0: win head; bits 8..15: context width
//  40  f32 featureScale
//  44  f32 policyScale
//  48  u32 reserved
//  52  u32 reserved
//  56  u64 reserved
//  64  i16 codebook[codebookSize * channels]
//      i16 cellW[channels]
//      f32 cellBias
//      f32 cellPos[cells]
//      i16 numW[9 * channels]
//      f32 numBias[9]
//      f32 numPos[cells * 9]
//      f32 regionW[channels]
//      i16 modW[context * channels]
//      f32 modHWeight[context * valueInput]
//      f32 modHBias[context]
//      f32 numCtx[9 * valueInput]
//      f32 vW1[hidden1 * valueInput], vB1[hidden1]
//      f32 vW2[hidden2 * hidden1],    vB2[hidden2]
//      f32 vW3[hidden2],              vB3
//      f32 vW4[hidden2],              vB4
//
// `python/shuyi_nnue/export.py` writes exactly this and
// `python/tests/test_parity.py` compares the two forwards on random positions.
#pragma once

#include "shuyi_nnue/features.h"

#include <cstdint>
#include <string>
#include <vector>

namespace shuyi::nnue {

// Value-head input layout.  v2/v3 stop after the globals (10 pooled blocks =
// 344); v4 appends row means, column means and the number ledger, because mean
// pooling is blind to arrangement and the ledger is what says which numbers can
// still take what.
constexpr int kPooledBlocks = 10;                            // mean + 9 regions
constexpr int kRowOffset = kPooledBlocks * kChannels;        // 320
constexpr int kColOffset = kRowOffset + 9 * kChannels;       // 608
constexpr int kContestOffset = kColOffset + 9 * kChannels;   // 896
constexpr int kGlobalsOffset = kContestOffset + kContest;    // 914
constexpr int kValueInput = kGlobalsOffset + kGlobals;       // 938
constexpr int kValueInputLegacy = 10 * kChannels + kGlobals;  // 344
constexpr int kHidden1 = 64;
constexpr int kHidden2 = 32;
constexpr int kContext = 8;  // default width of the global modulation vector
constexpr int kContextMax = 64;
constexpr int kCellIdMax = 128;

struct NetOut {
    float score = 0.0f;  // expected final total (P + A) from the side to move, points
    float win = 0.5f;    // win probability, side to move
};

// One node's cached evaluation: the pooled context, the modulated cell weights,
// the value head's output and the 81 cell policy logits.
struct NodeEval {
    float ctx[kValueInput]{};
    float h8[kContextMax]{};
    std::int16_t wNode[kChannels]{};
    float regionScore[kGroups]{};
    float numCtx[9]{};
    float cell[kCells]{};
    float score = 0.0f;
    float win = 0.5f;
};

// The 24 global features.  Kept as a free function because the search, the
// tools and the Python exporter must all agree on the order:
//   0..8   red remaining counts 1..9 / 3
//   9..17  black remaining counts 1..9 / 3
//   18     side to move  (+1 red, -1 black)
//   19     ply / 54
//   20     empty cells / 81
//   21     P / 30
//   22     A / 10
//   23     |A| / 10
void buildGlobals(const Board& board, int a2, float* out);

class Net {
public:
    bool load(const std::string& path, std::string* error = nullptr);
    bool save(const std::string& path, std::string* error = nullptr) const;
    // Deterministic weights, for tests and for searching with a random net.
    void initRandom(std::uint64_t seed);
    void initZero();
    bool loaded() const { return loaded_; }

    const std::int16_t* codebook() const { return codebook_.data(); }
    std::size_t codebookEntries() const { return codebook_.size() / kChannels; }
    int cellIdWidth() const { return cellIdDim_; }

    // Everything a search node needs in one pass: value head + policy context +
    // the 81 cell logits.  Leaves use `valueOnly`, which skips the policy work.
    void prepare(const Features& features, const float* globals, NodeEval& node) const;
    void valueOnly(const Features& features, const float* globals, NetOut& out) const;
    // Per-number logits for one cell, given the node it belongs to.
    void numberLogits(const Features& features, const NodeEval& node, int cell,
                      float* out) const;

private:
    void rebuildDerived();
    void buildContext(const Features& features, const float* globals, float* ctx) const;
    void valueFromContext(const float* ctx, NetOut& out) const;

    bool loaded_ = false;
    std::vector<std::int16_t> codebook_;

    std::vector<std::int16_t> cellW_;
    float cellB_ = 0.0f;
    std::vector<float> cellPos_;
    std::vector<std::int16_t> numW_;
    float numB_[9]{};
    std::vector<float> numPos_;
    std::vector<float> regionW_;
    std::vector<std::int16_t> modW_;
    std::vector<float> modHW_, modHB_;
    std::vector<float> numCtx_;
    // v3: cell(c) += <cellId[c], cellKey * ctx> / policyScale.  `cellIdF_` is the
    // dequantised copy so the per-cell dot is a plain float FMA on 81 x width.
    int context_ = kContext;
    int cellIdDim_ = 0;
    // v4: the value head also reads rows, columns and the number ledger.
    bool spatial_ = false;
    int valueInput_ = kValueInput;
    std::vector<std::int16_t> cellId_;
    std::vector<float> cellIdF_;
    std::vector<float> cellKey_;
    // Per codebook row: dot(codebook row, numW[n]) for the nine numbers.  It is
    // 6.4 MB of int32 and saves a 9-dot product for every shortlisted cell.
    std::vector<std::int32_t> numTable_;

    std::vector<float> vW1_, vB1_, vW2_, vB2_, vW3_, vW4_;
    float vB3_ = 0.0f;
    float vB4_ = 0.0f;
};

}  // namespace shuyi::nnue
