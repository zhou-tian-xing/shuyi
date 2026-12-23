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
// v5: the value head reads the pooled spatial trunk, which adds the per-channel
// maximum over the board to mean + region means (the cheap "is there a threat
// anywhere" statistic).  The pattern grid itself is mixed by depthwise-separable
// 3x3 blocks before the heads see it.
constexpr int kValueInputTrunk = 11 * kChannels + kGlobals;  // 376
// v6: the value head and the film drop the 18 hand counts; the policy head
// keeps the full 24 globals.  The file stores both widths.
constexpr int kHandGlobals = 18;
constexpr int kPolicyInputTrunk = kValueInputTrunk;                      // 376
constexpr int kValueInputTrunkNoHands = kValueInputTrunk - kHandGlobals;  // 358
constexpr int kHidden1Max = 128;
constexpr int kHidden2Max = 64;
constexpr int kTrunkMax = 2;
constexpr int kValuePoolMax = 8;  // v7: appended 32-wide content-weighted averages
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
    // Deterministic v5 weights with a spatial trunk, for the incremental test.
    void initRandomTrunk(std::uint64_t seed, int blocks = 2, int film = 2,
                         bool noHands = false, int valuePool = 0, int valueFilm = -1);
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
    // The next prepare/valueOnly rebuilds the whole spatial trunk instead of
    // diffing against the last board; the undo stack is cleared as well.
    void resetTrunkState() const;
    // Engine hot path, called right after Features::refresh of a played move:
    // advance the trunk by the cells that changed and remember how to undo it.
    // The alpha-beta edge then pays the convolutions once, not once per
    // evaluation and not a full rebuild per leaf.
    void pushTrunk(const Features& features) const;
    // Restore the trunk state saved by the matching pushTrunk.
    void popTrunk(const Features& features) const;

private:
    void rebuildDerived();
    void buildContext(const Features& features, const float* globals, float* ctx) const;
    void valueFromContext(const float* ctx, NetOut& out) const;
    // v5: keep the per-cell trunk output in step with `features` and fill
    // `feat_[c]` with the (optionally globally scaled) spatial feature of c.
    void syncTrunk(const Features& features, const float* globals, bool needPolicy) const;
    void updateConv(const Features& features) const;
    void applyChanged(const Features& features, const int* changed, int n) const;
    void buildTrunkContext(const float* globals, float* ctx, int globalsSkip,
                           bool valueGrid) const;
    void prepareTrunk(const Features& features, const float* globals, NodeEval& node) const;
    void convBlock(int block, int cell, const float* in, float* out) const;

    bool loaded_ = false;
    std::vector<std::int16_t> codebook_;

    std::vector<std::int16_t> cellW_;
    // v5 carries the policy weights as float (the spatial features are float,
    // so there is nothing to gain from the int16 quantisation there).
    std::vector<float> cellWf_, numWf_, modWf_;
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
    // v6: policy matrices use the full context; the value head and film use
    // the hand-free width.  For older formats both equal valueInput_.
    int policyInput_ = kValueInput;
    int valueGlobalsSkip_ = 0;  // 18 in v6: globals[18..23] are the value tail
    std::vector<std::int16_t> cellId_;
    std::vector<float> cellIdF_;
    std::vector<float> cellKey_;
    // Per codebook row: dot(codebook row, numW[n]) for the nine numbers.  It is
    // 6.4 MB of int32 and saves a 9-dot product for every shortlisted cell.
    std::vector<std::int32_t> numTable_;

    std::vector<float> vW1_, vB1_, vW2_, vB2_, vW3_, vW4_;
    float vB3_ = 0.0f;
    float vB4_ = 0.0f;

    // v5 spatial trunk.
    int hidden1_ = kHidden1;
    int hidden2_ = kHidden2;
    // Codebook unit of a v5 file (the header carries 1/256 there, finer than
    // the 1/32 the int16 policy dots of v2 needed).
    float codebookUnit_ = 1.0f / kFeatureScale;
    int trunkBlocks_ = 0;
    int trunkFilm_ = 0;  // policy: 0 none, 2 post-trunk global gain/shift
    int valueFilm_ = 0;  // value: 0 raw trunk features, 2 the same kind of film
    int valuePool_ = 0;  // v7: number of content-weighted averages appended to the value input
    std::vector<float> valuePoolQ_;  // [valuePool_][kChannels]
    std::vector<float> filmW_, filmB_;                 // [2C][valueInput], [2C]
    std::vector<float> trunkDw_, trunkDwB_;            // per block: [9][C], [C]
    std::vector<float> trunkPw_, trunkPwB_;            // per block: [C][C], [C]
    // The trunk state follows the last board the net was asked about.  The
    // engine is single-threaded per Net; a second board (new search, undo, the
    // opponent's reply) is picked up by diffing the 81 pattern indices, so the
    // state is correct even if the caller jumps.  A jump of more than a few
    // cells falls back to a full rebuild.
    mutable bool trunkInit_ = false;
    mutable std::int32_t lastPattern_[kCells]{};
    mutable float eGrid_[kCells][kChannels]{};
    mutable float h1_[kCells][kChannels]{};
    mutable float h2_[kCells][kChannels]{};
    mutable float feat_[kCells][kChannels]{};   // policy feature map
    mutable float vfeat_[kCells][kChannels]{};  // value feature map (hand-free film)
    // Per-move undo record: the rows of h1/h2 that `pushTrunk` overwrote.
    struct TrunkUndo {
        bool restore = false;
        int nChanged = 0;
        int changed[5] = {};
        int nH1 = 0;
        int h1Cells[21] = {};
        float oldH1[21][kChannels] = {};
        int nH2 = 0;
        int h2Cells[45] = {};
        float oldH2[45][kChannels] = {};
    };
    mutable std::vector<TrunkUndo> trunkUndo_;
};

}  // namespace shuyi::nnue
