// The distilled pattern-codebook network ("ShuyiNNUE").
//
// It is deliberately *not* a convolutional network.  A CNN spends almost all of
// its time re-deriving features for local patterns that did not change; in this
// game a move changes at most five crosses, so the same information can be
// looked up from a table.  Following Rapfi (arXiv:2503.13178), the expensive
// pattern extractor is trained as a network and then baked into a codebook --
// here the codebook rows are trained directly as an embedding table, because the
// canonical cross index is small enough (177,100 rows) that gradient sparsity is
// not a problem at our data volumes.
//
// Layout:
//
//   features   E[c] = codebook[crossIndex(c)]            int16 x 32 per cell
//   pooling    mean over 81 cells, mean over each 3x3 region   (10 x 32 values)
//   value      concat(10x32 pooled, 24 globals) -> 64 ReLU -> 32 ReLU -> score
//                                                                       -> win
//   policy     per-cell scalar  (int16 dot)             -- the shortlist
//              per-(cell, number) logit                  -- the ordering
//
// The value head predicts the *final total score* (P + A) from the side to move,
// in points.  That is the quantity alpha-beta maximises in this game: there is no
// mate, the terminal score is an integer plus A, and a win is simply a positive
// score.  A win-probability head is carried as well (it is what MCTS wants, and
// what the teacher reports) but the searcher uses the score.
//
// File format ("SHUYINUE", little-endian, 64-byte header):
//
//   0  magic[8]
//   8  u32 version
//  12  u32 channels
//  16  u32 codebookSize
//  20  u32 groups
//  24  u32 hidden1
//  28  u32 hidden2
//  32  u32 globals
//  36  u32 flags              bit0: win head present
//  40  f32 featureScale
//  44  f32 policyScale
//  48  u32 reserved
//  52  u32 reserved
//  56  u64 reserved
//  64  i16 codebook[codebookSize * channels]
//      i16 cellW[channels]
//      f32 cellB
//      i16 numW[9 * channels]
//      f32 numB[9]
//      f32 numG[9 * globals]
//      f32 vW1[hidden1 * valueInput]
//      f32 vB1[hidden1]
//      f32 vW2[hidden2 * hidden1]
//      f32 vB2[hidden2]
//      f32 vW3[hidden2]
//      f32 vB3
//      f32 vW4[hidden2]
//      f32 vB4
//
// `python/shuyi_nnue/export.py` writes exactly this and
// `python/tools/parity.py` compares the two forwards on random positions.
#pragma once

#include "shuyi_nnue/features.h"

#include <cstdint>
#include <string>
#include <vector>

namespace shuyi::nnue {

constexpr int kValueInput = 10 * kChannels + kGlobals;  // 344
constexpr int kHidden1 = 64;
constexpr int kHidden2 = 32;

struct NetOut {
    float score = 0.0f;  // expected final total (P + A) from the side to move, points
    float win = 0.5f;    // win probability, side to move
};

// The 24 global features.  Kept as a free function because the search, the
// bench and the Python exporter must all agree on the order:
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

    void value(const Features& features, const float* globals, NetOut& out) const;
    // Per-cell policy logits.  The cell head is a single int16 dot product, so it
    // is precomputed once per codebook row at load time: ordering touches all 81
    // cells at every node, and reading 81 int32 beats 81 dot products plus 5 KB of
    // codebook rows per node.
    void cellLogits(const Features& features, float* out) const;
    // `out` must hold 9 values; cell must be an in-range cell index.
    void numberLogits(const Features& features, const float* globals, int cell, float* out) const;

private:
    void rebuildDerived();

    bool loaded_ = false;
    std::vector<std::int16_t> codebook_;
    std::vector<std::int16_t> cellW_;
    float cellB_ = 0.0f;
    std::vector<std::int32_t> cellScore_;  // per codebook row: dot(codebook row, cellW_)
    std::vector<std::int16_t> numW_;
    float numB_[9]{};
    std::vector<float> numG_;  // 9 * kGlobals
    std::vector<float> vW1_, vB1_, vW2_, vB2_, vW3_, vW4_;
    float vB3_ = 0.0f;
    float vB4_ = 0.0f;
};

}  // namespace shuyi::nnue
