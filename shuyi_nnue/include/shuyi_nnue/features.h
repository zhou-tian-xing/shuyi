// Incremental pattern features.
//
// The board is decomposed into 81 crosses; each cross is one codebook index
// (pattern.h) and each row of the codebook is a 32-wide int16 feature vector.
// The heads consume pooled views of the resulting feature map:
//
//   sum_        the sum over all 81 cells            (a per-channel board total)
//   group_[g]   the sum over the 3x3 region g        (9 x 32, coarse locality)
//   row_[r]     the sum over row r                   (9 x 32, keeps orientation)
//   col_[c]     the sum over column c                (9 x 32, keeps orientation)
//   bucket_[s]  how many empty cells accept side s's numbers, by the enemy's
//               cross maximum there  (10 counts per side, the "number ledger")
//
// All of them are *additive* over cells, which is what makes them cheap: a stone
// at cell c changes the cross of exactly the cells in crossCells(c) -- at most 5 --
// so an update is 5 codebook lookups and 5 (add/subtract) pairs on the
// accumulators.  No float is involved, so play/undo restore the state exactly
// (a float accumulator would drift and make search depend on move order).
//
// `tests/test_features.cpp` checks the invariant that matters: after any
// sequence of play/undo, the incremental accumulators equal a full rebuild.
#pragma once

#include "shuyi_nnue/board.h"
#include "shuyi_nnue/pattern.h"

#include <cstdint>
#include <string>

namespace shuyi::nnue {

// Compile-time: the codebook row width, and therefore the value head's input
// width.  A model with a different width is refused at load time with a clear
// message rather than silently reinterpreting the weights.
constexpr int kChannels = 32;
constexpr int kGroups = pattern::kGroupsForHead;
constexpr int kGlobals = 24;
constexpr int kBucketMax = 10;   // enemy cross maximum 0..9
constexpr int kContest = 18;     // 2 sides x 9 numbers: cells still reachable
constexpr float kFeatureScale = 32.0f;  // int16 codebook unit

class Features {
public:
    // Full rebuild from the board.  `codebook` must be kCodebookSize * kChannels.
    void reset(const Board& board, const std::int16_t* codebook);

    // Re-derive the features of every cell whose cross contains `cell`.
    // Idempotent: calling it twice in a row changes nothing.
    void refresh(const Board& board, int cell);

    const std::int16_t* cell(int cell) const { return cell_[cell]; }
    // Codebook index of the cross centred on `cell`, kept in step with cell().
    std::int32_t pattern(int cell) const { return pattern_[cell]; }
    const std::int32_t* sum() const { return sum_; }
    const std::int32_t* group(int g) const { return group_[g]; }
    const std::int32_t* row(int r) const { return row_[r]; }
    const std::int32_t* col(int c) const { return col_[c]; }
    // Empty cells whose enemy cross maximum is exactly `m`, for side `s`:
    // side s may place any number n > m there (blocking rule) and wins the cell.
    std::int32_t bucket(int s, int m) const { return bucket_[s][m]; }
    const std::int16_t* codebook() const { return codebook_; }

    // For tests: recompute everything and compare against the incremental state.
    bool matchesRebuild(const Board& board, std::string* error = nullptr) const;

private:
    // Bucket bookkeeping for one cell: subtract the stored maxima' contribution,
    // recompute from the board, add it back.
    void rebucket(int cell, const Board& board);

    const std::int16_t* codebook_ = nullptr;
    alignas(32) std::int16_t cell_[kCells][kChannels]{};
    std::int32_t pattern_[kCells]{};
    alignas(32) std::int32_t sum_[kChannels]{};
    alignas(32) std::int32_t group_[kGroups][kChannels]{};
    alignas(32) std::int32_t row_[9][kChannels]{};
    alignas(32) std::int32_t col_[9][kChannels]{};
    // Cross maxima of the cell (red's max, black's max); -1 marks an occupied
    // cell, which contributes to no bucket.
    std::int8_t redMax_[kCells]{};
    std::int8_t blackMax_[kCells]{};
    std::int32_t bucket_[2][kBucketMax]{};
};

}  // namespace shuyi::nnue
