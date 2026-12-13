#include "shuyi_nnue/features.h"

#include <cstring>

namespace shuyi::nnue {

namespace {

// Cross maximum per colour around `cell`, or -1 when the cell is occupied.
void crossMaxima(const Board& board, int cell, std::int8_t* redMax, std::int8_t* blackMax) {
    if (board.stoneAt(cell) != 0) {
        *redMax = -1;
        *blackMax = -1;
        return;
    }
    int cells[5];
    const int n = pattern::crossCells(cell, cells);
    int red = 0;
    int black = 0;
    for (int i = 0; i < n; ++i) {
        const int v = board.stoneAt(cells[i]);
        if (v > 0) {
            if (v > red) red = v;
        } else if (v < 0) {
            if (-v > black) black = -v;
        }
    }
    *redMax = static_cast<std::int8_t>(red);
    *blackMax = static_cast<std::int8_t>(black);
}

}  // namespace

void Features::rebucket(int cell, const Board& board) {
    if (redMax_[cell] >= 0) {
        --bucket_[0][blackMax_[cell]];
        --bucket_[1][redMax_[cell]];
    }
    crossMaxima(board, cell, &redMax_[cell], &blackMax_[cell]);
    if (redMax_[cell] >= 0) {
        ++bucket_[0][blackMax_[cell]];
        ++bucket_[1][redMax_[cell]];
    }
}

void Features::reset(const Board& board, const std::int16_t* codebook) {
    codebook_ = codebook;
    std::memset(sum_, 0, sizeof(sum_));
    std::memset(group_, 0, sizeof(group_));
    std::memset(row_, 0, sizeof(row_));
    std::memset(col_, 0, sizeof(col_));
    std::memset(bucket_, 0, sizeof(bucket_));
    std::memset(redMax_, -1, sizeof(redMax_));
    std::memset(blackMax_, -1, sizeof(blackMax_));
    const std::int8_t* stones = board.stoneData();
    for (int c = 0; c < kCells; ++c) {
        const int idx = pattern::crossIndex(stones, c);
        pattern_[c] = idx;
        const std::int16_t* src = codebook_ + static_cast<std::size_t>(idx) * kChannels;
        std::int16_t* dst = cell_[c];
        std::int32_t* s = sum_;
        std::int32_t* g = group_[pattern::groupOf(c)];
        std::int32_t* r = row_[c / 9];
        std::int32_t* q = col_[c % 9];
        for (int k = 0; k < kChannels; ++k) {
            const std::int16_t v = src[k];
            dst[k] = v;
            s[k] += v;
            g[k] += v;
            r[k] += v;
            q[k] += v;
        }
    }
    for (int c = 0; c < kCells; ++c) rebucket(c, board);
}

// The compiler vectorises these two loops (32 int16 per cell); they are the
// hottest non-net code in the search, and both operands are 32-byte aligned
// class members, so the emitted code uses aligned loads.
void Features::refresh(const Board& board, int cell) {
    int cells[5];
    const int n = pattern::crossCells(cell, cells);
    const std::int8_t* stones = board.stoneData();
    for (int i = 0; i < n; ++i) {
        const int c = cells[i];
        const int idx = pattern::crossIndex(stones, c);
        pattern_[c] = idx;
        const std::int16_t* src = codebook_ + static_cast<std::size_t>(idx) * kChannels;
        std::int16_t* dst = cell_[c];
        std::int32_t* s = sum_;
        std::int32_t* g = group_[pattern::groupOf(c)];
        std::int32_t* r = row_[c / 9];
        std::int32_t* q = col_[c % 9];
        for (int k = 0; k < kChannels; ++k) {
            const std::int16_t nv = src[k];
            const std::int16_t ov = dst[k];
            if (nv != ov) {
                const std::int32_t delta = static_cast<std::int32_t>(nv) - ov;
                dst[k] = nv;
                s[k] += delta;
                g[k] += delta;
                r[k] += delta;
                q[k] += delta;
            }
        }
        rebucket(c, board);
    }
}

bool Features::matchesRebuild(const Board& board, std::string* error) const {
    Features ref;
    ref.reset(board, codebook_);
    if (std::memcmp(sum_, ref.sum_, sizeof(sum_)) != 0) {
        if (error) *error = "feature sum differs from a full rebuild";
        return false;
    }
    if (std::memcmp(group_, ref.group_, sizeof(group_)) != 0) {
        if (error) *error = "grouped features differ from a full rebuild";
        return false;
    }
    if (std::memcmp(row_, ref.row_, sizeof(row_)) != 0) {
        if (error) *error = "row features differ from a full rebuild";
        return false;
    }
    if (std::memcmp(col_, ref.col_, sizeof(col_)) != 0) {
        if (error) *error = "column features differ from a full rebuild";
        return false;
    }
    if (std::memcmp(bucket_, ref.bucket_, sizeof(bucket_)) != 0) {
        if (error) *error = "number buckets differ from a full rebuild";
        return false;
    }
    if (std::memcmp(cell_, ref.cell_, sizeof(cell_)) != 0) {
        if (error) *error = "per-cell features differ from a full rebuild";
        return false;
    }
    return true;
}

}  // namespace shuyi::nnue
