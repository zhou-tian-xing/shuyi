#include "shuyi_nnue/board.h"

#include "shuyi_nnue/zobrist.h"

#include <algorithm>
#include <cstdio>

namespace shuyi::nnue {

namespace {
inline int sign(int v) { return (v > 0) - (v < 0); }
}  // namespace

void Board::reset(Ruleset ruleset) {
    std::memset(board_, 0, sizeof(board_));
    std::memset(cellScore_, 0, sizeof(cellScore_));
    std::memset(blockReach_, 0, sizeof(blockReach_));
    std::memset(hist_, 0, sizeof(hist_));
    for (int s = 0; s < 2; ++s) {
        remaining_[s][0] = 0;
        for (int n = 1; n <= 9; ++n) remaining_[s][n] = kPiecesPerNumber;
        maxAvail_[s] = 9;
        // 81 empty cells, every one of them with reach 0 on both sides.
        hist_[s][0] = kCells;
    }
    emptyCount_ = kCells;
    stones_ = 0;
    ply_ = 0;
    passes_ = 0;
    rawScore_ = 0;
    key_ = 0;
    ruleset_ = ruleset;
    undos_ = 0;
}

inline int Board::evaluateCell(int cell) const {
    const int x = cell % kBoardSize;
    const int y = cell / kBoardSize;
    int redMax = 0;
    int blackMax = 0;
    const int8_t* b = board_;
    auto add = [&](int c) {
        const int v = b[c];
        if (v > 0) redMax = v > redMax ? v : redMax;
        else if (v < 0) { const int m = -v; blackMax = m > blackMax ? m : blackMax; }
    };
    add(cell);
    if (x > 0) add(cell - 1);
    if (x + 1 < kBoardSize) add(cell + 1);
    if (y > 0) add(cell - kBoardSize);
    if (y + 1 < kBoardSize) add(cell + kBoardSize);
    return sign(redMax - blackMax);
}

void Board::updateCellScore(int cell) {
    const int next = evaluateCell(cell);
    if (next != cellScore_[cell]) {
        rawScore_ += next - cellScore_[cell];
        cellScore_[cell] = static_cast<int8_t>(next);
    }
}

void Board::recomputeReach(int cell) {
    const int x = cell % kBoardSize;
    const int y = cell / kBoardSize;
    int redMax = 0;
    int blackMax = 0;
    const int8_t* b = board_;
    auto add = [&](int c) {
        const int v = b[c];
        if (v > 0) redMax = v > redMax ? v : redMax;
        else if (v < 0) { const int m = -v; blackMax = m > blackMax ? m : blackMax; }
    };
    if (x > 0) add(cell - 1);
    if (x + 1 < kBoardSize) add(cell + 1);
    if (y > 0) add(cell - kBoardSize);
    if (y + 1 < kBoardSize) add(cell + kBoardSize);
    blockReach_[0][cell] = static_cast<uint8_t>(blackMax);
    blockReach_[1][cell] = static_cast<uint8_t>(redMax);
}

void Board::recomputeMaxAvail(int sideIndex) {
    int best = 0;
    for (int n = 9; n >= 1; --n) {
        if (remaining_[sideIndex][n] != 0) { best = n; break; }
    }
    maxAvail_[sideIndex] = static_cast<uint8_t>(best);
}

int Board::legalMoves(uint16_t* out) const {
    if (gameOver()) return 0;
    const int s = side();
    const uint8_t* rem = remaining_[s];
    const bool blocks = rulesetBlocks(ruleset_);
    int count = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        if (board_[cell] != 0) continue;
        const int floorNumber = blocks ? blockReach_[s][cell] + 1 : 1;
        for (int n = floorNumber; n <= 9; ++n) {
            if (rem[n] != 0) out[count++] = makeMove(cell, n);
        }
    }
    return count;
}

int Board::searchMoves(uint16_t* out) const {
    const int count = legalMoves(out);
    if (count == 0 && rulesetHasPass(ruleset_) && !gameOver()) {
        out[0] = kMovePass;
        return 1;
    }
    return count;
}

bool Board::isLegal(uint16_t move) const {
    if (move >= kMaxMoves) return false;
    const int cell = move / 9;
    const int number = move % 9 + 1;
    if (board_[cell] != 0) return false;
    if (stones_ >= kTotalMoves) return false;
    if (remaining_[side()][number] == 0) return false;
    if (rulesetBlocks(ruleset_) && number <= blockReach_[side()][cell]) return false;
    return true;
}

bool Board::play(uint16_t move) {
    if (move == kMovePass) return pass();
    if (!isLegal(move)) return false;
    if (undos_ >= kMaxPly + 2) return false;

    const int cell = move / 9;
    const int number = move % 9 + 1;
    const int s = side();

    int cells[5];
    const int n = pattern::crossCells(cell, cells);
    for (int i = 0; i < n; ++i)
        if (board_[cells[i]] == 0) removeHist(cells[i]);

    UndoRecord& u = undo_[undos_++];
    u.move = move;
    u.rawScore = rawScore_;
    for (int i = 0; i < n; ++i) u.cellScore[i] = cellScore_[cells[i]];

    board_[cell] = static_cast<int8_t>(s == 0 ? number : -number);
    if (--remaining_[s][number] == 0) recomputeMaxAvail(s);
    --emptyCount_;
    ++stones_;
    ++ply_;
    key_ ^= zobrist::piece(s, number, cell) ^ zobrist::sideKey();

    for (int i = 0; i < n; ++i) {
        recomputeReach(cells[i]);
        if (board_[cells[i]] == 0) addHist(cells[i]);
        updateCellScore(cells[i]);
    }
    return true;
}

bool Board::pass() {
    if (!rulesetHasPass(ruleset_)) return false;
    if (gameOver()) return false;
    if (canPlaceAny(side())) return false;
    if (undos_ >= kMaxPly + 2) return false;
    UndoRecord& u = undo_[undos_++];
    u.move = kMovePass;
    u.rawScore = rawScore_;
    ++passes_;
    ++ply_;
    key_ ^= zobrist::sideKey();
    return true;
}

void Board::undo() {
    if (undos_ == 0) return;
    const UndoRecord u = undo_[--undos_];
    if (u.move == kMovePass) {
        --passes_;
        --ply_;
        key_ ^= zobrist::sideKey();
        return;
    }
    const int cell = u.move / 9;
    const int number = u.move % 9 + 1;
    // The side that played: the ply counter has not been decremented yet, so the
    // side to move is the opponent.
    const int s = side() ^ 1;

    int cells[5];
    const int n = pattern::crossCells(cell, cells);
    for (int i = 0; i < n; ++i)
        if (board_[cells[i]] == 0) removeHist(cells[i]);

    board_[cell] = 0;
    if (remaining_[s][number]++ == 0) recomputeMaxAvail(s);
    ++emptyCount_;
    --stones_;
    --ply_;
    key_ ^= zobrist::piece(s, number, cell) ^ zobrist::sideKey();
    rawScore_ = u.rawScore;

    for (int i = 0; i < n; ++i) {
        recomputeReach(cells[i]);
        if (board_[cells[i]] == 0) addHist(cells[i]);
        cellScore_[cells[i]] = u.cellScore[i];
    }
}

void Board::rebuildDerived() {
    rawScore_ = 0;
    std::memset(cellScore_, 0, sizeof(cellScore_));
    std::memset(hist_, 0, sizeof(hist_));
    emptyCount_ = 0;
    stones_ = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        recomputeReach(cell);
        if (board_[cell] == 0) {
            addHist(cell);
            ++emptyCount_;
        } else {
            ++stones_;
        }
    }
    for (int cell = 0; cell < kCells; ++cell) updateCellScore(cell);
}

int Board::validate(std::string* error) const {
    Board ref = *this;
    ref.rebuildDerived();
    if (ref.rawScore_ != rawScore_) {
        if (error) *error = "raw score differs from a from-scratch recomputation";
        return 1;
    }
    if (std::memcmp(ref.cellScore_, cellScore_, sizeof(cellScore_)) != 0) {
        if (error) *error = "per-cell score differs from a from-scratch recomputation";
        return 2;
    }
    if (std::memcmp(ref.blockReach_, blockReach_, sizeof(blockReach_)) != 0) {
        if (error) *error = "blocking reach differs from a from-scratch recomputation";
        return 3;
    }
    for (int s = 0; s < 2; ++s) {
        for (int r = 0; r < 10; ++r) {
            if (ref.hist_[s][r] != hist_[s][r]) {
                if (error) *error = "empty-cell histogram differs from a recomputation";
                return 4;
            }
        }
    }
    if (ref.emptyCount_ != emptyCount_ || ref.stones_ != stones_) {
        if (error) *error = "stone/empty counters are inconsistent";
        return 5;
    }
    // Zobrist key from scratch, same recipe as core::Position.
    uint64_t key = (side() == 1) ? zobrist::sideKey() : 0;
    for (int cell = 0; cell < kCells; ++cell) {
        const int v = board_[cell];
        if (v == 0) continue;
        key ^= zobrist::piece(v > 0 ? 0 : 1, v > 0 ? v : -v, cell);
    }
    if (key != key_) {
        if (error) *error = "incremental Zobrist key is inconsistent";
        return 6;
    }
    if (undos_ != ply_) {
        if (error) *error = "undo stack depth does not match the ply";
        return 7;
    }
    if (error) error->clear();
    return 0;
}

}  // namespace shuyi::nnue
