// A placement-position board built for depth-first search.
//
// `shuyi::Position` is the reference implementation of the rules, and it is the
// right thing for the UI, the protocol and the tests.  It is not the right thing
// for a searcher that wants six-figure node counts: its move generator returns
// std::vector, `play()` calls `isLegal()` which asks `gameOver()` which scans all
// 81 cells, and its history is a heap vector.  This board is the same rules with
// every derived quantity maintained incrementally, no allocation at all, and a
// fixed undo stack, so `play`/`undo` are a few dozen instructions plus the
// incremental score refresh.
//
// Everything here is validated against shuyi::Position by
// `tests/test_board.cpp`: random games are played through both boards and the
// stone array, the raw score, the Zobrist key, the legal move set and the
// terminal status are compared after every single move.
#pragma once

#include "shuyi/rules.h"
#include "shuyi_nnue/pattern.h"

#include <cstdint>
#include <cstring>
#include <string>

namespace shuyi::nnue {

using std::int8_t;
using std::int16_t;
using std::int32_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;

constexpr int kCells = pattern::kCells;
constexpr int kBoardSize = pattern::kBoardSize;
constexpr int kPiecesPerNumber = 3;
constexpr int kTotalMoves = 54;

constexpr uint16_t kMoveNone = 0xFFFF;
constexpr uint16_t kMovePass = 0xFFFE;

// 81 cells x 9 numbers.
constexpr int kMaxMoves = kCells * 9;
constexpr int kMaxPly = 64;

inline constexpr uint16_t makeMove(int cell, int number) {
    return static_cast<uint16_t>(cell * 9 + (number - 1));
}
inline constexpr int moveCell(uint16_t move) { return move / 9; }
inline constexpr int moveNumber(uint16_t move) { return move % 9 + 1; }

inline constexpr int cellOf(int x, int y) { return y * kBoardSize + x; }
inline constexpr int cellX(int cell) { return cell % kBoardSize; }
inline constexpr int cellY(int cell) { return cell / kBoardSize; }
inline constexpr int opponentSide(int side) { return side ^ 1; }

// One fixed-size move buffer; the searcher keeps one per ply.
struct MoveList {
    uint16_t moves[kMaxMoves + 2];
    int count = 0;
};

// What `undo()` needs.  Five cells is the cross of the played cell.
struct UndoRecord {
    uint16_t move = kMoveNone;
    int32_t rawScore = 0;
    int8_t cellScore[5] = {0, 0, 0, 0, 0};
};

class Board {
public:
    Board() { reset(); }

    void reset(Ruleset ruleset = kDefaultRuleset);

    Ruleset ruleset() const { return ruleset_; }
    // Call before any play; reset() re-derives everything.
    void setRuleset(Ruleset ruleset) { ruleset_ = ruleset; }

    int side() const { return ply_ & 1; }  // 0 red, 1 black
    int ply() const { return ply_; }
    int stones() const { return stones_; }
    int emptyCount() const { return emptyCount_; }
    int rawScore() const { return rawScore_; }  // P, red-positive
    uint64_t key() const { return key_; }
    int8_t stoneAt(int cell) const { return board_[cell]; }
    const int8_t* stoneData() const { return board_; }
    int cellScore(int cell) const { return cellScore_[cell]; }
    int remaining(int sideIndex, int number) const { return remaining_[sideIndex][number]; }
    int blockReach(int sideIndex, int cell) const { return blockReach_[sideIndex][cell]; }
    // Number of empty cells whose blockReach for `sideIndex` is `reach`.
    int emptyReachCount(int sideIndex, int reach) const {
        return hist_[sideIndex][reach];
    }
    int maxAvail(int sideIndex) const { return maxAvail_[sideIndex]; }
    bool canPlaceAny(int sideIndex) const {
        if (emptyCount_ == 0) return false;
        const int best = maxAvail_[sideIndex];
        for (int r = 0; r < best; ++r)
            if (hist_[sideIndex][r] != 0) return true;
        return false;
    }
    bool mustPass() const { return rulesetHasPass(ruleset_) && !gameOver() && !canPlaceAny(side()); }
    bool gameOver() const {
        if (stones_ >= kTotalMoves) return true;
        // NoPass has no pass: a player with no placement ends the game.  Both
        // other rule sets keep going (Classic always has a placement, Blocking
        // forces the pass).
        if (!rulesetHasPass(ruleset_)) return !canPlaceAny(side());
        return passes_ >= 2;
    }
    // Terminal total (P + A) in half-points, from the side to move.
    int terminalScore2(int a2) const {
        const int t2 = 2 * rawScore_ + a2;
        return side() == 0 ? t2 : -t2;
    }

    // All legal placements.  Returns the count and writes them to `out`.
    int legalMoves(uint16_t* out) const;
    // Placements, plus the single forced pass where the rules have passes.
    int searchMoves(uint16_t* out) const;
    bool isLegal(uint16_t move) const;

    bool play(uint16_t move);
    bool pass();
    void undo();

    // 0 on success, otherwise a non-zero code (and a message when `error` is
    // given).  Recomputes every derived quantity from scratch, so a search bug
    // that corrupts an accumulator shows up here instead of as a silent score.
    int validate(std::string* error = nullptr) const;

    // For tests and tools: rebuild the incremental state from the stone array.
    void rebuildDerived();

private:
    void recomputeReach(int cell);
    void updateCellScore(int cell);
    void recomputeMaxAvail(int sideIndex);
    void addHist(int cell) {
        ++hist_[0][blockReach_[0][cell]];
        ++hist_[1][blockReach_[1][cell]];
    }
    void removeHist(int cell) {
        --hist_[0][blockReach_[0][cell]];
        --hist_[1][blockReach_[1][cell]];
    }
    int evaluateCell(int cell) const;

    int8_t board_[kCells]{};
    uint8_t remaining_[2][10]{};
    int8_t cellScore_[kCells]{};
    // blockReach_[s][c]: largest number of a stone of side 1-s next to c.
    // A placement of number n at c is legal only when n > blockReach_[s][c].
    uint8_t blockReach_[2][kCells]{};
    // Count of *empty* cells per blockReach value, per side.  Ten buckets is all
    // `canPlaceAny` needs and it turns the terminal test into a short sum.
    uint16_t hist_[2][10]{};
    uint8_t maxAvail_[2]{2, 2};
    int emptyCount_ = kCells;
    int stones_ = 0;
    int ply_ = 0;
    int passes_ = 0;
    int rawScore_ = 0;
    uint64_t key_ = 0;
    Ruleset ruleset_ = kDefaultRuleset;
    UndoRecord undo_[kMaxPly + 2]{};
    int undos_ = 0;
};

}  // namespace shuyi::nnue
