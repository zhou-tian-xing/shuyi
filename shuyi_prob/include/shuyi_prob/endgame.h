// Exact play for the last few stones, with the task's monotonicity bounds.
//
// Placement is irreversible in this game.  A stone is never moved and never
// removed, so as the game advances:
//
//   * a cell's red and black maximum influence can only grow;
//   * empty cells only disappear;
//   * a cell's blocking reach (the largest enemy number next to it) can only
//     grow, so a placement that is illegal now can never become legal.
//
// That gives, for every cell i, a final red influence in [r_i, R_i] and a final
// black influence in [b_i, B_i], where R_i is r_i or the largest red number
// left in hand that could still be placed in i's cross, and B_i likewise.  The
// finished raw score is therefore inside
//
//   Lower = sum_i sign(r_i - B_i)      Upper = sum_i sign(R_i - b_i)
//
// and those are safe bounds on the *real terminal score*, which is exactly what
// an alpha-beta over real terminal scores may use.  They are not used to cut a
// depth-limited search with the remaining-piece value: that value is not a game
// score and a bound on it would not be sound.  `search.cpp` only calls this
// solver when the root is close enough to the end.
#pragma once

#include "shuyi_prob/state.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace shuyi::prob {

struct RawBounds {
    int lower = 0;  // red-positive, excludes A
    int upper = 0;
};

// Bounds on the terminal raw score.  `crossMax` is the incremental cache from
// State; a null pointer recomputes it.
RawBounds rawBounds(const nnue::Board& board, const std::uint8_t crossMax[2][nnue::kCells]);

struct ExactLimits {
    int maxPieces = 12;      // refuse to solve when more stones than this remain
    long long maxNodes = 150000;
    int maxTimeMs = 0;       // 0 = no clock
};

struct ExactMove {
    std::uint16_t move = nnue::kMoveNone;
    double score = 0.0;  // side to move, includes A
};

struct ExactResult {
    bool solved = false;
    bool attempted = false;
    // True when the game was already over at the root; `score` is the terminal
    // score and `best` is kMoveNone.
    bool terminal = false;
    double score = 0.0;  // side to move, includes A
    std::uint16_t best = nnue::kMoveNone;
    long long nodes = 0;
    int elapsedMs = 0;
    std::vector<ExactMove> moves;  // every root move's exact score when solved
};

// Solve `root` exactly.  Returns solved=false when the piece count, node budget
// or clock runs out; the caller falls back to the normal search.
ExactResult solveExact(const State& root, const EvalParams& params, const ExactLimits& limits);

}  // namespace shuyi::prob
