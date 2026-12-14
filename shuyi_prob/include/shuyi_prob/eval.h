// The probability-territory evaluator.
//
// The model is the one in the task specification, reproduced here so the code
// and the document can be read side by side.  For each cell i:
//
//   r_i, b_i   the largest red / black number in i's cross (i plus its four
//              orthogonal neighbours) -- the influence that is already certain.
//   h(s, n)    pieces of number n still in s's hand.
//   L(s, n)    legal placements of number n for side s on the whole board.
//   C(s, i, n) those of them inside i's cross.
//   p(s,i,n) = q * C(s,i,n) / L(s,n)          (0 when L == 0)
//
// With X(s,i) the final maximum influence on i,
//
//   F(s,i,k) = P(X <= k)
//            = 0                                     if r_s(i) > k
//            = prod_{n=k+1..9} (1 - p(s,i,n))^h(s,n) otherwise
//
// (F(s,i,-1) = 0, F(s,i,9) = 1), and the probability mass
// D(s,i,k) = F(s,i,k) - F(s,i,k-1) gives
//
//   P_red(i)   = sum_k D(red,i,k)   * F(black,i,k-1)
//   P_black(i) = sum_k D(black,i,k) * F(red,i,k-1)
//   E_i        = P_red(i) - P_black(i)
//   P          = sum_i E_i
//
// `probabilityScoreFromCross` is the hot implementation; it uses the
// incremental cross maxima maintained by `State`.  `probabilityScoreReference`
// recomputes everything from the stone array with the formulas above (including
// std::pow) and is what the tests compare against.  Keeping both is deliberate:
// the optimised one accumulates cross maxima incrementally, and an incremental
// accumulator that is never checked is a bug waiting for a quiet game.
#pragma once

#include "shuyi_nnue/board.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace shuyi::prob {

enum class EvalMode : std::uint8_t {
    Static = 0,           // S + A
    Hand = 1,             // S + 1.8 H + A
    MatchedHand = 2,      // S + 0.55 H + A
    PureProbability = 3,  // P + A
    Probability = 4,      // P + lambda H + A
};
constexpr int kEvalModeCount = 5;

const char* evalModeName(EvalMode mode);
bool parseEvalMode(std::string_view text, EvalMode& out);

struct EvalParams {
    // Probability and hand option are one term each; both are exposed because
    // the task asks for a parameter scan.
    EvalMode mode = EvalMode::Probability;
    double q = 0.8;
    double lambda = 0.55;
    // The rule's red compensation.  Kept as a parameter, as everywhere else in
    // this repository: it is an engine option, not a board property.
    double aValue = 1.0;
};

// The hand weight a mode actually uses.  `Hand` and `MatchedHand` are the fixed
// control groups from the task table; `Probability` reads the parameter.
double handWeight(const EvalParams& params);

// Red-positive H_red - H_black.
double handBalance(const nnue::Board& board);

struct ProbEval {
    // All values are red-positive.
    double probability = 0.0;  // P
    double staticScore = 0.0;  // S = board.rawScore()
    double hand = 0.0;         // H_red - H_black
    double total = 0.0;        // the mode's value: E = P + lambda H + A (or S ...)
};

// The full evaluator: probability model plus hand option plus A.
ProbEval evaluateRed(const nnue::Board& board, const EvalParams& params);

// Same, with the cross maxima already maintained by the caller (State).  This
// is the one the search calls; evaluateRed() recomputes them first.
ProbEval evaluateRedCross(const nnue::Board& board,
                          const std::uint8_t crossMax[2][nnue::kCells],
                          const EvalParams& params);

// Same value from the side to move's point of view.
double evaluateStm(const nnue::Board& board, const EvalParams& params);
double evaluateStmCross(const nnue::Board& board,
                        const std::uint8_t crossMax[2][nnue::kCells],
                        const EvalParams& params);

// Per-cell outcome probabilities from red's point of view.  E_i is
// red[i] - black[i] and the neutral mass is 1 - red[i] - black[i].
struct CellProbabilities {
    std::array<double, nnue::kCells> red{};
    std::array<double, nnue::kCells> black{};
};

// A position as plain arrays, so the model can be evaluated on a position that
// is not reachable by playing from the empty board (the colour-swap test needs
// exactly that).  `stones` uses the same encoding as nnue::Board::stoneAt.
struct PositionView {
    std::array<std::int8_t, nnue::kCells> stones{};
    std::array<std::array<std::uint8_t, 10>, 2> remaining{};
};

// The probability score only, with the cross maxima supplied by the caller.
// `crossMax[side][cell]` must be the largest stone of `side` in the cell's
// cross (0 when there is none), which is what `State` maintains.
double probabilityScoreFromCross(const nnue::Board& board,
                                 const std::uint8_t crossMax[2][nnue::kCells],
                                 double q, CellProbabilities* cells = nullptr);

// The literal reference implementation.  Recomputes the cross maxima from the
// stone array (it does not need, and cannot use, an incremental cache).
double probabilityScoreReference(const nnue::Board& board, double q,
                                 CellProbabilities* cells = nullptr);

// The same literal implementation over a PositionView.
double probabilityScoreView(const PositionView& view, double q,
                            CellProbabilities* cells = nullptr);

// Red-positive raw score from a stone array.
int rawScoreFromStones(const std::int8_t* stones);

// H_red - H_black from remaining counts.
double handBalanceFromCounts(const std::uint8_t remaining[2][10]);

// The cross maxima of a position, the definition the incremental cache must
// reproduce.
void computeCrossMax(const nnue::Board& board, std::uint8_t out[2][nnue::kCells]);

// L(s,n) for every number.  Exposed so the tests and the endgame bound can
// check the nesting property.
void computeLegalCounts(const nnue::Board& board, int out[2][10]);

// The 5 (or 3/4 at the border) cells whose cross contains `cell`, in a fixed
// order with the cell itself first.  Same geometric primitive as
// shuyi_nnue's pattern::crossCells, which is the point: the game has exactly
// one.
constexpr int crossCells(int cell, std::uint8_t out[5]) {
    const int x = cell % 9;
    const int y = cell / 9;
    int n = 0;
    out[n++] = static_cast<std::uint8_t>(cell);
    if (y + 1 < 9) out[n++] = static_cast<std::uint8_t>(cell + 9);
    if (y > 0) out[n++] = static_cast<std::uint8_t>(cell - 9);
    if (x > 0) out[n++] = static_cast<std::uint8_t>(cell - 1);
    if (x + 1 < 9) out[n++] = static_cast<std::uint8_t>(cell + 1);
    return n;
}

struct CrossTable {
    std::array<std::array<std::uint8_t, 5>, 81> cells{};
    std::array<std::uint8_t, 81> count{};
};

constexpr CrossTable makeCrossTable() {
    CrossTable table;
    for (int cell = 0; cell < 81; ++cell) {
        std::uint8_t cells[5] = {};
        const int n = crossCells(cell, cells);
        table.count[static_cast<std::size_t>(cell)] = static_cast<std::uint8_t>(n);
        for (int j = 0; j < n; ++j) table.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)] = cells[j];
    }
    return table;
}
inline constexpr CrossTable kCross = makeCrossTable();

// The eight isometries of the square, in the same order as
// shuyi::Position::transformCell (bit 0 is the identity).
constexpr int symmetryCell(int cell, int symmetry) {
    const int x = cell % 9;
    const int y = cell / 9;
    const int n = 8;
    switch (symmetry & 7) {
    case 0: return y * 9 + x;
    case 1: return y * 9 + (n - x);
    case 2: return (n - y) * 9 + x;
    case 3: return (n - y) * 9 + (n - x);
    case 4: return x * 9 + y;
    case 5: return (n - x) * 9 + y;
    case 6: return x * 9 + (n - y);
    default: return (n - x) * 9 + (n - y);
    }
}

constexpr std::array<std::array<std::uint8_t, 81>, 8> makeSymmetryTable() {
    std::array<std::array<std::uint8_t, 81>, 8> table{};
    for (int symmetry = 0; symmetry < 8; ++symmetry)
        for (int cell = 0; cell < 81; ++cell)
            table[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)] =
                static_cast<std::uint8_t>(symmetryCell(cell, symmetry));
    return table;
}
inline constexpr std::array<std::array<std::uint8_t, 81>, 8> kSymmetryCell = makeSymmetryTable();

// The board symmetry mask, recomputed from scratch (State maintains it
// incrementally).  Used by the tests.
std::uint8_t computeSymmetryMask(const nnue::Board& board);

}  // namespace shuyi::prob
