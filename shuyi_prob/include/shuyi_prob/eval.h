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

#include "shuyi_prob/bits81.h"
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

// Experimental corrections to the probability-territory model.  All flags
// default off, so V0 and V4 keep their historical values.
struct EvalCorrections {
    // Within a number, draw the remaining pieces from the legal cells without
    // replacement instead of the independent-with-replacement product.
    bool withoutReplacement = false;
    // Treat cells that cannot be overtaken by the opponent's remaining pieces
    // as certain.  When true, `lockWeight` controls the extra w_lock bonus.
    bool lockCells = false;
    // w_lock = lockWeight * remainingPieces / 54.  Zero disables the bonus but
    // keeps the deterministic locked-cell value.
    double lockWeight = 0.0;
    // Shape of the lock taper: w_lock = lockWeight * (R/54)^lockTaperPower.
    // 0 = constant, 1 = linear (the original V5), 2+ = faster decay.
    double lockTaperPower = 1.0;
    // Multiply an unlocked cell's expected value by 1 - centerKappa * c_i * rho,
    // where c_i is 0 at a corner, 0.5 at an edge and 1 inside.
    double centerKappa = 0.0;
    // Weight legal placements of numbers 7..9 at the four inset corners
    // (b2/h2/b8/h8) by 1 + edgeBeta * g(n).
    double edgeBeta = 0.0;
    // Correlation discount for non-locked cells controlled by a side when one
    // enemy high number can influence several of them at once.
    double crossEta = 0.0;
    // Direct penalty for an own high stone on a literal edge/corner, weighted
    // by the number of cross cells lost there (corner 2, edge 1, inside 0).
    double edgePenalty = 0.0;
    // Pairwise penalty for own high stones whose controlled crosses overlap in
    // one or two cells.  Pair weights are g(n_a) * g(n_b).
    double overlapPenalty1 = 0.0;
    double overlapPenalty2 = 0.0;

    bool probabilityEnabled() const {
        return withoutReplacement || lockCells || centerKappa != 0.0 ||
               edgeBeta != 0.0 || crossEta != 0.0;
    }
    bool highStoneEnabled() const {
        return edgePenalty != 0.0 || overlapPenalty1 != 0.0 ||
               overlapPenalty2 != 0.0;
    }
    bool enabled() const {
        return probabilityEnabled() || highStoneEnabled();
    }
};

// The tuned V5 correction set: the probability-territory corrections plus the
// direct edge-waste and control-overlap penalties for high stones.
inline constexpr EvalCorrections kV5Corrections{
    true,   // withoutReplacement
    true,   // lockCells
    3.0,    // lockWeight w0
    1.5,    // lockTaperPower
    0.1,    // centerKappa
    0.5,    // edgeBeta
    0.1,    // crossEta
    1.5,    // edgePenalty
    0.1,    // overlapPenalty1
    0.3,    // overlapPenalty2
};

// V5 keeps V4's formation term but at a lower weight: the probability
// corrections already reward stable high/low structure, so gamma=6 double
// counts it.  V4 remains gamma=6 when selected explicitly.
inline constexpr double kV5Gamma = 2.0;
// Re-tuned because the native hypergeometric draw and lock terms already
// absorb part of the old q=0.8 discount.
inline constexpr double kV5Q = 0.925;

struct EvalParams {
    // Probability and the remaining-piece value are one term each; both are
    // exposed because the task asks for a parameter scan.
    EvalMode mode = EvalMode::Probability;
    double q = 0.8;
    double lambda = 0.55;
    // The rule's red compensation.  Kept as a parameter, as everywhere else in
    // this repository: it is an engine option, not a board property.
    double aValue = 1.0;
    // V4's strict high/low formation term.  gamma == 0 is exactly V0; the
    // default is the V4 configuration from the task (E = P + 0.55 H + 6 J + A).
    // The term is only added in EvalMode::Probability, so the V0 control modes
    // keep their historical definitions.
    double gamma = 6.0;
    // V4-E: taper gamma to zero over plies 14..22 instead of keeping it for the
    // whole game.  Independent configuration; false is plain V4.
    bool synergyEarlyOnly = false;
    EvalCorrections corrections;
};

// The hand weight a mode actually uses.  `Hand` and `MatchedHand` are the fixed
// control groups from the task table; `Probability` reads the parameter.
double handWeight(const EvalParams& params);

// Red-positive remaining-piece value difference H_red - H_black.
double handBalance(const nnue::Board& board);

struct ProbEval {
    // All values are red-positive.
    double probability = 0.0;  // P
    double staticScore = 0.0;  // S = board.rawScore()
    double hand = 0.0;         // H_red - H_black
    double synergy = 0.0;      // J = J_red - J_black
    double synergyTerm = 0.0;  // gamma(t) * J, the amount actually added
    double lockBonus = 0.0;    // extra w_lock value from locked cells
    double edgeTerm = 0.0;     // direct boundary-high-stone penalty
    double overlapTerm = 0.0;  // high-stone control-overlap penalty
    double total = 0.0;        // E = P + lambda H + gamma(t) J + edge + overlap + A
};

struct HighStoneTerms {
    double edgeTerm = 0.0;
    double overlapTerm = 0.0;
    double total() const { return edgeTerm + overlapTerm; }
};

// Result of the corrected probability model.  `score` contains the cell
// values (locked cells included as +-1) and all discounts, but not the extra
// w_lock bonus, which is kept separately so callers can inspect it.
struct CorrectedProbability {
    double score = 0.0;
    double lockBonus = 0.0;
    Bits81 locked[2];
};

// One side's strict formation score.  `realized + 0.75 * potential`, exactly
// the J_side definition in the task.
struct SynergyBreakdown {
    double realized = 0.0;
    double potential = 0.0;
    double value() const { return realized + 0.75 * potential; }
};

struct SynergyEval {
    SynergyBreakdown red;
    SynergyBreakdown black;
    // Red-positive J.
    double j() const { return red.value() - black.value(); }
};

// Incremental data the evaluator can reuse.  `empty` is the set of empty
// cells, `stones[s][n]` the cells holding a stone of number n for side s, and
// `coverage[s][t]` the cells whose cross has an own maximum >= t.  State keeps
// this in sync with `crossMax` across play/undo.  It is only a cache: callers
// may omit it and the evaluator recomputes the same masks.
struct EvalBits {
    Bits81 empty;
    Bits81 stones[2][10];
    Bits81 coverage[2][10];
};

// Direct V5 high-stone terms: the boundary-waste penalty and the pairwise
// control-overlap penalty.  `bits` may be null; the function reads the stones
// from the board in that case.
HighStoneTerms evaluateHighStoneTerms(const nnue::Board& board,
                                      const EvalBits* bits,
                                      const EvalParams& params);

// The strict high/low synergy of one position.  `crossMax` must be the same
// incremental table the probability model uses; the overload without it
// recomputes the table.  Both sides are evaluated in one pass.
SynergyEval evaluateSynergy(const nnue::Board& board);
SynergyEval evaluateSynergy(const nnue::Board& board,
                            const std::uint8_t crossMax[2][nnue::kCells],
                            const EvalBits* bits = nullptr);

// J_side for tests and for callers that only need one side.
SynergyBreakdown strictSynergy(const nnue::Board& board, int side);
SynergyBreakdown strictSynergy(const nnue::Board& board, int side,
                               const std::uint8_t crossMax[2][nnue::kCells]);

// gamma(t): constant gamma for V4, or the V4-E taper
// 1 - clamp((t - 14) / 8, 0, 1).  t is the current ply (stones on the board in
// NoPass).
double synergyWeight(const EvalParams& params, int ply);

// The full evaluator: probability model plus remaining-piece value plus A.
ProbEval evaluateRed(const nnue::Board& board, const EvalParams& params);

// Same, with the cross maxima already maintained by the caller (State).  This
// is the one the search calls; evaluateRed() recomputes them first.
ProbEval evaluateRedCross(const nnue::Board& board,
                          const std::uint8_t crossMax[2][nnue::kCells],
                          const EvalParams& params,
                          const EvalBits* bits = nullptr);

// Same value from the side to move's point of view.
double evaluateStm(const nnue::Board& board, const EvalParams& params);
double evaluateStmCross(const nnue::Board& board,
                        const std::uint8_t crossMax[2][nnue::kCells],
                        const EvalParams& params,
                        const EvalBits* bits = nullptr);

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

// Literal corrected reference; recomputes every mask from the position view.
CorrectedProbability probabilityScoreCorrectedView(const PositionView& view,
                                                   const EvalParams& params,
                                                   std::array<double, nnue::kCells>* cellValues = nullptr);

// The strict formation term over an arbitrary position view.  Used by the
// colour-swap test, which needs a position that is not reachable by playing
// from the empty board.
SynergyEval evaluateSynergyView(const PositionView& view);

// The probability score only, with the cross maxima supplied by the caller.
// `crossMax[side][cell]` must be the largest stone of `side` in the cell's
// cross (0 when there is none), which is what `State` maintains.
double probabilityScoreFromCross(const nnue::Board& board,
                                 const std::uint8_t crossMax[2][nnue::kCells],
                                 double q, CellProbabilities* cells = nullptr);

// No-hit factor for one number.  `legal` and `local` are normally integers;
// the geometry correction makes them weighted effective counts.  When
// `withoutReplacement` is true, the factor is the hypergeometric avoidance
// probability with the q discount applied.
double numberNoHitFactor(int remaining, double legal, double local, double q,
                         bool withoutReplacement);

// The hot corrected model.  `bits` may be null; the function rebuilds the
// masks from the board in that case.
CorrectedProbability probabilityScoreCorrected(
    const nnue::Board& board, const std::uint8_t crossMax[2][nnue::kCells],
    const EvalBits* bits, const EvalParams& params,
    std::array<double, nnue::kCells>* cellValues = nullptr);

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
