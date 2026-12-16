#include "shuyi_prob/eval.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace shuyi::prob {
namespace {

// (1 - p)^h for the hand sizes this game has (0..3).  The generic pow() is
// several times slower and is only kept in the reference implementation.
inline double powHand(double base, int h) {
    switch (h) {
    case 0: return 1.0;
    case 1: return base;
    case 2: return base * base;
    default: return base * base * base;
    }
}

inline int sign(int value) { return (value > 0) - (value < 0); }

// The four cells one step inside both bordering edges (b2, b8, h2, h8).
// The NN main line's optimal first move is b2:9; literal edge/corner cells
// lose one of a big number's control cells, while the center is too open in
// the opening.  These inset corners are the geometry the high-number prior
// rewards.
constexpr std::array<int, 4> kInsetCornerCells = {10, 64, 16, 70};

constexpr Bits81 makeInsetCornerMask() {
    Bits81 out;
    for (int cell : kInsetCornerCells) out.set(cell);
    return out;
}
inline constexpr Bits81 kInsetCornerMask = makeInsetCornerMask();

// Each cross contains at most one inset corner; this table returns that cell
// or -1.
constexpr std::array<std::int8_t, nnue::kCells> makeInsetCornerInCross() {
    std::array<std::int8_t, nnue::kCells> out{};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        int found = -1;
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            for (int corner : kInsetCornerCells) {
                if (e == corner) found = corner;
            }
        }
        out[static_cast<std::size_t>(cell)] = static_cast<std::int8_t>(found);
    }
    return out;
}
inline constexpr std::array<std::int8_t, nnue::kCells> kInsetCornerInCross =
    makeInsetCornerInCross();

// 0 for a corner, 1 for a non-corner edge, 2 for an interior cell.
constexpr std::array<std::uint8_t, nnue::kCells> makeCenterClass() {
    std::array<std::uint8_t, nnue::kCells> out{};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int x = cell % 9;
        const int y = cell / 9;
        const int neighbours = (x > 0) + (x + 1 < 9) + (y > 0) + (y + 1 < 9);
        out[static_cast<std::size_t>(cell)] =
            static_cast<std::uint8_t>(neighbours == 2 ? 0 : (neighbours == 3 ? 1 : 2));
    }
    return out;
}
inline constexpr std::array<std::uint8_t, nnue::kCells> kCenterClass = makeCenterClass();

constexpr std::array<Bits81, nnue::kCells> makeCrossMasks() {
    std::array<Bits81, nnue::kCells> out{};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        for (int j = 0; j < m; ++j) {
            out[static_cast<std::size_t>(cell)].set(
                kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)]);
        }
    }
    return out;
}
inline constexpr std::array<Bits81, nnue::kCells> kCrossMasks = makeCrossMasks();

inline double highNumberWeight(int number) {
    if (number <= 6) return 0.0;
    return static_cast<double>(number - 6) / 3.0;
}

inline double lockTaper(const EvalCorrections& corr, int remainingPieces) {
    if (corr.lockTaperPower == 0.0) return 1.0;
    const double ratio = static_cast<double>(remainingPieces) /
                         static_cast<double>(nnue::kTotalMoves);
    if (corr.lockTaperPower == 1.0) return ratio;
    return std::pow(ratio, corr.lockTaperPower);
}

void buildEvalBits(const nnue::Board& board,
                   const std::uint8_t crossMax[2][nnue::kCells], EvalBits& bits) {
    bits = EvalBits{};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int stone = board.stoneAt(cell);
        if (stone == 0) {
            bits.empty.set(cell);
        } else {
            const int side = stone > 0 ? 0 : 1;
            const int number = stone > 0 ? stone : -stone;
            bits.stones[side][number].set(cell);
        }
    }
    for (int side = 0; side < 2; ++side) {
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            const int maximum = crossMax[side][cell];
            for (int threshold = 1; threshold <= maximum; ++threshold)
                bits.coverage[side][threshold].set(cell);
        }
    }
}

// Largest opposing number in the four orthogonal neighbours of `cell`.  This is
// the definition nnue::Board maintains incrementally; the reference path
// recomputes it from the stone array so it can also run on a PositionView.
int viewReach(const std::int8_t* stones, int side, int cell) {
    const int x = cell % 9;
    const int y = cell / 9;
    int reach = 0;
    const auto consider = [&](int c) {
        const int v = stones[c];
        if (side == 0) {
            if (v < 0 && -v > reach) reach = -v;
        } else {
            if (v > 0 && v > reach) reach = v;
        }
    };
    if (x > 0) consider(cell - 1);
    if (x + 1 < 9) consider(cell + 1);
    if (y > 0) consider(cell - 9);
    if (y + 1 < 9) consider(cell + 9);
    return reach;
}

}  // namespace

const char* evalModeName(EvalMode mode) {
    switch (mode) {
    case EvalMode::Static: return "static";
    case EvalMode::Hand: return "hand";
    case EvalMode::MatchedHand: return "matched";
    case EvalMode::PureProbability: return "pure";
    case EvalMode::Probability: return "probability";
    }
    return "probability";
}

bool parseEvalMode(std::string_view text, EvalMode& out) {
    if (text == "static" || text == "s") { out = EvalMode::Static; return true; }
    if (text == "hand" || text == "h") { out = EvalMode::Hand; return true; }
    if (text == "matched" || text == "matchedhand" || text == "mh") {
        out = EvalMode::MatchedHand;
        return true;
    }
    if (text == "pure" || text == "pureprobability" || text == "p") {
        out = EvalMode::PureProbability;
        return true;
    }
    if (text == "probability" || text == "prob") { out = EvalMode::Probability; return true; }
    return false;
}

double handWeight(const EvalParams& params) {
    switch (params.mode) {
    case EvalMode::Hand: return 1.8;
    case EvalMode::MatchedHand: return 0.55;
    case EvalMode::Probability: return params.lambda;
    case EvalMode::PureProbability:
    case EvalMode::Static:
    default: return 0.0;
    }
}

double handBalanceFromCounts(const std::uint8_t remaining[2][10]) {
    double red = 0.0;
    double black = 0.0;
    for (int n = 1; n <= 9; ++n) {
        red += static_cast<double>(n) * remaining[0][n];
        black += static_cast<double>(n) * remaining[1][n];
    }
    return red - black;
}

double handBalance(const nnue::Board& board) {
    std::uint8_t counts[2][10] = {};
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n) counts[s][n] = static_cast<std::uint8_t>(board.remaining(s, n));
    return handBalanceFromCounts(counts);
}

double numberNoHitFactor(int remaining, double legal, double local, double q,
                         bool withoutReplacement) {
    if (remaining <= 0) return 1.0;
    if (q == 0.0) return 1.0;
    if (legal <= 0.0 || local <= 0.0) return 1.0;
    if (withoutReplacement) {
        if (remaining >= legal) return 1.0 - q;
        double noHit = 1.0;
        for (int j = 0; j < remaining; ++j) {
            const double numerator = legal - local - j;
            if (numerator <= 0.0) {
                noHit = 0.0;
                break;
            }
            noHit *= numerator / (legal - j);
        }
        return 1.0 - q * (1.0 - noHit);
    }
    const double base = std::min(1.0, std::max(0.0, 1.0 - q * local / legal));
    return powHand(base, remaining);
}

HighStoneTerms evaluateHighStoneTerms(const nnue::Board& board,
                                      const EvalBits* bits,
                                      const EvalParams& params) {
    HighStoneTerms out;
    const EvalCorrections& corr = params.corrections;
    if (!corr.highStoneEnabled()) return out;

    struct Item {
        int cell;
        double g;
    };
    Item items[2][9];
    int counts[2] = {0, 0};
    const auto addStone = [&](int side, int number, int cell) {
        if (number < 7 || counts[side] >= 9) return;
        items[side][counts[side]++] = {cell, highNumberWeight(number)};
    };
    if (bits) {
        for (int side = 0; side < 2; ++side) {
            for (int n = 7; n <= 9; ++n) {
                Bits81 cells = bits->stones[side][n];
                while (!cells.empty()) {
                    const int cell = cells.first();
                    cells.clear(cell);
                    addStone(side, n, cell);
                }
            }
        }
    } else {
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            const int stone = board.stoneAt(cell);
            if (stone == 0) continue;
            addStone(stone > 0 ? 0 : 1, stone > 0 ? stone : -stone, cell);
        }
    }

    double edgeRaw[2] = {0.0, 0.0};
    double overlap1Raw[2] = {0.0, 0.0};
    double overlap2Raw[2] = {0.0, 0.0};
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < counts[side]; ++i) {
            const int cell = items[side][i].cell;
            const double g = items[side][i].g;
            edgeRaw[side] += g * static_cast<double>(
                5 - kCross.count[static_cast<std::size_t>(cell)]);
            for (int j = i + 1; j < counts[side]; ++j) {
                const int other = items[side][j].cell;
                const int overlap = popcount(
                    kCrossMasks[static_cast<std::size_t>(cell)] &
                    kCrossMasks[static_cast<std::size_t>(other)]);
                if (overlap <= 0) continue;
                const double pairWeight = g * items[side][j].g;
                if (overlap == 1) overlap1Raw[side] += pairWeight;
                else overlap2Raw[side] += pairWeight;
            }
        }
    }
    out.edgeTerm = -corr.edgePenalty * (edgeRaw[0] - edgeRaw[1]);
    out.overlapTerm = -(corr.overlapPenalty1 * (overlap1Raw[0] - overlap1Raw[1]) +
                        corr.overlapPenalty2 * (overlap2Raw[0] - overlap2Raw[1]));
    return out;
}

void computeLegalCounts(const nnue::Board& board, int out[2][10]) {
    for (int s = 0; s < 2; ++s)
        for (int n = 0; n < 10; ++n) out[s][n] = 0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (board.stoneAt(cell) != 0) continue;
        for (int s = 0; s < 2; ++s) {
            const int reach = board.blockReach(s, cell);
            for (int n = reach + 1; n <= 9; ++n) ++out[s][n];
        }
    }
}

void computeCrossMax(const nnue::Board& board, std::uint8_t out[2][nnue::kCells]) {
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        int red = 0;
        int black = 0;
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            const int v = board.stoneAt(e);
            if (v > 0) red = std::max(red, v);
            else if (v < 0) black = std::max(black, -v);
        }
        out[0][cell] = static_cast<std::uint8_t>(red);
        out[1][cell] = static_cast<std::uint8_t>(black);
    }
}

int rawScoreFromStones(const std::int8_t* stones) {
    int total = 0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        int red = 0;
        int black = 0;
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            const int v = stones[e];
            if (v > 0) red = std::max(red, v);
            else if (v < 0) black = std::max(black, -v);
        }
        total += sign(red - black);
    }
    return total;
}

std::uint8_t computeSymmetryMask(const nnue::Board& board) {
    std::uint8_t mask = 0;
    for (int symmetry = 0; symmetry < 8; ++symmetry) {
        bool same = true;
        for (int cell = 0; cell < nnue::kCells && same; ++cell) {
            const int mapped = kSymmetryCell[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)];
            if (board.stoneAt(cell) != board.stoneAt(mapped)) same = false;
        }
        if (same) mask = static_cast<std::uint8_t>(mask | (1u << symmetry));
    }
    return mask;
}

// ------------------------------------------------------------------ reference --
double probabilityScoreView(const PositionView& view, double q, CellProbabilities* cells) {
    int L[2][10] = {};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (view.stones[cell] != 0) continue;
        for (int s = 0; s < 2; ++s) {
            const int reach = viewReach(view.stones.data(), s, cell);
            for (int n = reach + 1; n <= 9; ++n) ++L[s][n];
        }
    }

    std::uint8_t crossMax[2][nnue::kCells] = {};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        int red = 0;
        int black = 0;
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            const int v = view.stones[e];
            if (v > 0) red = std::max(red, v);
            else if (v < 0) black = std::max(black, -v);
        }
        crossMax[0][cell] = static_cast<std::uint8_t>(red);
        crossMax[1][cell] = static_cast<std::uint8_t>(black);
    }

    double total = 0.0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        double F[2][10];
        for (int s = 0; s < 2; ++s) {
            const int current = crossMax[s][cell];
            F[s][9] = 1.0;
            for (int k = 8; k >= 0; --k) {
                if (current > k) {
                    F[s][k] = 0.0;
                    continue;
                }
                const int n = k + 1;
                int C = 0;
                for (int j = 0; j < m; ++j) {
                    const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
                    if (view.stones[e] != 0) continue;
                    if (viewReach(view.stones.data(), s, e) < n) ++C;
                }
                const double p = L[s][n] > 0 ? q * static_cast<double>(C) / static_cast<double>(L[s][n])
                                             : 0.0;
                F[s][k] = F[s][k + 1] * std::pow(1.0 - p, view.remaining[s][n]);
            }
        }
        double pRed = 0.0;
        double pBlack = 0.0;
        double previousRed = 0.0;
        double previousBlack = 0.0;
        for (int k = 0; k <= 9; ++k) {
            const double dRed = F[0][k] - previousRed;
            const double dBlack = F[1][k] - previousBlack;
            pRed += dRed * previousBlack;
            pBlack += dBlack * previousRed;
            previousRed = F[0][k];
            previousBlack = F[1][k];
        }
        if (cells) {
            cells->red[static_cast<std::size_t>(cell)] = pRed;
            cells->black[static_cast<std::size_t>(cell)] = pBlack;
        }
        total += pRed - pBlack;
    }
    return total;
}

double probabilityScoreReference(const nnue::Board& board, double q, CellProbabilities* cells) {
    PositionView view;
    for (int cell = 0; cell < nnue::kCells; ++cell)
        view.stones[static_cast<std::size_t>(cell)] = static_cast<std::int8_t>(board.stoneAt(cell));
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n)
            view.remaining[static_cast<std::size_t>(s)][static_cast<std::size_t>(n)] =
                static_cast<std::uint8_t>(board.remaining(s, n));
    return probabilityScoreView(view, q, cells);
}

CorrectedProbability probabilityScoreCorrectedView(const PositionView& view,
                                                   const EvalParams& params,
                                                   std::array<double, nnue::kCells>* cellValues) {
    CorrectedProbability out;
    const EvalCorrections& corr = params.corrections;
    if (!corr.probabilityEnabled()) {
        CellProbabilities cells;
        out.score = probabilityScoreView(view, params.q, cellValues ? &cells : nullptr);
        if (cellValues) {
            for (int cell = 0; cell < nnue::kCells; ++cell)
                (*cellValues)[static_cast<std::size_t>(cell)] =
                    cells.red[static_cast<std::size_t>(cell)] -
                    cells.black[static_cast<std::size_t>(cell)];
        }
        return out;
    }

    const std::int8_t* stones = view.stones.data();
    int L[2][10] = {};
    int remainingPieces = 0;
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n)
            remainingPieces += view.remaining[static_cast<std::size_t>(s)]
                                          [static_cast<std::size_t>(n)];
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (stones[cell] != 0) continue;
        for (int s = 0; s < 2; ++s) {
            const int reach = viewReach(stones, s, cell);
            for (int n = reach + 1; n <= 9; ++n) ++L[s][n];
        }
    }

    std::uint8_t crossMax[2][nnue::kCells] = {};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        int red = 0;
        int black = 0;
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            const int v = stones[e];
            if (v > 0) red = std::max(red, v);
            else if (v < 0) black = std::max(black, -v);
        }
        crossMax[0][cell] = static_cast<std::uint8_t>(red);
        crossMax[1][cell] = static_cast<std::uint8_t>(black);
    }

    int maxRemaining[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        for (int n = 9; n >= 1; --n) {
            if (view.remaining[static_cast<std::size_t>(s)][static_cast<std::size_t>(n)] != 0) {
                maxRemaining[s] = n;
                break;
            }
        }
    }

    std::uint8_t lockedCell[nnue::kCells] = {};
    Bits81 controlled[2];
    const double lockW =
        corr.lockCells ? corr.lockWeight * lockTaper(corr, remainingPieces) : 0.0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        for (int s = 0; s < 2; ++s) {
            const int own = crossMax[s][cell];
            const int opponent = crossMax[s ^ 1][cell];
            if (corr.lockCells && own > opponent) {
                const int opponentMax = maxRemaining[s ^ 1];
                bool locked = opponentMax < own;
                if (!locked) {
                    bool canEnter = false;
                    const int m = kCross.count[static_cast<std::size_t>(cell)];
                    for (int j = 0; j < m; ++j) {
                        const int e =
                            kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
                        if (stones[e] == 0 && viewReach(stones, s ^ 1, e) < opponentMax) {
                            canEnter = true;
                            break;
                        }
                    }
                    locked = !canEnter;
                }
                if (locked) {
                    lockedCell[cell] = static_cast<std::uint8_t>(s + 1);
                    out.locked[s].set(cell);
                    break;
                }
            }
        }
        if (lockedCell[cell] == 0) {
            if (crossMax[0][cell] > crossMax[1][cell]) controlled[0].set(cell);
            else if (crossMax[1][cell] > crossMax[0][cell]) controlled[1].set(cell);
        }
    }

    double coupling[2][nnue::kCells] = {};
    if (corr.crossEta != 0.0) {
        for (int threatener = 0; threatener < 2; ++threatener) {
            const int defender = threatener ^ 1;
            for (int n = 7; n <= 9; ++n) {
                if (view.remaining[static_cast<std::size_t>(threatener)]
                                  [static_cast<std::size_t>(n)] == 0)
                    continue;
                Bits81 legal;
                for (int cell = 0; cell < nnue::kCells; ++cell) {
                    if (stones[cell] == 0 && viewReach(stones, threatener, cell) < n)
                        legal.set(cell);
                }
                if (legal.empty()) continue;
                const Bits81 influence = cross(legal);
                Bits81 group = influence & controlled[defender];
                const int k = popcount(group);
                if (k < 2) continue;
                const double weight = static_cast<double>(k - 1) / static_cast<double>(k);
                while (!group.empty()) {
                    const int cell = group.first();
                    group.clear(cell);
                    coupling[defender][cell] =
                        std::max(coupling[defender][cell], weight);
                }
            }
        }
    }

    int cornerLegalCount[2][10] = {};
    if (corr.edgeBeta != 0.0) {
        for (int s = 0; s < 2; ++s) {
            for (int n = 7; n <= 9; ++n) {
                int count = 0;
                for (int corner : kInsetCornerCells) {
                    if (stones[corner] == 0 && viewReach(stones, s, corner) < n) ++count;
                }
                cornerLegalCount[s][n] = count;
            }
        }
    }

    const double rho = static_cast<double>(remainingPieces) /
                       static_cast<double>(nnue::kTotalMoves);
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (lockedCell[cell] != 0) {
            const int s = lockedCell[cell] == 1 ? 0 : 1;
            const double value = s == 0 ? 1.0 : -1.0;
            out.score += value;
            out.lockBonus += value * lockW;
            if (cellValues) (*cellValues)[static_cast<std::size_t>(cell)] = value;
            continue;
        }

        const int m = kCross.count[static_cast<std::size_t>(cell)];
        double F[2][10];
        for (int s = 0; s < 2; ++s) {
            F[s][9] = 1.0;
            for (int k = 8; k >= 0; --k) {
                if (crossMax[s][cell] > k) {
                    F[s][k] = 0.0;
                    continue;
                }
                const int n = k + 1;
                int C = 0;
                for (int j = 0; j < m; ++j) {
                    const int e =
                        kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
                    if (stones[e] == 0 && viewReach(stones, s, e) < n) ++C;
                }
                const bool weighted = corr.edgeBeta != 0.0 && n >= 7;
                double Lw = static_cast<double>(L[s][n]);
                double Cw = static_cast<double>(C);
                if (weighted) {
                    const double bonus = corr.edgeBeta * highNumberWeight(n);
                    Lw += bonus * static_cast<double>(cornerLegalCount[s][n]);
                    const int corner =
                        kInsetCornerInCross[static_cast<std::size_t>(cell)];
                    if (corner >= 0 && stones[corner] == 0 &&
                        viewReach(stones, s, corner) < n)
                        Cw += bonus;
                }
                const double factor =
                    numberNoHitFactor(view.remaining[static_cast<std::size_t>(s)]
                                                   [static_cast<std::size_t>(n)],
                                      Lw, Cw, params.q, corr.withoutReplacement);
                F[s][k] = F[s][k + 1] * factor;
            }
        }

        double pRed = 0.0;
        double pBlack = 0.0;
        double previousRed = 0.0;
        double previousBlack = 0.0;
        for (int k = 0; k <= 9; ++k) {
            const double dRed = F[0][k] - previousRed;
            const double dBlack = F[1][k] - previousBlack;
            pRed += dRed * previousBlack;
            pBlack += dBlack * previousRed;
            previousRed = F[0][k];
            previousBlack = F[1][k];
        }
        double value = pRed - pBlack;
        if (corr.centerKappa != 0.0) {
            const double c = 0.5 * static_cast<double>(
                kCenterClass[static_cast<std::size_t>(cell)]);
            value *= std::max(0.0, 1.0 - corr.centerKappa * c * rho);
        }
        if (corr.crossEta != 0.0) {
            int owner = -1;
            if (crossMax[0][cell] > crossMax[1][cell]) owner = 0;
            else if (crossMax[1][cell] > crossMax[0][cell]) owner = 1;
            if (owner >= 0) {
                value *= std::max(0.0,
                                  1.0 - corr.crossEta *
                                            coupling[owner][static_cast<std::size_t>(cell)]);
            }
        }
        out.score += value;
        if (cellValues) (*cellValues)[static_cast<std::size_t>(cell)] = value;
    }
    return out;
}

// ----------------------------------------------------------------- optimised --
double probabilityScoreFromCross(const nnue::Board& board,
                                 const std::uint8_t crossMax[2][nnue::kCells],
                                 double q, CellProbabilities* cells) {
    // L(s,n): every empty cell whose blocking reach is below n is a legal
    // placement of n.  Board already maintains the empty-cell histogram by
    // blocking reach, so derive the prefix sums directly instead of scanning
    // all 81 cells again.
    int L[2][10] = {};
    for (int s = 0; s < 2; ++s) {
        int running = 0;
        for (int n = 1; n <= 9; ++n) {
            running += board.emptyReachCount(s, n - 1);
            L[s][n] = running;
        }
    }

    // factor(s,n,c) = (1 - q*c/L(s,n))^h(s,n), the one factor that depends on
    // both the number and the cell's local count.  Six values of c is all a
    // cross can produce, and h <= 3, so this table costs 108 entries per
    // evaluation and removes every pow() from the per-cell loop.
    float factor[2][10][6];
    for (int s = 0; s < 2; ++s) {
        for (int n = 1; n <= 9; ++n) {
            const int h = board.remaining(s, n);
            const int l = L[s][n];
            float* row = factor[s][n];
            if (h == 0) {
                for (int c = 0; c < 6; ++c) row[c] = 1.0f;
                continue;
            }
            for (int c = 0; c < 6; ++c) {
                float base = 1.0f;
                if (l > 0) {
                    base = 1.0f - static_cast<float>(q * static_cast<double>(c) / static_cast<double>(l));
                    if (base < 0.0f) base = 0.0f;
                }
                row[c] = static_cast<float>(powHand(base, h));
            }
        }
    }

    double total = 0.0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        std::uint8_t count0[10] = {};
        std::uint8_t count1[10] = {};
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            if (board.stoneAt(e) != 0) continue;
            ++count0[board.blockReach(0, e)];
            ++count1[board.blockReach(1, e)];
        }
        std::uint8_t C[2][10] = {};
        for (int s = 0; s < 2; ++s) {
            unsigned running = 0;
            const std::uint8_t* counts = s == 0 ? count0 : count1;
            for (int n = 1; n <= 9; ++n) {
                running += counts[n - 1];
                C[s][n] = static_cast<std::uint8_t>(running);
            }
        }

        const int redMax = crossMax[0][cell];
        const int blackMax = crossMax[1][cell];
        float F[2][10];
        F[0][9] = 1.0f;
        F[1][9] = 1.0f;
        for (int k = 8; k >= 0; --k) {
            const int n = k + 1;
            F[0][k] = redMax > k ? 0.0f
                                 : F[0][k + 1] * factor[0][n][C[0][n]];
            F[1][k] = blackMax > k ? 0.0f
                                   : F[1][k + 1] * factor[1][n][C[1][n]];
        }

        float pRed = 0.0f;
        float pBlack = 0.0f;
        float previousRed = 0.0f;
        float previousBlack = 0.0f;
        for (int k = 0; k <= 9; ++k) {
            const float dRed = F[0][k] - previousRed;
            const float dBlack = F[1][k] - previousBlack;
            pRed += dRed * previousBlack;
            pBlack += dBlack * previousRed;
            previousRed = F[0][k];
            previousBlack = F[1][k];
        }
        if (cells) {
            cells->red[static_cast<std::size_t>(cell)] = pRed;
            cells->black[static_cast<std::size_t>(cell)] = pBlack;
        }
        total += static_cast<double>(pRed) - static_cast<double>(pBlack);
    }
    return total;
}

CorrectedProbability probabilityScoreCorrected(
    const nnue::Board& board, const std::uint8_t crossMax[2][nnue::kCells],
    const EvalBits* suppliedBits, const EvalParams& params,
    std::array<double, nnue::kCells>* cellValues) {
    CorrectedProbability out;
    const EvalCorrections& corr = params.corrections;
    if (!corr.probabilityEnabled()) {
        CellProbabilities cells;
        out.score = probabilityScoreFromCross(board, crossMax, params.q,
                                              cellValues ? &cells : nullptr);
        if (cellValues) {
            for (int cell = 0; cell < nnue::kCells; ++cell)
                (*cellValues)[static_cast<std::size_t>(cell)] =
                    cells.red[static_cast<std::size_t>(cell)] -
                    cells.black[static_cast<std::size_t>(cell)];
        }
        return out;
    }

    EvalBits localBits;
    if (!suppliedBits) {
        buildEvalBits(board, crossMax, localBits);
        suppliedBits = &localBits;
    }
    const EvalBits& bits = *suppliedBits;

    int L[2][10] = {};
    for (int s = 0; s < 2; ++s) {
        int running = 0;
        for (int n = 1; n <= 9; ++n) {
            running += board.emptyReachCount(s, n - 1);
            L[s][n] = running;
        }
    }

    int maxRemaining[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        for (int n = 9; n >= 1; --n) {
            if (board.remaining(s, n) != 0) {
                maxRemaining[s] = n;
                break;
            }
        }
    }

    const int remainingPieces = nnue::kTotalMoves - board.stones();
    const double lockW =
        corr.lockCells ? corr.lockWeight * lockTaper(corr, remainingPieces) : 0.0;

    std::uint8_t lockedCell[nnue::kCells] = {};
    Bits81 controlled[2];
    if (corr.lockCells || corr.crossEta != 0.0) {
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            for (int s = 0; s < 2; ++s) {
                const int own = crossMax[s][cell];
                const int opponent = crossMax[s ^ 1][cell];
                if (corr.lockCells && own > opponent) {
                    const int opponentMax = maxRemaining[s ^ 1];
                    bool locked = opponentMax < own;
                    if (!locked) {
                        // The opponent's largest remaining number is the only
                        // one that could change this cell, and legal sets only
                        // shrink.  If it has no legal cell in this cross now,
                        // it never will.
                        const Bits81 legal = bits.empty - bits.coverage[s][opponentMax];
                        locked = (legal & kCrossMasks[static_cast<std::size_t>(cell)]).empty();
                    }
                    if (locked) {
                        lockedCell[cell] = static_cast<std::uint8_t>(s + 1);
                        out.locked[s].set(cell);
                        break;
                    }
                }
            }
            if (corr.crossEta != 0.0 && lockedCell[cell] == 0) {
                if (crossMax[0][cell] > crossMax[1][cell]) controlled[0].set(cell);
                else if (crossMax[1][cell] > crossMax[0][cell]) controlled[1].set(cell);
            }
        }
    }

    double coupling[2][nnue::kCells] = {};
    if (corr.crossEta != 0.0) {
        for (int threatener = 0; threatener < 2; ++threatener) {
            const int defender = threatener ^ 1;
            for (int n = 7; n <= 9; ++n) {
                if (board.remaining(threatener, n) == 0) continue;
                const Bits81 legal = bits.empty - bits.coverage[defender][n];
                if (legal.empty()) continue;
                const Bits81 influence = cross(legal);
                Bits81 group = influence & controlled[defender];
                const int k = popcount(group);
                if (k < 2) continue;
                const double weight = static_cast<double>(k - 1) / static_cast<double>(k);
                while (!group.empty()) {
                    const int cell = group.first();
                    group.clear(cell);
                    coupling[defender][cell] =
                        std::max(coupling[defender][cell], weight);
                }
            }
        }
    }

    Bits81 legalHigh[2][10];
    int cornerLegalCount[2][10] = {};
    if (corr.edgeBeta != 0.0) {
        for (int s = 0; s < 2; ++s) {
            for (int n = 7; n <= 9; ++n) {
                legalHigh[s][n] = bits.empty - bits.coverage[s ^ 1][n];
                cornerLegalCount[s][n] = popcount(legalHigh[s][n] & kInsetCornerMask);
            }
        }
    }

    // Factors are indexed by the ordinary local count C and by whether the
    // cross's inset corner is a legal landing for this number.  A cross holds
    // at most one inset corner, so the geometry correction needs no wider key.
    float factor[2][10][6][2];
    const bool noReplacement = corr.withoutReplacement;
    const double q = params.q;
    if (!noReplacement && corr.edgeBeta == 0.0) {
        // Locks, center discount and correlation correction do not change the
        // per-number landing factor.  Keep this path identical to the original
        // hot evaluator instead of paying for the weighted/no-replacement
        // checks on every factor.
        for (int s = 0; s < 2; ++s) {
            for (int n = 1; n <= 9; ++n) {
                const int h = board.remaining(s, n);
                const int l = L[s][n];
                if (h <= 0 || l <= 0 || q == 0.0) {
                    for (int c = 0; c <= 5; ++c) factor[s][n][c][0] = 1.0f;
                    continue;
                }
                for (int c = 0; c <= 5; ++c) {
                    float base = 1.0f;
                    base = static_cast<float>(1.0 - q * static_cast<double>(c) /
                                                       static_cast<double>(l));
                    if (base < 0.0f) base = 0.0f;
                    factor[s][n][c][0] = static_cast<float>(powHand(base, h));
                }
            }
        }
    } else {
        for (int s = 0; s < 2; ++s) {
            for (int n = 1; n <= 9; ++n) {
                const int h = board.remaining(s, n);
                const bool weighted = corr.edgeBeta != 0.0 && n >= 7;
                const double bonus = weighted ? corr.edgeBeta * highNumberWeight(n) : 0.0;
                const double Lw = static_cast<double>(L[s][n]) +
                                  bonus * static_cast<double>(cornerLegalCount[s][n]);
                if (h <= 0 || Lw <= 0.0 || q == 0.0) {
                    for (int c = 0; c <= 5; ++c) {
                        factor[s][n][c][0] = 1.0f;
                        factor[s][n][c][1] = 1.0f;
                    }
                    continue;
                }
                const double invL = 1.0 / Lw;
                double invDen = 0.0;
                if (noReplacement && h < Lw) {
                    double denominator = 1.0;
                    for (int j = 0; j < h; ++j) denominator *= (Lw - j);
                    invDen = 1.0 / denominator;
                }
                const auto factorFor = [&](double local) -> double {
                    if (local <= 0.0) return 1.0;
                    if (noReplacement) {
                        if (h >= Lw) return 1.0 - q;
                        double numerator = 1.0;
                        for (int j = 0; j < h; ++j) {
                            const double value = Lw - local - j;
                            if (value <= 0.0) {
                                numerator = 0.0;
                                break;
                            }
                            numerator *= value;
                        }
                        const double noHit =
                            std::min(1.0, std::max(0.0, numerator * invDen));
                        return 1.0 - q * (1.0 - noHit);
                    }
                    const double base =
                        std::min(1.0, std::max(0.0, 1.0 - q * local * invL));
                    return powHand(base, h);
                };
                for (int c = 0; c <= 5; ++c) {
                    factor[s][n][c][0] =
                        static_cast<float>(factorFor(static_cast<double>(c)));
                    if (weighted) {
                        factor[s][n][c][1] =
                            static_cast<float>(factorFor(static_cast<double>(c) + bonus));
                    }
                }
            }
        }
    }

    const double rho = static_cast<double>(remainingPieces) /
                       static_cast<double>(nnue::kTotalMoves);
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (lockedCell[cell] != 0) {
            const int s = lockedCell[cell] == 1 ? 0 : 1;
            const double value = s == 0 ? 1.0 : -1.0;
            out.score += value;
            out.lockBonus += value * lockW;
            if (cellValues) (*cellValues)[static_cast<std::size_t>(cell)] = value;
            continue;
        }

        const int m = kCross.count[static_cast<std::size_t>(cell)];
        std::uint8_t count0[10] = {};
        std::uint8_t count1[10] = {};
        for (int j = 0; j < m; ++j) {
            const int e =
                kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            if (board.stoneAt(e) != 0) continue;
            ++count0[board.blockReach(0, e)];
            ++count1[board.blockReach(1, e)];
        }
        std::uint8_t C[2][10] = {};
        for (int s = 0; s < 2; ++s) {
            unsigned running = 0;
            const std::uint8_t* counts = s == 0 ? count0 : count1;
            for (int n = 1; n <= 9; ++n) {
                running += counts[n - 1];
                C[s][n] = static_cast<std::uint8_t>(running);
            }
        }

        const int corner = kInsetCornerInCross[static_cast<std::size_t>(cell)];
        float F[2][10];
        F[0][9] = 1.0f;
        F[1][9] = 1.0f;
        if (corr.edgeBeta == 0.0) {
            const int redMax = crossMax[0][cell];
            const int blackMax = crossMax[1][cell];
            for (int k = 8; k >= 0; --k) {
                const int n = k + 1;
                F[0][k] = redMax > k
                    ? 0.0f
                    : F[0][k + 1] * factor[0][n][C[0][n]][0];
                F[1][k] = blackMax > k
                    ? 0.0f
                    : F[1][k + 1] * factor[1][n][C[1][n]][0];
            }
        } else {
            const int redMax = crossMax[0][cell];
            const int blackMax = crossMax[1][cell];
            for (int k = 8; k >= 0; --k) {
                const int n = k + 1;
                int redFlag = 0;
                int blackFlag = 0;
                if (n >= 7 && corner >= 0) {
                    redFlag = legalHigh[0][n].test(corner) ? 1 : 0;
                    blackFlag = legalHigh[1][n].test(corner) ? 1 : 0;
                }
                F[0][k] = redMax > k
                    ? 0.0f
                    : F[0][k + 1] * factor[0][n][C[0][n]][redFlag];
                F[1][k] = blackMax > k
                    ? 0.0f
                    : F[1][k + 1] * factor[1][n][C[1][n]][blackFlag];
            }
        }
        float pRed = 0.0f;
        float pBlack = 0.0f;
        float previousRed = 0.0f;
        float previousBlack = 0.0f;
        for (int k = 0; k <= 9; ++k) {
            const float dRed = F[0][k] - previousRed;
            const float dBlack = F[1][k] - previousBlack;
            pRed += dRed * previousBlack;
            pBlack += dBlack * previousRed;
            previousRed = F[0][k];
            previousBlack = F[1][k];
        }
        double value = static_cast<double>(pRed) - static_cast<double>(pBlack);
        if (corr.centerKappa != 0.0) {
            const double c = 0.5 * static_cast<double>(
                kCenterClass[static_cast<std::size_t>(cell)]);
            value *= std::max(0.0, 1.0 - corr.centerKappa * c * rho);
        }
        if (corr.crossEta != 0.0) {
            int owner = -1;
            if (crossMax[0][cell] > crossMax[1][cell]) owner = 0;
            else if (crossMax[1][cell] > crossMax[0][cell]) owner = 1;
            if (owner >= 0) {
                value *= std::max(0.0,
                                  1.0 - corr.crossEta *
                                            coupling[owner][static_cast<std::size_t>(cell)]);
            }
        }
        out.score += value;
        if (cellValues) (*cellValues)[static_cast<std::size_t>(cell)] = value;
    }
    return out;
}

// ---------------------------------------------------------------------- full --
ProbEval evaluateRedCross(const nnue::Board& board,
                          const std::uint8_t crossMax[2][nnue::kCells],
                          const EvalParams& params,
                          const EvalBits* bits) {
    ProbEval out;
    // A terminal position is scored by the rules, never by the models.  In
    // particular the formation term must not make a lower-scoring terminal
    // position look better than a higher-scoring one.
    if (board.gameOver()) {
        out.staticScore = static_cast<double>(board.rawScore());
        out.total = out.staticScore + params.aValue;
        return out;
    }
    out.staticScore = static_cast<double>(board.rawScore());
    out.hand = handBalance(board);
    const bool probabilityMode =
        params.mode == EvalMode::Probability || params.mode == EvalMode::PureProbability;
    if (probabilityMode && params.corrections.highStoneEnabled()) {
        const HighStoneTerms terms = evaluateHighStoneTerms(board, bits, params);
        out.edgeTerm = terms.edgeTerm;
        out.overlapTerm = terms.overlapTerm;
    }
    switch (params.mode) {
    case EvalMode::Static:
        out.total = out.staticScore + params.aValue;
        break;
    case EvalMode::Hand:
        out.total = out.staticScore + 1.8 * out.hand + params.aValue;
        break;
    case EvalMode::MatchedHand:
        out.total = out.staticScore + 0.55 * out.hand + params.aValue;
        break;
    case EvalMode::PureProbability:
        if (params.corrections.probabilityEnabled()) {
            const CorrectedProbability probability =
                probabilityScoreCorrected(board, crossMax, bits, params);
            out.probability = probability.score + probability.lockBonus;
            out.lockBonus = probability.lockBonus;
        } else {
            out.probability = probabilityScoreFromCross(board, crossMax, params.q, nullptr);
        }
        out.total = out.probability + out.edgeTerm + out.overlapTerm + params.aValue;
        break;
    case EvalMode::Probability:
    default:
        if (params.corrections.probabilityEnabled()) {
            const CorrectedProbability probability =
                probabilityScoreCorrected(board, crossMax, bits, params);
            out.probability = probability.score + probability.lockBonus;
            out.lockBonus = probability.lockBonus;
        } else {
            out.probability = probabilityScoreFromCross(board, crossMax, params.q, nullptr);
        }
        if (params.gamma != 0.0) {
            const SynergyEval synergy = evaluateSynergy(board, crossMax, bits);
            out.synergy = synergy.j();
            out.synergyTerm = synergyWeight(params, board.ply()) * out.synergy;
        }
        out.total = out.probability + params.lambda * out.hand + out.synergyTerm +
                    out.edgeTerm + out.overlapTerm + params.aValue;
        break;
    }
    return out;
}

ProbEval evaluateRed(const nnue::Board& board, const EvalParams& params) {
    std::uint8_t crossMax[2][nnue::kCells] = {};
    computeCrossMax(board, crossMax);
    return evaluateRedCross(board, crossMax, params);
}

double evaluateStmCross(const nnue::Board& board,
                        const std::uint8_t crossMax[2][nnue::kCells],
                        const EvalParams& params,
                        const EvalBits* bits) {
    const ProbEval value = evaluateRedCross(board, crossMax, params, bits);
    return board.side() == 0 ? value.total : -value.total;
}

double evaluateStm(const nnue::Board& board, const EvalParams& params) {
    const ProbEval value = evaluateRed(board, params);
    return board.side() == 0 ? value.total : -value.total;
}

}  // namespace shuyi::prob
