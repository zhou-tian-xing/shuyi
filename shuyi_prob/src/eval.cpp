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

// ----------------------------------------------------------------- optimised --
double probabilityScoreFromCross(const nnue::Board& board,
                                 const std::uint8_t crossMax[2][nnue::kCells],
                                 double q, CellProbabilities* cells) {
    // L(s,n): every empty cell whose blocking reach is below n is a legal
    // placement of n.  Reach is the same for both sides, but the reach *value*
    // is not, so the histogram is kept per side.
    std::uint8_t reachHistogram[2][10] = {};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        if (board.stoneAt(cell) != 0) continue;
        ++reachHistogram[0][board.blockReach(0, cell)];
        ++reachHistogram[1][board.blockReach(1, cell)];
    }
    int L[2][10] = {};
    for (int s = 0; s < 2; ++s) {
        int running = 0;
        for (int n = 1; n <= 9; ++n) {
            running += reachHistogram[s][n - 1];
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

// ---------------------------------------------------------------------- full --
ProbEval evaluateRedCross(const nnue::Board& board,
                          const std::uint8_t crossMax[2][nnue::kCells],
                          const EvalParams& params) {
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
        out.probability = probabilityScoreFromCross(board, crossMax, params.q, nullptr);
        out.total = out.probability + params.aValue;
        break;
    case EvalMode::Probability:
    default:
        out.probability = probabilityScoreFromCross(board, crossMax, params.q, nullptr);
        if (params.gamma != 0.0) {
            const SynergyEval synergy = evaluateSynergy(board, crossMax);
            out.synergy = synergy.j();
            out.synergyTerm = synergyWeight(params, board.ply()) * out.synergy;
        }
        out.total = out.probability + params.lambda * out.hand + out.synergyTerm +
                    params.aValue;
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
                        const EvalParams& params) {
    const ProbEval value = evaluateRedCross(board, crossMax, params);
    return board.side() == 0 ? value.total : -value.total;
}

double evaluateStm(const nnue::Board& board, const EvalParams& params) {
    const ProbEval value = evaluateRed(board, params);
    return board.side() == 0 ? value.total : -value.total;
}

}  // namespace shuyi::prob
