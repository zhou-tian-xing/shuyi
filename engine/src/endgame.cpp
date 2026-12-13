#include "shuyi/endgame.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace shuyi {
namespace {

using Clock = std::chrono::steady_clock;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// Score of the finished game from the side to move.  Same convention as the
// search: `finalScore` is Red-positive, so Black negates it.
double terminalScore(const Position& position, double aValue) {
    const double total = position.finalScore(aValue);
    return position.sideToMove() == Player::Red ? total : -total;
}

struct Budget {
    long long nodes = 0;
    long long limit = 0;
    // 0 = no clock.  Checked every kClockEvery nodes: a steady_clock read is
    // cheap but not free, and the solve is the only thing on this thread.
    Clock::time_point deadline{};
    bool hasDeadline = false;

    bool exhausted() const { return nodes > limit; }
    bool expired() const { return hasDeadline && Clock::now() >= deadline; }
    bool stop() const { return exhausted() || expired(); }
};

constexpr long long kClockEvery = 2048;

// Negamax on the score, which is what the game maximises: a win is a positive
// score, a draw is zero, and among wins the larger score is the better one.  That
// makes the value ordering total, so alpha-beta prunes correctly without a
// separate win/draw/loss layer.
//
// Play/undo, not "copy the position": a Position carries its history vector, so a
// copy allocates on every node.  Measured on the laptop, that alone was ~600 k
// nodes/s; the same tree walked with play/undo runs several times faster, which is
// the difference between a 0.4 s stall and a 0.05 s one.
double negamax(Position& position, double aValue, double alpha, double beta, Budget& budget) {
    if (position.gameOver()) return terminalScore(position, aValue);
    if (++budget.nodes > budget.limit) return 0.0;
    if (budget.hasDeadline && (budget.nodes % kClockEvery) == 0 && budget.expired()) return 0.0;
    const std::vector<Move> moves = position.searchMoves();
    if (moves.empty()) return terminalScore(position, aValue);
    double best = -kInfinity;
    for (const Move& move : moves) {
        position.play(move);
        const double value = -negamax(position, aValue, -beta, -alpha, budget);
        position.undo();
        if (budget.stop()) return 0.0;
        best = std::max(best, value);
        alpha = std::max(alpha, best);
        if (alpha >= beta) break;  // the opponent has a better option elsewhere
    }
    return best;
}

// Absolute control of a finished position: the same clampScore the score is
// summed from, so the 81 cells add up to the final margin before A.
EndgameOwnership terminalControl(const Position& position) {
    EndgameOwnership out;
    out.solved = true;
    for (int cell = 0; cell < kCells; ++cell) {
        out.cells[static_cast<std::size_t>(cell)] = static_cast<float>(position.scoreCell(cell));
    }
    return out;
}

// Averages the final boards of optimal play, one node at a time.  `width` is the
// fallback switch: 0 expands every optimal move (the mixture), 1 only the first
// one (one line to the end).  Play/undo on the caller's copy, so a node costs no
// allocation -- the same reason `negamax` walks instead of copying.
struct OwnershipWalk {
    double aValue = 0.0;
    long long budget = 0;
    long long spent = 0;
    int timeLimitMs = 0;
    Clock::time_point started{};

    int remainingMs() const {
        if (timeLimitMs <= 0) return 0;
        const auto used =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
        return static_cast<int>(std::max<long long>(0, timeLimitMs - used));
    }
    bool stuck() const { return spent > budget || (timeLimitMs > 0 && remainingMs() <= 0); }

    // Solve `position` and add its continuation to `sum`; false when the budget or
    // the clock ran out first.
    bool descend(Position& position, double weight, std::array<double, kCells>& sum, int width) {
        if (stuck()) return false;
        if (position.gameOver()) {
            const EndgameOwnership end = terminalControl(position);
            for (int cell = 0; cell < kCells; ++cell) {
                sum[static_cast<std::size_t>(cell)] += weight * end.cells[static_cast<std::size_t>(cell)];
            }
            return true;
        }
        const EndgameSolution solution =
            solveEndgame(position, aValue, budget - spent, remainingMs());
        spent += solution.nodes;
        if (!solution.solved) return false;
        return walk(position, solution, weight, sum, width);
    }

    // `position` is already solved: average its optimal continuations.
    bool walk(Position& position, const EndgameSolution& solution, double weight,
              std::array<double, kCells>& sum, int width) {
        const double best = solution.score;
        int count = 0;
        for (const EndgameMove& move : solution.moves) {
            if (move.score >= best - 1e-9) ++count;
        }
        if (count == 0) return false;
        if (width > 0) count = std::min(count, width);
        const double share = weight / static_cast<double>(count);
        int taken = 0;
        for (const EndgameMove& move : solution.moves) {
            if (move.score < best - 1e-9) continue;
            if (taken++ >= count) break;
            if (!position.play(move.move)) return false;
            const bool ok = descend(position, share, sum, width);
            position.undo();
            if (!ok) return false;
        }
        return true;
    }
};

} // namespace

int pliesRemaining(const Position& position) {
    return std::max(0, kTotalMoves - position.stones());
}

EndgameSolution solveEndgame(const Position& position, double aValue, long long nodeBudget,
                             int timeLimitMs) {
    EndgameSolution solution;
    Budget budget;
    budget.limit = nodeBudget;
    if (timeLimitMs > 0) {
        budget.hasDeadline = true;
        budget.deadline = Clock::now() + std::chrono::milliseconds(timeLimitMs);
    }
    if (position.gameOver()) {
        solution.solved = true;
        solution.score = terminalScore(position, aValue);
        solution.moves.clear();
        return solution;
    }

    Position work = position;
    const std::vector<Move> moves = work.searchMoves();
    if (moves.empty()) {
        solution.solved = true;
        solution.score = terminalScore(work, aValue);
        return solution;
    }

    double best = -kInfinity;
    Move bestMove = moves.front();
    solution.moves.reserve(moves.size());
    for (const Move& move : moves) {
        work.play(move);
        // Full window per root move: every root move needs its own exact score,
        // not just the best one, because the board shows them all.
        const double value = -negamax(work, aValue, -kInfinity, kInfinity, budget);
        work.undo();
        if (budget.stop()) {
            solution.moves.clear();
            // Still report the work spent: a caller comparing budgets needs it.
            solution.nodes = budget.nodes;
            return solution;  // too many plies left: let the caller search
        }
        solution.moves.push_back(EndgameMove{move, value});
        if (value > best) {
            best = value;
            bestMove = move;
        }
    }
    solution.solved = true;
    solution.score = best;
    solution.best = bestMove;
    solution.nodes = budget.nodes;
    return solution;
}

EndgameOwnership solveEndgameOwnership(const Position& position, const EndgameSolution& solution,
                                       double aValue, long long nodeBudget, int timeLimitMs) {
    EndgameOwnership out;
    if (!solution.solved) return out;
    if (position.gameOver()) return terminalControl(position);

    // The walk plays and undoes its way down, so it needs its own copy: the caller
    // may be holding `position` for something else.
    Position work = position;
    std::array<double, kCells> sum{};
    OwnershipWalk walk;
    walk.aValue = aValue;
    walk.budget = nodeBudget;
    walk.timeLimitMs = timeLimitMs;
    walk.started = Clock::now();
    if (!walk.walk(work, solution, 1.0, sum, 0)) {
        // Too wide (every move equally best) or out of budget: one optimal line
        // still says where the game ends, and it is what an equal-probability
        // mixture degenerates to when there is nothing to mix.
        sum.fill(0.0);
        OwnershipWalk line;
        line.aValue = aValue;
        line.budget = nodeBudget;
        line.timeLimitMs = timeLimitMs;
        line.started = Clock::now();
        if (!line.walk(work, solution, 1.0, sum, 1)) return out;
    }
    out.solved = true;
    for (int cell = 0; cell < kCells; ++cell) {
        out.cells[static_cast<std::size_t>(cell)] = static_cast<float>(sum[static_cast<std::size_t>(cell)]);
    }
    return out;
}

EndgameLine solveEndgameLine(const Position& position, double aValue, int maxPlies,
                             long long nodeBudget, int timeLimitMs) {
    EndgameLine line;
    Position work = position;
    long long spent = 0;
    const auto started = Clock::now();
    for (int ply = 0; ply < maxPlies; ++ply) {
        if (work.gameOver() || spent >= nodeBudget) break;
        int remaining = 0;
        if (timeLimitMs > 0) {
            const auto used =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
            remaining = static_cast<int>(std::max<long long>(0, timeLimitMs - used));
            if (remaining <= 0) break;
        }
        const EndgameSolution solution = solveEndgame(work, aValue, nodeBudget - spent, remaining);
        spent += solution.nodes;
        if (!solution.solved || !solution.best.valid()) break;
        if (!work.play(solution.best)) break;
        line.moves.push_back(solution.best);
    }
    line.nodes = spent;
    return line;
}

} // namespace shuyi
