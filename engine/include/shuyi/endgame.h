// Exact play for the last few plies.
//
// The MCTS proof machinery publishes a margin only when every reply is solved,
// and it stops collecting replies once a win is found.  In the last three or four
// plies that leaves the most useful number -- "by how many points" -- unpublished
// even though the answer is a finite computation: at most 36 x 27 x 18 = 17,496
// leaves with three stones left, and alpha-beta cuts that hard.
//
// So once few stones remain the engine does not search, it solves.  The result is
// exact, deterministic (the same position always gives the same number) and
// complete (every legal move gets its own margin).
//
// Both limits are needed.  The node budget bounds the work; the time limit bounds
// the *wait*, because nodes and milliseconds are not proportional across
// positions (measured with tools/research/endgame_cost.cpp: a 7-ply position
// ranged from a few hundred nodes to about 700 k, and an 8-ply one can need
// millions).  A solver that blows its limit returns "not solved" and costs
// nothing but the wait.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "shuyi/position.h"

namespace shuyi {

struct EndgameMove {
    Move move{};
    double score = 0.0;  // side-to-move perspective, includes the A value
};

struct EndgameSolution {
    bool solved = false;
    double score = 0.0;  // best achievable, side-to-move perspective
    Move best{};
    // Every legal move with its exact score.  Empty when !solved.
    std::vector<EndgameMove> moves;
    long long nodes = 0;
};

// Bounds on the final raw score, red-positive and before A.  Every continuation
// of `position` ends inside [lower, upper].  The bound is the game's monotonicity:
// a stone is never removed, so a cell's red and black maxima can only grow, and a
// placement that is blocked now can never become legal later.  It is exposed for
// the tests that check the solver's pruning stays sound; the solver itself uses it
// at every node.
struct EndgameBounds {
    int lower = 0;
    int upper = 0;
};
EndgameBounds endgameRawBounds(const Position& position);

// A persistent transposition table for the exact solver.  `solve()` has the same
// contract as solveEndgame(), but the proven and bounded subtrees are kept between
// calls: a caller can spend a small budget, stop, and continue later without
// paying for the part already solved.  The table is keyed by the position (its
// Zobrist key, passes and ruleset) and stores raw scores, so it is independent of
// A and can be shared by every position of one engine.
class EndgameSolver {
public:
    EndgameSolver();
    ~EndgameSolver();
    EndgameSolver(const EndgameSolver&) = delete;
    EndgameSolver& operator=(const EndgameSolver&) = delete;
    EndgameSolver(EndgameSolver&&) noexcept;
    EndgameSolver& operator=(EndgameSolver&&) noexcept;

    EndgameSolution solve(const Position& position, double aValue,
                          long long nodeBudget, int timeLimitMs);
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stones still in hand on both sides: the game cannot last longer than this many
// plies (a pass would, which is why the solver also stops on gameOver()).
int pliesRemaining(const Position& position);

// Solve `position` exactly.  Returns solved=false when either limit runs out (too
// many plies left), so the caller can fall back to a search.  `timeLimitMs == 0`
// means no clock, which is what the tests use: a fixed answer must not depend on
// how fast the machine happened to be.
EndgameSolution solveEndgame(const Position& position, double aValue,
                             long long nodeBudget = 250000, int timeLimitMs = 0);

// Who owns each cell once the game is played out.
//
// A solved position does not have one final board: every continuation that keeps
// the solved value is an equally valid answer, and they differ in which cells end
// up whose.  The map here is the average over those continuations, each optimal
// move taken with equal probability at every ply -- a distribution of final
// boards, which is what the solve can say and a network estimate cannot.
//
// `solution` is the caller's own solve of `position`; it is not paid for twice.
// The walk solves the descendants it needs, so it costs a fraction of that solve
// -- except where every move is equally best, which has an exponential number of
// continuations.  There the budget stops it and one optimal line is taken instead:
// a bounded answer beats a stalled engine, and the score is the same either way.
struct EndgameOwnership {
    bool solved = false;
    // Absolute, not side-to-move relative: +1 the cell is red's at the end, -1
    // black's, 0 neutral.  The 81 values sum to the final margin before A.
    std::array<float, kCells> cells{};
};

EndgameOwnership solveEndgameOwnership(const Position& position, const EndgameSolution& solution,
                                       double aValue, long long nodeBudget, int timeLimitMs);

// The continuation optimal play takes from `position` -- the position *after* a
// move -- best move first.  A solved position has no tree to read a line off, and
// a front end that previews "and then what" needs one from it too, so the solver
// walks its own answer.  `maxPlies` and the budget bound the cost, and a line that
// runs out is still a preview of the first moves.
struct EndgameLine {
    std::vector<Move> moves;
    long long nodes = 0;
};

EndgameLine solveEndgameLine(const Position& position, double aValue, int maxPlies,
                             long long nodeBudget, int timeLimitMs);

} // namespace shuyi
