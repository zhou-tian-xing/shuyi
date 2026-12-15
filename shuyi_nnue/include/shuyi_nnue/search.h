// Depth-first NNUE search: PVS alpha-beta over a width-limited move list.
//
// The branching factor of 数弈 is 81 cells x 9 numbers = 729.  No alpha-beta
// engine can afford that at every node, and no engine needs to: the network's
// cell policy says which few cells are worth looking at, and the number policy
// orders the digits inside a cell.  The searcher therefore *shortlists cells by
// NNUE activity* and orders moves inside the shortlist, then applies the usual
// late-move machinery on top.  With `SearchLimits::pruning = false` the
// shortlist and every reduction are disabled and the result is exactly
// depth-limited minimax with the NNUE as the leaf evaluator -- that is what
// `tests/test_search.cpp` checks the pruned searcher against.
//
// Terminal handling is the other game-specific part.  The score of a finished
// game is an integer (P) plus A, so there are no mate scores: a terminal node
// returns 2P + A in half-points from the side to move, and the TT needs no
// ply-dependent adjustment.  In the last `exactPlies` plies the searcher turns
// every heuristic off, which makes the remaining subtree exact.
#pragma once

#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"
#include "shuyi_nnue/tt.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace shuyi::nnue {

constexpr int kScoreInf = 30000;
constexpr int kScoreLimit = 400;  // half-points; |P| <= 73 so this is generous

struct SearchLimits {
    int maxDepth = 12;
    std::int64_t maxNodes = 0;  // 0 = no node cap
    int maxTimeMs = 0;          // 0 = no clock
    // Root shortlist: cells, not moves.  0 means "every legal move".
    int rootCells = 40;
    // Cap on the root moves actually searched after ordering.  Each kept cell
    // brings ~5 legal numbers, so rootCells=20 is ~100 root moves: the root is
    // where most of a 300 ms search goes.  0 means no cap.
    int rootMoveLimit = 0;
    // Interior shortlist: cellsBase + cellsPerDepth * (depth - 1), capped.
    int cellsBase = 10;
    int cellsPerDepth = 3;
    int cellsMax = 40;
    // Moves actually examined per node: movesBase + movesPerDepth * (depth - 1).
    // The cell shortlist bounds breadth; this bounds the work after ordering,
    // which is what turns a 700-way branching factor into a usable tree.
    int movesBase = 16;
    int movesPerDepth = 8;
    int movesMax = 96;
    bool pruning = true;
    bool policyOrder = true;
    int exactPlies = 4;
    double aValue = 0.5;
    // 0 maximises the score head's expected total (P + A); 1 maximises the win
    // head's probability, which is the game's actual payoff and is labelled by
    // the 256-visit search rather than by one noisy game result.
    int objective = 0;
};

// Environment overrides for tuning runs: SHUYI_NNUE_CELLS_BASE,
// SHUYI_NNUE_CELLS_PER_DEPTH, SHUYI_NNUE_CELLS_MAX, SHUYI_NNUE_MOVES_BASE,
// SHUYI_NNUE_MOVES_PER_DEPTH, SHUYI_NNUE_MOVES_MAX, SHUYI_NNUE_ROOT_CELLS,
// SHUYI_NNUE_ROOT_MOVES, SHUYI_NNUE_EXACT_PLIES.  Unset or unparsable variables
// leave the field alone.
void applyLimitOverrides(SearchLimits& limits);

struct RootMoveInfo {
    std::uint16_t move = kMoveNone;
    int score2 = 0;
    // Nodes the search spent inside this move's subtree.  Alpha-beta has no
    // "visits" per move, but this is the honest analogue and it is what a front
    // end needs to rank candidates.
    std::int64_t nodes = 0;
};

struct SearchResult {
    std::uint16_t best = kMoveNone;
    int score2 = 0;
    // The root's own head outputs, so a front end can report points and a win
    // probability whichever objective produced `score2`.
    float rootScore = 0.0f;
    float rootWin = 0.5f;
    int objective = 0;
    int depth = 0;
    std::int64_t nodes = 0;
    int elapsedMs = 0;
    bool aborted = false;
    std::vector<std::uint16_t> pv;
    std::vector<RootMoveInfo> moves;
};

class Searcher {
public:
    Searcher();
    ~Searcher();

    // The net must outlive the searcher.  Without one, search() returns no move.
    void setNet(const Net* net);
    const Net* net() const { return net_; }

    void setHashMb(std::size_t megabytes);
    void clear();

    // Asynchronous stop for a protocol front end: `search` returns as soon as
    // the flag is seen (its partial iteration is discarded).  Cleared at the
    // start of every search.
    void requestStop() { stopRequested_.store(true, std::memory_order_relaxed); }

    // Plays and undoes its own moves; the caller's board is unchanged.
    SearchResult search(Board& board, const SearchLimits& limits);

    // Static evaluation of a position in half-points (side to move).
    int evaluatePosition(Board& board);

private:
    using Clock = std::chrono::steady_clock;

    static constexpr int kCellSlots = kCells + 8;

    struct PlyFrame {
        std::uint16_t moves[kMaxMoves + 2];
        float score[kMaxMoves + 2];
        std::uint8_t numOrder[kCellSlots][9];
        float numScore[kCellSlots][9];
        std::uint8_t numCount[kCellSlots];
        int cells[kCellSlots];
        NodeEval node;
        int cellCount = 0;
        std::uint16_t killers[2];
        int count = 0;
        int staticEval = 0;
        bool hasEval = false;
    };

    int utility(float score, float win) const;
    int terminalValue(const Board& board) const;
    int negamax(Board& board, int depth, int alpha, int beta, int ply, bool pvNode);
    int evaluateLeaf(Board& board);
    void checkLimits();
    int cellWidth(int depth, bool pvNode) const;
    int buildMoves(Board& board, int ply, int cellWidth, std::uint16_t ttMove);
    int ensureEval(Board& board, int ply);
    void updateKillers(PlyFrame& frame, std::uint16_t move);
    void recordHistory(int side, std::uint16_t move, int depth);

    const Net* net_ = nullptr;
    TranspositionTable tt_;
    Features features_;
    SearchLimits limits_;
    int objective_ = 0;
    int a2_ = 0;
    float globals_[kGlobals]{};

    std::int64_t nodes_ = 0;
    bool stopped_ = false;
    std::atomic<bool> stopRequested_{false};
    Clock::time_point start_{};
    int timeLimitMs_ = 0;
    std::int64_t nodeLimit_ = 0;

    std::unique_ptr<PlyFrame[]> frames_;
    std::vector<std::int32_t> history_;  // [2][kMaxMoves]
    std::uint16_t pvTable_[kMaxPly][kMaxPly]{};
    int pvLength_[kMaxPly]{};

    std::vector<std::uint16_t> rootMoves_;
    std::vector<int> rootScores_;
    std::vector<std::int64_t> rootNodes_;
};

}  // namespace shuyi::nnue
