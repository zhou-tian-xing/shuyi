// The searcher against plain minimax, and its structural invariants.
//
// With `SearchLimits::pruning = false` the searcher is depth-limited minimax
// with the NNUE at the leaves -- no width limit, no reductions, no futility.
// That makes it comparable, move for move, to a reference negamax written
// directly against the board and the net.  Everything else here is about the
// pruned searcher behaving: it must return a legal move, leave the caller's
// board untouched, be deterministic, and handle the forced pass.
#include "harness.h"

#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"
#include "shuyi_nnue/search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

using namespace shuyi::nnue;

namespace {

const Net& testNet() {
    static const Net net = [] {
        Net n;
        n.initRandom(0x5EED5678u);
        return n;
    }();
    return net;
}

int clampToLimit(int v) {
    if (v > kScoreLimit) return kScoreLimit;
    if (v < -kScoreLimit) return -kScoreLimit;
    return v;
}

int referenceEval(Board& board, Features& features, int a2) {
    float globals[kGlobals];
    buildGlobals(board, a2, globals);
    NetOut out;
    testNet().valueOnly(features, globals, out);
    return clampToLimit(static_cast<int>(std::lround(out.score * 2.0f)));
}

int referenceNegamax(Board& board, Features& features, int a2, int depth, int alpha, int beta) {
    if (board.gameOver()) return board.terminalScore2(a2);
    if (depth <= 0) return referenceEval(board, features, a2);
    if (board.mustPass()) {
        board.pass();
        const int value = -referenceNegamax(board, features, a2, depth - 1, -beta, -alpha);
        board.undo();
        return value;
    }
    std::uint16_t moves[kMaxMoves + 2];
    const int n = board.legalMoves(moves);
    if (n == 0) return board.terminalScore2(a2);
    int best = -kScoreInf;
    for (int i = 0; i < n; ++i) {
        const std::uint16_t move = moves[i];
        CHECK(board.play(move));
        features.refresh(board, moveCell(move));
        const int value = -referenceNegamax(board, features, a2, depth - 1, -beta, -alpha);
        board.undo();
        features.refresh(board, moveCell(move));
        best = std::max(best, value);
        alpha = std::max(alpha, best);
        if (alpha >= beta) break;
    }
    return best;
}

// A position reached by `plies` random legal placements.
void randomPosition(Board& board, int plies, std::uint32_t seed, shuyi::Ruleset ruleset) {
    board.reset(ruleset);
    std::mt19937 rng(seed);
    for (int i = 0; i < plies; ++i) {
        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n == 0) break;
        board.play(moves[rng() % n]);
    }
}

SearchLimits exactLimits(int depth, double aValue = 0.5) {
    SearchLimits limits;
    limits.maxDepth = depth;
    limits.pruning = false;
    limits.rootCells = 0;
    limits.aValue = aValue;
    return limits;
}

}  // namespace

TEST_CASE(searchMatchesMinimaxEndgame) {
    Searcher searcher;
    searcher.setNet(&testNet());
    searcher.setHashMb(8);
    for (int i = 0; i < 2; ++i) {
        Board board;
        randomPosition(board, 46 + i, 1000u + static_cast<std::uint32_t>(i), shuyi::Ruleset::NoPass);
        if (board.gameOver()) continue;
        Features features;
        features.reset(board, testNet().codebook());
        const int expected = referenceNegamax(board, features, 1, 3, -kScoreInf, kScoreInf);
        const SearchResult result = searcher.search(board, exactLimits(3));
        CHECK_MSG(result.score2 == expected, "pruned-off search must equal plain minimax");
        CHECK(result.best != kMoveNone);
        if (result.best != kMoveNone)
            CHECK(board.isLegal(result.best) || result.best == kMovePass);
    }
}

TEST_CASE(searchMatchesMinimaxMidgame) {
    Searcher searcher;
    searcher.setNet(&testNet());
    searcher.setHashMb(8);
    Board board;
    randomPosition(board, 20, 2024u, shuyi::Ruleset::NoPass);
    Features features;
    features.reset(board, testNet().codebook());
    const int expected = referenceNegamax(board, features, 1, 2, -kScoreInf, kScoreInf);
    const SearchResult result = searcher.search(board, exactLimits(2));
    CHECK_MSG(result.score2 == expected, "pruned-off search must equal plain minimax");
}

TEST_CASE(searchLeavesBoardUntouched) {
    Searcher searcher;
    searcher.setNet(&testNet());
    searcher.setHashMb(8);
    for (int i = 0; i < 4; ++i) {
        Board board;
        randomPosition(board, 12 + 10 * i, 300u + static_cast<std::uint32_t>(i),
                       shuyi::Ruleset::NoPass);
        const std::uint64_t key = board.key();
        const int score = board.rawScore();
        const int stones = board.stones();
        SearchLimits limits;
        limits.maxDepth = 4;
        limits.maxNodes = 20000;
        const SearchResult result = searcher.search(board, limits);
        CHECK(board.key() == key);
        CHECK(board.rawScore() == score);
        CHECK(board.stones() == stones);
        CHECK(result.nodes > 0);
        if (result.best != kMoveNone) CHECK(board.isLegal(result.best));
    }
}

TEST_CASE(searchIsDeterministic) {
    Board board;
    randomPosition(board, 24, 4242u, shuyi::Ruleset::NoPass);
    SearchLimits limits;
    limits.maxDepth = 5;
    limits.maxNodes = 30000;
    Searcher a;
    a.setNet(&testNet());
    a.setHashMb(8);
    const SearchResult ra = a.search(board, limits);
    Searcher b;
    b.setNet(&testNet());
    b.setHashMb(8);
    const SearchResult rb = b.search(board, limits);
    CHECK(ra.best == rb.best);
    CHECK(ra.score2 == rb.score2);
    CHECK(ra.nodes == rb.nodes);
}

TEST_CASE(searchExactZoneIsExact) {
    // With two plies left the searcher turns pruning off by itself; the score
    // must then equal a plain two-ply minimax.
    Searcher searcher;
    searcher.setNet(&testNet());
    searcher.setHashMb(8);
    Board board;
    randomPosition(board, 52, 55u, shuyi::Ruleset::NoPass);
    if (board.gameOver()) return;
    Features features;
    features.reset(board, testNet().codebook());
    const int expected = referenceNegamax(board, features, 1, 2, -kScoreInf, kScoreInf);
    SearchLimits limits;
    limits.maxDepth = 8;
    limits.exactPlies = 4;
    limits.aValue = 0.5;
    const SearchResult result = searcher.search(board, limits);
    CHECK(result.score2 == expected);
}

TEST_CASE(searchHandlesForcedPass) {
    // Under the blocking rule a player can be starved.  The search must emit the
    // pass as a move instead of treating the position as terminal.
    Searcher searcher;
    searcher.setNet(&testNet());
    searcher.setHashMb(8);
    std::mt19937 rng(9u);
    int found = 0;
    for (int attempt = 0; attempt < 400 && found < 3; ++attempt) {
        Board board;
        board.reset(shuyi::Ruleset::Blocking);
        bool starved = false;
        for (int ply = 0; ply < 60; ++ply) {
            if (board.gameOver()) break;
            if (board.mustPass()) {
                starved = true;
                break;
            }
            std::uint16_t moves[kMaxMoves + 2];
            const int n = board.searchMoves(moves);
            if (n == 0) break;
            // Prefer the largest number still in hand: burning 9s early is what
            // starves the opponent.
            std::uint16_t best = moves[0];
            for (int i = 1; i < n; ++i)
                if (moveNumber(moves[i]) > moveNumber(best)) best = moves[i];
            if ((rng() % 4) == 0) best = moves[rng() % n];
            board.play(best);
        }
        if (!starved) continue;
        ++found;
        SearchLimits limits;
        limits.maxDepth = 3;
        limits.aValue = 1.26;
        const SearchResult result = searcher.search(board, limits);
        CHECK(result.best != kMoveNone);
        // A starved side has exactly one search move: the pass.
        CHECK(result.best == kMovePass);
    }
    // The generator is allowed to miss, but it finds these positions in practice.
    CHECK_MSG(found > 0, "no starved blocking position found; the pass path is untested");
}
