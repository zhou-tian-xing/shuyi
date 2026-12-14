// The searcher's structural contract: with every selective device turned off it
// must be depth-limited minimax; terminal positions must use the real rules
// value before any depth cut; a timeout must still leave a legal move.
#include "harness.h"
#include "util.h"

#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace shuyi;
using namespace shuyi::prob;
using namespace shuyi_prob_test;

namespace {

SearchLimits exactLimits(int depth, const EvalParams& params) {
    SearchLimits limits;
    limits.maxDepth = depth;
    limits.maxNodes = 0;
    limits.timeLimitMs = 0;
    limits.topK = 0;
    limits.useSymmetry = false;
    limits.useTT = false;
    limits.fullWidthPieces = 0;
    limits.fullWidthDepthOne = true;
    limits.exactPieces = 0;
    limits.order = OrderMode::Static;
    limits.eval = params;
    return limits;
}

bool isLegalMove(const State& state, std::uint16_t move) {
    if (move == nnue::kMovePass) return state.board().mustPass();
    if (move == nnue::kMoveNone) return false;
    return state.board().isLegal(move);
}

}  // namespace

TEST_CASE(test_terminal_uses_the_real_score) {
    // Play random NoPass games to their early end; the score must be raw + A and
    // there must be no move.
    EvalParams params;
    params.aValue = 1.0;
    int terminalPositions = 0;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        State state = randomState(200, seed * 2654435761u);
        if (!state.board().gameOver()) continue;
        ++terminalPositions;
        Searcher searcher;
        const SearchResult result = searcher.search(state, exactLimits(4, params));
        CHECK(result.best == nnue::kMoveNone);
        CHECK(std::fabs(result.score - terminalStm(state, params)) < 1e-9);
    }
    CHECK_MSG(terminalPositions > 0, "the random games should reach the NoPass terminal");
    std::printf("  terminal positions: %d\n", terminalPositions);
}

TEST_CASE(test_full_width_search_is_minimax) {
    EvalParams params;
    const int depth = 2;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        State state = randomState(38, seed * 40503u);
        if (state.board().gameOver()) continue;
        State reference = state;
        const double expected = referenceNegamax(reference, depth, params);
        Searcher searcher;
        const SearchResult result = searcher.search(state, exactLimits(depth, params));
        CHECK_MSG(std::fabs(result.score - expected) < 1e-6, "full-width alpha-beta must equal minimax");
        CHECK(result.depth == depth);
    }
}

TEST_CASE(test_full_width_depth_three_is_minimax) {
    EvalParams params;
    // A late position keeps the reference tree small enough to enumerate.
    for (std::uint32_t seed = 1; seed <= 2; ++seed) {
        State state = randomState(46, seed * 69621u);
        if (state.board().gameOver()) continue;
        std::uint16_t moves[nnue::kMaxMoves + 2];
        if (state.board().searchMoves(moves) > 40) continue;
        State reference = state;
        const double expected = referenceNegamax(reference, 3, params);
        Searcher searcher;
        const SearchResult result = searcher.search(state, exactLimits(3, params));
        CHECK(std::fabs(result.score - expected) < 1e-6);
    }
}

TEST_CASE(test_symmetry_pruning_preserves_the_value) {
    EvalParams params;
    // The empty board has all eight isometries; at depth 1 the searcher
    // enumerates every root move, so this compares the pruned move set with the
    // unpruned one directly.
    for (std::uint32_t seed = 1; seed <= 2; ++seed) {
        State state = randomState(0, seed);
        SearchLimits plain = exactLimits(1, params);
        SearchLimits symmetric = plain;
        symmetric.useSymmetry = true;
        Searcher searcher;
        const SearchResult a = searcher.search(state, plain);
        const SearchResult b = searcher.search(state, symmetric);
        CHECK(std::fabs(a.score - b.score) < 1e-9);
        CHECK(b.stats.nodes <= a.stats.nodes);
        CHECK(b.stats.symmetrySkips > 0);
    }
}

TEST_CASE(test_transposition_table_preserves_the_value) {
    EvalParams params;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        State state = randomState(30, seed * 15485863u);
        if (state.board().gameOver()) continue;
        SearchLimits plain = exactLimits(3, params);
        SearchLimits cached = plain;
        cached.useTT = true;
        cached.ttMegabytes = 16;
        Searcher searcherA;
        Searcher searcherB;
        const SearchResult a = searcherA.search(state, plain);
        const SearchResult b = searcherB.search(state, cached);
        CHECK(std::fabs(a.score - b.score) < 1e-6);
    }
}

TEST_CASE(test_search_does_not_modify_the_caller) {
    EvalParams params;
    State state = randomState(26, 987654321u);
    const std::uint64_t key = state.key();
    const int stones = state.stones();
    const int raw = state.rawScore();
    Searcher searcher;
    (void)searcher.search(state, exactLimits(3, params));
    CHECK(state.key() == key);
    CHECK(state.stones() == stones);
    CHECK(state.rawScore() == raw);
}

TEST_CASE(test_tiny_time_budget_still_returns_a_legal_move) {
    EvalParams params;
    int tested = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        State state = randomState(20, seed * 32452843u);
        if (state.board().gameOver()) continue;
        SearchLimits limits = exactLimits(64, params);
        limits.topK = 12;
        limits.useSymmetry = true;
        limits.useTT = true;
        limits.exactPieces = 8;
        limits.timeLimitMs = 1;
        Searcher searcher;
        const SearchResult result = searcher.search(state, limits);
        CHECK(isLegalMove(state, result.best));
        CHECK(result.elapsedMs <= 50);  // generous on a loaded machine
        ++tested;
    }
    CHECK(tested > 0);
}

TEST_CASE(test_evaluation_budget_is_respected) {
    EvalParams params;
    params.gamma = 6.0;
    State state = randomState(20, 24681357u);
    if (state.board().gameOver()) return;
    SearchLimits limits = exactLimits(64, params);
    limits.topK = 12;
    limits.useSymmetry = true;
    limits.useTT = true;
    limits.exactPieces = 0;
    limits.timeLimitMs = 0;
    limits.maxEvals = 500;
    Searcher searcher;
    const SearchResult result = searcher.search(state, limits);
    CHECK(result.stats.evals <= 500);
    CHECK(isLegalMove(state, result.best));
}

TEST_CASE(test_top_k_reduces_nodes) {
    EvalParams params;
    State state = randomState(24, 555555u);
    if (state.board().gameOver()) return;
    SearchLimits full = exactLimits(3, params);
    SearchLimits narrow = full;
    narrow.topK = 8;
    Searcher searcherA;
    Searcher searcherB;
    const SearchResult a = searcherA.search(state, full);
    const SearchResult b = searcherB.search(state, narrow);
    CHECK(b.stats.nodes < a.stats.nodes);
    CHECK(isLegalMove(state, b.best));
}

TEST_CASE(test_child_eval_ordering_is_a_legal_search) {
    EvalParams params;
    State state = randomState(22, 777777u);
    if (state.board().gameOver()) return;
    SearchLimits limits = exactLimits(2, params);
    limits.topK = 0;
    limits.order = OrderMode::ChildEval;
    Searcher searcher;
    const SearchResult result = searcher.search(state, limits);
    // Ordering must not change a full-width value.
    State reference = state;
    const double expected = referenceNegamax(reference, 2, params);
    CHECK(std::fabs(result.score - expected) < 1e-6);
}

TEST_CASE(test_deterministic) {
    EvalParams params;
    State state = randomState(28, 13579u);
    if (state.board().gameOver()) return;
    SearchLimits limits = exactLimits(3, params);
    limits.topK = 12;
    limits.useTT = true;
    limits.useSymmetry = true;
    Searcher a;
    Searcher b;
    const SearchResult first = a.search(state, limits);
    const SearchResult second = b.search(state, limits);
    CHECK(first.best == second.best);
    CHECK(std::fabs(first.score - second.score) < 1e-12);
    CHECK(first.stats.nodes == second.stats.nodes);
}
