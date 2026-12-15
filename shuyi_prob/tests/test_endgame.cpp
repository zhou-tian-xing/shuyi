// The exact endgame solver: its bounds must contain every playout, and its
// value must equal the plain minimax on positions small enough to enumerate.
#include "harness.h"
#include "util.h"

#include "shuyi_prob/endgame.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;
using namespace shuyi_prob_test;

namespace {

int remainingPieces(const State& state) {
    int total = 0;
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n) total += state.board().remaining(s, n);
    return total;
}

int playoutRaw(State state, std::mt19937& rng) {
    std::uint16_t moves[nnue::kMaxMoves + 2];
    while (!state.board().gameOver()) {
        const int count = state.board().searchMoves(moves);
        if (count == 0) break;
        const std::uint16_t move = moves[rng() % static_cast<unsigned>(count)];
        if (!state.play(move)) break;
    }
    return state.board().rawScore();
}

}  // namespace

TEST_CASE(test_bounds_contain_every_playout) {
    std::mt19937 rng(20261214u);
    int samples = 0;
    for (std::uint32_t seed = 1; seed <= 12; ++seed) {
        State state = randomState(44 + static_cast<int>(seed % 6), seed * 15485863u);
        if (state.board().gameOver()) continue;
        const RawBounds bounds = rawBounds(state.board(), state.crossMaxPtr());
        CHECK(bounds.lower <= bounds.upper);
        for (int trial = 0; trial < 200; ++trial) {
            const int raw = playoutRaw(state, rng);
            CHECK(raw >= bounds.lower);
            CHECK(raw <= bounds.upper);
            ++samples;
        }
    }
    CHECK(samples > 0);
}

TEST_CASE(test_bounds_contain_every_playout_classic) {
    // Classic allows any remaining number on any empty cell; the monotonic
    // bounds must not assume blocking.  This position class is also used by
    // the exact-solver tests, where a false bound would change the root scores.
    std::mt19937 rng(20261215u);
    int samples = 0;
    for (std::uint32_t seed = 1; seed <= 12; ++seed) {
        State state = buildState(randomMoves(44 + static_cast<int>(seed % 6), seed * 15485863u,
                                             Ruleset::Classic),
                                 Ruleset::Classic);
        if (state.board().gameOver()) continue;
        const RawBounds bounds = rawBounds(state.board(), state.crossMaxPtr());
        CHECK(bounds.lower <= bounds.upper);
        for (int trial = 0; trial < 200; ++trial) {
            const int raw = playoutRaw(state, rng);
            CHECK(raw >= bounds.lower);
            CHECK(raw <= bounds.upper);
            ++samples;
        }
    }
    CHECK(samples > 0);
}

TEST_CASE(test_bounds_are_exact_at_the_terminal) {
    for (std::uint32_t seed = 1; seed <= 10; ++seed) {
        State state = randomState(200, seed * 2654435761u);
        if (!state.board().gameOver()) continue;
        const RawBounds bounds = rawBounds(state.board(), state.crossMaxPtr());
        CHECK(bounds.lower == state.board().rawScore());
        CHECK(bounds.upper == state.board().rawScore());
    }
}

TEST_CASE(test_bounds_are_exact_when_no_pieces_remain) {
    const std::vector<std::uint16_t> moves = randomMoves(54, 13579u, Ruleset::Classic);
    State state = buildState(moves, Ruleset::Classic);
    REQUIRE(state.board().gameOver());
    const RawBounds bounds = rawBounds(state.board(), state.crossMaxPtr());
    CHECK(bounds.lower == state.board().rawScore());
    CHECK(bounds.upper == state.board().rawScore());
}

TEST_CASE(test_exact_matches_minimax) {
    EvalParams params;
    int solved = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        // A Classic game prefix leaves few stones and is still a legal position
        // for the same rules machinery.
        State state = buildState(randomMoves(51, seed * 32452843u, Ruleset::Classic), Ruleset::Classic);
        if (state.board().gameOver()) continue;
        const int pieces = remainingPieces(state);
        if (pieces > 3) continue;
        ExactLimits limits;
        limits.maxPieces = 6;
        limits.maxNodes = 400000;
        limits.maxTimeMs = 0;
        const ExactResult result = solveExact(state, params, limits);
        REQUIRE(result.solved);
        State reference = state;
        const double expected = referenceNegamax(reference, pieces + 1, params);
        CHECK(std::fabs(result.score - expected) < 1e-9);
        CHECK(result.best != nnue::kMoveNone);
        CHECK(state.board().isLegal(result.best));
        ++solved;
    }
    CHECK_MSG(solved > 0, "at least one small endgame must have been solved");
}

TEST_CASE(test_exact_returns_every_root_move) {
    EvalParams params;
    State state = buildState(randomMoves(52, 99991u, Ruleset::Classic), Ruleset::Classic);
    if (state.board().gameOver()) return;
    ExactLimits limits;
    limits.maxPieces = 10;
    limits.maxNodes = 400000;
    const ExactResult result = solveExact(state, params, limits);
    REQUIRE(result.solved);
    std::uint16_t moves[nnue::kMaxMoves + 2];
    const int count = state.board().searchMoves(moves);
    CHECK(static_cast<int>(result.moves.size()) == count);
    for (int i = 1; i < static_cast<int>(result.moves.size()); ++i)
        CHECK(result.moves[static_cast<std::size_t>(i - 1)].score >=
              result.moves[static_cast<std::size_t>(i)].score);
}

TEST_CASE(test_exact_refuses_too_many_pieces) {
    EvalParams params;
    State state = randomState(20, 123457u);
    REQUIRE(!state.board().gameOver());
    ExactLimits limits;
    limits.maxPieces = 2;
    limits.maxNodes = 1000;
    const ExactResult result = solveExact(state, params, limits);
    CHECK(result.attempted);
    CHECK(!result.solved);
}

TEST_CASE(test_exact_root_move_scores_are_exact) {
    EvalParams params;
    State state = buildState(randomMoves(52, 24680u, Ruleset::Classic), Ruleset::Classic);
    if (state.board().gameOver()) return;
    const int pieces = remainingPieces(state);
    if (pieces > 2) return;
    ExactLimits limits;
    limits.maxPieces = 4;
    limits.maxNodes = 200000;
    const ExactResult result = solveExact(state, params, limits);
    REQUIRE(result.solved);
    for (const ExactMove& entry : result.moves) {
        State child = state;
        REQUIRE(child.play(entry.move));
        const double expected = -referenceNegamax(child, pieces, params);
        CHECK(std::fabs(entry.score - expected) < 1e-9);
    }
}

TEST_CASE(test_exact_node_budget_is_respected) {
    EvalParams params;
    State state = buildState(randomMoves(48, 77777u, Ruleset::Classic), Ruleset::Classic);
    if (state.board().gameOver()) return;
    ExactLimits limits;
    limits.maxPieces = 12;
    limits.maxNodes = 50;  // deliberately far too small
    const ExactResult result = solveExact(state, params, limits);
    CHECK(result.nodes <= 200);
    if (!result.solved) CHECK(result.nodes > 0);
}
