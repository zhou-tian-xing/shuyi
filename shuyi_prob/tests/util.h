// Test helpers: positions that are actually reachable, and the plain minimax
// the alpha-beta searcher is checked against.
#pragma once

#include "harness.h"

#include "shuyi_prob/eval.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace shuyi_prob_test {

inline std::uint16_t parseMove(const std::string& token) {
    if (token == "pass") return shuyi::nnue::kMovePass;
    if (token.size() != 4 || token[2] != ':') return shuyi::nnue::kMoveNone;
    const char file = token[0];
    const char rank = token[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9') return shuyi::nnue::kMoveNone;
    const int number = token[3] - '0';
    if (number < 1 || number > 9) return shuyi::nnue::kMoveNone;
    return shuyi::nnue::makeMove((rank - '1') * 9 + (file - 'a'), number);
}

// A deterministic random game prefix, as a move list, so it can be replayed
// under a board symmetry.
inline std::vector<std::uint16_t> randomMoves(int plies, std::uint32_t seed,
                                              shuyi::Ruleset ruleset = shuyi::Ruleset::NoPass) {
    shuyi::prob::State state;
    state.reset(ruleset);
    std::mt19937 rng(seed);
    std::vector<std::uint16_t> moves;
    std::uint16_t buffer[shuyi::nnue::kMaxMoves + 2];
    for (int ply = 0; ply < plies; ++ply) {
        const int count = state.board().searchMoves(buffer);
        if (count == 0) break;
        const std::uint16_t move = buffer[rng() % static_cast<unsigned>(count)];
        if (!state.play(move)) break;
        moves.push_back(move);
    }
    return moves;
}

inline shuyi::prob::State buildState(const std::vector<std::uint16_t>& moves,
                                     shuyi::Ruleset ruleset = shuyi::Ruleset::NoPass) {
    shuyi::prob::State state;
    state.reset(ruleset);
    for (std::uint16_t move : moves) {
        if (!state.play(move)) break;
    }
    return state;
}

inline shuyi::prob::State randomState(int plies, std::uint32_t seed,
                                      shuyi::Ruleset ruleset = shuyi::Ruleset::NoPass) {
    return buildState(randomMoves(plies, seed, ruleset), ruleset);
}

inline double terminalStm(const shuyi::prob::State& state, const shuyi::prob::EvalParams& params) {
    const double red = static_cast<double>(state.board().rawScore()) + params.aValue;
    return state.side() == 0 ? red : -red;
}

// Depth-limited full-width minimax on the same evaluator.  No alpha-beta, no
// TT, no width limit, no symmetry: the searcher's value must match this when it
// is configured without any of its pruning.
inline double referenceNegamax(shuyi::prob::State& state, int depth,
                               const shuyi::prob::EvalParams& params) {
    if (state.board().gameOver()) return terminalStm(state, params);
    if (depth <= 0) return state.evaluate(params);
    std::uint16_t moves[shuyi::nnue::kMaxMoves + 2];
    const int count = state.board().searchMoves(moves);
    if (count == 0) return terminalStm(state, params);
    double best = -1e9;
    for (int i = 0; i < count; ++i) {
        if (!state.play(moves[i])) continue;
        const double value = -referenceNegamax(state, depth - 1, params);
        state.undo();
        if (value > best) best = value;
    }
    return best;
}

inline shuyi::prob::PositionView viewOf(const shuyi::prob::State& state) {
    shuyi::prob::PositionView view;
    for (int cell = 0; cell < shuyi::nnue::kCells; ++cell)
        view.stones[static_cast<std::size_t>(cell)] =
            static_cast<std::int8_t>(state.board().stoneAt(cell));
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n)
            view.remaining[static_cast<std::size_t>(s)][static_cast<std::size_t>(n)] =
                static_cast<std::uint8_t>(state.board().remaining(s, n));
    return view;
}

}  // namespace shuyi_prob_test
