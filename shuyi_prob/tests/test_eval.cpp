// The probability model's contract, checked the way section 8 of the task
// lists it, plus the incremental caches against their from-scratch definitions.
#include "harness.h"
#include "util.h"

#include "shuyi_prob/eval.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace shuyi;
using namespace shuyi::prob;
using namespace shuyi_prob_test;

namespace {

constexpr double kTolerance = 2e-4;

std::vector<State> samplePositions() {
    std::vector<State> positions;
    for (int plies = 0; plies <= 44; plies += 4) {
        for (std::uint32_t seed = 1; seed <= 3; ++seed) {
            positions.push_back(randomState(plies, seed * 7919u + static_cast<std::uint32_t>(plies)));
        }
    }
    return positions;
}

}  // namespace

TEST_CASE(test_optimised_matches_reference) {
    double worst = 0.0;
    for (const State& state : samplePositions()) {
        CellProbabilities expected;
        CellProbabilities actual;
        const double reference = probabilityScoreReference(state.board(), 0.8, &expected);
        const double optimised =
            probabilityScoreFromCross(state.board(), state.crossMaxPtr(), 0.8, &actual);
        worst = std::max(worst, std::fabs(reference - optimised));
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            worst = std::max(worst, std::fabs(expected.red[static_cast<std::size_t>(cell)] -
                                              actual.red[static_cast<std::size_t>(cell)]));
            worst = std::max(worst, std::fabs(expected.black[static_cast<std::size_t>(cell)] -
                                              actual.black[static_cast<std::size_t>(cell)]));
        }
    }
    CHECK_MSG(worst < kTolerance, "optimised evaluator must agree with the literal reference");
    std::printf("  worst reference/optimised difference: %.3e\n", worst);
}

TEST_CASE(test_cell_probabilities_are_distributions) {
    for (const State& state : samplePositions()) {
        CellProbabilities cells;
        const double score = probabilityScoreFromCross(state.board(), state.crossMaxPtr(), 0.8, &cells);
        CHECK(std::fabs(score) <= 81.0 + 1e-9);
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            const double red = cells.red[static_cast<std::size_t>(cell)];
            const double black = cells.black[static_cast<std::size_t>(cell)];
            CHECK(red >= -1e-7);
            CHECK(black >= -1e-7);
            CHECK(red <= 1.0 + 1e-6);
            CHECK(black <= 1.0 + 1e-6);
            CHECK(red + black <= 1.0 + 1e-6);
        }
        double sum = 0.0;
        for (int cell = 0; cell < nnue::kCells; ++cell)
            sum += cells.red[static_cast<std::size_t>(cell)] - cells.black[static_cast<std::size_t>(cell)];
        CHECK(std::fabs(sum - score) < 1e-6);
    }
}

TEST_CASE(test_q_zero_is_the_real_score) {
    for (const State& state : samplePositions()) {
        const double probability = probabilityScoreFromCross(state.board(), state.crossMaxPtr(), 0.0, nullptr);
        const double reference = probabilityScoreReference(state.board(), 0.0, nullptr);
        CHECK(std::fabs(probability - static_cast<double>(state.board().rawScore())) < 1e-6);
        CHECK(std::fabs(reference - static_cast<double>(state.board().rawScore())) < 1e-6);
    }
}

TEST_CASE(test_no_pieces_left_is_the_real_score) {
    // A Classic game fills all 54 cells, which is the only way both hands can be
    // empty at once.
    std::vector<std::uint16_t> moves = randomMoves(54, 424242u, Ruleset::Classic);
    State state = buildState(moves, Ruleset::Classic);
    REQUIRE(state.board().gameOver());
    REQUIRE(state.board().stones() == 54);
    const double probability = probabilityScoreFromCross(state.board(), state.crossMaxPtr(), 0.8, nullptr);
    CHECK(std::fabs(probability - static_cast<double>(state.board().rawScore())) < 1e-6);
    const double reference = probabilityScoreReference(state.board(), 0.8, nullptr);
    CHECK(std::fabs(reference - static_cast<double>(state.board().rawScore())) < 1e-6);
}

TEST_CASE(test_permanent_territory_is_certain) {
    constexpr int centerCell = 4 * 9 + 4;
    // A red 9 owns its cross once Black has no 9 left: nothing can beat 9, so
    // Black's final influence in that cross stays below 9.  This must be 1, not
    // merely close to it.  (Black *could* still reach the cross with a 9 while
    // one is in hand, which is why this position spends all three first.)
    const std::vector<std::uint16_t> moves = {
        parseMove("e5:9"), parseMove("a1:9"), parseMove("e4:1"),
        parseMove("i9:9"), parseMove("e6:1"), parseMove("h9:9"),
    };
    State state = buildState(moves);
    REQUIRE(state.board().stones() == 6);
    REQUIRE(state.board().remaining(1, 9) == 0);
    CellProbabilities cells;
    probabilityScoreFromCross(state.board(), state.crossMaxPtr(), 0.8, &cells);
    std::uint8_t cross[5];
    const int count = crossCells(centerCell, cross);
    CHECK(count == 5);
    for (int j = 0; j < count; ++j) {
        const int cell = cross[j];
        CHECK(std::fabs(cells.red[static_cast<std::size_t>(cell)] - 1.0) < 1e-6);
        CHECK(std::fabs(cells.black[static_cast<std::size_t>(cell)] - 0.0) < 1e-6);
        CHECK(state.crossMax(1, cell) < 9);
    }

    // A cell where both sides already have a 9 is neutral, not red's.  e6's
    // cross holds a red 9 (e5) and a black 9 (e7); both are already at the
    // maximum, so the cell is permanently neutral.
    const std::vector<std::uint16_t> both = {
        parseMove("e5:9"), parseMove("e7:9"), parseMove("a1:1"),
        parseMove("i9:9"), parseMove("a2:1"), parseMove("h9:9"),
    };
    State neutral = buildState(both);
    constexpr int neutralCell = 5 * 9 + 4;
    CHECK(neutral.crossMax(0, neutralCell) == 9);
    CHECK(neutral.crossMax(1, neutralCell) == 9);
    CellProbabilities neutralCells;
    probabilityScoreFromCross(neutral.board(), neutral.crossMaxPtr(), 0.8, &neutralCells);
    CHECK(std::fabs(neutralCells.red[static_cast<std::size_t>(neutralCell)] - 0.0) < 1e-6);
    CHECK(std::fabs(neutralCells.black[static_cast<std::size_t>(neutralCell)] - 0.0) < 1e-6);
}

TEST_CASE(test_colour_swap_negates) {
    int checked = 0;
    for (const State& state : samplePositions()) {
        const PositionView view = viewOf(state);
        PositionView swapped = view;
        for (int cell = 0; cell < nnue::kCells; ++cell)
            swapped.stones[static_cast<std::size_t>(cell)] =
                static_cast<std::int8_t>(-view.stones[static_cast<std::size_t>(cell)]);
        for (int n = 1; n <= 9; ++n) {
            swapped.remaining[0][static_cast<std::size_t>(n)] = view.remaining[1][static_cast<std::size_t>(n)];
            swapped.remaining[1][static_cast<std::size_t>(n)] = view.remaining[0][static_cast<std::size_t>(n)];
        }
        const double original = probabilityScoreView(view, 0.8, nullptr);
        const double opposite = probabilityScoreView(swapped, 0.8, nullptr);
        CHECK(std::fabs(original + opposite) < 1e-9);
        CHECK(rawScoreFromStones(view.stones.data()) + rawScoreFromStones(swapped.stones.data()) == 0);
        CHECK(std::fabs(handBalanceFromCounts(reinterpret_cast<const std::uint8_t(*)[10]>(view.remaining.data())) +
                        handBalanceFromCounts(reinterpret_cast<const std::uint8_t(*)[10]>(swapped.remaining.data()))) < 1e-12);
        const double a = 1.0;
        const double totalOriginal = original + 0.55 * handBalanceFromCounts(reinterpret_cast<const std::uint8_t(*)[10]>(view.remaining.data())) + a;
        const double totalSwapped = opposite + 0.55 * handBalanceFromCounts(reinterpret_cast<const std::uint8_t(*)[10]>(swapped.remaining.data())) + a;
        CHECK(std::fabs(totalOriginal + totalSwapped - 2.0 * a) < 1e-9);
        ++checked;
    }
    CHECK(checked > 0);
}

TEST_CASE(test_board_isometries_preserve_the_value) {
    // Replaying a symmetry of every move produces the transformed position and
    // legality is preserved, so every value must be identical.
    int checked = 0;
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        const std::vector<std::uint16_t> moves = randomMoves(30, seed * 104729u);
        State original = buildState(moves);
        EvalParams params;
        const ProbEval referenceValue = original.evaluateRed(params);
        for (int symmetry = 1; symmetry < 8; ++symmetry) {
            std::vector<std::uint16_t> transformed;
            transformed.reserve(moves.size());
            for (std::uint16_t move : moves) {
                if (move == nnue::kMovePass) {
                    transformed.push_back(move);
                    continue;
                }
                const int cell = nnue::moveCell(move);
                const int mapped = kSymmetryCell[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)];
                transformed.push_back(nnue::makeMove(mapped, nnue::moveNumber(move)));
            }
            State other = buildState(transformed);
            CHECK(other.board().stones() == original.board().stones());
            const ProbEval value = other.evaluateRed(params);
            CHECK(std::fabs(value.probability - referenceValue.probability) < 1e-9);
            CHECK(std::fabs(value.total - referenceValue.total) < 1e-9);
            CHECK(other.symmetryMask() == computeSymmetryMask(other.board()));
            ++checked;
        }
    }
    CHECK(checked > 0);
}

TEST_CASE(test_incremental_caches_and_undo) {
    // Play a random game and, after every move and after undoing it, compare the
    // incremental cross maxima and symmetry mask with a from-scratch count.
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        const std::vector<std::uint16_t> moves = randomMoves(40, seed * 65537u);
        State state;
        state.reset(Ruleset::NoPass);
        std::vector<std::uint16_t> played;
        for (std::uint16_t move : moves) {
            REQUIRE(state.play(move));
            played.push_back(move);
            std::uint8_t expected[2][nnue::kCells] = {};
            computeCrossMax(state.board(), expected);
            for (int s = 0; s < 2; ++s)
                for (int cell = 0; cell < nnue::kCells; ++cell)
                    CHECK(state.crossMax(s, cell) == expected[s][cell]);
            CHECK(state.symmetryMask() == computeSymmetryMask(state.board()));
        }
        while (!played.empty()) {
            state.undo();
            played.pop_back();
            std::uint8_t expected[2][nnue::kCells] = {};
            computeCrossMax(state.board(), expected);
            for (int s = 0; s < 2; ++s)
                for (int cell = 0; cell < nnue::kCells; ++cell)
                    CHECK(state.crossMax(s, cell) == expected[s][cell]);
            CHECK(state.symmetryMask() == computeSymmetryMask(state.board()));
        }
        CHECK(state.board().stones() == 0);
        CHECK(state.symmetryMask() == 0xFF);
    }
}

TEST_CASE(test_raw_score_after_matches_a_played_move) {
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        State state = randomState(24, seed * 31337u);
        std::uint16_t moves[nnue::kMaxMoves + 2];
        const int count = state.board().searchMoves(moves);
        for (int i = 0; i < count; ++i) {
            const int before = state.rawScore();
            const int predicted = state.rawScoreAfter(moves[i]);
            REQUIRE(state.play(moves[i]));
            CHECK(state.rawScore() == predicted);
            state.undo();
            CHECK(state.rawScore() == before);
        }
    }
}

TEST_CASE(test_incremental_eval_bits_and_legal_histogram) {
    for (const State& state : samplePositions()) {
        // Board's empty-cell histogram must agree with the from-scratch legal
        // count table that the probability reference uses.
        int legal[2][10] = {};
        computeLegalCounts(state.board(), legal);
        for (int s = 0; s < 2; ++s) {
            int running = 0;
            for (int n = 1; n <= 9; ++n) {
                running += state.board().emptyReachCount(s, n - 1);
                CHECK(running == legal[s][n]);
            }
        }

        // The incremental masks are a cache of the board and cross maxima.  A
        // mismatch here would make State::evaluate differ from the public
        // evaluator, so compare both the masks and the resulting value.
        EvalBits expected;
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            const int stone = state.board().stoneAt(cell);
            if (stone == 0) {
                expected.empty.set(cell);
            } else {
                expected.stones[stone > 0 ? 0 : 1][stone > 0 ? stone : -stone].set(cell);
            }
        }
        for (int side = 0; side < 2; ++side) {
            for (int cell = 0; cell < nnue::kCells; ++cell) {
                const int maximum = state.crossMax(side, cell);
                for (int threshold = 1; threshold <= maximum; ++threshold)
                    expected.coverage[side][threshold].set(cell);
            }
        }
        const EvalBits& actual = state.evalBits();
        CHECK(actual.empty.lo == expected.empty.lo && actual.empty.hi == expected.empty.hi);
        for (int side = 0; side < 2; ++side) {
            for (int n = 1; n <= 9; ++n) {
                CHECK(actual.stones[side][n].lo == expected.stones[side][n].lo);
                CHECK(actual.stones[side][n].hi == expected.stones[side][n].hi);
                CHECK(actual.coverage[side][n].lo == expected.coverage[side][n].lo);
                CHECK(actual.coverage[side][n].hi == expected.coverage[side][n].hi);
            }
        }
        EvalParams params;
        params.gamma = 6.0;
        const ProbEval cached = state.evaluateRed(params);
        const ProbEval fresh = evaluateRed(state.board(), params);
        CHECK(std::fabs(cached.total - fresh.total) < 1e-12);
        CHECK(std::fabs(cached.probability - fresh.probability) < 1e-12);
        CHECK(std::fabs(cached.synergy - fresh.synergy) < 1e-12);
    }
}
