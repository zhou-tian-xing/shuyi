// V4's strict high/low formation term, checked against section 12 of the
// task: the empty-board corner skeleton, realized/redundant/counterfactual
// gates, resource limits, and the basic invariants.
#include "harness.h"
#include "util.h"

#include "shuyi_prob/eval.h"
#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;
using namespace shuyi_prob_test;

namespace {

EvalParams v4Params() {
    EvalParams params;
    params.mode = EvalMode::Probability;
    params.gamma = 6.0;
    params.synergyEarlyOnly = false;
    return params;
}

EvalParams v0Params() {
    EvalParams params = v4Params();
    params.gamma = 0.0;
    return params;
}

bool hasOwnHigh(const State& state, int side) {
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int stone = state.board().stoneAt(cell);
        if (side == 0 && stone >= 7) return true;
        if (side == 1 && stone <= -7) return true;
    }
    return false;
}

int maxRemaining(const State& state, int side) {
    for (int n = 9; n >= 1; --n)
        if (state.board().remaining(side, n) > 0) return n;
    return 0;
}

std::vector<State> samples() {
    std::vector<State> positions;
    for (int plies = 4; plies <= 48; plies += 4)
        for (std::uint32_t seed = 1; seed <= 3; ++seed)
            positions.push_back(randomState(plies, seed * 65537u + static_cast<std::uint32_t>(plies)));
    return positions;
}

}  // namespace

TEST_CASE(test_v4_empty_board_shape_values) {
    const EvalParams v4 = v4Params();
    const EvalParams v0 = v0Params();
    struct Case {
        const char* move;
        double v0WithoutA;
        double expectedJ;
    };
    const Case cases[] = {
        {"b2:9", -3.909, 0.75},
        {"e5:9", -3.943, 0.0},
        {"b2:1", -0.069, 0.0},
        {"a1:1", -0.092, 0.0},
    };
    double evaluated[4] = {};
    for (int i = 0; i < 4; ++i) {
        State state = buildState({parseMove(cases[i].move)});
        const ProbEval value = state.evaluateRed(v4);
        const SynergyEval side = evaluateSynergy(state.board(), state.crossMaxPtr());
        const double v0Total = state.evaluateRed(v0).total - v0.aValue;
        evaluated[i] = value.total;
        CHECK_MSG(std::fabs(value.synergy - cases[i].expectedJ) < 1e-12,
                  "J must match the strict definition");
        CHECK(std::fabs(value.synergyTerm - 6.0 * cases[i].expectedJ) < 1e-12);
        CHECK_MSG(std::fabs(v0Total - cases[i].v0WithoutA) < 2e-3,
                  "V0 reference value from the task table");
        if (i == 0) {
            CHECK(std::fabs(side.red.realized - 0.0) < 1e-12);
            CHECK(std::fabs(side.red.potential - 1.0) < 1e-12);
            CHECK(std::fabs(value.total - (value.probability + 0.55 * value.hand +
                                           v4.aValue + 4.5)) < 1e-9);
        } else {
            CHECK(std::fabs(side.red.realized) < 1e-12);
            CHECK(std::fabs(side.red.potential) < 1e-12);
        }
    }
    CHECK_MSG(evaluated[0] > evaluated[2], "b2:9 must outrank b2:1 under V4");
    CHECK_MSG(evaluated[0] > evaluated[1], "the corner skeleton must outrank central e5:9");
}

TEST_CASE(test_realized_corner_synergy) {
    // Red b2:9, Black far away, Red a1:1.  a1's two neighbours are blocked by
    // the 9, so the 1 supplies control that does not exist without it.
    const State state = buildState({
        parseMove("b2:9"), parseMove("e5:1"), parseMove("a1:1"), parseMove("e6:1"),
    });
    REQUIRE(state.board().stones() == 4);
    const SynergyEval synergy = evaluateSynergy(state.board(), state.crossMaxPtr());
    CHECK_MSG(std::fabs(synergy.red.realized - 1.0) < 1e-12, "a1:1 must be a realized synergy");
    CHECK(std::fabs(synergy.red.potential) < 1e-12);
    CHECK(std::fabs(synergy.black.value()) < 1e-12);
    CHECK(std::fabs(synergy.j() - 1.0) < 1e-12);
}

TEST_CASE(test_redundant_control_is_not_counted) {
    // Without the 2 at a2, a1:1 is a realized synergy.  With it, a2 already
    // controls a1 (2 > enemy influence 0), so the 1 is redundant.
    const State base = buildState({
        parseMove("b2:9"), parseMove("e5:1"), parseMove("a1:1"), parseMove("e6:1"),
    });
    const State redundant = buildState({
        parseMove("b2:9"), parseMove("e5:1"), parseMove("a2:2"), parseMove("e6:1"),
        parseMove("a1:1"),
    });
    REQUIRE(base.board().stones() == 4);
    REQUIRE(redundant.board().stones() == 5);
    const SynergyBreakdown a = strictSynergy(base.board(), 0, base.crossMaxPtr());
    const SynergyBreakdown b = strictSynergy(redundant.board(), 0, redundant.crossMaxPtr());
    CHECK(std::fabs(a.realized - 1.0) < 1e-12);
    CHECK_MSG(std::fabs(b.realized) < 1e-12, "a friendly 2 at a2 already owns a1");
}

TEST_CASE(test_counterfactual_necessity) {
    // b1 and a2 are occupied by healthy low stones.  a1:1 is safe, but not
    // because of the 9: with the 9's blocking removed there is still no empty
    // adjacent cell for Black to use.  The strict term must stay zero.
    const State blocked = buildState({
        parseMove("b2:9"), parseMove("e5:1"), parseMove("b1:2"), parseMove("e6:1"),
        parseMove("a2:2"), parseMove("e7:1"), parseMove("a1:1"),
    });
    REQUIRE(blocked.board().stones() == 7);
    const SynergyBreakdown value = strictSynergy(blocked.board(), 0, blocked.crossMaxPtr());
    CHECK_MSG(std::fabs(value.realized) < 1e-12, "no high-blocking credit when the 9 is not needed");
    CHECK(std::fabs(value.potential) < 1e-12);
}

TEST_CASE(test_counterfactual_at_enemy_max_six) {
    // Black has spent every 7/8/9, so M=6.  With only the red 9 at b2, a1 is
    // protected by the 9 and is a potential anchor.
    const State highOnly = buildState({
        parseMove("b2:9"), parseMove("e5:7"), parseMove("h1:1"), parseMove("e6:7"),
        parseMove("h2:1"), parseMove("e7:7"), parseMove("h3:1"), parseMove("f5:8"),
        parseMove("h4:2"), parseMove("f6:8"), parseMove("h5:2"), parseMove("f7:8"),
        parseMove("h6:2"), parseMove("g5:9"), parseMove("i1:3"), parseMove("g6:9"),
        parseMove("i2:3"), parseMove("g7:9"),
    });
    REQUIRE(highOnly.board().stones() == 18);
    REQUIRE(maxRemaining(highOnly, 1) == 6);
    const SynergyBreakdown positive = strictSynergy(highOnly.board(), 0, highOnly.crossMaxPtr());
    CHECK_MSG(std::fabs(positive.potential - 1.0) < 1e-12,
              "a red 9 alone protects a1 when M=6");

    // Now red 6s at b1 and a2.  They already block Black's 6, so removing the
    // 9's blocking changes nothing; a1 must not be a strict candidate.
    const State ownSix = buildState({
        parseMove("b2:9"), parseMove("e5:7"), parseMove("b1:6"), parseMove("e6:7"),
        parseMove("a2:6"), parseMove("e7:7"), parseMove("h1:1"), parseMove("f5:8"),
        parseMove("h2:1"), parseMove("f6:8"), parseMove("h3:1"), parseMove("f7:8"),
        parseMove("h4:2"), parseMove("g5:9"), parseMove("i5:2"), parseMove("g6:9"),
        parseMove("i6:3"), parseMove("g7:9"),
    });
    REQUIRE(ownSix.board().stones() == 18);
    REQUIRE(maxRemaining(ownSix, 1) == 6);
    const SynergyBreakdown blocked = strictSynergy(ownSix.board(), 0, ownSix.crossMaxPtr());
    CHECK_MSG(std::fabs(blocked.realized) < 1e-12, "own 6s already do the blocking");
    CHECK_MSG(std::fabs(blocked.potential) < 1e-12,
              "the 9 is not necessary once own 6s block both neighbours");
}

TEST_CASE(test_hand_and_position_resource_limits) {
    // One candidate cell (a1) and three 1s in hand: only one pairing, not three.
    const State one = buildState({parseMove("b2:9")});
    const SynergyBreakdown single = strictSynergy(one.board(), 0, one.crossMaxPtr());
    CHECK(std::fabs(single.potential - 1.0) < 1e-12);

    // Two corner skeletons (a1 and i9), but only one 1 left.  The 2s and 3s
    // are exhausted, so the potential cannot exceed the one available piece.
    const State scarce = buildState({
        parseMove("b2:9"), parseMove("a5:1"), parseMove("h8:9"), parseMove("a6:1"),
        parseMove("e5:1"), parseMove("a7:1"), parseMove("e6:1"), parseMove("b5:2"),
        parseMove("d5:2"), parseMove("b6:2"), parseMove("d6:2"), parseMove("b7:2"),
        parseMove("d7:2"), parseMove("c5:3"), parseMove("f5:3"), parseMove("c6:3"),
        parseMove("f6:3"), parseMove("c7:3"), parseMove("f7:3"), parseMove("e3:4"),
    });
    REQUIRE(scarce.board().stones() == 20);
    REQUIRE(scarce.board().remaining(0, 1) == 1);
    REQUIRE(scarce.board().remaining(0, 2) == 0);
    REQUIRE(scarce.board().remaining(0, 3) == 0);
    const SynergyBreakdown tight = strictSynergy(scarce.board(), 0, scarce.crossMaxPtr());
    CHECK_MSG(std::fabs(tight.potential - 1.0) < 1e-12,
              "potential must be capped by the remaining low pieces");
    CHECK(tight.potential <= static_cast<double>(scarce.board().remaining(0, 1) +
                                                 scarce.board().remaining(0, 2) +
                                                 scarce.board().remaining(0, 3)));
}

TEST_CASE(test_v4_root_ordering_keeps_the_corner_skeleton) {
    // At depth 1 with topK=1 the root's ordering is the whole decision.  V4
    // must rank one of the b2/b8/h2/h8 9s over the central e5:9.
    EvalParams params = v4Params();
    SearchLimits limits;
    limits.maxDepth = 1;
    limits.topK = 1;
    limits.useSymmetry = false;
    limits.useTT = false;
    limits.exactPieces = 0;
    limits.order = OrderMode::Static;
    limits.eval = params;
    State state;
    state.reset(Ruleset::NoPass);
    Searcher searcher;
    const SearchResult result = searcher.search(state, limits);
    REQUIRE(result.best != nnue::kMoveNone);
    CHECK(nnue::moveNumber(result.best) == 9);
    const int cell = nnue::moveCell(result.best);
    const bool cornerSkeleton = cell == 1 * 9 + 1 || cell == 1 * 9 + 7 ||
                                cell == 7 * 9 + 1 || cell == 7 * 9 + 7;
    CHECK_MSG(cornerSkeleton, "V4 root order should prefer a corner 9 skeleton");
    CHECK_MSG(result.best != nnue::makeMove(4 * 9 + 4, 9), "central e5:9 must not win");
}

TEST_CASE(test_v4e_taper) {
    EvalParams params = v4Params();
    params.synergyEarlyOnly = true;
    CHECK(std::fabs(synergyWeight(params, 0) - 6.0) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 14) - 6.0) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 16) - 4.5) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 18) - 3.0) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 20) - 1.5) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 22) - 0.0) < 1e-12);
    CHECK(std::fabs(synergyWeight(params, 40) - 0.0) < 1e-12);
    params.synergyEarlyOnly = false;
    CHECK(std::fabs(synergyWeight(params, 40) - 6.0) < 1e-12);
}

TEST_CASE(test_gamma_zero_is_v0_and_synergy_is_additive) {
    for (const State& state : samples()) {
        const EvalParams v0 = v0Params();
        const EvalParams v4 = v4Params();
        const ProbEval a = state.evaluateRed(v0);
        const ProbEval b = state.evaluateRed(v4);
        const SynergyEval j = evaluateSynergy(state.board(), state.crossMaxPtr());
        CHECK(std::fabs(a.total - (a.probability + 0.55 * a.hand + v0.aValue)) < 1e-9);
        CHECK(std::fabs(a.synergyTerm) < 1e-12);
        CHECK(std::fabs(b.synergy - j.j()) < 1e-12);
        CHECK(std::fabs((b.total - a.total) - 6.0 * j.j()) < 1e-9);
    }
}

TEST_CASE(test_no_high_or_small_enemy_means_zero) {
    int noHigh = 0;
    int smallEnemy = 0;
    for (const State& state : samples()) {
        const SynergyEval value = evaluateSynergy(state.board(), state.crossMaxPtr());
        if (!hasOwnHigh(state, 0)) {
            CHECK(std::fabs(value.red.value()) < 1e-12);
            ++noHigh;
        }
        if (!hasOwnHigh(state, 1)) CHECK(std::fabs(value.black.value()) < 1e-12);
        if (maxRemaining(state, 1) <= 1) {
            CHECK(std::fabs(value.red.value()) < 1e-12);
            ++smallEnemy;
        }
        if (maxRemaining(state, 0) <= 1) CHECK(std::fabs(value.black.value()) < 1e-12);
    }
    // The sample must actually exercise both early exits.
    CHECK_MSG(noHigh > 0, "the sample should contain a side with no 7..9");
    CHECK_MSG(smallEnemy > 0, "the sample should contain a side whose enemy max is <= 1");
}

TEST_CASE(test_terminal_ignores_synergy) {
    const EvalParams params = v4Params();
    int terminals = 0;
    for (std::uint32_t seed = 1; seed <= 40 && terminals < 8; ++seed) {
        State state = randomState(200, seed * 2654435761u);
        if (!state.board().gameOver()) continue;
        ++terminals;
        const ProbEval value = state.evaluateRed(params);
        CHECK(std::fabs(value.total -
                        (static_cast<double>(state.board().rawScore()) + params.aValue)) < 1e-12);
        CHECK(std::fabs(value.synergyTerm) < 1e-12);
        const SynergyEval synergy = evaluateSynergy(state.board());
        CHECK(std::fabs(synergy.j()) < 1e-12);
    }
    CHECK_MSG(terminals > 0, "random games should reach terminal positions");
}

TEST_CASE(test_synergy_is_symmetric) {
    int checked = 0;
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        const std::vector<std::uint16_t> moves = randomMoves(30, seed * 104729u);
        State original = buildState(moves);
        const SynergyEval reference = evaluateSynergy(original.board(), original.crossMaxPtr());
        for (int symmetry = 1; symmetry < 8; ++symmetry) {
            std::vector<std::uint16_t> transformed;
            transformed.reserve(moves.size());
            for (std::uint16_t move : moves) {
                const int cell = nnue::moveCell(move);
                const int mapped = kSymmetryCell[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)];
                transformed.push_back(nnue::makeMove(mapped, nnue::moveNumber(move)));
            }
            State other = buildState(transformed);
            const SynergyEval value = evaluateSynergy(other.board(), other.crossMaxPtr());
            CHECK(std::fabs(value.red.realized - reference.red.realized) < 1e-12);
            CHECK(std::fabs(value.red.potential - reference.red.potential) < 1e-12);
            CHECK(std::fabs(value.black.realized - reference.black.realized) < 1e-12);
            CHECK(std::fabs(value.black.potential - reference.black.potential) < 1e-12);
            ++checked;
        }
    }
    CHECK(checked > 0);
}

TEST_CASE(test_colour_swap_negates_synergy) {
    int checked = 0;
    for (const State& state : samples()) {
        const PositionView view = viewOf(state);
        PositionView swapped = view;
        for (int cell = 0; cell < nnue::kCells; ++cell)
            swapped.stones[static_cast<std::size_t>(cell)] =
                static_cast<std::int8_t>(-view.stones[static_cast<std::size_t>(cell)]);
        for (int n = 1; n <= 9; ++n) {
            swapped.remaining[0][static_cast<std::size_t>(n)] = view.remaining[1][static_cast<std::size_t>(n)];
            swapped.remaining[1][static_cast<std::size_t>(n)] = view.remaining[0][static_cast<std::size_t>(n)];
        }
        const SynergyEval original = evaluateSynergyView(view);
        const SynergyEval opposite = evaluateSynergyView(swapped);
        CHECK(std::fabs(original.j() + opposite.j()) < 1e-12);
        CHECK(std::fabs(original.red.value() - opposite.black.value()) < 1e-12);
        CHECK(std::fabs(original.black.value() - opposite.red.value()) < 1e-12);
        ++checked;
    }
    CHECK(checked > 0);
}
