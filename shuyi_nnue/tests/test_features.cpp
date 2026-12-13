// Incremental features must equal a full rebuild, always.
//
// The accumulator is the one piece of state that is not derived on demand: it is
// updated by subtracting the old codebook row and adding the new one as stones
// are played and undone.  An error there does not crash -- it biases the
// evaluation in a way that depends on move order -- so this test checks the
// invariant after every single move, after every undo, and against a board that
// has been walked far away and back.
#include "harness.h"

#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"

#include <random>
#include <string>
#include <vector>

using namespace shuyi::nnue;

namespace {

Net makeTestNet() {
    Net net;
    net.initRandom(0xC0FFEEu);
    return net;
}

}  // namespace

TEST_CASE(featuresRebuildAfterEveryMove) {
    const Net net = makeTestNet();
    Features features;
    std::mt19937 rng(4242u);
    for (int game = 0; game < 8; ++game) {
        Board board;
        board.reset(game % 2 ? shuyi::Ruleset::NoPass : shuyi::Ruleset::Classic);
        features.reset(board, net.codebook());
        std::string error;
        CHECK_MSG(features.matchesRebuild(board, &error), error.c_str());
        std::vector<std::uint16_t> played;
        for (int ply = 0; ply < 54; ++ply) {
            if (board.gameOver()) break;
            std::uint16_t moves[kMaxMoves + 2];
            const int n = board.searchMoves(moves);
            if (n == 0) break;
            const std::uint16_t move = moves[rng() % n];
            CHECK(board.play(move));
            if (move != kMovePass) features.refresh(board, moveCell(move));
            CHECK_MSG(features.matchesRebuild(board, &error), error.c_str());
            played.push_back(move);
        }
        while (!played.empty()) {
            const std::uint16_t move = played.back();
            board.undo();
            if (move != kMovePass) features.refresh(board, moveCell(move));
            CHECK_MSG(features.matchesRebuild(board, &error), error.c_str());
            played.pop_back();
        }
    }
}

TEST_CASE(featuresAreAdditive) {
    // sum() and group() must be exact sums of the per-cell rows: the whole design
    // of the incremental update rests on this being true in integer arithmetic.
    const Net net = makeTestNet();
    Features features;
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    features.reset(board, net.codebook());

    std::mt19937 rng(99u);
    for (int ply = 0; ply < 40; ++ply) {
        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n == 0) break;
        const std::uint16_t move = moves[rng() % n];
        CHECK(board.play(move));
        features.refresh(board, moveCell(move));

        std::int32_t sum[kChannels] = {0};
        std::int32_t group[kGroups][kChannels] = {{0}};
        for (int c = 0; c < kCells; ++c) {
            const std::int16_t* row = features.cell(c);
            for (int k = 0; k < kChannels; ++k) {
                sum[k] += row[k];
                group[pattern::groupOf(c)][k] += row[k];
            }
        }
        for (int k = 0; k < kChannels; ++k) {
            CHECK(features.sum()[k] == sum[k]);
        }
        for (int g = 0; g < kGroups; ++g)
            for (int k = 0; k < kChannels; ++k) CHECK(features.group(g)[k] == group[g][k]);
    }
}
