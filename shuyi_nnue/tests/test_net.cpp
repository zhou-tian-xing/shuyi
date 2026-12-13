// Model file and forward pass.
//
// Two things are checked here: the on-disk format round-trips bit for bit, and
// the forward pass is deterministic and finite for arbitrary positions.  The
// cross-language check (Python writes a model, C++ reads it) lives in
// python/tests/test_parity.py and runs as a separate CTest.
#include "harness.h"

#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using namespace shuyi::nnue;

TEST_CASE(netSaveLoadRoundTrip) {
    Net net;
    net.initRandom(1234567u);
    const std::string path = "nnue_test_model.bin";
    std::string error;
    REQUIRE(net.save(path, &error));
    Net loaded;
    REQUIRE(loaded.load(path, &error));
    CHECK(loaded.codebookEntries() == static_cast<std::size_t>(pattern::kCodebookSize));

    // Evaluate a handful of positions through both nets: identical weights must
    // produce identical numbers.
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    Features features;
    features.reset(board, net.codebook());
    std::mt19937 rng(5u);
    for (int ply = 0; ply < 12; ++ply) {
        float globals[kGlobals];
        buildGlobals(board, 1, globals);
        NetOut a;
        NetOut b;
        net.value(features, globals, a);
        loaded.value(features, globals, b);
        CHECK(a.score == b.score);
        CHECK(a.win == b.win);
        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n == 0) break;
        const std::uint16_t move = moves[rng() % n];
        board.play(move);
        if (move != kMovePass) features.refresh(board, moveCell(move));
    }
    std::remove(path.c_str());
}

TEST_CASE(netRejectsForeignFile) {
    const std::string path = "nnue_test_bad.bin";
    std::FILE* file = std::fopen(path.c_str(), "wb");
    REQUIRE(file != nullptr);
    const char junk[64] = {'N', 'O', 'T', 'A', 'M', 'O', 'D', 'E', 'L'};
    std::fwrite(junk, 1, sizeof(junk), file);
    std::fclose(file);
    Net net;
    std::string error;
    CHECK(!net.load(path, &error));
    CHECK(!error.empty());
    std::remove(path.c_str());
}

TEST_CASE(netForwardIsFinite) {
    Net net;
    net.initRandom(99u);
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    Features features;
    features.reset(board, net.codebook());
    std::mt19937 rng(17u);
    for (int ply = 0; ply < 50; ++ply) {
        float globals[kGlobals];
        buildGlobals(board, 1, globals);
        NetOut out;
        net.value(features, globals, out);
        CHECK(std::isfinite(out.score));
        CHECK(out.score > -1000.0f && out.score < 1000.0f);
        CHECK(out.win >= 0.0f && out.win <= 1.0f);

        float cell[kCells];
        net.cellLogits(features, cell);
        for (int c = 0; c < kCells; ++c) CHECK(std::isfinite(cell[c]));
        float numbers[9];
        net.numberLogits(features, globals, 0, numbers);
        for (int n = 0; n < 9; ++n) CHECK(std::isfinite(numbers[n]));

        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n == 0) break;
        const std::uint16_t move = moves[rng() % n];
        board.play(move);
        if (move != kMovePass) features.refresh(board, moveCell(move));
    }
}

TEST_CASE(netFeatureScaleMatchesFormat) {
    // The codebook stores int16 values in units of 1/32; the loader and the
    // exporter must agree on that, so the constant is checked against the file.
    CHECK(kFeatureScale == 32.0f);
    CHECK(kValueInput == 10 * kChannels + kGlobals);
}
