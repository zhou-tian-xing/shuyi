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
        NodeEval a;
        NodeEval b;
        net.prepare(features, globals, a);
        loaded.prepare(features, globals, b);
        CHECK(a.score == b.score);
        CHECK(a.win == b.win);
        for (int c = 0; c < kCells; ++c) CHECK(a.cell[c] == b.cell[c]);
        for (int k = 0; k < kChannels; ++k) CHECK(a.wNode[k] == b.wNode[k]);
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
        NodeEval node;
        net.prepare(features, globals, node);
        CHECK(std::isfinite(node.score));
        CHECK(node.score > -1000.0f && node.score < 1000.0f);
        CHECK(node.win >= 0.0f && node.win <= 1.0f);
        for (int c = 0; c < kCells; ++c) CHECK(std::isfinite(node.cell[c]));
        for (int c = 0; c < kCells; c += 7) {
            float numbers[9];
            net.numberLogits(features, node, c, numbers);
            for (int n = 0; n < 9; ++n) CHECK(std::isfinite(numbers[n]));
        }
        NetOut leaf;
        net.valueOnly(features, globals, leaf);
        CHECK(std::fabs(leaf.score - node.score) < 1e-5f);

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
    // v4 appends rows, columns and the number ledger after the pooled blocks.
    CHECK(kValueInput == 28 * kChannels + kContest + kGlobals);
    CHECK(kValueInputLegacy == 10 * kChannels + kGlobals);
    CHECK(kRowOffset == 10 * kChannels);
    CHECK(kGlobalsOffset + kGlobals == kValueInput);
}

TEST_CASE(trunkIncrementalMatchesRebuild) {
    // A v5 net keeps the spatial trunk incrementally: a move changes at most
    // five cells' cross patterns, so only the cells whose 3x3 neighbourhood
    // intersects a change are recomputed.  `a` syncs from the previous board;
    // `b` is reset and rebuilt from scratch for every position.  They must
    // agree, including after an undo, and the leaf path must match prepare.
    const int blocks = 2;
    const std::uint64_t seed = 20261215u;
    Net a;
    a.initRandomTrunk(seed, blocks, 2);
    Net b;
    b.initRandomTrunk(seed, blocks, 2);
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    Features features;
    features.reset(board, a.codebook());
    std::mt19937 rng(31u);
    for (int ply = 0; ply < 40; ++ply) {
        float globals[kGlobals];
        buildGlobals(board, 1, globals);
        NodeEval na;
        a.prepare(features, globals, na);

        Features fb;
        fb.reset(board, b.codebook());
        b.resetTrunkState();
        NodeEval nb;
        b.prepare(fb, globals, nb);
        CHECK(std::fabs(na.score - nb.score) < 1e-4f);
        CHECK(std::fabs(na.win - nb.win) < 1e-5f);
        for (int c = 0; c < kCells; ++c) {
            CHECK(std::fabs(na.cell[c] - nb.cell[c]) < 1e-4f);
            float la[9];
            float lb[9];
            a.numberLogits(features, na, c, la);
            b.numberLogits(fb, nb, c, lb);
            for (int n = 0; n < 9; ++n) CHECK(std::fabs(la[n] - lb[n]) < 1e-4f);
        }
        NetOut leaf;
        a.valueOnly(features, globals, leaf);
        CHECK(std::fabs(leaf.score - na.score) < 1e-5f);

        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n == 0) break;
        const std::uint16_t move = moves[rng() % n];
        if (move == kMovePass) continue;
        board.play(move);
        features.refresh(board, moveCell(move));
        a.pushTrunk(features);  // the search's hot path: snapshot + advance
        float childGlobals[kGlobals];
        buildGlobals(board, 1, childGlobals);
        NodeEval child;
        a.prepare(features, childGlobals, child);
        Features fc;
        fc.reset(board, b.codebook());
        b.resetTrunkState();
        NodeEval childRef;
        b.prepare(fc, childGlobals, childRef);
        CHECK(std::fabs(child.score - childRef.score) < 1e-4f);
        for (int c = 0; c < kCells; ++c)
            CHECK(std::fabs(child.cell[c] - childRef.cell[c]) < 1e-4f);
        board.undo();
        features.refresh(board, moveCell(move));
        a.popTrunk(features);  // restore the snapshot; no convolutions on undo
        float backGlobals[kGlobals];
        buildGlobals(board, 1, backGlobals);
        NodeEval back;
        a.prepare(features, backGlobals, back);
        CHECK(std::fabs(back.score - na.score) < 1e-4f);
        for (int c = 0; c < kCells; ++c)
            CHECK(std::fabs(back.cell[c] - na.cell[c]) < 1e-4f);
    }
}

TEST_CASE(trunkValueWidthsRoundTrip) {
    // v5 carries one context width for policy and value; v6 drops the 18 hand
    // globals from the value head and the film while the policy keeps them.
    // Both must round-trip, and the v6 value must not move when only hands do.
    const std::uint64_t seed = 20261216u;
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    float globals[kGlobals];
    buildGlobals(board, 1, globals);
    float changed[kGlobals];
    for (int i = 0; i < kGlobals; ++i) changed[i] = globals[i];
    for (int i = 0; i < kHandGlobals; ++i) changed[i] = 0.5f - changed[i];

    for (int noHands = 0; noHands < 2; ++noHands) {
        Net net;
        net.initRandomTrunk(seed, 2, 2, noHands != 0);
        const std::string path = noHands ? "nnue_test_trunk_v6.bin" : "nnue_test_trunk_v5.bin";
        std::string error;
        REQUIRE(net.save(path, &error));
        Net loaded;
        REQUIRE(loaded.load(path, &error));
        std::remove(path.c_str());

        Features features;
        features.reset(board, net.codebook());
        NodeEval a;
        NodeEval b;
        NodeEval c;
        net.prepare(features, globals, a);
        net.prepare(features, changed, b);
        loaded.prepare(features, globals, c);
        CHECK(std::fabs(a.score - c.score) < 1e-5f);
        CHECK(std::fabs(a.win - c.win) < 1e-6f);
        for (int cell = 0; cell < kCells; ++cell)
            CHECK(std::fabs(a.cell[cell] - c.cell[cell]) < 1e-5f);

        NetOut va;
        NetOut vb;
        net.valueOnly(features, globals, va);
        net.valueOnly(features, changed, vb);
        CHECK(std::fabs(va.score - a.score) < 1e-5f);
        CHECK(std::fabs(va.win - a.win) < 1e-6f);
        if (noHands) {
            // v6 subtracts the hand columns from the full film output, so the
            // value is mathematically hand-invariant but not bit-identical.
            CHECK(std::fabs(va.score - vb.score) < 1e-5f);
            CHECK(std::fabs(va.win - vb.win) < 1e-6f);
            bool policyMoved = false;
            for (int cell = 0; cell < kCells; ++cell)
                if (std::fabs(a.cell[cell] - b.cell[cell]) > 1e-5f) policyMoved = true;
            CHECK(policyMoved);
        }
    }
}

TEST_CASE(trunkV7ValueReadoutsRoundTrip) {
    // v7 adds two independent switches: whether the value uses the global
    // film, and how many content-weighted board averages follow the 376 old
    // value inputs.  All combinations must round-trip and keep the leaf path
    // identical to prepare, including after an incremental play/undo cycle.
    struct Case { int pool; int valueFilm; };
    const Case cases[] = {{0, 0}, {4, 2}, {4, 0}};
    const std::uint64_t seed = 20261223u;
    int caseIndex = 0;
    for (const Case& one : cases) {
        Net net;
        net.initRandomTrunk(seed + static_cast<std::uint64_t>(caseIndex), 1, 2, false,
                            one.pool, one.valueFilm);
        const std::string path = "nnue_test_trunk_v7_" + std::to_string(caseIndex) + ".bin";
        std::string error;
        REQUIRE(net.save(path, &error));
        std::FILE* raw = std::fopen(path.c_str(), "rb");
        REQUIRE(raw != nullptr);
        std::uint32_t version = 0;
        CHECK(std::fseek(raw, 8, SEEK_SET) == 0);
        CHECK(std::fread(&version, 4, 1, raw) == 1);
        std::fclose(raw);
        CHECK(version == 7);
        Net loaded;
        REQUIRE(loaded.load(path, &error));
        std::remove(path.c_str());

        Board board;
        board.reset(shuyi::Ruleset::NoPass);
        std::mt19937 rng(71u + static_cast<unsigned>(caseIndex));
        for (int i = 0; i < 12; ++i) {
            std::uint16_t moves[kMaxMoves + 2];
            const int n = board.searchMoves(moves);
            if (n == 0) break;
            board.play(moves[rng() % n]);
        }
        Features features;
        features.reset(board, net.codebook());
        float globals[kGlobals];
        buildGlobals(board, 1, globals);
        NodeEval a;
        NodeEval b;
        net.prepare(features, globals, a);
        loaded.prepare(features, globals, b);
        CHECK(std::fabs(a.score - b.score) < 1e-5f);
        CHECK(std::fabs(a.win - b.win) < 1e-5f);
        for (int c = 0; c < kCells; ++c) CHECK(std::fabs(a.cell[c] - b.cell[c]) < 1e-5f);
        NetOut va;
        NetOut vb;
        net.valueOnly(features, globals, va);
        loaded.valueOnly(features, globals, vb);
        CHECK(std::fabs(va.score - a.score) < 1e-5f);
        CHECK(std::fabs(vb.score - a.score) < 1e-5f);
        CHECK(std::fabs(va.win - a.win) < 1e-5f);

        // Incremental play then undo: the new pooled readout has no cache of
        // its own and must follow the restored vfeat_ rows exactly.
        std::uint16_t moves[kMaxMoves + 2];
        const int n = board.searchMoves(moves);
        if (n > 0) {
            const std::uint16_t move = moves[rng() % n];
            if (move != kMovePass) {
                board.play(move);
                features.refresh(board, moveCell(move));
                net.pushTrunk(features);
                float childGlobals[kGlobals];
                buildGlobals(board, 1, childGlobals);
                NodeEval child;
                net.prepare(features, childGlobals, child);
                Features fresh;
                fresh.reset(board, loaded.codebook());
                loaded.resetTrunkState();
                NodeEval childRef;
                loaded.prepare(fresh, childGlobals, childRef);
                CHECK(std::fabs(child.score - childRef.score) < 1e-4f);
                CHECK(std::fabs(child.win - childRef.win) < 1e-5f);
                board.undo();
                features.refresh(board, moveCell(move));
                net.popTrunk(features);
                NodeEval back;
                net.prepare(features, globals, back);
                CHECK(std::fabs(back.score - a.score) < 1e-4f);
                CHECK(std::fabs(back.win - a.win) < 1e-5f);
            }
        }
        ++caseIndex;
    }
}
