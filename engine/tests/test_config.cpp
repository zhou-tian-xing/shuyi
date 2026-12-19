// shuyi.cfg is the only place the search's *objective* is configured, and an
// objective that silently falls back to something else makes every number it
// produces unreproducible.  These tests pin the two properties that matter: a
// good file applies exactly what it says, and a bad one is refused with the line
// number instead of being half-applied.
#include "shuyi/config.h"
#include "shuyi/engine.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using namespace shuyi;

namespace {

int failures = 0;

void checkImpl(bool condition, const char* expression, int line) {
    if (!condition) {
        std::cerr << "FAILED line " << line << ": " << expression << "\n";
        ++failures;
    }
}

#define CHECK(expression) checkImpl((expression), #expression, __LINE__)

// Written next to the test binary rather than in %TEMP%: the point is to test
// the parser, and a temp-directory lookup is one more thing that can fail.
std::string writeTemp(const std::string& name, const std::string& text) {
    const std::string path = name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    out.close();
    return path;
}

void testDefaultsAreTheKataShape() {
    // Out of the box the search must not be win-loss only: that is the setting
    // this whole file exists to make explicit.
    EngineOptions options;
    CHECK(options.searchUtility == EngineOptions::SearchUtility::Mixed);
    CHECK(options.winLossUtilityFactor > 0.0);
    CHECK(options.scoreUtilityFactor > 0.0);
    CHECK(options.scoreUtilityScale > 0.0);
    CHECK(options.uncertaintyWeight);
    // The blocking adaptive prover is opt-in now; the default endgame solver is
    // the progressive one.  Enabling these passes stopped the info stream for
    // over a second on a carried root with 8 stones left.
    CHECK(options.proofTopMoves == 0);
}

void testFileAppliesEveryKey() {
    const std::string path = writeTemp("shuyi_cfg_good.cfg",
        "# expert settings\n"
        "\n"
        "search.utility      = score      # the numerith_onnx route\n"
        "utility.winloss     = 0.75\n"
        "utility.score       = 0.5\n"
        "utility.score_scale = 4.5\n"
        "search.cpuct        = 2.25\n"
        "search.score_cpuct  = 0.3\n"
        "search.uncertainty_weight = false\n"
        "search.visits       = 1024\n"
        "search.root_children = 96\n"
        "search.prior_blend  = 0.65\n"
        "noise.dirichlet     = 0.25\n"
        "noise.weight        = 0.2\n"
        "score.scale         = 12\n"
        "endgame.exact_plies = 5\n"
        "endgame.time_ms = 1500\n"
        "endgame.nodes = 2500000\n"
        "endgame.after_plies = 7\n");   // retired, still accepted
    EngineOptions options;
    std::string error;
    CHECK(loadEngineConfig(path, options, &error));
    CHECK(error.empty());
    CHECK(options.searchUtility == EngineOptions::SearchUtility::Score);
    CHECK(std::abs(options.winLossUtilityFactor - 0.75) < 1e-9);
    CHECK(std::abs(options.scoreUtilityFactor - 0.5) < 1e-9);
    CHECK(std::abs(options.scoreUtilityScale - 4.5) < 1e-9);
    CHECK(std::abs(options.mctsPuct - 2.25) < 1e-9);
    CHECK(std::abs(options.scorePuct - 0.3) < 1e-9);
    CHECK(!options.uncertaintyWeight);
    CHECK(options.visits == 1024);
    CHECK(options.mctsRootChildren == 96);
    CHECK(std::abs(options.nnPriorBlend - 0.65) < 1e-9);
    CHECK(std::abs(options.rootDirichletAlpha - 0.25) < 1e-9);
    CHECK(std::abs(options.rootNoiseWeight - 0.2) < 1e-9);
    CHECK(std::abs(options.scoreScale - 12.0) < 1e-9);
    CHECK(options.exactEndgamePlies == 5);
    CHECK(options.exactEndgameTimeMs == 1500);
    CHECK(options.exactEndgameNodes == 2500000);
    std::remove(path.c_str());
}

void testLegacyProofIsOptIn() {
    const std::string path = writeTemp("shuyi_cfg_legacy_proof.cfg",
        "search.proof_top_moves = 3\n");
    EngineOptions options;
    std::string error;
    CHECK(loadEngineConfig(path, options, &error));
    CHECK(error.empty());
    CHECK(options.proofTopMoves == 3);
    std::remove(path.c_str());
}

void testAnUnknownKeyIsRefusedWithItsLine() {
    const std::string path = writeTemp("shuyi_cfg_typo.cfg",
        "search.utility = mixed\n"
        "utility.scores = 0.5\n");       // typo: score -> scores
    EngineOptions options;
    std::string error;
    CHECK(!loadEngineConfig(path, options, &error));
    CHECK(error.find(":2:") != std::string::npos);
    CHECK(error.find("utility.scores") != std::string::npos);
    std::remove(path.c_str());
}

void testOutOfRangeValuesAreRefused() {
    const std::string path = writeTemp("shuyi_cfg_range.cfg",
        "search.utility = mixed\n"
        "search.prior_blend = 1.5\n");
    EngineOptions options;
    std::string error;
    CHECK(!loadEngineConfig(path, options, &error));
    CHECK(error.find(":2:") != std::string::npos);
    std::remove(path.c_str());

    const std::string bad = writeTemp("shuyi_cfg_mode.cfg",
        "search.utility = winning\n");
    EngineOptions other;
    CHECK(!loadEngineConfig(bad, other, &error));
    CHECK(error.find("winloss, score or mixed") != std::string::npos);
    std::remove(bad.c_str());
}

void testMissingFileIsReportedNotIgnored() {
    EngineOptions options;
    std::string error;
    CHECK(!loadEngineConfig("definitely/not/here/shuyi.cfg", options, &error));
    CHECK(error.find("cannot open") != std::string::npos);
}

void testDescribeUtilityNamesTheShape() {
    EngineOptions options;
    const std::string mixed = describeUtility(options);
    CHECK(mixed.find("mixed") != std::string::npos);
    options.searchUtility = EngineOptions::SearchUtility::Score;
    CHECK(describeUtility(options).find("score") != std::string::npos);
    options.searchUtility = EngineOptions::SearchUtility::WinLoss;
    CHECK(describeUtility(options) == "winloss");
}

} // namespace

// Called from test_position.cpp's main, like the other suites.
int runConfigTests() {
    const int before = failures;
    testDefaultsAreTheKataShape();
    testFileAppliesEveryKey();
    testLegacyProofIsOptIn();
    testAnUnknownKeyIsRefusedWithItsLine();
    testOutOfRangeValuesAreRefused();
    testMissingFileIsReportedNotIgnored();
    testDescribeUtilityNamesTheShape();
    return failures - before;
}
