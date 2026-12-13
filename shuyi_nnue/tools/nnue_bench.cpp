// Throughput benchmark: nodes per second of the NNUE searcher, and evaluations
// per second of the bare evaluator.
//
//   nnue_bench --model weights.shuyi_nnue --depth 6 --games 12
//   nnue_bench --random-net --depth 5 --nodes 200000
//
// Positions come from random legal playouts (deterministic from --seed), so the
// benchmark needs no data files and measures the same mix of midgame and endgame
// nodes every run.
#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"
#include "shuyi_nnue/search.h"
#include "shuyi_nnue/simd.h"

#include "path_arg.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace shuyi::nnue;

namespace {

std::string argValue(int argc, char** argv, const char* name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

bool flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string modelPath = argValue(argc, argv, "--model", "");
    const std::string rulesetName = argValue(argc, argv, "--ruleset", "nopass");
    const int depth = std::atoi(argValue(argc, argv, "--depth", "6").c_str());
    const long long nodes = std::atoll(argValue(argc, argv, "--nodes", "0").c_str());
    const int games = std::atoi(argValue(argc, argv, "--games", "12").c_str());
    const int ttMb = std::atoi(argValue(argc, argv, "--tt", "64").c_str());
    const double aValue = std::atof(argValue(argc, argv, "--a", "0.5").c_str());
    const unsigned seed = static_cast<unsigned>(std::atoi(argValue(argc, argv, "--seed", "1").c_str()));
    const int evalRuns = std::atoi(argValue(argc, argv, "--evals", "200000").c_str());

    shuyi::Ruleset ruleset = shuyi::Ruleset::NoPass;
    shuyi::parseRuleset(rulesetName, ruleset);

    Net net;
    if (flag(argc, argv, "--random-net") || modelPath.empty()) {
        net.initRandom(0xBEEF1234u);
        std::printf("model      : random (seed 0xBEEF1234) -- throughput only\n");
    } else {
        std::string error;
        if (!tools::loadNet(net, modelPath, error)) {
            std::fprintf(stderr, "cannot load model: %s\n", error.c_str());
            return 1;
        }
        std::printf("model      : %s\n", modelPath.c_str());
    }
    std::printf("simd       : %s\n", simd::backend());
    std::printf("ruleset    : %s   depth: %d   nodes: %lld\n", rulesetName.c_str(), depth, nodes);

    // Positions: one snapshot every four plies of a random game.
    std::mt19937 rng(seed);
    std::vector<Board> positions;
    for (int g = 0; g < games; ++g) {
        Board board;
        board.reset(ruleset);
        for (int ply = 0; ply < 54 && !board.gameOver(); ++ply) {
            if (ply >= 8 && (ply % 4) == 0) positions.push_back(board);
            std::uint16_t moves[kMaxMoves + 2];
            const int n = board.searchMoves(moves);
            if (n == 0) break;
            board.play(moves[rng() % n]);
        }
    }
    if (positions.empty()) {
        std::fprintf(stderr, "no positions\n");
        return 1;
    }

    Searcher searcher;
    searcher.setNet(&net);
    searcher.setHashMb(static_cast<std::size_t>(ttMb));

    SearchLimits limits;
    limits.maxDepth = depth;
    limits.maxNodes = nodes;
    limits.aValue = aValue;

    long long totalNodes = 0;
    long long totalMs = 0;
    int completed = 0;
    int depthSum = 0;
    using Clock = std::chrono::steady_clock;
    for (const Board& position : positions) {
        Board board = position;
        const auto start = Clock::now();
        const SearchResult result = searcher.search(board, limits);
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        totalNodes += result.nodes;
        totalMs += std::max<long long>(1, elapsed / 1000);
        depthSum += result.depth;
        ++completed;
    }

    // Bare evaluator throughput: the incremental features and the value head with
    // no search around them.
    Board board = positions[positions.size() / 2];
    Features features;
    features.reset(board, net.codebook());
    float globals[kGlobals];
    buildGlobals(board, 1, globals);
    const int runs = std::max(1000, evalRuns);
    NetOut out;
    const auto evalStart = Clock::now();
    for (int i = 0; i < runs; ++i) {
        net.valueOnly(features, globals, out);
    }
    const auto evalUs =
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - evalStart).count();
    const double evalsPerSecond = evalUs > 0 ? runs * 1e6 / static_cast<double>(evalUs) : 0.0;

    std::printf("\npositions  : %d\n", completed);
    std::printf("avg depth  : %.2f\n", completed ? static_cast<double>(depthSum) / completed : 0.0);
    std::printf("nodes      : %lld\n", totalNodes);
    std::printf("time       : %.3f s\n", totalMs / 1000.0);
    std::printf("nps        : %.0f k nodes/s\n",
                totalMs > 0 ? totalNodes / static_cast<double>(totalMs) : 0.0);
    std::printf("value head : %.0f evaluations/s (%.0f ns each)\n", evalsPerSecond,
                evalsPerSecond > 0 ? 1e9 / evalsPerSecond : 0.0);
    return 0;
}
