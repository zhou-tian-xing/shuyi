// One-shot best-move tool.
//
//   nnue_move --model w.bin --moves "e5-5 d4-3" --depth 8
//   nnue_move --model w.bin --moves "e5-5" --nodes 50000 --pv
//   nnue_move --model w.bin --moves "" --eval
//
// Coordinates are the game's own: files a..i left to right, ranks 1..9 bottom
// to top, and `e5-7` means "place a 7 on e5".  It is the same notation
// core::squareName uses, so a move list can be copied out of a record.
#include "shuyi_nnue/board.h"
#include "shuyi_nnue/features.h"
#include "shuyi_nnue/net.h"
#include "shuyi_nnue/search.h"
#include "shuyi_nnue/simd.h"

#include "path_arg.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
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

std::string cellName(int cell) {
    std::string s;
    s.push_back(static_cast<char>('a' + cell % 9));
    s.push_back(static_cast<char>('1' + cell / 9));
    return s;
}

std::string moveName(std::uint16_t move) {
    if (move == kMovePass) return "pass";
    if (move == kMoveNone) return "none";
    return cellName(moveCell(move)) + "-" + std::to_string(moveNumber(move));
}

bool parseMove(const std::string& token, std::uint16_t& out) {
    if (token == "pass") {
        out = kMovePass;
        return true;
    }
    if (token.size() != 4) return false;
    const char file = static_cast<char>(std::tolower(static_cast<unsigned char>(token[0])));
    const char rank = token[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9' || token[2] != '-') return false;
    const int number = token[3] - '0';
    if (number < 1 || number > 9) return false;
    out = makeMove(cellOf(file - 'a', rank - '1'), number);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string modelPath = argValue(argc, argv, "--model", "");
    const std::string movesText = argValue(argc, argv, "--moves", "");
    const std::string rulesetName = argValue(argc, argv, "--ruleset", "nopass");
    const int depth = std::atoi(argValue(argc, argv, "--depth", "8").c_str());
    const long long nodes = std::atoll(argValue(argc, argv, "--nodes", "0").c_str());
    const int timeMs = std::atoi(argValue(argc, argv, "--time", "0").c_str());
    const int ttMb = std::atoi(argValue(argc, argv, "--tt", "64").c_str());
    const int rootCells = std::atoi(argValue(argc, argv, "--root-cells", "40").c_str());
    const int cellsMax = std::atoi(argValue(argc, argv, "--cells-max", "40").c_str());
    const int movesMax = std::atoi(argValue(argc, argv, "--moves-max", "96").c_str());
    const double aValue = std::atof(argValue(argc, argv, "--a", "0.5").c_str());
    const int objective = argValue(argc, argv, "--objective", "score") == "win" ? 1 : 0;

    shuyi::Ruleset ruleset = shuyi::Ruleset::NoPass;
    shuyi::parseRuleset(rulesetName, ruleset);

    Net net;
    if (flag(argc, argv, "--random-net") || modelPath.empty()) {
        net.initRandom(0xBEEF1234u);
    } else {
        std::string error;
        if (!tools::loadNet(net, modelPath, error)) {
            std::fprintf(stderr, "cannot load model: %s\n", error.c_str());
            return 1;
        }
    }

    Board board;
    board.reset(ruleset);
    std::istringstream stream(movesText);
    std::string token;
    while (stream >> token) {
        std::uint16_t move = kMoveNone;
        if (!parseMove(token, move)) {
            std::fprintf(stderr, "bad move token: %s\n", token.c_str());
            return 1;
        }
        if (!board.play(move)) {
            std::fprintf(stderr, "illegal move: %s\n", token.c_str());
            return 1;
        }
    }

    if (flag(argc, argv, "--dump")) {
        // Everything the Python parity test needs to reproduce this evaluation:
        // the pattern index and feature sum per cell, the pooled value input and
        // the head outputs.  Printed one field per line with a fixed word order.
        Features features;
        features.reset(board, net.codebook());
        float globals[kGlobals];
        buildGlobals(board, 1, globals);
        NodeEval node;
        net.prepare(features, globals, node);
        const float* cell = node.cell;
        NetOut out;
        out.score = node.score;
        out.win = node.win;
        std::printf("score %.9g\n", out.score);
        std::printf("win %.9g\n", out.win);
        std::printf("globals");
        for (int k = 0; k < kGlobals; ++k) std::printf(" %.9g", globals[k]);
        std::printf("\ncontest");
        for (int s = 0; s < 2; ++s) {
            for (int n = 1; n <= 9; ++n) {
                // Same rule as Net::buildContext: cells reachable by this number,
                // zero when the side has no copy of it left.
                const int remaining = static_cast<int>(globals[s * 9 + n - 1] * 3.0f + 0.5f);
                int cells = 0;
                if (remaining > 0)
                    for (int m = 0; m < n; ++m) cells += features.bucket(s, m);
                std::printf(" %.9g", static_cast<float>(cells) * (1.0f / 81.0f));
            }
        }
        std::printf("\nidx");
        for (int c = 0; c < kCells; ++c) std::printf(" %d", static_cast<int>(features.pattern(c)));
        std::printf("\nsum");
        for (int k = 0; k < kChannels; ++k) std::printf(" %d", features.sum()[k]);
        std::printf("\ngroups");
        for (int g = 0; g < kGroups; ++g)
            for (int k = 0; k < kChannels; ++k) std::printf(" %d", features.group(g)[k]);
        std::printf("\ncell");
        for (int c = 0; c < kCells; ++c) std::printf(" %.9g", cell[c]);
        std::printf("\nnum");
        for (int c = 0; c < kCells; ++c) {
            float numbers[9];
            net.numberLogits(features, node, c, numbers);
            for (int n = 0; n < 9; ++n) std::printf(" %.9g", numbers[n]);
        }
        std::printf("\n");
        return 0;
    }

    Searcher searcher;
    searcher.setNet(&net);
    searcher.setHashMb(static_cast<std::size_t>(ttMb));

    if (flag(argc, argv, "--eval")) {
        const int score = searcher.evaluatePosition(board);
        std::printf("score2 %d  score %.1f  P %d\n", score, score * 0.5, board.rawScore());
        return 0;
    }

    SearchLimits limits;
    limits.maxDepth = depth;
    limits.maxNodes = nodes;
    limits.maxTimeMs = timeMs;
    limits.aValue = aValue;
    limits.rootCells = rootCells;
    limits.cellsMax = cellsMax;
    limits.movesMax = movesMax;
    limits.objective = objective;
    applyLimitOverrides(limits);
    const SearchResult result = searcher.search(board, limits);
    // With the win objective `score2` is a probability in half-point clothing, so
    // report the root's own heads there -- points and win probability both.
    const double points = result.objective == 0 ? result.score2 * 0.5 : result.rootScore;
    if (result.best == kMoveNone) {
        std::printf("best none (terminal, score %.1f)\n", points);
        return 0;
    }
    const double seconds = result.elapsedMs > 0 ? result.elapsedMs / 1000.0 : 1e-6;
    std::printf("best %s  score %.1f  win %.3f  depth %d  nodes %lld  time %d ms  nps %.0f\n",
                moveName(result.best).c_str(), points, result.rootWin, result.depth,
                static_cast<long long>(result.nodes), result.elapsedMs,
                result.nodes / seconds);
    if (flag(argc, argv, "--pv") && !result.pv.empty()) {
        std::printf("pv");
        for (std::uint16_t move : result.pv) std::printf(" %s", moveName(move).c_str());
        std::printf("\n");
    }
    return 0;
}
