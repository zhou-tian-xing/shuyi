// Measures the update cadence of the progressive exact-endgame solver.
//
// The engine solves the root in short slices while MCTS keeps publishing, so a
// long analysis can spend seconds on the exact endgame without one blocking
// report.  This tool runs one random NoPass position and prints the largest gap
// between analysis updates, how many updates arrived, and the final nodes.
//
//   shuyi_endgame_progressive [plies=7] [seed=14265] [analysis_ms=6000]
//
#include "shuyi/engine.h"
#include "shuyi/position.h"

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace shuyi;
using Clock = std::chrono::steady_clock;

static Position randomLate(int plies, std::uint64_t seed) {
    Position late;
    late.setRuleset(Ruleset::NoPass);
    while (kTotalMoves - late.stones() > plies && !late.gameOver()) {
        const std::vector<Move> moves = late.searchMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    return late;
}

int main(int argc, char** argv) {
    const int plies = argc > 1 ? std::atoi(argv[1]) : 7;
    const std::uint64_t seed = argc > 2
                                   ? std::strtoull(argv[2], nullptr, 10)
                                   : 4242ULL + 3ULL * 977ULL;
    const int analysisMs = argc > 3 ? std::atoi(argv[3]) : 6000;
    if (plies <= 0 || plies > kTotalMoves || analysisMs <= 0) {
        std::fprintf(stderr,
                     "usage: shuyi_endgame_progressive [plies] [seed] [analysis_ms]\n");
        return 2;
    }
    Position late = randomLate(plies, seed);
    if (late.gameOver() || kTotalMoves - late.stones() != plies) {
        std::printf("seed %llu with %d plies left did not produce a live position\n",
                    static_cast<unsigned long long>(seed), plies);
        return 1;
    }
    EngineOptions options;
    options.seed = 53;
    options.mctsMaxChildren = 24;
    options.aValue = 1.0;
    options.proofTopMoves = 0;
    options.proofEveryVisits = 0;
    options.exactEndgameNodes = 4000000;
    options.exactEndgameTimeMs = 2000;
    auto engine = makeEngine(EngineKind::Mcts, options);

    const auto start = Clock::now();
    auto last = start;
    double maxGap = 0.0;
    int updates = 0;
    SearchRequest request;
    request.visits = 0;
    request.timeLimitMs = analysisMs;
    request.reportIntervalMs = 100;
    request.onUpdate = [&](const Analysis& update) {
        const auto now = Clock::now();
        const double gap = std::chrono::duration<double, std::milli>(now - last).count();
        if (gap > maxGap) maxGap = gap;
        last = now;
        ++updates;
        if (updates <= 3) {
            std::printf("update %d at %.0f ms gap=%.0f nodes=%lld proven=%d visits=%d\n", updates,
                        std::chrono::duration<double, std::milli>(now - start).count(), gap,
                        update.nodes, update.proven ? 1 : 0, update.visits);
        }
    };
    const Analysis final = engine->search(late, request);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::printf("plies=%d seed=%llu final proven=%d visits=%d nodes=%lld elapsed=%.0fms "
                "updates=%d maxGap=%.0fms\n",
                plies, static_cast<unsigned long long>(seed), final.proven ? 1 : 0,
                final.visits, final.nodes, elapsed, updates, maxGap);
    return 0;
}
