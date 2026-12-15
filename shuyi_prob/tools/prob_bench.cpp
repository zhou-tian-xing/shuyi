// prob_bench: measure what this engine actually costs.
//
//   prob_bench --mode eval         evaluator throughput and reference parity
//   prob_bench --mode search       alpha-beta throughput at a fixed depth/time
//   prob_bench --mode both
//
// Everything is deterministic given --seed.  Positions are random legal games,
// not hand-picked ones, because a hand-picked position is where an engine looks
// its best.
#include "shuyi/io.h"
#include "shuyi_prob/eval.h"
#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;

namespace {

struct Options {
    std::string mode = "both";
    int positions = 40;
    int plies = 24;
    int depth = 4;
    int timeMs = 0;
    int topK = 12;
    int synergyOrderPlies = 1;
    long long maxNodes = 0;
    long long maxEvals = 0;
    bool symmetry = true;
    bool tt = true;
    std::string order = "static";
    std::string evalMode = "probability";
    double q = 0.8;
    double lambda = 0.55;
    double a = 1.0;
    double gamma = 6.0;
    bool synergyEarlyOnly = false;
    int reps = 20;
    std::uint32_t seed = 12345;
    bool reference = true;
    int exactPieces = 8;
};

bool parseArgs(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&](const char* fallback) -> std::string {
            return i + 1 < argc ? argv[++i] : fallback;
        };
        if (key == "--mode") options.mode = value("both");
        else if (key == "--positions") options.positions = std::atoi(value("40").c_str());
        else if (key == "--plies") options.plies = std::atoi(value("24").c_str());
        else if (key == "--depth") options.depth = std::atoi(value("4").c_str());
        else if (key == "--time-ms") options.timeMs = std::atoi(value("0").c_str());
        else if (key == "--topk") options.topK = std::atoi(value("12").c_str());
        else if (key == "--order-plies") options.synergyOrderPlies = std::atoi(value("1").c_str());
        else if (key == "--max-nodes") options.maxNodes = std::atoll(value("0").c_str());
        else if (key == "--max-evals") options.maxEvals = std::atoll(value("0").c_str());
        else if (key == "--symmetry") options.symmetry = std::atoi(value("1").c_str()) != 0;
        else if (key == "--tt") options.tt = std::atoi(value("1").c_str()) != 0;
        else if (key == "--order") options.order = value("static");
        else if (key == "--eval") options.evalMode = value("probability");
        else if (key == "--q") options.q = std::atof(value("0.8").c_str());
        else if (key == "--lambda") options.lambda = std::atof(value("0.55").c_str());
        else if (key == "--a") options.a = std::atof(value("1.0").c_str());
        else if (key == "--gamma") options.gamma = std::atof(value("6.0").c_str());
        else if (key == "--early-only") options.synergyEarlyOnly = std::atoi(value("1").c_str()) != 0;
        else if (key == "--exact-pieces") options.exactPieces = std::atoi(value("8").c_str());
        else if (key == "--reps") options.reps = std::atoi(value("20").c_str());
        else if (key == "--seed") options.seed = static_cast<std::uint32_t>(std::strtoul(value("12345").c_str(), nullptr, 10));
        else if (key == "--no-reference") options.reference = false;
        else if (key == "--help" || key == "-h") {
            std::printf("%s", "prob_bench [--mode eval|search|both|tt] [--positions N] [--plies P]\n"
                              "           [--depth D] [--time-ms T] [--topk K] [--order static|child-eval]\n"
                              "           [--eval static|hand|matched|pure|probability] [--q Q]\n"
                              "           [--lambda L] [--a A] [--gamma G] [--early-only 0|1]\n"
                              "           [--order-plies N] [--exact-pieces N] [--max-nodes N] [--max-evals N]\n"
                              "           [--symmetry 0|1] [--tt 0|1] [--reps N]\n"
                              "           [--seed S] [--no-reference]\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", key.c_str());
            return false;
        }
    }
    return true;
}

void randomPosition(State& state, int plies, std::mt19937& rng) {
    state.reset(Ruleset::NoPass);
    std::uint16_t moves[nnue::kMaxMoves + 2];
    for (int ply = 0; ply < plies; ++ply) {
        const int count = state.board().searchMoves(moves);
        if (count == 0) break;
        const int pick = static_cast<int>(rng() % static_cast<unsigned>(count));
        if (!state.play(moves[pick])) break;
    }
}

bool randomPositionAtPlies(State& state, int plies, std::mt19937& rng) {
    randomPosition(state, plies, rng);
    return state.board().stones() == plies && !state.board().gameOver();
}

struct TtAggregate {
    long long nodes = 0;
    long long evals = 0;
    long long ttHits = 0;
    long long ttStores = 0;
    long long ttMoveTries = 0;
    long long ttMoveCutoffs = 0;
    long long exactNodes = 0;
    long long depthSum = 0;
    long long elapsedUs = 0;
    int positions = 0;
    int aborted = 0;
    int exactSolved = 0;
};

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t at = static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1));
    return values[at];
}

}  // namespace

int main(int argc, char** argv) {
    Utf8Args utf8(argc, argv);
    argv = utf8.pointers();
    Options options;
    if (!parseArgs(argc, argv, options)) return 1;

    EvalParams params;
    if (!parseEvalMode(options.evalMode, params.mode)) {
        std::fprintf(stderr, "unknown eval mode: %s\n", options.evalMode.c_str());
        return 1;
    }
    params.q = options.q;
    params.lambda = options.lambda;
    params.aValue = options.a;
    params.gamma = options.gamma;
    params.synergyEarlyOnly = options.synergyEarlyOnly;

    SearchLimits limits;
    limits.maxDepth = options.depth;
    limits.timeLimitMs = options.timeMs;
    limits.topK = options.topK;
    limits.synergyOrderPlies = options.synergyOrderPlies;
    limits.maxNodes = options.maxNodes;
    limits.maxEvals = options.maxEvals;
    limits.useSymmetry = options.symmetry;
    limits.useTT = options.tt;
    limits.exactPieces = options.exactPieces;
    limits.eval = params;
    if (!parseOrderMode(options.order, limits.order)) {
        std::fprintf(stderr, "unknown order mode: %s\n", options.order.c_str());
        return 1;
    }

    std::mt19937 rng(options.seed);
    std::vector<State> positions;
    positions.reserve(static_cast<std::size_t>(options.positions));
    for (int i = 0; i < options.positions; ++i) {
        State state;
        randomPosition(state, options.plies, rng);
        positions.push_back(state);
    }

    if (options.mode == "eval" || options.mode == "both") {
        CellProbabilities cells;
        // Warm up, then time.
        for (int i = 0; i < 3; ++i)
            for (const State& state : positions) (void)state.evaluate(params);
        double worst = 0.0;
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(options.positions) * static_cast<std::size_t>(options.reps));
        const auto start = std::chrono::steady_clock::now();
        long long calls = 0;
        for (int rep = 0; rep < options.reps; ++rep) {
            for (const State& state : positions) {
                if (rep == 0 && options.reference) {
                    const double expected = probabilityScoreReference(state.board(), params.q, nullptr);
                    const double got = probabilityScoreFromCross(state.board(), state.crossMaxPtr(), params.q, nullptr);
                    worst = std::max(worst, std::fabs(expected - got));
                }
                const auto tick = std::chrono::steady_clock::now();
                const double p = probabilityScoreFromCross(state.board(), state.crossMaxPtr(), params.q, nullptr);
                const auto tock = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(tock - tick).count());
                (void)p;
                ++calls;
            }
        }
        const auto end = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(end - start).count();
        double mean = 0.0;
        for (double sample : samples) mean += sample;
        mean /= static_cast<double>(samples.size());
        std::printf("eval: calls=%lld seconds=%.4f us_per_eval=%.3f evals_per_second=%.0f\n",
                    calls, seconds, seconds * 1e6 / static_cast<double>(calls),
                    static_cast<double>(calls) / seconds);
        std::printf("eval: mean_us=%.3f median_us=%.3f p90_us=%.3f max_us=%.3f reference_max_error=%.3e\n",
                    mean, percentile(samples, 0.5), percentile(samples, 0.9), percentile(samples, 1.0),
                    worst);

        // The full evaluator (hand term and mode switch included), which is what
        // the search actually calls.
        const auto fullStart = std::chrono::steady_clock::now();
        long long fullCalls = 0;
        for (int rep = 0; rep < options.reps; ++rep)
            for (const State& state : positions) {
                (void)state.evaluate(params);
                ++fullCalls;
            }
        const auto fullEnd = std::chrono::steady_clock::now();
        const double fullSeconds = std::chrono::duration<double>(fullEnd - fullStart).count();
        std::printf("eval: full_state_evaluate us_per_call=%.3f per_second=%.0f\n",
                    fullSeconds * 1e6 / static_cast<double>(fullCalls),
                    static_cast<double>(fullCalls) / fullSeconds);
    }

    if (options.mode == "search" || options.mode == "both") {
        Searcher searcher;
        long long nodes = 0;
        long long evals = 0;
        long long cutoffs = 0;
        long long ttHits = 0;
        long long ttStores = 0;
        long long ttMoveTries = 0;
        long long ttMoveCutoffs = 0;
        long long symmetrySkips = 0;
        long long depthSum = 0;
        int searched = 0;
        int aborted = 0;
        const auto start = std::chrono::steady_clock::now();
        for (const State& state : positions) {
            if (state.board().gameOver()) continue;
            const SearchResult result = searcher.search(state, limits);
            nodes += result.stats.nodes;
            evals += result.stats.evals;
            cutoffs += result.stats.cutoffs;
            ttHits += result.stats.ttHits;
            ttStores += result.stats.ttStores;
            ttMoveTries += result.stats.ttMoveTries;
            ttMoveCutoffs += result.stats.ttMoveCutoffs;
            symmetrySkips += result.stats.symmetrySkips;
            depthSum += result.depth;
            ++searched;
            if (result.aborted) ++aborted;
        }
        const auto end = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(end - start).count();
        std::printf("search: positions=%d seconds=%.4f nodes=%lld nodes_per_second=%.0f\n",
                    searched, seconds, nodes,
                    seconds > 0 ? static_cast<double>(nodes) / seconds : 0.0);
        std::printf("search: evals=%lld evals_per_second=%.0f cutoffs=%lld tt_hits=%lld tt_stores=%lld "
                    "symmetry_skips=%lld\n",
                    evals, seconds > 0 ? static_cast<double>(evals) / seconds : 0.0, cutoffs,
                    ttHits, ttStores, symmetrySkips);
        const double hitRate = nodes > 0 ? static_cast<double>(ttHits) / static_cast<double>(nodes) : 0.0;
        std::printf("search: tt_move_tries=%lld tt_move_cutoffs=%lld\\n",
                    ttMoveTries, ttMoveCutoffs);
        std::printf("search: avg_depth=%.2f aborted=%d tt_hit_rate=%.3f topk=%d order=%s\n",
                    searched > 0 ? static_cast<double>(depthSum) / searched : 0.0, aborted, hitRate,
                    limits.topK, orderModeName(limits.order));
    }
    if (options.mode == "tt") {
        struct Phase {
            const char* name;
            int minRemaining;
            int maxRemaining;
        };
        const Phase phases[] = {
            {"opening 54-41", 41, 54},
            {"middle 40-25", 25, 40},
            {"late 24-13", 13, 24},
            {"endgame 12-9", 9, 12},
            {"endgame 8-5", 5, 8},
            {"final 4-1", 1, 4},
        };
        Searcher offSearcher;
        Searcher onSearcher;
        {
            // The first TT search allocates the table.  Pay that once, outside
            // the timed phase comparisons.
            State warm;
            SearchLimits warmLimits = limits;
            warmLimits.useTT = true;
            warmLimits.maxDepth = 1;
            warmLimits.timeLimitMs = 0;
            warmLimits.exactPieces = 0;
            (void)onSearcher.search(warm, warmLimits);
        }
        for (const Phase& phase : phases) {
            std::vector<State> phasePositions;
            phasePositions.reserve(static_cast<std::size_t>(options.positions));
            int attempts = 0;
            const int maxAttempts = std::max(100, options.positions * 200);
            while (static_cast<int>(phasePositions.size()) < options.positions &&
                   attempts < maxAttempts) {
                ++attempts;
                const int remaining = phase.minRemaining +
                    static_cast<int>(rng() % static_cast<unsigned>(phase.maxRemaining - phase.minRemaining + 1));
                const int plies = nnue::kTotalMoves - remaining;
                State state;
                if (!randomPositionAtPlies(state, plies, rng)) continue;
                phasePositions.push_back(state);
            }
            if (phasePositions.empty()) {
                std::printf("tt phase=%s remaining=%d..%d positions=0 attempts=%d\n",
                            phase.name, phase.minRemaining, phase.maxRemaining, attempts);
                continue;
            }

            SearchLimits off = limits;
            off.useTT = false;
            SearchLimits on = limits;
            on.useTT = true;
            TtAggregate offAgg;
            TtAggregate onAgg;
            int sameBest = 0;
            double maxScoreDiff = 0.0;
            for (const State& state : phasePositions) {
                const auto offStart = std::chrono::steady_clock::now();
                const SearchResult offResult = offSearcher.search(state, off);
                const auto offEnd = std::chrono::steady_clock::now();
                const auto onStart = std::chrono::steady_clock::now();
                const SearchResult onResult = onSearcher.search(state, on);
                const auto onEnd = std::chrono::steady_clock::now();

                offAgg.elapsedUs +=
                    std::chrono::duration_cast<std::chrono::microseconds>(offEnd - offStart).count();
                onAgg.elapsedUs +=
                    std::chrono::duration_cast<std::chrono::microseconds>(onEnd - onStart).count();
                offAgg.nodes += offResult.stats.nodes;
                onAgg.nodes += onResult.stats.nodes;
                offAgg.evals += offResult.stats.evals;
                onAgg.evals += onResult.stats.evals;
                onAgg.ttHits += onResult.stats.ttHits;
                onAgg.ttStores += onResult.stats.ttStores;
                onAgg.ttMoveTries += onResult.stats.ttMoveTries;
                onAgg.ttMoveCutoffs += onResult.stats.ttMoveCutoffs;
                offAgg.exactNodes += offResult.stats.exactNodes;
                onAgg.exactNodes += onResult.stats.exactNodes;
                if (offResult.stats.exactSolved) ++offAgg.exactSolved;
                if (onResult.stats.exactSolved) ++onAgg.exactSolved;
                offAgg.depthSum += offResult.depth;
                onAgg.depthSum += onResult.depth;
                ++offAgg.positions;
                ++onAgg.positions;
                if (offResult.aborted) ++offAgg.aborted;
                if (onResult.aborted) ++onAgg.aborted;
                // With a wall-clock limit the two runs may finish at different
                // depths, so their scores and best moves are not expected to be
                // identical.  Only fixed-depth runs are exact comparisons.
                if (options.timeMs == 0) {
                    if (offResult.best == onResult.best) ++sameBest;
                    maxScoreDiff = std::max(maxScoreDiff, std::fabs(offResult.score - onResult.score));
                }
            }

            const auto rate = [](const TtAggregate& aggregate, long long value) {
                return aggregate.elapsedUs > 0
                    ? static_cast<double>(value) * 1e6 / static_cast<double>(aggregate.elapsedUs)
                    : 0.0;
            };
            const double offSeconds = static_cast<double>(offAgg.elapsedUs) / 1e6;
            const double onSeconds = static_cast<double>(onAgg.elapsedUs) / 1e6;
            std::printf("tt   exact: off_solved=%d off_nodes=%lld on_solved=%d on_nodes=%lld\n",
                        offAgg.exactSolved, offAgg.exactNodes,
                        onAgg.exactSolved, onAgg.exactNodes);
            std::printf("tt phase=%s remaining=%d..%d positions=%d attempts=%d\n",
                        phase.name, phase.minRemaining, phase.maxRemaining,
                        static_cast<int>(phasePositions.size()), attempts);
            std::printf("tt   off: nodes=%lld evals=%lld nodes_per_second=%.0f seconds=%.4f "
                        "avg_depth=%.2f aborted=%d\n",
                        offAgg.nodes, offAgg.evals, rate(offAgg, offAgg.nodes), offSeconds,
                        static_cast<double>(offAgg.depthSum) / offAgg.positions, offAgg.aborted);
            std::printf("tt   on : nodes=%lld evals=%lld nodes_per_second=%.0f seconds=%.4f "
                        "avg_depth=%.2f aborted=%d tt_hits=%lld tt_stores=%lld "
                        "tt_move_tries=%lld tt_move_cutoffs=%lld same_best=%d/%d max_score_diff=%.6f\n",
                        onAgg.nodes, onAgg.evals, rate(onAgg, onAgg.nodes), onSeconds,
                        static_cast<double>(onAgg.depthSum) / onAgg.positions, onAgg.aborted,
                        onAgg.ttHits, onAgg.ttStores, onAgg.ttMoveTries, onAgg.ttMoveCutoffs,
                        sameBest, onAgg.positions, maxScoreDiff);
            std::printf("tt   gain: nodes_saved=%.1f%% time_saved=%.1f%%\n",
                        offAgg.nodes > 0
                            ? 100.0 * static_cast<double>(offAgg.nodes - onAgg.nodes) /
                                  static_cast<double>(offAgg.nodes)
                            : 0.0,
                        offSeconds > 0 ? 100.0 * (offSeconds - onSeconds) / offSeconds : 0.0);
        }
    }
    return 0;
}
