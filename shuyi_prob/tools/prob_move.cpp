// prob_move: one position in, one move out.
//
//   prob_move --moves "e5:5 a1:3" --depth 5
//   prob_move --moves "..." --time-ms 280 --eval probability
//   prob_move --moves "..." --eval-only
//
// The position is the opening after the listed moves, which are written
// `cell:number` (a1..i9) in the order they were played.  This tool exists so a
// position can be inspected without the protocol, the UI or a network.
#include "shuyi/io.h"
#include "shuyi_prob/eval.h"
#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;

namespace {

bool parseMoveToken(const std::string& token, std::uint16_t& move) {
    if (token == "pass") {
        move = nnue::kMovePass;
        return true;
    }
    const std::size_t colon = token.find(':');
    if (colon == std::string::npos || colon != 2) return false;
    const char file = token[0];
    const char rank = token[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9') return false;
    const int number = std::atoi(token.c_str() + colon + 1);
    if (number < 1 || number > 9) return false;
    move = nnue::makeMove((rank - '1') * 9 + (file - 'a'), number);
    return true;
}

std::string moveName(std::uint16_t move) {
    if (move == nnue::kMovePass) return "pass";
    if (move == nnue::kMoveNone) return "none";
    std::string text;
    text.push_back(static_cast<char>('a' + nnue::moveCell(move) % 9));
    text.push_back(static_cast<char>('1' + nnue::moveCell(move) / 9));
    text.push_back(':');
    text += std::to_string(nnue::moveNumber(move));
    return text;
}

}  // namespace

int main(int argc, char** argv) {
    Utf8Args utf8(argc, argv);
    argv = utf8.pointers();

    std::string moves;
    std::string evalMode = "probability";
    std::string order = "static";
    double q = 0.8;
    double lambda = 0.55;
    double a = 1.0;
    double gamma = 6.0;
    bool synergyEarlyOnly = false;
    bool withoutReplacement = false;
    bool locks = false;
    double lockWeight = 0.0;
    double lockTaperPower = 1.0;
    double centerKappa = 0.0;
    double edgeBeta = 0.0;
    double crossEta = 0.0;
    double edgePenalty = 0.0;
    double overlapPenalty1 = 0.0;
    double overlapPenalty2 = 0.0;
    int depth = 6;
    int timeMs = 0;
    int topK = 12;
    int synergyOrderPlies = 1;
    bool symmetry = true;
    bool tt = true;
    int exactPieces = 8;
    bool evalOnly = false;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&](const char* fallback) -> std::string {
            return i + 1 < argc ? argv[++i] : fallback;
        };
        if (key == "--moves") moves = value("");
        else if (key == "--eval") evalMode = value("probability");
        else if (key == "--order") order = value("static");
        else if (key == "--q") q = std::atof(value("0.8").c_str());
        else if (key == "--lambda") lambda = std::atof(value("0.55").c_str());
        else if (key == "--a") a = std::atof(value("1.0").c_str());
        else if (key == "--gamma") gamma = std::atof(value("6.0").c_str());
        else if (key == "--early-only") synergyEarlyOnly = std::atoi(value("1").c_str()) != 0;
        else if (key == "--no-replacement") withoutReplacement = std::atoi(value("1").c_str()) != 0;
        else if (key == "--locks") locks = std::atoi(value("1").c_str()) != 0;
        else if (key == "--lock-weight") lockWeight = std::atof(value("0.0").c_str());
        else if (key == "--lock-taper-power") lockTaperPower = std::atof(value("1.0").c_str());
        else if (key == "--center-kappa") centerKappa = std::atof(value("0.0").c_str());
        else if (key == "--edge-beta") edgeBeta = std::atof(value("0.0").c_str());
        else if (key == "--cross-eta") crossEta = std::atof(value("0.0").c_str());
        else if (key == "--edge-penalty") edgePenalty = std::atof(value("0.0").c_str());
        else if (key == "--overlap-penalty-1") overlapPenalty1 = std::atof(value("0.0").c_str());
        else if (key == "--overlap-penalty-2") overlapPenalty2 = std::atof(value("0.0").c_str());
        else if (key == "--depth") depth = std::atoi(value("6").c_str());
        else if (key == "--time-ms") timeMs = std::atoi(value("0").c_str());
        else if (key == "--topk") topK = std::atoi(value("12").c_str());
        else if (key == "--order-plies") synergyOrderPlies = std::atoi(value("1").c_str());
        else if (key == "--symmetry") symmetry = std::atoi(value("1").c_str()) != 0;
        else if (key == "--tt") tt = std::atoi(value("1").c_str()) != 0;
        else if (key == "--exact-pieces") exactPieces = std::atoi(value("8").c_str());
        else if (key == "--eval-only") evalOnly = true;
        else if (key == "--help" || key == "-h") {
            std::printf("%s", "prob_move --moves \"e5:5 a1:3\" [--depth D] [--time-ms T] [--topk K]\n"
                              "          [--eval static|hand|matched|pure|probability] [--q Q] [--lambda L]\n"
                              "          [--a A] [--gamma G] [--early-only 0|1]\n"
                              "          [--no-replacement 0|1] [--locks 0|1] [--lock-weight W]\n"
                              "          [--lock-taper-power P]\n"
                              "          [--center-kappa K] [--edge-beta B] [--cross-eta E]\n"
                              "          [--edge-penalty D] [--overlap-penalty-1 P1] [--overlap-penalty-2 P2]\n"
                              "          [--order static|child-eval] [--order-plies N]\n"
                              "          [--symmetry 0|1] [--tt 0|1]\n"
                              "          [--exact-pieces N] [--eval-only]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", key.c_str());
            return 1;
        }
    }

    EvalParams params;
    if (!parseEvalMode(evalMode, params.mode)) {
        std::fprintf(stderr, "unknown eval mode: %s\n", evalMode.c_str());
        return 1;
    }
    params.q = q;
    params.lambda = lambda;
    params.aValue = a;
    params.gamma = gamma;
    params.synergyEarlyOnly = synergyEarlyOnly;
    params.corrections.withoutReplacement = withoutReplacement;
    params.corrections.lockCells = locks;
    params.corrections.lockWeight = lockWeight;
    params.corrections.lockTaperPower = lockTaperPower;
    params.corrections.centerKappa = centerKappa;
    params.corrections.edgeBeta = edgeBeta;
    params.corrections.crossEta = crossEta;
    params.corrections.edgePenalty = edgePenalty;
    params.corrections.overlapPenalty1 = overlapPenalty1;
    params.corrections.overlapPenalty2 = overlapPenalty2;

    State state;
    state.reset(Ruleset::NoPass);
    std::istringstream stream(moves);
    std::string token;
    while (stream >> token) {
        std::uint16_t move = nnue::kMoveNone;
        if (!parseMoveToken(token, move)) {
            std::fprintf(stderr, "bad move token: %s\n", token.c_str());
            return 1;
        }
        if (!state.play(move)) {
            const int cell = nnue::moveCell(move);
            std::fprintf(stderr,
                         "illegal move: %s (stones=%d side=%d cell=%d number=%d reach=%d "
                         "remaining=%d)\n",
                         token.c_str(), state.stones(), state.side(), cell,
                         nnue::moveNumber(move), state.board().blockReach(state.side(), cell),
                         state.board().remaining(state.side(), nnue::moveNumber(move)));
            return 1;
        }
    }
    const ProbEval value = state.evaluateRed(params);
    std::printf("position: stones=%d side=%s\n", state.stones(),
                state.side() == 0 ? "red" : "black");
    const SynergyEval synergy = evaluateSynergy(state.board(), state.crossMaxPtr());
    std::printf("eval: P=%.4f S=%d H=%+.0f J=%+.4f (red %.2f+0.75*%.2f, black %.2f+0.75*%.2f) "
                "gammaJ=%+.4f total_red=%.4f total_stm=%.4f\n",
                value.probability, static_cast<int>(value.staticScore), value.hand,
                synergy.j(), synergy.red.realized, synergy.red.potential, synergy.black.realized,
                synergy.black.potential, value.synergyTerm, value.total,
                state.side() == 0 ? value.total : -value.total);

    if (evalOnly) return 0;
    if (state.board().gameOver()) {
        std::printf("best=none terminal=1 score_stm=%.4f\n",
                    state.side() == 0 ? value.total : -value.total);
        return 0;
    }

    SearchLimits limits;
    limits.maxDepth = depth;
    limits.timeLimitMs = timeMs;
    limits.topK = topK;
    limits.synergyOrderPlies = synergyOrderPlies;
    limits.useSymmetry = symmetry;
    limits.useTT = tt;
    limits.exactPieces = exactPieces;
    limits.eval = params;
    if (!parseOrderMode(order, limits.order)) {
        std::fprintf(stderr, "unknown order mode: %s\n", order.c_str());
        return 1;
    }

    Searcher searcher;
    const SearchResult result = searcher.search(state, limits);
    std::printf("best=%s score_stm=%.4f depth=%d nodes=%lld evals=%lld cutoffs=%lld tt_hits=%lld "
                "tt_stores=%lld symmetry_skips=%lld elapsed_ms=%d aborted=%d exact=%d\n",
                moveName(result.best).c_str(), result.score, result.depth, result.stats.nodes,
                result.stats.evals, result.stats.cutoffs, result.stats.ttHits, result.stats.ttStores,
                result.stats.symmetrySkips, result.elapsedMs, result.aborted ? 1 : 0,
                result.exact ? 1 : 0);
    std::printf("pv");
    for (std::uint16_t move : result.pv) std::printf(" %s", moveName(move).c_str());
    std::printf("\n");
    int shown = 0;
    for (const RootMoveInfo& move : result.moves) {
        if (shown++ >= 12) break;
        std::printf("root %-8s score=%+.4f nodes=%lld\n", moveName(move.move).c_str(), move.score,
                    move.nodes);
    }
    return 0;
}
