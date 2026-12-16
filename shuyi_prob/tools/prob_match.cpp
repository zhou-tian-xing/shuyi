// prob_match: reproducible head-to-head games.
//
//   prob_match --model MODEL.bin --red probability --black policy --games 20
//              --time-ms 300 --seed 20261214 --out build/prob_direct/match.jsonl
//
// Each round draws a random opening from the seed and plays it twice, once with
// player A red and once with A black, so the colour assignment cancels.  A
// "player" is either this engine (with one of the five evaluation functions) or
// the network's raw policy argmax: one forward pass per move, no MCTS, no value
// head, no endgame search -- exactly the baseline the task names.
//
// Everything is deterministic given --seed: the openings, the random player,
// and the engine (the TT is generation-scoped, so a search never reuses another
// search's entries).
#include "shuyi/io.h"
#include "shuyi/nn.h"
#include "shuyi/position.h"
#include "shuyi_prob/eval.h"
#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;

namespace {

enum class PlayerKind { Probability, Policy, Random };

struct PlayerSpec {
    std::string name;
    PlayerKind kind = PlayerKind::Probability;
    EvalMode mode = EvalMode::Probability;
    double q = 0.8;
    double lambda = 0.55;
    double gamma = 6.0;
    bool synergyEarlyOnly = false;
    bool withoutReplacement = false;
    bool lockCells = false;
    double lockWeight = 0.0;
    double lockTaperPower = 1.0;
    double centerKappa = 0.0;
    double edgeBeta = 0.0;
    double crossEta = 0.0;
    double edgePenalty = 0.0;
    double overlapPenalty1 = 0.0;
    double overlapPenalty2 = 0.0;
    OrderMode order = OrderMode::Static;
    int topK = -1;  // -1 = use the match-wide value
};

struct Options {
    std::string model;
    std::string redSpec = "probability";
    std::string blackSpec = "policy";
    std::string out;
    std::string rulesetName = "nopass";
    int games = 20;
    int timeMs = 300;
    int depth = 64;
    int topK = 12;
    int openingPlies = 4;
    int maxPlies = 200;
    double aValue = 1.0;
    double gamma = 6.0;
    bool synergyEarlyOnly = false;
    bool withoutReplacement = false;
    bool lockCells = false;
    double lockWeight = 0.0;
    double lockTaperPower = 1.0;
    double centerKappa = 0.0;
    double edgeBeta = 0.0;
    double crossEta = 0.0;
    double edgePenalty = 0.0;
    double overlapPenalty1 = 0.0;
    double overlapPenalty2 = 0.0;
    int synergyOrderPlies = 1;
    long long maxNodes = 0;
    long long maxEvals = 0;
    std::uint32_t seed = 20261214;
    std::string order = "static";
    bool symmetry = true;
    bool tt = true;
    int exactPieces = 8;
    std::string redQ;
    std::string redLambda;
    std::string redGamma;
    std::string redEarly;
    std::string blackQ;
    std::string blackLambda;
    std::string blackGamma;
    std::string blackEarly;
    std::string redOrder;
    std::string blackOrder;
    std::string redTopK;
    std::string blackTopK;
    std::string opening;
    bool quiet = false;
};

bool parseSpec(const std::string& text, PlayerSpec& spec) {
    spec.name = text;
    if (text == "policy" || text == "nnpolicy" || text == "nn") {
        spec.kind = PlayerKind::Policy;
        return true;
    }
    if (text == "random") {
        spec.kind = PlayerKind::Random;
        return true;
    }
    if (text == "v0") {
        spec.kind = PlayerKind::Probability;
        spec.mode = EvalMode::Probability;
        spec.gamma = 0.0;
        spec.synergyEarlyOnly = false;
        return true;
    }
    if (text == "v4") {
        spec.kind = PlayerKind::Probability;
        spec.mode = EvalMode::Probability;
        spec.gamma = 6.0;
        spec.synergyEarlyOnly = false;
        return true;
    }
    if (text == "v4e" || text == "v4-e") {
        spec.kind = PlayerKind::Probability;
        spec.mode = EvalMode::Probability;
        spec.gamma = 6.0;
        spec.synergyEarlyOnly = true;
        return true;
    }
    if (text == "v5") {
        spec.kind = PlayerKind::Probability;
        spec.mode = EvalMode::Probability;
        spec.gamma = kV5Gamma;
        spec.q = kV5Q;
        spec.synergyEarlyOnly = false;
        spec.withoutReplacement = kV5Corrections.withoutReplacement;
        spec.lockCells = kV5Corrections.lockCells;
        spec.lockWeight = kV5Corrections.lockWeight;
        spec.lockTaperPower = kV5Corrections.lockTaperPower;
        spec.centerKappa = kV5Corrections.centerKappa;
        spec.edgeBeta = kV5Corrections.edgeBeta;
        spec.crossEta = kV5Corrections.crossEta;
        spec.edgePenalty = kV5Corrections.edgePenalty;
        spec.overlapPenalty1 = kV5Corrections.overlapPenalty1;
        spec.overlapPenalty2 = kV5Corrections.overlapPenalty2;
        return true;
    }
    EvalMode mode;
    if (parseEvalMode(text, mode)) {
        spec.kind = PlayerKind::Probability;
        spec.mode = mode;
        return true;
    }
    return false;
}

std::string cellName(int cell) {
    std::string text;
    text.push_back(static_cast<char>('a' + cell % 9));
    text.push_back(static_cast<char>('1' + cell / 9));
    return text;
}

std::string moveName(const Move& move) {
    if (move.number == kPassNumber) return "pass";
    return cellName(move.cell) + ":" + std::to_string(move.number);
}

bool parseMoveText(const std::string& token, Move& out) {
    if (token == "pass") {
        out = Move(0, kPassNumber);
        return true;
    }
    if (token.size() != 4 || token[2] != ':') return false;
    const char file = token[0];
    const char rank = token[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9') return false;
    const int number = token[3] - '0';
    if (number < 1 || number > 9) return false;
    out = Move((rank - '1') * 9 + (file - 'a'), number);
    return true;
}

struct Aggregate {
    int games = 0;
    int aWins = 0;
    int bWins = 0;
    int draws = 0;
    double aScoreSum = 0.0;
    int redWins = 0;
    int blackWins = 0;
    int earlyGames = 0;
    long long stonesSum = 0;
    long long remainingSum = 0;
    long long probMoves = 0;
    long long nodes = 0;
    long long evals = 0;
    long long cutoffs = 0;
    long long ttHits = 0;
    long long ttStores = 0;
    long long depthSum = 0;
    long long depthMoves = 0;
    long long elapsedUs = 0;
    long long exactSolves = 0;
    long long firstRed9Sum = 0;
    int firstRed9Count = 0;
    long long firstBlack9Sum = 0;
    int firstBlack9Count = 0;
};

struct GameRecord {
    int round = 0;
    int game = 0;
    std::string red;
    std::string black;
    std::vector<Move> opening;
    std::vector<Move> moves;
    double score = 0.0;
    std::string winner;
    int stones = 0;
    int remaining = 0;
    bool early = false;
    int firstRed9 = -1;    // 1-based ply, -1 = never
    int firstBlack9 = -1;
};

void appendJsonString(std::string& out, const std::string& text) {
    out.push_back('"');
    for (char ch : text) {
        if (ch == '"' || ch == '\\') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
}

std::string recordJson(const GameRecord& record) {
    std::string out;
    out += "{\"round\":" + std::to_string(record.round);
    out += ",\"game\":" + std::to_string(record.game);
    out += ",\"red\":";
    appendJsonString(out, record.red);
    out += ",\"black\":";
    appendJsonString(out, record.black);
    out += ",\"opening\":[";
    for (std::size_t i = 0; i < record.opening.size(); ++i) {
        if (i) out += ",";
        appendJsonString(out, moveName(record.opening[i]));
    }
    out += "],\"moves\":[";
    for (std::size_t i = 0; i < record.moves.size(); ++i) {
        if (i) out += ",";
        appendJsonString(out, moveName(record.moves[i]));
    }
    out += "],\"score\":" + std::to_string(record.score);
    out += ",\"winner\":";
    appendJsonString(out, record.winner);
    out += ",\"stones\":" + std::to_string(record.stones);
    out += ",\"remaining\":" + std::to_string(record.remaining);
    out += ",\"early\":";
    out += record.early ? "true" : "false";
    out += ",\"first_red_9\":" + std::to_string(record.firstRed9);
    out += ",\"first_black_9\":" + std::to_string(record.firstBlack9);
    out += "}";
    return out;
}

class Game {
public:
    Game(const PlayerSpec& red, const PlayerSpec& black, const std::vector<Move>& opening,
         int round, int gameIndex, int maxPlies, Ruleset ruleset, const SearchLimits& redLimits,
         const SearchLimits& blackLimits)
        : red_(red),
          black_(black),
          opening_(opening),
          round_(round),
          gameIndex_(gameIndex),
          maxPlies_(maxPlies),
          ruleset_(ruleset) {
        position_.setRuleset(ruleset_);
        state_.reset(ruleset_);
        limits_[0] = redLimits;
        limits_[1] = blackLimits;
        record_.round = round;
        record_.game = gameIndex;
        record_.red = red.name;
        record_.black = black.name;
        record_.opening = opening;
    }

    bool play(PlayerKind redKind, PlayerKind blackKind, PolicyValueNet* net, std::mt19937& rng,
              Aggregate& aggregate, double aValue) {
        for (const Move& move : opening_) {
            const int side = position_.sideToMove() == Player::Red ? 0 : 1;
            const int ply = static_cast<int>(record_.moves.size()) + 1;
            if (move.number == 9 && side == 0 && record_.firstRed9 < 0) record_.firstRed9 = ply;
            if (move.number == 9 && side == 1 && record_.firstBlack9 < 0) record_.firstBlack9 = ply;
            if (!position_.play(move)) return false;
            const std::uint16_t fastMove = move.number == kPassNumber
                                               ? nnue::kMovePass
                                               : nnue::makeMove(move.cell, move.number);
            if (!state_.play(fastMove)) return false;
            record_.moves.push_back(move);
        }

        while (!position_.gameOver() && static_cast<int>(record_.moves.size()) < maxPlies_) {
            const int side = position_.sideToMove() == Player::Red ? 0 : 1;
            const PlayerKind kind = side == 0 ? redKind : blackKind;
            Move move;
            if (kind == PlayerKind::Probability) {
                const auto start = std::chrono::steady_clock::now();
                SearchResult result = searcher_[side].search(state_, limits_[side]);
                const auto end = std::chrono::steady_clock::now();
                if (result.best == nnue::kMoveNone) return false;
                move = Move(nnue::moveCell(result.best), nnue::moveNumber(result.best));
                ++aggregate.probMoves;
                aggregate.nodes += result.stats.nodes;
                aggregate.evals += result.stats.evals;
                aggregate.cutoffs += result.stats.cutoffs;
                aggregate.ttHits += result.stats.ttHits;
                aggregate.ttStores += result.stats.ttStores;
                if (!result.exact) {
                    aggregate.depthSum += result.depth;
                    ++aggregate.depthMoves;
                }
                aggregate.elapsedUs += static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
                if (result.exact) ++aggregate.exactSolves;
            } else if (kind == PlayerKind::Policy) {
                if (net == nullptr) return false;
                NnOutput output = net->evaluate(position_, aValue);
                double best = -1e30;
                bool found = false;
                for (const Move& candidate : position_.searchMoves()) {
                    if (candidate.number == kPassNumber) continue;
                    const float logit = output.policy[candidate.cell * 9 + (candidate.number - 1)];
                    if (!found || logit > best) {
                        best = logit;
                        move = candidate;
                        found = true;
                    }
                }
                if (!found) {
                    // Only a forcing rule set can reach this: the side to move has
                    // no placement and must pass.
                    const std::vector<Move> candidates = position_.searchMoves();
                    if (candidates.empty() || candidates[0].number != kPassNumber) return false;
                    move = candidates[0];
                }
            } else {
                const std::vector<Move> moves = position_.searchMoves();
                if (moves.empty()) return false;
                move = moves[rng() % moves.size()];
            }
            const int ply = static_cast<int>(record_.moves.size()) + 1;
            if (move.number == 9 && side == 0 && record_.firstRed9 < 0) record_.firstRed9 = ply;
            if (move.number == 9 && side == 1 && record_.firstBlack9 < 0) record_.firstBlack9 = ply;
            if (!position_.play(move)) return false;
            const std::uint16_t fastMove = move.number == kPassNumber
                                               ? nnue::kMovePass
                                               : nnue::makeMove(move.cell, move.number);
            if (!state_.play(fastMove)) return false;
            record_.moves.push_back(move);
        }

        record_.score = position_.finalScore(aValue);
        record_.stones = position_.stones();
        record_.remaining = position_.remainingPieces(Player::Red) + position_.remainingPieces(Player::Black);
        record_.early = position_.stones() < kTotalMoves;
        const Outcome outcome = position_.outcome(aValue);
        record_.winner = outcome == Outcome::RedWin ? "red" : (outcome == Outcome::BlackWin ? "black" : "draw");

        ++aggregate.games;
        const bool aIsRed = (gameIndex_ % 2) == 0;
        const double aScore = aIsRed ? record_.score : -record_.score;
        aggregate.aScoreSum += aScore;
        if (aScore > 0.0) ++aggregate.aWins;
        else if (aScore < 0.0) ++aggregate.bWins;
        else ++aggregate.draws;
        if (outcome == Outcome::RedWin) ++aggregate.redWins;
        if (outcome == Outcome::BlackWin) ++aggregate.blackWins;
        if (record_.early) ++aggregate.earlyGames;
        aggregate.stonesSum += record_.stones;
        aggregate.remainingSum += record_.remaining;
        if (record_.firstRed9 > 0) {
            aggregate.firstRed9Sum += record_.firstRed9;
            ++aggregate.firstRed9Count;
        }
        if (record_.firstBlack9 > 0) {
            aggregate.firstBlack9Sum += record_.firstBlack9;
            ++aggregate.firstBlack9Count;
        }
        return true;
    }

    const GameRecord& record() const { return record_; }

private:
    PlayerSpec red_;
    PlayerSpec black_;
    std::vector<Move> opening_;
    int round_ = 0;
    int gameIndex_ = 0;
    int maxPlies_ = 200;
    Ruleset ruleset_ = Ruleset::NoPass;
    Position position_;
    State state_;
    SearchLimits limits_[2];
    Searcher searcher_[2];
    GameRecord record_;
};

}  // namespace

int main(int argc, char** argv) {
    Utf8Args utf8(argc, argv);
    argv = utf8.pointers();
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&](const char* fallback) -> std::string {
            return i + 1 < argc ? argv[++i] : fallback;
        };
        if (key == "--model") options.model = value("");
        else if (key == "--red") options.redSpec = value("probability");
        else if (key == "--black") options.blackSpec = value("policy");
        else if (key == "--games") options.games = std::atoi(value("20").c_str());
        else if (key == "--time-ms") options.timeMs = std::atoi(value("300").c_str());
        else if (key == "--depth") options.depth = std::atoi(value("64").c_str());
        else if (key == "--topk") options.topK = std::atoi(value("12").c_str());
        else if (key == "--opening-plies") options.openingPlies = std::atoi(value("4").c_str());
        else if (key == "--max-plies") options.maxPlies = std::atoi(value("200").c_str());
        else if (key == "--a") options.aValue = std::atof(value("1.0").c_str());
        else if (key == "--gamma") options.gamma = std::atof(value("6.0").c_str());
        else if (key == "--early-only") options.synergyEarlyOnly = std::atoi(value("0").c_str()) != 0;
        else if (key == "--no-replacement") options.withoutReplacement = std::atoi(value("0").c_str()) != 0;
        else if (key == "--locks") options.lockCells = std::atoi(value("0").c_str()) != 0;
        else if (key == "--lock-weight") options.lockWeight = std::atof(value("0.0").c_str());
        else if (key == "--lock-taper-power") options.lockTaperPower = std::atof(value("1.0").c_str());
        else if (key == "--center-kappa") options.centerKappa = std::atof(value("0.0").c_str());
        else if (key == "--edge-beta") options.edgeBeta = std::atof(value("0.0").c_str());
        else if (key == "--cross-eta") options.crossEta = std::atof(value("0.0").c_str());
        else if (key == "--edge-penalty") options.edgePenalty = std::atof(value("0.0").c_str());
        else if (key == "--overlap-penalty-1") options.overlapPenalty1 = std::atof(value("0.0").c_str());
        else if (key == "--overlap-penalty-2") options.overlapPenalty2 = std::atof(value("0.0").c_str());
        else if (key == "--order-plies") options.synergyOrderPlies = std::atoi(value("1").c_str());
        else if (key == "--max-nodes") options.maxNodes = std::atoll(value("0").c_str());
        else if (key == "--max-evals") options.maxEvals = std::atoll(value("0").c_str());
        else if (key == "--seed") options.seed = static_cast<std::uint32_t>(std::strtoul(value("20261214").c_str(), nullptr, 10));
        else if (key == "--order") options.order = value("static");
        else if (key == "--symmetry") options.symmetry = std::atoi(value("1").c_str()) != 0;
        else if (key == "--tt") options.tt = std::atoi(value("1").c_str()) != 0;
        else if (key == "--exact-pieces") options.exactPieces = std::atoi(value("8").c_str());
        else if (key == "--red-q") options.redQ = value("");
        else if (key == "--red-lambda") options.redLambda = value("");
        else if (key == "--red-gamma") options.redGamma = value("");
        else if (key == "--red-early") options.redEarly = value("");
        else if (key == "--black-q") options.blackQ = value("");
        else if (key == "--black-lambda") options.blackLambda = value("");
        else if (key == "--black-gamma") options.blackGamma = value("");
        else if (key == "--black-early") options.blackEarly = value("");
        else if (key == "--red-order") options.redOrder = value("");
        else if (key == "--black-order") options.blackOrder = value("");
        else if (key == "--red-topk") options.redTopK = value("");
        else if (key == "--black-topk") options.blackTopK = value("");
        else if (key == "--opening") options.opening = value("");
        else if (key == "--ruleset") options.rulesetName = value("nopass");
        else if (key == "--out") options.out = value("");
        else if (key == "--quiet") options.quiet = true;
        else if (key == "--help" || key == "-h") {
            std::printf("%s", "prob_match --red SPEC --black SPEC [--model M.bin] [--games N]\n"
                              "           [--time-ms T] [--depth D] [--topk K] [--opening-plies P]\n"
                              "           [--seed S] [--a A] [--order static|child-eval]\n"
                              "           [--gamma G] [--early-only 0|1] [--order-plies N]\n"
                              "           [--no-replacement 0|1] [--locks 0|1] [--lock-weight W]\n"
                              "           [--lock-taper-power P]\n"
                              "           [--center-kappa K] [--edge-beta B] [--cross-eta E]\n"
                              "           [--edge-penalty D] [--overlap-penalty-1 P1] [--overlap-penalty-2 P2]\n"
                              "           [--max-nodes N] [--max-evals N]\n"
                              "           [--symmetry 0|1] [--tt 0|1] [--exact-pieces N]\n"
                              "           [--red-q Q] [--red-lambda L] [--red-gamma G] [--red-early 0|1]\n"
                              "           [--black-q Q] [--black-lambda L] [--black-gamma G] [--black-early 0|1]\n"
                              "           [--red-order M] [--black-order M] [--red-topk K] [--black-topk K]\n"
                              "           [--opening \"e5:5,a1:3\"] [--ruleset nopass] [--out FILE] [--quiet]\n"
                              "SPEC = v0|v4|v4e|v5|static|hand|matched|pure|probability|policy|random\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", key.c_str());
            return 1;
        }
    }

    Ruleset ruleset = Ruleset::NoPass;
    if (!parseRuleset(options.rulesetName, ruleset)) {
        std::fprintf(stderr, "unknown rule set: %s\n", options.rulesetName.c_str());
        return 1;
    }

    PlayerSpec red;
    PlayerSpec black;
    if (!parseSpec(options.redSpec, red) || !parseSpec(options.blackSpec, black)) {
        std::fprintf(stderr, "unknown player spec: %s / %s\n", options.redSpec.c_str(),
                     options.blackSpec.c_str());
        return 1;
    }
    if (!options.redQ.empty()) red.q = std::atof(options.redQ.c_str());
    if (!options.redLambda.empty()) red.lambda = std::atof(options.redLambda.c_str());
    if (!options.redGamma.empty()) red.gamma = std::atof(options.redGamma.c_str());
    if (!options.redEarly.empty()) red.synergyEarlyOnly = std::atoi(options.redEarly.c_str()) != 0;
    if (!options.blackQ.empty()) black.q = std::atof(options.blackQ.c_str());
    if (!options.blackLambda.empty()) black.lambda = std::atof(options.blackLambda.c_str());
    if (!options.blackGamma.empty()) black.gamma = std::atof(options.blackGamma.c_str());
    if (!options.blackEarly.empty()) black.synergyEarlyOnly = std::atoi(options.blackEarly.c_str()) != 0;
    // The aliases v0/v4/v4e set their own gamma; the global flags apply to the
    // generic evaluation names (probability, pure, ...).
    if (options.redSpec == "probability" || options.redSpec == "prob") {
        if (options.redGamma.empty()) red.gamma = options.gamma;
        if (options.redEarly.empty()) red.synergyEarlyOnly = options.synergyEarlyOnly;
    }
    if (options.blackSpec == "probability" || options.blackSpec == "prob") {
        if (options.blackGamma.empty()) black.gamma = options.gamma;
        if (options.blackEarly.empty()) black.synergyEarlyOnly = options.synergyEarlyOnly;
    }
    const auto applyCorrections = [&](PlayerSpec& spec, const std::string& specName) {
        // v0/v4/v4e are reproducible baselines: their aliases must not silently
        // inherit experimental correction flags.  Use the generic probability
        // spec when an experiment is intended.
        if (specName == "v0" || specName == "v4" || specName == "v4e" ||
            specName == "v4-e" || specName == "v5" ||
            spec.kind != PlayerKind::Probability)
            return;
        spec.withoutReplacement = options.withoutReplacement;
        spec.lockCells = options.lockCells;
        spec.lockWeight = options.lockWeight;
        spec.lockTaperPower = options.lockTaperPower;
        spec.centerKappa = options.centerKappa;
        spec.edgeBeta = options.edgeBeta;
        spec.crossEta = options.crossEta;
        spec.edgePenalty = options.edgePenalty;
        spec.overlapPenalty1 = options.overlapPenalty1;
        spec.overlapPenalty2 = options.overlapPenalty2;
    };
    applyCorrections(red, options.redSpec);
    applyCorrections(black, options.blackSpec);

    const bool needsNet = red.kind == PlayerKind::Policy || black.kind == PlayerKind::Policy;
    PolicyValueNet net;
    if (needsNet) {
        if (options.model.empty()) {
            std::fprintf(stderr, "--model is required when a policy player is used\n");
            return 1;
        }
        std::string error;
        if (!net.load(options.model, &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
    }
    if (options.games < 2) options.games = 2;
    if (options.games % 2 != 0) ++options.games;

    SearchLimits baseLimits;
    baseLimits.maxDepth = options.depth;
    baseLimits.timeLimitMs = options.timeMs;
    baseLimits.topK = options.topK;
    baseLimits.useSymmetry = options.symmetry;
    baseLimits.useTT = options.tt;
    baseLimits.exactPieces = options.exactPieces;
    baseLimits.maxNodes = options.maxNodes;
    baseLimits.maxEvals = options.maxEvals;
    baseLimits.synergyOrderPlies = options.synergyOrderPlies;
    baseLimits.eval.aValue = options.aValue;
    baseLimits.eval.gamma = options.gamma;
    baseLimits.eval.synergyEarlyOnly = options.synergyEarlyOnly;
    if (!parseOrderMode(options.order, baseLimits.order)) {
        std::fprintf(stderr, "unknown order mode: %s\n", options.order.c_str());
        return 1;
    }
    red.order = baseLimits.order;
    black.order = baseLimits.order;
    if (!options.redOrder.empty() && !parseOrderMode(options.redOrder, red.order)) {
        std::fprintf(stderr, "unknown red order mode: %s\n", options.redOrder.c_str());
        return 1;
    }
    if (!options.blackOrder.empty() && !parseOrderMode(options.blackOrder, black.order)) {
        std::fprintf(stderr, "unknown black order mode: %s\n", options.blackOrder.c_str());
        return 1;
    }
    if (!options.redTopK.empty()) red.topK = std::atoi(options.redTopK.c_str());
    if (!options.blackTopK.empty()) black.topK = std::atoi(options.blackTopK.c_str());

    std::mt19937 rng(options.seed);
    std::ofstream out;
    if (!options.out.empty()) {
        out = openOutUtf8(options.out);
        if (!out) {
            std::fprintf(stderr, "cannot open %s\n", options.out.c_str());
            return 1;
        }
    }

    // A user-specified opening is validated once and then used for every round;
    // otherwise each round draws one from the seed.
    std::vector<Move> fixedOpening;
    if (!options.opening.empty()) {
        std::string text = options.opening;
        for (char& ch : text)
            if (ch == ',' || ch == ';') ch = ' ';
        Position check;
        check.setRuleset(ruleset);
        const char* cursor = text.c_str();
        while (*cursor) {
            while (*cursor == ' ') ++cursor;
            if (!*cursor) break;
            const char* end = cursor;
            while (*end && *end != ' ') ++end;
            Move move;
            if (!parseMoveText(std::string(cursor, end), move)) {
                std::fprintf(stderr, "bad opening move: %.*s\n", static_cast<int>(end - cursor),
                             cursor);
                return 1;
            }
            if (!check.play(move)) {
                std::fprintf(stderr, "illegal opening move: %.*s\n", static_cast<int>(end - cursor),
                             cursor);
                return 1;
            }
            fixedOpening.push_back(move);
            cursor = end;
        }
    }

    Aggregate aggregate;
    std::printf("match: A=%s B=%s games=%d time_ms=%d topk=%d order=%s a=%.3f gamma=%.2f "
                "order_plies=%d max_nodes=%lld max_evals=%lld seed=%u\n",
                red.name.c_str(), black.name.c_str(), options.games, options.timeMs, options.topK,
                orderModeName(baseLimits.order), options.aValue, options.gamma,
                options.synergyOrderPlies, options.maxNodes, options.maxEvals, options.seed);

    const int rounds = options.games / 2;
    for (int round = 0; round < rounds; ++round) {
        Position openingPosition;
        openingPosition.setRuleset(ruleset);
        std::vector<Move> opening = fixedOpening;
        for (const Move& move : fixedOpening) {
            if (!openingPosition.play(move)) break;
        }
        for (int ply = static_cast<int>(opening.size()); ply < options.openingPlies; ++ply) {
            const std::vector<Move> moves = openingPosition.legalMoves();
            if (moves.empty()) break;
            const Move move = moves[rng() % moves.size()];
            if (!openingPosition.play(move)) break;
            opening.push_back(move);
        }
        for (int which = 0; which < 2; ++which) {
            const int gameIndex = round * 2 + which;
            const PlayerSpec& redSpec = which == 0 ? red : black;
            const PlayerSpec& blackSpec = which == 0 ? black : red;

            SearchLimits redLimits = baseLimits;
            redLimits.eval.mode = redSpec.mode;
            redLimits.eval.q = redSpec.q;
            redLimits.eval.lambda = redSpec.lambda;
            redLimits.eval.gamma = redSpec.gamma;
            redLimits.eval.synergyEarlyOnly = redSpec.synergyEarlyOnly;
            redLimits.eval.corrections.withoutReplacement = redSpec.withoutReplacement;
            redLimits.eval.corrections.lockCells = redSpec.lockCells;
            redLimits.eval.corrections.lockWeight = redSpec.lockWeight;
            redLimits.eval.corrections.lockTaperPower = redSpec.lockTaperPower;
            redLimits.eval.corrections.centerKappa = redSpec.centerKappa;
            redLimits.eval.corrections.edgeBeta = redSpec.edgeBeta;
            redLimits.eval.corrections.crossEta = redSpec.crossEta;
            redLimits.eval.corrections.edgePenalty = redSpec.edgePenalty;
            redLimits.eval.corrections.overlapPenalty1 = redSpec.overlapPenalty1;
            redLimits.eval.corrections.overlapPenalty2 = redSpec.overlapPenalty2;
            redLimits.order = redSpec.order;
            if (redSpec.topK >= 0) redLimits.topK = redSpec.topK;
            SearchLimits blackLimits = baseLimits;
            blackLimits.eval.mode = blackSpec.mode;
            blackLimits.eval.q = blackSpec.q;
            blackLimits.eval.lambda = blackSpec.lambda;
            blackLimits.eval.gamma = blackSpec.gamma;
            blackLimits.eval.synergyEarlyOnly = blackSpec.synergyEarlyOnly;
            blackLimits.eval.corrections.withoutReplacement = blackSpec.withoutReplacement;
            blackLimits.eval.corrections.lockCells = blackSpec.lockCells;
            blackLimits.eval.corrections.lockWeight = blackSpec.lockWeight;
            blackLimits.eval.corrections.lockTaperPower = blackSpec.lockTaperPower;
            blackLimits.eval.corrections.centerKappa = blackSpec.centerKappa;
            blackLimits.eval.corrections.edgeBeta = blackSpec.edgeBeta;
            blackLimits.eval.corrections.crossEta = blackSpec.crossEta;
            blackLimits.eval.corrections.edgePenalty = blackSpec.edgePenalty;
            blackLimits.eval.corrections.overlapPenalty1 = blackSpec.overlapPenalty1;
            blackLimits.eval.corrections.overlapPenalty2 = blackSpec.overlapPenalty2;
            blackLimits.order = blackSpec.order;
            if (blackSpec.topK >= 0) blackLimits.topK = blackSpec.topK;

            Game game(redSpec, blackSpec, opening, round, gameIndex, options.maxPlies, ruleset,
                      redLimits, blackLimits);
            if (!game.play(redSpec.kind, blackSpec.kind, needsNet ? &net : nullptr, rng, aggregate,
                           options.aValue)) {
                std::fprintf(stderr, "game %d failed\n", gameIndex);
                return 1;
            }
            if (!options.quiet) {
                const GameRecord& record = game.record();
                std::printf(
                    "game %2d round %2d %-11s vs %-11s -> %-5s score=%+6.1f stones=%2d plies=%3zu\n",
                    gameIndex, round, redSpec.name.c_str(), blackSpec.name.c_str(),
                    record.winner.c_str(), record.score, record.stones, record.moves.size());
            }
            if (out.is_open()) out << recordJson(game.record()) << "\n";
        }
    }

    const int games = aggregate.games;
    const double aScoreRate =
        games > 0 ? (static_cast<double>(aggregate.aWins) + 0.5 * aggregate.draws) / games : 0.0;
    std::printf("\n== summary ==\n");
    std::printf("games=%d A_wins=%d B_wins=%d draws=%d A_score_rate=%.4f A_avg_score=%+.3f\n",
                games, aggregate.aWins, aggregate.bWins, aggregate.draws, aScoreRate,
                games > 0 ? aggregate.aScoreSum / games : 0.0);
    std::printf("red_wins=%d black_wins=%d draws=%d\n", aggregate.redWins, aggregate.blackWins,
                aggregate.draws);
    std::printf("early_termination=%d/%d (%.1f%%) avg_stones=%.1f avg_remaining=%.1f\n",
                aggregate.earlyGames, games,
                games > 0 ? 100.0 * aggregate.earlyGames / games : 0.0,
                games > 0 ? static_cast<double>(aggregate.stonesSum) / games : 0.0,
                games > 0 ? static_cast<double>(aggregate.remainingSum) / games : 0.0);
    if (aggregate.probMoves > 0) {
        const double seconds = static_cast<double>(aggregate.elapsedUs) / 1e6;
        std::printf(
            "prob_moves=%lld avg_depth=%.2f avg_ms=%.2f nodes=%lld nodes_per_second=%.0f "
            "evals=%lld cutoffs=%lld tt_hits=%lld tt_stores=%lld exact_solves=%lld\n",
            aggregate.probMoves,
            aggregate.depthMoves > 0
                ? static_cast<double>(aggregate.depthSum) / static_cast<double>(aggregate.depthMoves)
                : 0.0,
            static_cast<double>(aggregate.elapsedUs) / 1000.0 /
                static_cast<double>(aggregate.probMoves),
            aggregate.nodes, seconds > 0 ? static_cast<double>(aggregate.nodes) / seconds : 0.0,
            aggregate.evals, aggregate.cutoffs, aggregate.ttHits, aggregate.ttStores,
            aggregate.exactSolves);
        const double hitRate = aggregate.nodes > 0
                                   ? static_cast<double>(aggregate.ttHits) /
                                         static_cast<double>(aggregate.nodes)
                                   : 0.0;
        std::printf("prob_tt_hit_rate=%.4f\n", hitRate);
    }
    std::printf("first_9: red_avg=%.2f (%d games) black_avg=%.2f (%d games)\n",
                aggregate.firstRed9Count > 0
                    ? static_cast<double>(aggregate.firstRed9Sum) / aggregate.firstRed9Count
                    : 0.0,
                aggregate.firstRed9Count,
                aggregate.firstBlack9Count > 0
                    ? static_cast<double>(aggregate.firstBlack9Sum) / aggregate.firstBlack9Count
                    : 0.0,
                aggregate.firstBlack9Count);
    if (out.is_open()) out.close();
    return 0;
}
