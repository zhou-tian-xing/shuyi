// shuyi_nnue_engine: the NNUE searcher behind the repository's line protocol.
//
//   shuyi_nnue_engine.exe            reads commands on stdin, writes on stdout
//   shuyi_nnue_engine.exe --help
//
// The contract is protocol/ENGINE_PROTOCOL.md version 2.  This program is a
// *second* engine, not a replacement: `shuyi_engine.exe` runs MCTS with the big
// network on the GPU, this one runs depth-first alpha-beta with the distilled
// codebook on the CPU.  Both speak the same protocol so `training/arena.py`,
// `training/leaderboard.py` and the UI can rate them in one pool.
//
// One protocol visit is one node, as the protocol prescribes for alpha-beta, so
// `set_visits 500000` means "spend half a million nodes" and the rating is
// reproducible on any machine.
#include "shuyi/io.h"
#include "shuyi_nnue/board.h"
#include "shuyi_nnue/net.h"
#include "shuyi_nnue/search.h"
#include "shuyi_nnue/simd.h"

#include "path_arg.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace shuyi::nnue;

namespace {

std::mutex g_out;

void emit(const std::string& line) {
    std::lock_guard<std::mutex> lock(g_out);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string cellName(int cell) {
    std::string s;
    s.push_back(static_cast<char>('a' + cell % 9));
    s.push_back(static_cast<char>('1' + cell / 9));
    return s;
}

std::string moveToken(std::uint16_t move) {
    if (move == kMovePass) return "pass";
    if (move == kMoveNone) return "none";
    return cellName(moveCell(move)) + ":" + std::to_string(moveNumber(move));
}

bool parseMove(const std::string& cell, const std::string& number, std::uint16_t& out) {
    if (cell.size() != 2) return false;
    const char file = static_cast<char>(std::tolower(static_cast<unsigned char>(cell[0])));
    const char rank = cell[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9') return false;
    const int n = std::atoi(number.c_str());
    if (n < 1 || n > 9) return false;
    out = makeMove(cellOf(file - 'a', rank - '1'), n);
    return true;
}

// Win probability from an expected final score in points.  The score head is a
// point estimate, the protocol wants a probability; this is a monotone,
// roughly calibrated bridge (a 5-point edge maps to about 0.7).
double winrateFromPoints(double points) {
    return 1.0 / (1.0 + std::exp(-points / 2.6));
}

std::string formatPoints(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.2f", value);
    return buffer;
}

class Engine {
public:
    Engine() {
        searcher_.setNet(&net_);
        searcher_.setHashMb(128);
        board_.reset(ruleset_);
    }

    int run();

private:
    void handle(const std::string& line);
    void reply(const std::string& text) { emit("= " + text); }
    void fail(const std::string& text) { emit("? " + text); }
    void publish(const Board& board, const SearchResult& result, int elapsedMs,
                 const char* engineName);
    std::string analysisJson(const Board& board, const SearchResult& result, int elapsedMs,
                             const char* engineName);
    int runSearch(int nodeBudget, int clockMs, SearchResult& result);

    Net net_;
    Searcher searcher_;
    Board board_;
    shuyi::Ruleset ruleset_ = shuyi::Ruleset::NoPass;
    int a2_ = 1;
    int visits_ = 100000;   // default node budget for a move
    int clockMs_ = 0;       // hard clock (0 = none)
    int objective_ = 0;     // 0 = score head, 1 = win head
    bool hasModel_ = false;
    std::string modelName_;

    // Last analysis, so `report` can answer without searching.
    std::uint64_t reportedKey_ = 0;
    bool hasReport_ = false;
    SearchResult reported_;
    int reportedMs_ = 0;

    std::thread worker_;
    std::atomic<bool> busy_{false};
};

void Engine::publish(const Board& board, const SearchResult& result, int elapsedMs,
                     const char* engineName) {
    emit("info " + analysisJson(board, result, elapsedMs, engineName));
}

std::string Engine::analysisJson(const Board& board, const SearchResult& result, int elapsedMs,
                                 const char* engineName) {
    const double score = result.objective == 0 ? result.score2 * 0.5 : result.rootScore;
    std::ostringstream out;
    out.precision(4);
    out << std::fixed;
    out << "{";
    out << "\"engine\":\"" << engineName << "\"";
    out << ",\"turn\":\"" << (board_.side() == 0 ? "red" : "black") << "\"";
    out << ",\"backend\":\"cpu\"";
    out << ",\"nn\":\"" << (hasModel_ ? modelName_ : "") << "\"";
    out << ",\"a_input\":1";
    out << ",\"visits\":" << result.nodes;
    out << ",\"nodes\":" << result.nodes;
    out << ",\"depth\":" << result.depth;
    out << ",\"proven\":" << (board_.gameOver() ? "true" : "false");
    out << ",\"winrate\":" << winrateFromPoints(score);
    out << ",\"has_score\":true";
    out << ",\"score\":" << score;
    out << ",\"best\":\"" << moveToken(result.best) << "\"";
    out << ",\"elapsed_ms\":" << elapsedMs;
    out << ",\"pv\":[";
    for (std::size_t i = 0; i < result.pv.size() && i < 12; ++i) {
        if (i) out << ",";
        out << "\"" << moveToken(result.pv[i]) << "\"";
    }
    out << "],\"moves\":[";
    // The protocol wants a shortlist of candidates, best first -- not all 729
    // legal actions.  Twelve is what a front end draws.
    bool first = true;
    int emitted = 0;
    for (const RootMoveInfo& info : result.moves) {
        if (emitted++ >= 12) break;
        if (!first) out << ",";
        first = false;
        const double moveScore = info.score2 * 0.5;
        out << "{\"move\":\"" << moveToken(info.move) << "\"";
        out << ",\"winrate\":" << winrateFromPoints(moveScore);
        out << ",\"visits\":" << info.nodes;
        out << ",\"has_score\":true";
        out << ",\"score\":" << moveScore << "}";
    }
    out << "],\"cells\":[";
    // One entry per *cell*, carrying that cell's best number: a front end draws
    // one mark per point, and 729 entries per move would be 15 KB of JSON.
    bool cellSeen[kCells] = {};
    first = true;
    for (const RootMoveInfo& info : result.moves) {
        if (info.move == kMovePass) continue;
        const int cell = moveCell(info.move);
        if (cellSeen[cell]) continue;
        cellSeen[cell] = true;
        if (!first) out << ",";
        first = false;
        const double moveScore = info.score2 * 0.5;
        out << "{\"cell\":\"" << cellName(cell) << "\"";
        out << ",\"number\":" << moveNumber(info.move);
        out << ",\"winrate\":" << winrateFromPoints(moveScore);
        out << ",\"visits\":" << info.nodes;
        out << ",\"has_score\":true";
        out << ",\"score\":" << moveScore;
        out << ",\"proven\":false}";
    }
    out << "]}";
    return out.str();
}

int Engine::runSearch(int nodeBudget, int clockMs, SearchResult& result) {
    SearchLimits limits;
    limits.maxDepth = 64;
    limits.maxNodes = nodeBudget > 0 ? nodeBudget : 0;
    limits.maxTimeMs = clockMs > 0 ? clockMs : 0;
    limits.aValue = a2_ * 0.5;
    limits.objective = objective_;
    applyLimitOverrides(limits);
    result = searcher_.search(board_, limits);
    return result.elapsedMs;
}

void Engine::handle(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> words;
    std::string word;
    while (in >> word) words.push_back(word);
    if (words.empty() || words[0][0] == '#') return;

    // Optional command id: every reply of that command repeats it.
    std::string prefix;
    std::size_t at = 0;
    if (!words[0].empty() && std::isdigit(static_cast<unsigned char>(words[0][0]))) {
        prefix = words[0] + " ";
        at = 1;
    }
    if (at >= words.size()) return;
    const std::string& command = words[at];
    auto arg = [&](std::size_t index, const char* fallback) -> std::string {
        return at + index < words.size() ? words[at + index] : fallback;
    };
    (void)prefix;

    if (command == "protocol_version") {
        reply("2");
    } else if (command == "name") {
        reply("ShuyiNNUE");
    } else if (command == "version") {
        reply("0.1.0");
    } else if (command == "list_commands") {
        reply("protocol_version name version list_commands capabilities boardsize ruleset "
              "clear_board play genmove analyze report stop set_a set_visits set_time "
              "set_objective set_model set_engine set_backend bench quit");
    } else if (command == "capabilities") {
        reply("engine=nnue proto=2 cuda=0 backend=cpu rulesets=classic,blocking,nopass "
              "visits=1 stream=1 json=1 model=1 a_input=1");
    } else if (command == "boardsize") {
        if (arg(1, "") != "9") fail("only 9x9 is supported");
        else reply("");
    } else if (command == "ruleset") {
        const std::string name = arg(1, "");
        if (name.empty()) {
            reply(shuyi::rulesetName(ruleset_));
            return;
        }
        shuyi::Ruleset parsed;
        if (!shuyi::parseRuleset(name, parsed)) {
            fail("unknown rule set: " + name);
            return;
        }
        if (board_.stones() != 0) {
            fail("rule set can only change before the first move");
            return;
        }
        ruleset_ = parsed;
        board_.reset(ruleset_);
        hasReport_ = false;
        reply(shuyi::rulesetName(ruleset_));
    } else if (command == "clear_board") {
        board_.reset(ruleset_);
        hasReport_ = false;
        reply("");
    } else if (command == "set_a") {
        const double value = std::atof(arg(1, "0.5").c_str());
        a2_ = static_cast<int>(std::llround(value * 2.0));
        reply(formatPoints(a2_ * 0.5));
    } else if (command == "set_visits") {
        const std::string text = arg(1, "");
        const long long n = std::atoll(text.c_str());
        if (text == "off" || n <= 0) {
            visits_ = 0;
            reply("off");
        } else {
            visits_ = static_cast<int>(n);
            reply(std::to_string(visits_));
        }
    } else if (command == "set_time") {
        clockMs_ = std::atoi(arg(1, "0").c_str());
        reply(std::to_string(clockMs_));
    } else if (command == "set_objective") {
        const std::string kind = arg(1, "score");
        if (kind != "score" && kind != "win") {
            fail("set_objective takes score or win");
            return;
        }
        objective_ = kind == "win" ? 1 : 0;
        reply(kind);
    } else if (command == "set_model") {
        const std::string path = arg(1, "");
        std::string error;
        if (!tools::loadNet(net_, path, error)) {
            fail(error);
            return;
        }
        hasModel_ = true;
        const std::size_t slash = path.find_last_of("/\\");
        modelName_ = slash == std::string::npos ? path : path.substr(slash + 1);
        searcher_.clear();
        reply(modelName_);
    } else if (command == "set_engine") {
        const std::string kind = arg(1, "");
        if (kind == "nnue" || kind == "mcts_nn" || kind == "alphabeta") {
            searcher_.clear();
            reply("nnue");
        } else {
            fail("this binary only runs the nnue engine, not " + kind);
        }
    } else if (command == "set_backend") {
        const std::string kind = arg(1, "");
        if (kind == "cpu" || kind == "auto") reply("cpu");
        else fail("this build has no gpu backend");
    } else if (command == "play") {
        const std::string side = arg(1, "");
        const std::string cell = arg(2, "");
        const std::string number = arg(3, "");
        const int expected = side == "red" ? 0 : (side == "black" ? 1 : -1);
        if (expected < 0) {
            fail("side must be red or black");
            return;
        }
        if (expected != board_.side()) {
            fail("it is " + std::string(board_.side() == 0 ? "red" : "black") + "'s turn");
            return;
        }
        std::uint16_t move = kMoveNone;
        if (cell == "pass") {
            move = kMovePass;
        } else if (!parseMove(cell, number, move)) {
            fail("bad move: " + cell + " " + number);
            return;
        }
        if (!board_.play(move)) {
            fail("illegal move: " + cell + " " + number);
            return;
        }
        hasReport_ = false;
        reply("");
    } else if (command == "genmove") {
        if (!hasModel_) {
            fail("no model loaded (set_model)");
            return;
        }
        if (board_.gameOver()) {
            fail("game is over");
            return;
        }
        const int budget = at + 2 < words.size() ? std::atoi(words[at + 2].c_str()) : visits_;
        busy_.store(true);
        SearchResult result;
        const int elapsed = runSearch(budget, clockMs_, result);
        busy_.store(false);
        if (result.best == kMoveNone) {
            fail("no move");
            return;
        }
        reported_ = result;
        reportedMs_ = elapsed;
        reportedKey_ = board_.key();
        hasReport_ = true;
        publish(board_, result, elapsed, "nnue");
        if (result.best == kMovePass) {
            reply("pass");
        } else {
            reply(cellName(moveCell(result.best)) + " " + std::to_string(moveNumber(result.best)));
        }
    } else if (command == "analyze") {
        if (!hasModel_) {
            fail("no model loaded (set_model)");
            return;
        }
        const int budget = at + 2 < words.size() ? std::atoi(words[at + 2].c_str()) : visits_;
        if (worker_.joinable()) worker_.join();
        busy_.store(true);
        const std::uint64_t key = board_.key();
        Board snapshot = board_;
        worker_ = std::thread([this, snapshot, budget, key]() mutable {
            Searcher worker_searcher;
            worker_searcher.setNet(&net_);
            worker_searcher.setHashMb(128);
            SearchLimits limits;
            limits.maxDepth = 64;
            limits.maxNodes = budget > 0 ? budget : 0;
            limits.maxTimeMs = clockMs_ > 0 ? clockMs_ : 0;
            limits.aValue = a2_ * 0.5;
            limits.objective = objective_;
            applyLimitOverrides(limits);
            const SearchResult result = worker_searcher.search(snapshot, limits);
            emit("info " + analysisJson(snapshot, result, result.elapsedMs, "nnue"));
            busy_.store(false);
            emit(result.aborted ? "= stopped" : "= done visits=" + std::to_string(result.nodes) +
                                      " proven=0 elapsed_ms=" + std::to_string(result.elapsedMs));
            (void)key;
        });
    } else if (command == "stop") {
        searcher_.requestStop();
        if (worker_.joinable()) worker_.join();
        busy_.store(false);
        reply("stopped");
    } else if (command == "report") {
        if (!hasReport_ || reportedKey_ != board_.key()) {
            reply("done visits=0");
            return;
        }
        publish(board_, reported_, reportedMs_, "nnue");
        reply("done visits=" + std::to_string(reported_.nodes));
    } else if (command == "bench") {
        if (!hasModel_) {
            fail("no model loaded (set_model)");
            return;
        }
        const int budget = std::atoi(arg(1, "100000").c_str());
        SearchResult result;
        const int elapsed = runSearch(budget, clockMs_, result);
        const double seconds = elapsed > 0 ? elapsed / 1000.0 : 1e-6;
        reply("visits=" + std::to_string(result.nodes) + " time_ms=" + std::to_string(elapsed) +
              " visits_per_second=" + std::to_string(static_cast<long long>(result.nodes / seconds)));
    } else if (command == "quit") {
        searcher_.requestStop();
        if (worker_.joinable()) worker_.join();
        reply("");
        std::fflush(stdout);
        std::exit(0);
    } else {
        fail("unknown command: " + command);
    }
}

int Engine::run() {
    std::string line;
    while (std::getline(std::cin, line)) {
        // A worker may be mid-search; commands that need the engine wait for it.
        if (line.rfind("stop", 0) != 0 && worker_.joinable()) worker_.join();
        handle(line);
    }
    if (worker_.joinable()) worker_.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        std::printf("shuyi_nnue_engine: NNUE alpha-beta engine, protocol v2\n"
                    "usage: shuyi_nnue_engine  (commands on stdin)\n"
                    "simd: %s\n", simd::backend());
        return 0;
    }
    Engine engine;
    return engine.run();
}
