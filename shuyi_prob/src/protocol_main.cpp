// shuyi_prob_engine — the traditional engine as a protocol service.
//
// This is the same search the `prob_move` and `prob_match` tools run; the only
// difference is the front door.  It owns one position, one mode (V0, V4 or
// V4-E) and one search at a time, and it speaks protocol/ENGINE_PROTOCOL.md.
//
// The engine deliberately publishes only what this search actually knows:
// best move, principal variation, nodes, depth, score and elapsed time.  It
// does not invent a win rate, a score margin or a candidate list -- a
// depth-first alpha-beta search has none of those.  A front end that draws an
// MCTS panel can still connect (the protocol is additive), but this engine's
// `capabilities` says `display=search` so the window can show the search's own
// numbers instead of an empty MCTS panel.
#include "shuyi/position.h"
#include "shuyi_prob/eval.h"
#include "shuyi_prob/search.h"
#include "shuyi_prob/state.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace shuyi;
using namespace shuyi::prob;

namespace {

constexpr int kProtocolVersion = 2;
constexpr const char* kEngineName = "shuyi_prob";
constexpr const char* kEngineVersion = "1.0.0";

using Clock = std::chrono::steady_clock;

struct Mode {
    const char* name;
    EvalMode eval;
    double gamma;
    double q;
    bool earlyOnly;
    EvalCorrections corrections;
};

constexpr Mode kModes[] = {
    {"v0", EvalMode::Probability, 0.0, 0.8, false, EvalCorrections{}},
    {"v4", EvalMode::Probability, 6.0, 0.8, false, EvalCorrections{}},
    {"v4e", EvalMode::Probability, 6.0, 0.8, true, EvalCorrections{}},
    {"v5", EvalMode::Probability, kV5Gamma, kV5Q, false, kV5Corrections},
};

const Mode* findMode(const std::string& name) {
    for (const Mode& mode : kModes) {
        if (name == mode.name) return &mode;
    }
    if (name == "v4-e") return findMode("v4e");
    return nullptr;
}

std::string lower(std::string text) {
    for (char& c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return text;
}

std::string trim(const std::string& text) {
    std::size_t first = 0;
    while (first < text.size() && (text[first] == ' ' || text[first] == '\t')) ++first;
    std::size_t last = text.size();
    while (last > first && (text[last - 1] == ' ' || text[last - 1] == '\t' ||
                            text[last - 1] == '\r')) {
        --last;
    }
    return text.substr(first, last - first);
}

std::string moveName(std::uint16_t move) {
    if (move == nnue::kMoveNone) return "none";
    if (move == nnue::kMovePass) return "pass";
    std::string text;
    text.push_back(static_cast<char>('a' + nnue::moveCell(move) % 9));
    text.push_back(static_cast<char>('1' + nnue::moveCell(move) / 9));
    text.push_back(':');
    text += std::to_string(nnue::moveNumber(move));
    return text;
}

bool parseMoveToken(const std::string& token, std::uint16_t& move) {
    if (token == "pass") {
        move = nnue::kMovePass;
        return true;
    }
    if (token.size() < 4 || (token[2] != ':' && token[2] != ' ')) return false;
    const char file = token[0];
    const char rank = token[1];
    if (file < 'a' || file > 'i' || rank < '1' || rank > '9') return false;
    int number = 0;
    try {
        number = std::stoi(token.substr(3));
    } catch (...) {
        return false;
    }
    if (number < 1 || number > 9) return false;
    move = nnue::makeMove((rank - '1') * 9 + (file - 'a'), number);
    return true;
}

bool parsePlayer(const std::string& text, Player& player) {
    if (text == "red") {
        player = Player::Red;
        return true;
    }
    if (text == "black") {
        player = Player::Black;
        return true;
    }
    return false;
}

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (char c : text) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    out += '"';
    return out;
}

std::string number(double value, int decimals) {
    if (!std::isfinite(value)) value = 0.0;
    if (value == 0.0) value = 0.0;
    char buffer[64]{};
    std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
    return buffer;
}

std::string pvArray(const std::vector<std::uint16_t>& pv) {
    std::string out = "[";
    for (std::size_t i = 0; i < pv.size(); ++i) {
        if (i) out += ',';
        out += quoted(moveName(pv[i]));
    }
    out += ']';
    return out;
}

class Session {
public:
    Session() {
        state_.reset(ruleset_);
        applyMode();
    }

    int run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            handleLine(line);
            if (quit_) break;
        }
        stopAndJoin();
        return 0;
    }

private:
    void handleLine(const std::string& raw) {
        std::string line = trim(raw);
        if (line.empty() || line[0] == '#') return;

        // Optional command id: an integer followed by one space.  Every reply
        // repeats it, which is what lets a front end pipe commands.
        std::string id;
        const std::size_t space = line.find(' ');
        if (space != std::string::npos && space > 0 && space <= 10) {
            bool numeric = true;
            for (std::size_t i = 0; i < space; ++i) {
                if (line[i] < '0' || line[i] > '9') {
                    numeric = false;
                    break;
                }
            }
            if (numeric) {
                id = line.substr(0, space);
                line = trim(line.substr(space + 1));
            }
        }

        std::string command;
        std::string args;
        const std::size_t split = line.find(' ');
        if (split == std::string::npos) {
            command = lower(line);
        } else {
            command = lower(line.substr(0, split));
            args = trim(line.substr(split + 1));
        }

        if (command == "protocol_version") return respond(id, true, std::to_string(kProtocolVersion));
        if (command == "name") return respond(id, true, kEngineName);
        if (command == "version") return respond(id, true, kEngineVersion);
        if (command == "list_commands") {
            return respond(id, true,
                           "protocol_version name version list_commands capabilities boardsize "
                           "ruleset clear_board play genmove analyze report stop set_mode "
                           "set_backend set_visits set_time set_a set_ownership set_hover quit");
        }
        if (command == "capabilities") return capabilities(id);
        if (command == "quit") {
            stopAndJoin();
            respond(id, true, "");
            quit_ = true;
            return;
        }
        if (command == "stop") {
            if (!worker_.joinable()) return respond(id, true, "stopped");
            stopRequested_.store(true, std::memory_order_relaxed);
            searcher_.requestStop();
            worker_.join();
            return;  // the worker's final reply is the answer to stop
        }
        if (command == "boardsize") {
            int size = 0;
            if (!(std::istringstream(args) >> size)) return respond(id, false, "usage: boardsize 9");
            if (size != kSize) {
                return respond(id, false, "unsupported boardsize " + std::to_string(size) +
                                              ": this engine plays 9x9 only");
            }
            return respond(id, true, "");
        }
        if (command == "ruleset") {
            stopAndJoin();
            if (state_.stones() > 0) {
                return respond(id, false, "the rule set can only change before the first move");
            }
            if (args.empty()) {
                return respond(id, true, rulesetName(ruleset_));
            }
            Ruleset parsed = ruleset_;
            if (!parseRuleset(lower(args), parsed)) {
                return respond(id, false, "unknown rule set: " + args);
            }
            ruleset_ = parsed;
            state_.reset(ruleset_);
            invalidateCache();
            return respond(id, true, rulesetName(ruleset_));
        }
        if (command == "clear_board") {
            stopAndJoin();
            state_.reset(ruleset_);
            invalidateCache();
            return respond(id, true, "");
        }
        if (command == "play") return play(id, args);
        if (command == "analyze") return analyze(id, args, false);
        if (command == "genmove") return analyze(id, args, true);
        if (command == "report") return report(id);
        if (command == "set_mode") {
            stopAndJoin();
            const Mode* mode = findMode(lower(trim(args)));
            if (!mode) return respond(id, false, "unknown mode: " + args);
            mode_ = mode;
            applyMode();
            invalidateCache();
            return respond(id, true, mode_->name);
        }
        if (command == "set_backend") {
            const std::string backend = lower(trim(args));
            if (backend == "cpu" || backend == "auto") return respond(id, true, "cpu");
            return respond(id, false, "this engine has no CUDA backend");
        }
        if (command == "set_visits") {
            int value = 0;
            if (!(std::istringstream(args) >> value) || value < 0) {
                return respond(id, false, "usage: set_visits <n>");
            }
            visits_ = value;
            return respond(id, true, visits_ == 0 ? "off" : std::to_string(visits_));
        }
        if (command == "set_time") {
            int value = 0;
            if (!(std::istringstream(args) >> value) || value < 0) {
                return respond(id, false, "usage: set_time <ms>");
            }
            timeMs_.store(value, std::memory_order_relaxed);
            return respond(id, true, std::to_string(value));
        }
        if (command == "set_a") {
            double value = 0.0;
            if (!(std::istringstream(args) >> value) || !std::isfinite(value)) {
                return respond(id, false, "usage: set_a <value>");
            }
            stopAndJoin();
            aValue_ = value;
            applyMode();
            invalidateCache();
            return respond(id, true, number(aValue_, 1));
        }
        if (command == "set_ownership") return respond(id, true, "off");
        if (command == "set_hover") return respond(id, true, "none");
        if (command == "bench") {
            int visits = visits_;
            std::istringstream(args) >> visits;
            SearchLimits limits = makeLimits(std::max(1, visits), false);
            const Clock::time_point started = Clock::now();
            const SearchResult result = searcher_.search(state_, limits);
            const long long ms = static_cast<long long>(
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started)
                    .count());
            const double rate = ms > 0 ? result.stats.nodes * 1000.0 / ms : 0.0;
            return respond(id, true,
                           "visits=" + std::to_string(result.stats.nodes) + " time_ms=" +
                               std::to_string(ms) + " visits_per_second=" +
                               number(rate, 0));
        }
        respond(id, false, "unknown command: " + command);
    }

    void capabilities(const std::string& id) {
        std::ostringstream out;
        out << "engine=" << kEngineName << " proto=" << kProtocolVersion
            << " cuda=0 backend=cpu rulesets=classic,blocking,nopass visits=1 stream=1 json=1"
            << " report=1 model=0 a_input=0 ownership=0 display=search"
            << " modes=v0,v4,v4e,v5 mode=" << mode_->name << " stateless=1";
        respond(id, true, out.str());
    }

    void applyMode() {
        params_ = EvalParams{};
        params_.mode = mode_->eval;
        params_.gamma = mode_->gamma;
        params_.q = mode_->q;
        params_.synergyEarlyOnly = mode_->earlyOnly;
        params_.corrections = mode_->corrections;
        params_.aValue = aValue_;
    }

    void invalidateCache() {
        cacheValid_ = false;
        cacheKey_ = 0;
    }

    bool cacheMatches() const {
        return cacheValid_ && cacheKey_ == state_.key() && cacheMode_ == mode_->name &&
               cacheA_ == aValue_ && cacheRuleset_ == static_cast<int>(ruleset_);
    }

    SearchLimits makeLimits(int visits, bool playMode) const {
        SearchLimits limits;
        limits.maxDepth = 64;
        limits.maxNodes = visits > 0 ? visits : 0;
        limits.timeLimitMs =
            (visits == 0 && playMode) ? std::max(1, timeMs_.load(std::memory_order_relaxed)) : 0;
        limits.topK = 12;
        limits.exactPieces = 8;
        limits.eval = params_;
        return limits;
    }

    void play(const std::string& id, const std::string& args) {
        stopAndJoin();
        std::istringstream input(args);
        std::string side;
        std::string cell;
        std::string numberText;
        if (!(input >> side >> cell)) {
            return respond(id, false, "usage: play <red|black> <cell> <number> | pass");
        }
        Player player;
        if (!parsePlayer(lower(side), player)) return respond(id, false, "unknown colour: " + side);
        if (static_cast<int>(player) != state_.side()) {
            return respond(id, false, "wrong side to move: it is " +
                                          std::string(state_.side() == 0 ? "red" : "black") +
                                          "'s turn");
        }
        std::uint16_t move = nnue::kMoveNone;
        if (lower(cell) == "pass") {
            move = nnue::kMovePass;
        } else {
            if (!(input >> numberText)) {
                return respond(id, false, "usage: play <red|black> <cell> <number>");
            }
            const std::string token = lower(cell) + ":" + numberText;
            if (!parseMoveToken(token, move)) return respond(id, false, "bad move: " + token);
        }
        if (!state_.play(move)) return respond(id, false, "illegal move: " + args);
        invalidateCache();
        respond(id, true, "");
    }

    void startSearch(const std::string& id, int visits, bool playMode) {
        stopAndJoin();
        if (state_.gameOver()) {
            return respond(id, false, "game is over");
        }
        const State snapshot = state_;
        const int turn = snapshot.side();
        const std::string mode = mode_->name;
        const double aValue = aValue_;
        const int ruleset = static_cast<int>(ruleset_);
        stopRequested_.store(false, std::memory_order_relaxed);
        // Iterative deepening publishes each completed depth while the next one
        // runs.  The window's search panel is otherwise blank for a search with
        // no node limit, because its only answer used to be the final one.
        searcher_.setProgressCallback([this, id, turn](const SearchResult& snapshot) {
            if (snapshot.depth > 0 &&
                (snapshot.stats.nodes > 0 || snapshot.best != nnue::kMoveNone)) {
                sendInfo(id, snapshot, turn, snapshot.elapsedMs);
            }
        });
        worker_ = std::thread([this, id, snapshot, turn, visits, playMode, mode, aValue,
                               ruleset]() {
            SearchLimits limits = makeLimits(visits, playMode);
            const SearchResult result = searcher_.search(snapshot, limits);
            const bool stopped = stopRequested_.load(std::memory_order_relaxed);
            const int elapsed = result.elapsedMs;
            if (!playMode) {
                if (result.stats.nodes > 0 || result.best != nnue::kMoveNone) {
                    sendInfo(id, result, turn, elapsed);
                }
                if (stopped) {
                    respond(id, true, "stopped visits=" + std::to_string(result.stats.nodes));
                } else if (result.best == nnue::kMoveNone) {
                    respond(id, false, "no legal move");
                } else {
                    respond(id, true,
                            "done visits=" + std::to_string(result.stats.nodes) + " proven=" +
                                (result.exact ? "1" : "0") + " elapsed_ms=" +
                                std::to_string(elapsed));
                }
            } else {
                if (stopped) {
                    respond(id, true, "stopped");
                } else if (result.best == nnue::kMoveNone) {
                    respond(id, false, "no legal move");
                } else if (result.best == nnue::kMovePass) {
                    respond(id, true, "pass");
                } else {
                    if (result.stats.nodes > 0) sendInfo(id, result, turn, elapsed);
                    respond(id, true,
                            squareName(nnue::moveCell(result.best)) + " " +
                                std::to_string(nnue::moveNumber(result.best)));
                }
            }
            if (snapshot.key() == state_.key() && !stopped) {
                cache_ = result;
                cacheKey_ = snapshot.key();
                cacheMode_ = mode;
                cacheA_ = aValue;
                cacheRuleset_ = ruleset;
                cacheValid_ = true;
            }
        });
    }

    void analyze(const std::string& id, const std::string& args, bool playMode) {
        std::istringstream input(args);
        std::string colour;
        if (!(input >> colour)) {
            return respond(id, false, playMode ? "usage: genmove <red|black> [visits]"
                                               : "usage: analyze <red|black> [visits] [interval <ms>]");
        }
        Player player;
        if (!parsePlayer(lower(colour), player)) return respond(id, false, "unknown colour: " + colour);
        if (static_cast<int>(player) != state_.side()) {
            return respond(id, false, "wrong side to move: it is " +
                                          std::string(state_.side() == 0 ? "red" : "black") +
                                          "'s turn");
        }
        int visits = visits_;
        int interval = 100;
        std::string token;
        while (input >> token) {
            if (lower(token) == "interval") {
                if (!(input >> interval) || interval < 1 || interval > 60000) {
                    return respond(id, false, "interval must be 1..60000 milliseconds");
                }
                continue;
            }
            const bool numeric = std::all_of(token.begin(), token.end(),
                                             [](char c) { return c >= '0' && c <= '9'; });
            if (!numeric || token.size() > 9) {
                return respond(id, false, "unexpected argument: " + token);
            }
            visits = std::stoi(token);
        }
        (void)interval;
        if (visits < 0) return respond(id, false, "visits must be >= 0");
        if (state_.gameOver()) {
            return respond(id, false, "game is over");
        }
        startSearch(id, visits, playMode);
    }

    void report(const std::string& id) {
        stopAndJoin();
        if (!cacheMatches()) return respond(id, true, "done visits=0");
        const int turn = state_.side();
        sendInfo(id, cache_, turn, cache_.elapsedMs);
        respond(id, true, "done visits=" + std::to_string(cache_.stats.nodes));
    }

    void sendInfo(const std::string& id, const SearchResult& result, int turn, int elapsed) {
        std::ostringstream out;
        out << '{';
        out << "\"engine\":\"" << kEngineName << '"';
        out << ",\"mode\":\"" << mode_->name << '"';
        out << ",\"turn\":\"" << (turn == 0 ? "red" : "black") << '"';
        out << ",\"backend\":\"cpu\"";
        out << ",\"visits\":" << result.stats.nodes;
        out << ",\"nodes\":" << result.stats.nodes;
        out << ",\"depth\":" << result.depth;
        out << ",\"proven\":" << (result.exact ? "true" : "false");
        out << ",\"has_score\":true";
        out << ",\"score\":" << number(result.score, 3);
        out << ",\"best\":" << quoted(moveName(result.best));
        out << ",\"elapsed_ms\":" << elapsed;
        out << ",\"a_input\":0";
        out << ",\"pv\":" << pvArray(result.pv);
        out << '}';
        sendLine((id.empty() ? std::string() : id + " ") + "info " + out.str());
    }

    void respond(const std::string& id, bool ok, const std::string& text) {
        std::string line;
        if (!id.empty()) line += id + " ";
        line += ok ? "= " : "? ";
        line += text;
        sendLine(line);
    }

    void sendLine(const std::string& line) {
        std::lock_guard<std::mutex> lock(outputMutex_);
        std::cout << line << '\n';
        std::cout.flush();
    }

    void stopAndJoin() {
        if (!worker_.joinable()) return;
        stopRequested_.store(true, std::memory_order_relaxed);
        searcher_.requestStop();
        worker_.join();
        stopRequested_.store(false, std::memory_order_relaxed);
    }

    State state_;
    Ruleset ruleset_ = kDefaultRuleset;
    EvalParams params_;
    const Mode* mode_ = &kModes[3];
    double aValue_ = 1.0;
    int visits_ = 512;
    std::atomic<int> timeMs_{1000};

    Searcher searcher_;
    std::thread worker_;
    std::atomic<bool> stopRequested_{false};
    bool quit_ = false;
    std::mutex outputMutex_;

    SearchResult cache_;
    bool cacheValid_ = false;
    std::uint64_t cacheKey_ = 0;
    std::string cacheMode_;
    double cacheA_ = 0.0;
    int cacheRuleset_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::ios::sync_with_stdio(false);
    Session session;
    return session.run();
}
