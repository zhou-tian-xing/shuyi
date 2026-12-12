#include "protocol.h"

#include "shuyi/format.h"
#include "shuyi/protocol_json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace numerith {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kProtocolVersion = 2;
constexpr const char* kEngineVersion = "0.1.0-onnx";

std::string trim(std::string value) {
    while (!value.empty() && (value.back() == '\r' || value.back() == '\n' || value.back() == ' ' ||
                              value.back() == '\t')) {
        value.pop_back();
    }
    std::size_t start = 0;
    while (start < value.size() && (value[start] == ' ' || value[start] == '\t')) ++start;
    return value.substr(start);
}

std::string lower(std::string value) {
    for (char& c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

bool parsePlayer(const std::string& text, shuyi::Player& player) {
    const std::string t = lower(text);
    if (t == "red" || t == "r") {
        player = shuyi::Player::Red;
        return true;
    }
    if (t == "black" || t == "b") {
        player = shuyi::Player::Black;
        return true;
    }
    return false;
}

const char* sideName(shuyi::Player player) {
    return player == shuyi::Player::Red ? "red" : "black";
}

std::string moveToken(shuyi::Move move) {
    if (shuyi::isPass(move)) return "pass";
    return shuyi::squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
}

long long elapsedMs(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

}  // namespace

ProtocolSession::ProtocolSession(std::string modelPath, std::string runtimeDir,
                                 ScoreMctsConfig config, int threads, OnnxBackend backend)
    : config_(config),
      modelPath_(std::move(modelPath)),
      runtimeDir_(std::move(runtimeDir)),
      threads_(threads),
      backend_(backend) {
    position_.setRuleset(config_.ruleset);
    net_ = std::make_shared<OnnxNet>();
    if (!modelPath_.empty()) {
        std::string error;
        if (!net_->load(modelPath_, &error, runtimeDir_, threads_, backend_)) {
            loadError_ = error;
        }
    }
    rebuildEngine();
}

ProtocolSession::~ProtocolSession() { stopAndJoin(); }

void ProtocolSession::writeLine(const std::string& text) {
    std::lock_guard<std::mutex> lock(outputMutex_);
    std::cout << text << '\n';
    std::cout.flush();
}

void ProtocolSession::respond(const std::string& id, bool ok, const std::string& text) {
    std::string line;
    if (!id.empty()) {
        line += id;
        line += ' ';
    }
    line += ok ? "= " : "? ";
    line += text;
    writeLine(line);
}

void ProtocolSession::rebuildEngine() {
    engine_ = std::make_unique<ScoreMcts>(net_, config_);
}

bool ProtocolSession::reloadModel(const std::string& path, std::string* error) {
    auto fresh = std::make_shared<OnnxNet>();
    if (!fresh->load(path, error, runtimeDir_, threads_, backend_)) return false;
    net_ = std::move(fresh);
    modelPath_ = path;
    loadError_.clear();
    rebuildEngine();
    return true;
}

bool ProtocolSession::ensureReady(std::string* error) const {
    if (!net_ || !net_->loaded()) {
        if (error) *error = loadError_.empty() ? "no ONNX model loaded: set_model <path>" : loadError_;
        return false;
    }
    if (!engine_) {
        if (error) *error = "no search engine";
        return false;
    }
    return true;
}

void ProtocolSession::stopAndJoin() {
    stop_.store(true, std::memory_order_relaxed);
    if (worker_.joinable()) worker_.join();
    stop_.store(false, std::memory_order_relaxed);
}

void ProtocolSession::handle(const std::string& raw) {
    const std::string line = trim(raw);
    if (line.empty() || line[0] == '#') return;

    std::istringstream input(line);
    std::string token;
    input >> token;
    id_.clear();
    const bool numeric = !token.empty() &&
                         std::all_of(token.begin(), token.end(),
                                     [](char c) { return c >= '0' && c <= '9'; });
    if (numeric) {
        id_ = token;
        if (!(input >> token)) {
            respond(false, "missing command");
            return;
        }
    }
    const std::string command = lower(token);

    if (command == "protocol_version") return respond(true, std::to_string(kProtocolVersion));
    if (command == "name") return respond(true, "NumerithOnnx");
    if (command == "version") return respond(true, kEngineVersion);
    if (command == "list_commands") {
        return respond(true,
                       "protocol_version name version list_commands capabilities boardsize "
                       "ruleset clear_board play genmove analyze stop set_engine set_backend "
                       "set_model set_visits set_time set_a set_cpuct bench selfplay quit");
    }
    if (command == "capabilities") return cmdCapabilities();
    if (command == "quit") {
        stopAndJoin();
        respond(true, "");
        quit_ = true;
        return;
    }
    if (command == "stop") {
        stopAndJoin();
        return respond(true, "stopped");
    }
    if (command == "boardsize") {
        int size = 0;
        if (!(input >> size)) return respond(false, "usage: boardsize 9");
        if (size != shuyi::kSize) {
            return respond(false, "unsupported boardsize " + std::to_string(size) +
                                      ": this engine plays 9x9 only");
        }
        return respond(true, "");
    }
    if (command == "clear_board") {
        stopAndJoin();
        position_.reset();
        rebuildEngine();
        return respond(true, "");
    }
    if (command == "ruleset") {
        std::string value;
        if (!(input >> value)) return respond(true, shuyi::rulesetName(position_.ruleset()));
        if (position_.stones() != 0) {
            return respond(false, "the ruleset can only change before the first move");
        }
        stopAndJoin();
        shuyi::Ruleset parsed = position_.ruleset();
        if (!shuyi::parseRuleset(lower(value), parsed)) {
            return respond(false, "usage: ruleset [classic|blocking|nopass]");
        }
        position_.setRuleset(parsed);
        rebuildEngine();
        return respond(true, shuyi::rulesetName(parsed));
    }
    if (command == "set_engine") {
        std::string name;
        if (!(input >> name)) return respond(false, "usage: set_engine <onnx|mcts_score>");
        name = lower(name);
        if (name != "onnx" && name != "mcts_score" && name != "mcts_nn" && name != "mcts-score") {
            return respond(false, "this build only has the ONNX score engine");
        }
        return respond(true, "mcts_score");
    }
    if (command == "set_backend") {
        std::string name;
        if (!(input >> name)) return respond(false, "usage: set_backend <cuda|cpu|auto|onnx>");
        name = lower(name);
        OnnxBackend requested = OnnxBackend::Auto;
        if (name == "cuda") requested = OnnxBackend::Cuda;
        else if (name == "cpu") requested = OnnxBackend::Cpu;
        else if (name == "auto" || name == "onnx") requested = OnnxBackend::Auto;
        else return respond(false, "backend must be cuda, cpu, auto or onnx");
        stopAndJoin();
        const OnnxBackend previous = backend_;
        backend_ = requested;
        if (!modelPath_.empty()) {
            std::string error;
            auto fresh = std::make_shared<OnnxNet>();
            if (!fresh->load(modelPath_, &error, runtimeDir_, threads_, backend_)) {
                backend_ = previous;
                return respond(false, error);
            }
            net_ = std::move(fresh);
            loadError_.clear();
            rebuildEngine();
            return respond(true, net_->provider());
        }
        return respond(true, requested == OnnxBackend::Cpu
                                 ? "cpu"
                                 : (requested == OnnxBackend::Cuda ? "cuda" : "auto"));
    }
    if (command == "set_model") {
        std::string path;
        std::getline(input, path);
        path = trim(path);
        if (path.empty()) return respond(false, "usage: set_model <path to .onnx>");
        stopAndJoin();
        std::string error;
        if (!reloadModel(path, &error)) return respond(false, error);
        return respond(true, path + " (ONNX score model, " + net_->provider() + ")");
    }
    if (command == "set_visits") {
        int visits = 0;
        if (!(input >> visits)) return respond(false, "usage: set_visits <n>");
        if (visits < 0) return respond(false, "visits must be >= 0");
        defaultVisits_ = visits;
        return respond(true, visits > 0 ? std::to_string(visits) : std::string("off"));
    }
    if (command == "set_time") {
        int ms = 0;
        if (!(input >> ms)) return respond(false, "usage: set_time <milliseconds>");
        if (ms < 0) return respond(false, "time must be >= 0");
        timeLimitMs_ = ms;
        return respond(true, std::to_string(ms));
    }
    if (command == "set_a") {
        double value = 0.0;
        if (!(input >> value) || !std::isfinite(value)) return respond(false, "usage: set_a <value>");
        stopAndJoin();
        config_.aValue = value;
        rebuildEngine();
        std::ostringstream formatted;
        formatted << value;
        return respond(true, formatted.str());
    }
    if (command == "set_cpuct") {
        double value = 0.0;
        if (!(input >> value) || !std::isfinite(value) || value < 0.0) {
            return respond(false, "usage: set_cpuct <value >= 0>");
        }
        stopAndJoin();
        config_.cpuct = value;
        rebuildEngine();
        std::ostringstream formatted;
        formatted << value;
        return respond(true, formatted.str());
    }
    if (command == "play") {
        std::string color;
        std::string vertex;
        if (!(input >> color >> vertex)) {
            return respond(false, "usage: play <red|black> <a1..i9> <1..9>|pass");
        }
        shuyi::Player player;
        if (!parsePlayer(color, player)) {
            return respond(false, "usage: play <red|black> <a1..i9> <1..9>|pass");
        }
        if (player != position_.sideToMove()) {
            return respond(false, std::string("wrong side to move: it is ") +
                                      sideName(position_.sideToMove()) + "'s turn");
        }
        stopAndJoin();
        shuyi::Move move{};
        if (lower(vertex) == "pass") {
            if (!position_.pass()) {
                return respond(false, "pass is only legal when no placement is legal");
            }
            move = shuyi::Move(shuyi::kPassCell, shuyi::kPassNumber);
        } else {
            int number = 0;
            int cell = 0;
            if (!shuyi::parseSquare(vertex, cell) || !(input >> number) || number < 1 || number > 9) {
                return respond(false, "usage: play <red|black> <a1..i9> <1..9>|pass");
            }
            move = shuyi::Move(cell, number);
            if (!position_.play(move)) return respond(false, "illegal move " + moveToken(move));
        }
        if (engine_) engine_->onPlay(position_, move);
        return respond(true, "");
    }
    if (command == "genmove") {
        std::string rest;
        std::getline(input, rest);
        return cmdAnalyze(rest, true);
    }
    if (command == "analyze") {
        std::string rest;
        std::getline(input, rest);
        return cmdAnalyze(rest, false);
    }
    if (command == "bench") {
        std::string rest;
        std::getline(input, rest);
        return cmdBench(rest);
    }
    if (command == "selfplay") {
        std::string rest;
        std::getline(input, rest);
        return cmdSelfplay(rest);
    }

    respond(false, "unknown command: " + command);
}

void ProtocolSession::cmdCapabilities() {
    const bool model = net_ && net_->loaded();
    const bool cuda = model && net_->cudaActive();
    const std::string backend = model ? net_->provider() : "cpu";
    std::ostringstream out;
    out << "engine=numerith_onnx proto=" << kProtocolVersion << " cuda=" << (cuda ? 1 : 0)
        << " backend=" << backend
        << " rulesets=classic,blocking,nopass visits=1 stream=1 json=1"
        << " model=" << (model ? 1 : 0)
        // KataGo-architecture models read A as a global input; the external
        // score model does not, and A is applied to its output only.
        << " a_input=" << ((model && net_->katagoContract()) ? 1 : 0)
        << " cpuct=" << config_.cpuct
        << " threads=" << (model ? net_->threads() : threads_);
    respond(true, out.str());
}

void ProtocolSession::cmdAnalyze(const std::string& args, bool playMode) {
    std::istringstream input(args);
    std::string color;
    if (!(input >> color)) {
        return respond(false, playMode ? "usage: genmove <red|black> [visits]"
                                       : "usage: analyze <red|black> [visits] [interval <ms>]");
    }
    shuyi::Player player;
    if (!parsePlayer(color, player)) return respond(false, "unknown colour: " + color);
    if (player != position_.sideToMove()) {
        return respond(false, std::string("wrong side to move: it is ") +
                                  sideName(position_.sideToMove()) + "'s turn");
    }
    if (position_.gameOver()) return respond(false, "game is over");

    int visits = defaultVisits_;
    int interval = 100;
    std::string token;
    while (input >> token) {
        if (lower(token) == "interval") {
            if (!(input >> interval) || interval < 1 || interval > 60000) {
                return respond(false, "interval must be 1..60000 milliseconds");
            }
            continue;
        }
        const bool numeric = std::all_of(token.begin(), token.end(),
                                         [](char c) { return c >= '0' && c <= '9'; });
        if (!numeric || token.size() > 9) return respond(false, "unexpected argument: " + token);
        visits = std::stoi(token);
    }
    if (visits < 0) return respond(false, "visits must be >= 0");

    stopAndJoin();
    std::string error;
    if (!ensureReady(&error)) return respond(false, error);

    const shuyi::Position snapshot = position_;
    ScoreMcts* engine = engine_.get();
    const std::string id = id_;
    const std::string turn = sideName(snapshot.sideToMove());
    const std::string tag = net_->modelName();
    const std::string backend = net_->provider();
    const bool analysisMode = !playMode;
    const int timeLimit =
        (analysisMode && visits == 0) ? 0 : (visits > 0 ? 0 : timeLimitMs_);

    worker_ = std::thread([this, snapshot, engine, id, turn, tag, backend, analysisMode, visits,
                           interval, timeLimit]() {
        const Clock::time_point started = Clock::now();
        shuyi::SearchRequest request;
        request.visits = visits;
        request.reportIntervalMs = interval;
        request.timeLimitMs = timeLimit;
        request.stop = &stop_;
        request.onUpdate = [&](const shuyi::Analysis& update) {
            std::string line;
            if (!id.empty()) line += id + " ";
            line += "info ";
            line += shuyi::analysisJson(update, backend, turn, elapsedMs(started), tag, false);
            writeLine(line);
        };

        const shuyi::Analysis last = engine->search(snapshot, request);
        const bool stopped = stop_.load(std::memory_order_relaxed);
        if (!analysisMode) {
            if (stopped) {
                respond(id, true, "stopped");
            } else if (!last.valid) {
                const std::string reason = engine->lastError();
                respond(id, false, reason.empty() ? "no legal move"
                                                  : "no legal move: " + reason);
            } else if (shuyi::isPass(last.best)) {
                respond(id, true, "pass");
            } else {
                respond(id, true, shuyi::squareName(last.best.cell) + " " +
                                      std::to_string(static_cast<int>(last.best.number)));
            }
        } else if (stopped) {
            respond(id, true, "stopped");
        } else if (!last.valid) {
            const std::string reason = engine->lastError();
            respond(id, false, reason.empty() ? "search is not available in this position"
                                              : reason);
        } else {
            std::ostringstream out;
            out << "done visits=" << last.visits
                << " proven=" << (last.proven ? 1 : 0)
                << " elapsed_ms=" << elapsedMs(started);
            respond(id, true, out.str());
        }
    });
}

void ProtocolSession::cmdBench(const std::string& args) {
    std::istringstream input(args);
    int visits = defaultVisits_;
    std::string token;
    if (input >> token) {
        const bool numeric = std::all_of(token.begin(), token.end(),
                                         [](char c) { return c >= '0' && c <= '9'; });
        if (!numeric) return respond(false, "usage: bench [visits]");
        visits = std::stoi(token);
    }
    if (visits < 1) return respond(false, "bench needs a visit budget >= 1");
    stopAndJoin();
    std::string error;
    if (!ensureReady(&error)) return respond(false, error);

    ScoreMcts fresh(net_, config_);
    shuyi::Position board;
    board.setRuleset(position_.ruleset());
    for (int ply = 0; ply < 6 && !board.gameOver(); ++ply) {
        const std::vector<shuyi::Move> moves = board.searchMoves();
        if (moves.empty()) break;
        if (!board.play(moves[static_cast<std::size_t>(ply * 7) % moves.size()])) break;
    }
    const Clock::time_point started = Clock::now();
    shuyi::SearchRequest request;
    request.visits = visits;
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = fresh.search(board, request);
    const long long ms = std::max<long long>(1, elapsedMs(started));
    const double seconds = static_cast<double>(ms) / 1000.0;
    std::ostringstream vps;
    vps << std::fixed << std::setprecision(1)
        << static_cast<double>(analysis.visits) / seconds;
    std::ostringstream out;
    out << "visits=" << analysis.visits << " time_ms=" << ms
        << " visits_per_second=" << vps.str()
        << " engine=mcts_score backend=" << net_->provider() << " nn=" << net_->modelName()
        << " cpuct=" << config_.cpuct;
    respond(true, out.str());
}

void ProtocolSession::cmdSelfplay(const std::string& args) {
    std::istringstream input(args);
    int games = 1;
    int visits = defaultVisits_;
    if (!(input >> games)) games = 1;
    if (!(input >> visits)) visits = defaultVisits_;
    if (games < 1) return respond(false, "usage: selfplay <games> [visits]");
    if (visits < 1) return respond(false, "selfplay needs a visit budget >= 1");
    stopAndJoin();
    std::string error;
    if (!ensureReady(&error)) return respond(false, error);

    int red = 0;
    int black = 0;
    int draw = 0;
    long long plies = 0;
    for (int game = 0; game < games; ++game) {
        shuyi::Position board;
        board.setRuleset(position_.ruleset());
        ScoreMcts fresh(net_, config_);
        while (!board.gameOver()) {
            shuyi::SearchRequest request;
            request.visits = visits;
            request.timeLimitMs = 0;
            request.reportIntervalMs = 1000000;
            const shuyi::Analysis move = fresh.search(board, request);
            if (!move.best.valid()) break;
            if (!board.play(move.best)) break;
            fresh.onPlay(board, move.best);
        }
        plies += board.ply();
        const shuyi::Outcome outcome = board.outcome(config_.aValue);
        if (outcome == shuyi::Outcome::RedWin) ++red;
        else if (outcome == shuyi::Outcome::BlackWin) ++black;
        else ++draw;
    }
    std::ostringstream out;
    out << "games=" << games << " red=" << red << " black=" << black << " draw=" << draw
        << " avg_ply=" << (games > 0 ? static_cast<double>(plies) / games : 0.0)
        << " visits=" << visits << " engine=mcts_score backend=" << net_->provider();
    respond(true, out.str());
}

}  // namespace numerith
