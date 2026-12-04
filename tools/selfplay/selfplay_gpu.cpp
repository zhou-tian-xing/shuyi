// Native C++/CUDA search driver: self-play, one-ply value scan, GPU arena,
// and a forward-throughput benchmark.
//
// Why this file exists
// --------------------
// The engine's tree lives in C++ and every simulation needs exactly one neural
// evaluation, so the only sane design is: descend one leaf per game, evaluate
// all leaves of the tick in ONE batched CUDA call, expand and back up.  There is
// no Python and no per-simulation host round trip anywhere in here.
//
// The search budget is always a visit count (--visits), never a time limit: a
// time limit silently degrades into "11 simulations on a slow machine", which
// produces policy targets that are pure noise (target entropy == uniform
// entropy, max probability below uniform).  That is how two generations were
// wasted, so time is not an option here at all.
//
// Modes
// -----
//   selfplay  MCTS self-play with the given model, writes a SYSELF2 shard
//   oneply    full-width one-ply value scan: every legal move is evaluated and
//             the policy target is softmax((Q - max Q) / T).  Branching at the
//             start of the game is 729 (81 cells x 9 numbers), so a tree search
//             with a few hundred visits cannot produce a learnable target until
//             the prior is already informative.  This mode bootstraps it.
//   match     A vs B arena, colours alternating, argmax moves, GPU evaluation
//   bench     forward throughput sweep, used to size --batch-games
#include "shuyi/engine.h"
#include "shuyi/nn.h"
#include "shuyi/nn_cuda.h"
#include "shuyi/nn_cuda_v5.h"
#include "shuyi/nn_v5.h"
#include "shuyi/io.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace shuyi;

namespace {

// v3 added the rule-set byte; v4 appends the game's final score to every sample,
// which is the target of the score head.  v5 appends the search's own root value
// at the moment the move was chosen: it is what lets the trainer build KataGo's
// short-horizon value targets (the exponentially weighted average of the next
// turns' search values), which the final outcome alone cannot provide.
constexpr char kMagic[8] = {'S', 'Y', 'S', 'E', 'L', 'F', '7', '\0'};
constexpr std::uint32_t kVersion = 7;
constexpr int kMaxPlies = 54;
constexpr int kNumbers = 9;
constexpr int kMoves = kCells * kNumbers; // 729

struct Node {
    std::array<std::int8_t, kCells> board{};
    std::array<std::uint8_t, 18> rem{};
    std::int16_t raw = 0;
    std::uint8_t ply = 0;    // turns played, passes included
    std::uint8_t side = 0;
    std::uint8_t stones = 0; // stones placed (0..54)
    std::uint8_t passes = 0; // consecutive passes, 2 ends the game
};

// The rule set is fixed for the whole process (one run, one rule set).  Node is
// copied through the tree by value, so carrying the rule set inside it would
// cost more than this one global, and there is exactly one player of the game.
Ruleset g_ruleset = kDefaultRuleset;
bool hasPlacement(const Node& node);  // defined after blockingReach

// A game ends when all 54 stones are placed or both sides passed in a row.  Under
// NoPass it also ends the moment the side to move has no placement at all.
bool terminalState(const Node& node) {
    if (node.stones >= kMaxPlies || node.passes >= 2) return true;
    return !rulesetHasPass(g_ruleset) && !hasPlacement(node);
}

struct Edge {
    float prior = 0.0f;
    float visits = 0.0f;
    float value = 0.0f;   // sum of win probabilities, side-to-move perspective
    float score = 0.0f;   // sum of expected margins, same perspective
    int child = -1;
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<int> firstEdge;
    std::vector<int> edgeCount;
    std::vector<int> nodeVisits;
    std::vector<Edge> edges;
    std::vector<Move> move;
    std::vector<std::uint8_t> terminal;

    void reset(const Node& root) {
        nodes.assign(1, root);
        firstEdge.assign(1, 0);
        edgeCount.assign(1, 0);
        nodeVisits.assign(1, 0);
        terminal.assign(1, 0);
        edges.clear();
        move.clear();
    }

    int newNode(const Node& node) {
        const int index = static_cast<int>(nodes.size());
        nodes.push_back(node);
        firstEdge.push_back(0);
        edgeCount.push_back(0);
        nodeVisits.push_back(0);
        terminal.push_back(0);
        return index;
    }
};

struct Options {
    std::string mode = "selfplay";
    int games = 100;
    int batchGames = 128;
    int visits = 1024;
    int visitsB = 0; // 0 = same as `visits`; otherwise side B gets its own budget
    int rootK = 32;   // 0 = no truncation at the root (full width)
    int topK = 16;    // 0 = no truncation inside the tree
    int opening = 2;
    int tempMoves = 12;
    int chunk = 1024;
    int threads = 0; // 0 = all hardware threads
    // Independent game groups, each on its own thread with its own model
    // instance and CUDA stream.  With one group the CPU halves of a tick
    // (descend / expand) run while the GPU is idle and the GPU idles while the
    // CPU walks the trees; two groups overlap those halves across threads.
    int groups = 1;
    bool stats = false;      // per-phase timing of a tick
    Ruleset ruleset = kDefaultRuleset;
    double temperature = 1.0;
    double oneplyTemperature = 0.05; // used when --oneply-temp-scale is 0
    double oneplyTempScale = 0.5;    // T = scale * std(Q) over the legal moves
    double noise = 0.25;
    double dirichlet = 0.3;
    double cpuct = 1.5;
    double komi = 1.0;
    // What the search maximises on an edge, the same three modes the engine
    // reads from shuyi.cfg.  Self-play used to always use the win probability;
    // if the engine ships a different definition, the data it generates has to
    // come from the same one, or the value head is taught the wrong ranking.
    std::string utility = "winloss";   // winloss | mixed | score
    double utilityScore = 0.35;        // `mixed`: weight of the margin term
    double utilityScale = 3.0;         // points at which tanh(margin/scale) = 0.76
    // `--mode match` 可以让 B 侧单独用一套效用。引擎的 `search.utility` 是启动
    // 配置，所以“混合 vs 纯目差”这种比较只能在同一个进程里按边给参数：两边本来
    // 就是同一份搜索代码，差别只有 edgeUtility 和 cpuct，而 cpuct 必须跟着 Q 的
    // 量级走（score 模式的 Q 是目差/scale，用 1.5 会把访问摊平）。空/负数 = 与 A 相同。
    std::string utilityB;              // winloss | mixed | score (empty = same as A)
    double utilityScoreB = -1.0;       // <0 = same as A
    double utilityScaleB = 0.0;        // <=0 = same as A
    double cpuctB = 0.0;               // <=0 = same as A
    // Per-generation A for self-play.  A game played at A teaches the network
    // what a game at that A looks like; relabelling a game played at 0.5 can
    // only fake the other points.  A group takes one value each (a group shares
    // one evaluator, and A is an evaluator input), so a shard ends up with all of
    // them, and the row records which one it was.
    std::vector<double> aValues;
    // KataGo's policy surprise weighting: half of the per-game write budget is
    // spread uniformly, the other half proportionally to how much the search
    // disagreed with the root prior.  A game keeps its total row count; only the
    // distribution of those rows across positions changes.
    double surpriseWeight = 0.5;
    double surpriseCap = 6.0;  // no single position may become this many rows
    std::uint64_t seed = 20261122;
    std::string model;
    std::string modelB;
    std::string nameA = "A";
    std::string nameB = "B";
    // --model-b random: side B plays uniform-random moves (the Elo anchor).
    bool randomB = false;
    std::string out = "data/selfplay.bin";
    std::string jsonOut;
    std::string csvOut;
    std::string dumpFeatures;
    bool check = false;
};

// Edge value under the configured utility.  Same formula as the engine's
// edgeUtility, so a self-play move and an engine move at the same position mean
// the same thing -- which is the point: the search that generates the data has
// to rank moves the way the search that uses the data does.
double edgeUtility(const Edge& edge, const Options& o) {
    const double win = edge.visits > 0.0f ? edge.value / edge.visits : 0.5;
    if (o.utility == "winloss") return win;
    const double margin = edge.visits > 0.0f ? edge.score / edge.visits : 0.0;
    if (o.utility == "score") return margin / (o.utilityScale > 0.0 ? o.utilityScale : 1.0);
    const double scale = o.utilityScale > 0.0 ? o.utilityScale : 1.0;
    const double s = 0.5 + 0.5 * std::tanh(margin / scale);
    const double w = 1.0;                                        // utility.winloss
    const double sw = o.utilityScore >= 0.0 ? o.utilityScore : 0.0;
    if (w + sw <= 0.0) return win;
    return (w * win + sw * s) / (w + sw);
}

void usage() {
    std::cout
        << "usage: shuyi_selfplay_gpu --model PATH [options]\n"
        << "\n"
        << "  --mode selfplay|oneply|match|bench   (default selfplay)\n"
        << "  --model PATH         model for selfplay/oneply, side A for match\n"
        << "  --model-b PATH       side B model (match)\n"
        << "  --games N            number of games\n"
        << "  --batch-games N      games evaluated per CUDA call\n"
        << "  --visits N           simulations per move (selfplay/match)\n"
        << "  --root-k N           root candidates kept, 0 = all legal moves\n"
        << "  --top-k N            interior candidates kept, 0 = all legal moves\n"
        << "  --komi X             points added to Red's raw score\n"
        << "  --opening N          random opening plies\n"
        << "  --temp T / --temp-moves N   self-play temperature schedule\n"
        << "  --noise W / --dirichlet A   Dirichlet root noise\n"
        << "  --cpuct C            PUCT constant\n"
        << "  --utility M / --utility-score F / --utility-scale S\n"
        << "                       what an edge is ranked by: winloss | mixed | score\n"
        << "  --utility-b M / --utility-score-b F / --utility-scale-b S / --cpuct-b C\n"
        << "                       side B's own set in --mode match (default: A's)\n"
        << "  --surprise-weight W  share of the write budget spread by policy surprise\n"
        << "                       (0 = one row per position, 0.5 = KataGo default)\n"
        << "  --oneply-temp T      softmax temperature for oneply targets\n"
        << "  --chunk N            positions per CUDA call inside one batch\n"
        << "  --groups N           concurrent game groups (default 1); each group runs\n"
        << "                       one CUDA batch and overlaps the other's CPU phases\n"
        << "  --out PATH           shard path (selfplay/oneply)\n"
        << "  --json PATH / --csv PATH   match results\n"
        << "  --seed N\n"
        << "  --check              rule parity + CUDA vs CPU reference\n"
        << "  --dump-features PATH write feature planes for the layout test\n";
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&](const char* name) {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--help" || arg == "-h") {
            usage();
            return false;
        } else if (arg == "--mode") {
            o.mode = next("--mode");
        } else if (arg == "--model") {
            o.model = next("--model");
        } else if (arg == "--model-b") {
            o.modelB = next("--model-b");
        } else if (arg == "--name-a") {
            o.nameA = next("--name-a");
        } else if (arg == "--name-b") {
            o.nameB = next("--name-b");
        } else if (arg == "--games") {
            o.games = std::max(1, std::stoi(next("--games")));
        } else if (arg == "--batch-games") {
            o.batchGames = std::clamp(std::stoi(next("--batch-games")), 1, 8192);
        } else if (arg == "--visits") {
            o.visits = std::max(1, std::stoi(next("--visits")));
        } else if (arg == "--visits-b") {
            o.visitsB = std::max(1, std::stoi(next("--visits-b")));
        } else if (arg == "--root-k") {
            o.rootK = std::max(0, std::stoi(next("--root-k")));
        } else if (arg == "--top-k") {
            o.topK = std::max(0, std::stoi(next("--top-k")));
        } else if (arg == "--opening") {
            o.opening = std::max(0, std::stoi(next("--opening")));
        } else if (arg == "--temp-moves") {
            o.tempMoves = std::max(0, std::stoi(next("--temp-moves")));
        } else if (arg == "--ruleset") {
            if (!parseRuleset(next("--ruleset"), o.ruleset)) {
                std::cerr << "--ruleset must be classic, blocking or nopass" << std::endl;
                return false;
            }
        } else if (arg == "--stats") {
            o.stats = true;
        } else if (arg == "--threads") {
            o.threads = std::max(1, std::stoi(next("--threads")));
        } else if (arg == "--groups") {
            o.groups = std::clamp(std::stoi(next("--groups")), 1, 16);
        } else if (arg == "--chunk") {
            o.chunk = std::clamp(std::stoi(next("--chunk")), 64, 65536);
        } else if (arg == "--temperature" || arg == "--temp") {
            o.temperature = std::stod(next("--temperature"));
        } else if (arg == "--oneply-temp") {
            o.oneplyTemperature = std::stod(next("--oneply-temp"));
            o.oneplyTempScale = 0.0;
        } else if (arg == "--oneply-temp-scale") {
            o.oneplyTempScale = std::stod(next("--oneply-temp-scale"));
        } else if (arg == "--noise") {
            o.noise = std::stod(next("--noise"));
        } else if (arg == "--surprise-weight") {
            o.surpriseWeight = std::stod(next("--surprise-weight"));
        } else if (arg == "--dirichlet") {
            o.dirichlet = std::stod(next("--dirichlet"));
        } else if (arg == "--utility") {
            o.utility = next("--utility");
            if (o.utility != "winloss" && o.utility != "mixed" && o.utility != "score") {
                std::fprintf(stderr, "--utility must be winloss, mixed or score");
                std::fputc(10, stderr);
                return 2;
            }
        } else if (arg == "--utility-score") {
            o.utilityScore = std::stod(next("--utility-score"));
        } else if (arg == "--utility-scale") {
            o.utilityScale = std::stod(next("--utility-scale"));
        } else if (arg == "--utility-b") {
            o.utilityB = next("--utility-b");
            if (o.utilityB != "winloss" && o.utilityB != "mixed" && o.utilityB != "score") {
                std::fprintf(stderr, "--utility-b must be winloss, mixed or score");
                std::fputc(10, stderr);
                return 2;
            }
        } else if (arg == "--utility-score-b") {
            o.utilityScoreB = std::stod(next("--utility-score-b"));
        } else if (arg == "--utility-scale-b") {
            o.utilityScaleB = std::stod(next("--utility-scale-b"));
        } else if (arg == "--cpuct-b") {
            o.cpuctB = std::stod(next("--cpuct-b"));
        } else if (arg == "--cpuct") {
            o.cpuct = std::stod(next("--cpuct"));
        } else if (arg == "--komi") {
            o.komi = std::stod(next("--komi"));
        } else if (arg == "--a-values") {
            o.aValues.clear();
            std::string list = next("--a-values");
            std::size_t begin = 0;
            while (begin <= list.size()) {
                const std::size_t comma = list.find(',', begin);
                const std::string item =
                    list.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
                if (!item.empty()) o.aValues.push_back(std::stod(item));
                if (comma == std::string::npos) break;
                begin = comma + 1;
            }
            if (o.aValues.empty()) {
                std::cerr << "--a-values needs at least one number\n";
                return 1;
            }
        } else if (arg == "--seed") {
            o.seed = std::stoull(next("--seed"));
        } else if (arg == "--out") {
            o.out = next("--out");
        } else if (arg == "--json") {
            o.jsonOut = next("--json");
        } else if (arg == "--csv") {
            o.csvOut = next("--csv");
        } else if (arg == "--dump-features") {
            o.dumpFeatures = next("--dump-features");
        } else if (arg == "--check") {
            o.check = true;
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (o.model.empty() && o.mode != "random") {
        std::cerr << "--model is required\n";
        return false;
    }
    if (o.mode == "match" && o.modelB.empty()) {
        std::cerr << "--model-b is required for --mode match\n";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- rules ---

std::array<int, 5> crossOf(int cell) {
    const int x = cell % 9;
    const int y = cell / 9;
    std::array<int, 5> cells{};
    int n = 0;
    cells[n++] = cell;
    if (x > 0) cells[n++] = cell - 1;
    if (x < 8) cells[n++] = cell + 1;
    if (y > 0) cells[n++] = cell - 9;
    if (y < 8) cells[n++] = cell + 9;
    while (n < 5) cells[n++] = -1; // unique cells only: duplicates would double count
    return cells;
}

int scoreSign(const std::array<std::int8_t, kCells>& board, int cell) {
    if (cell < 0) return 0;
    const int x = cell % 9;
    const int y = cell / 9;
    int redMax = 0;
    int blackMax = 0;
    const auto add = [&](int xx, int yy) {
        if (xx < 0 || xx > 8 || yy < 0 || yy > 8) return;
        const int v = board[yy * 9 + xx];
        if (v > 0) redMax = std::max<int>(redMax, v);
        else if (v < 0) blackMax = std::max<int>(blackMax, -v);
    };
    add(x, y);
    add(x - 1, y);
    add(x + 1, y);
    add(x, y - 1);
    add(x, y + 1);
    return (redMax > blackMax) - (redMax < blackMax);
}

Node makeStart() {
    Node node;
    node.rem.fill(3);
    node.stones = 0;
    node.passes = 0;
    return node;
}

// Largest opposing number in the four orthogonal neighbours of `cell`.
int blockingReach(const Node& node, int cell) {
    const int x = cell % 9;
    const int y = cell / 9;
    const int mySign = (node.side == 0) ? 1 : -1;
    int reach = 0;
    const auto consider = [&](int xx, int yy) {
        if (xx < 0 || xx > 8 || yy < 0 || yy > 8) return;
        const int v = node.board[yy * 9 + xx];
        if (v == 0 || v * mySign > 0) return; // empty or my own
        reach = std::max(reach, v > 0 ? v : -v);
    };
    consider(x - 1, y);
    consider(x + 1, y);
    consider(x, y - 1);
    consider(x, y + 1);
    return reach;
}

bool play(Node& node, Move mv, Ruleset ruleset);

// Is any (cell, number) placement legal for the side to move?
bool hasPlacement(const Node& node) {
    if (node.stones >= kMaxPlies) return false;
    const int side = node.side;
    int largest = 0;
    for (int number = kNumbers; number >= 1; --number) {
        if (node.rem[side * 9 + (number - 1)] > 0) {
            largest = number;
            break;
        }
    }
    if (largest == 0) return false;
    for (int cell = 0; cell < kCells; ++cell) {
        if (node.board[cell] != 0) continue;
        if (!rulesetBlocks(g_ruleset) || largest > blockingReach(node, cell)) return true;
    }
    return false;
}

// Forced pass: the side to move has no placement but the game goes on.
[[noreturn]] void noMoveError() {
    std::fprintf(stderr, "no legal move and the ruleset has no pass (ruleset %s)\n",
                 rulesetName(g_ruleset));
    std::abort();
}

bool passTurn(Node& node) {
    // NoPass has no pass: a position with no placement is terminal, so reaching
    // here under that rule set means terminalState() and the move generator
    // disagree.  Callers turn the false return into a hard error.
    if (!rulesetHasPass(g_ruleset)) return false;
    ++node.ply;
    ++node.passes;
    node.side = static_cast<std::uint8_t>(node.ply & 1);
    return true;
}

bool applyMove(Node& node, Move mv, Ruleset ruleset) {
    if (mv.number == kPassNumber) return passTurn(node);
    return play(node, mv, ruleset);
}

bool play(Node& node, Move mv, Ruleset ruleset) {
    if (mv.cell >= kCells || mv.number < 1 || mv.number > 9) return false;
    if (node.board[mv.cell] != 0) return false;
    const int side = node.ply & 1;
    if (node.rem[side * 9 + (mv.number - 1)] == 0) return false;
    if (rulesetBlocks(ruleset) && mv.number <= blockingReach(node, mv.cell)) return false;
    const auto cross = crossOf(mv.cell);
    int before = 0;
    for (int i = 0; i < 5; ++i) before += scoreSign(node.board, cross[i]);
    node.board[mv.cell] = static_cast<std::int8_t>(side == 0 ? mv.number : -mv.number);
    int after = 0;
    for (int i = 0; i < 5; ++i) after += scoreSign(node.board, cross[i]);
    node.raw = static_cast<std::int16_t>(node.raw + after - before);
    --node.rem[side * 9 + (mv.number - 1)];
    ++node.ply;
    ++node.stones;
    node.passes = 0;
    node.side = static_cast<std::uint8_t>(node.ply & 1);
    return true;
}

// Exact margin of a finished game, side-to-move perspective: the backup flips
// it per ply like the win probability.
double terminalMargin(const Node& node, double komi) {
    const double total = static_cast<double>(node.raw) + komi;
    return node.side == 0 ? total : -total;
}

double terminalValue(const Node& node, double komi) {
    const double total = static_cast<double>(node.raw) + komi;
    if (total > 0.0) return node.side == 0 ? 1.0 : 0.0;
    if (total < 0.0) return node.side == 1 ? 1.0 : 0.0;
    return 0.5;
}

void legalMoves(const Node& node, std::vector<Move>& out, Ruleset ruleset) {
    out.clear();
    if (terminalState(node)) return;
    const int side = node.side;
    for (int number = 1; number <= kNumbers; ++number) {
        if (node.rem[side * 9 + (number - 1)] == 0) continue;
        for (int cell = 0; cell < kCells; ++cell) {
            if (node.board[cell] != 0) continue;
            if (rulesetBlocks(ruleset) && number <= blockingReach(node, cell)) continue;
            out.emplace_back(cell, number);
        }
    }
}

// ------------------------------------------------------------ evaluation ---

// One model, whichever architecture it is.  Only one of `cpu`/`cpuV5` is set:
// a v5 file has no PolicyValueNet behind it, and its CPU reference is an
// NbtftNet.  Metadata is copied out at load time so callers never have to know
// which kind they hold.
struct ModelSlot {
    std::unique_ptr<PolicyValueNet> cpu;
    std::unique_ptr<NbtftNet> cpuV5;
    std::unique_ptr<CudaPolicyValueNet> gpu;
    std::unique_ptr<CudaNbtftNet> gpuV5;
    std::string name;
    int planes = 37;
    int globals = 24;
    int channels = 96;
    int blocks = 6;
    Ruleset ruleset = kDefaultRuleset;
    bool aInput = true;
    bool scoreHead = true;
    bool v5 = false;
};

class Evaluator {
public:
    bool init(const std::vector<std::string>& paths, int chunk, std::string* error) {
        chunk_ = std::max(64, chunk);
        for (const std::string& path : paths) {
            ModelSlot slot;
            slot.name = path;
            std::string err;
            // The architecture is a header byte, not a guess: SHUYINN5 has no
            // PolicyValueNet reader and every other version has no v5 reader, so
            // dispatching on the magic is the only thing that can work.
            char magic[8]{};
            {
                std::ifstream probe = openInUtf8(path);
                if (probe) probe.read(magic, sizeof(magic));
            }
            slot.v5 = std::equal(std::begin(magic), std::end(magic), "SHUYINN5");
            if (slot.v5) {
                auto cpu = std::make_unique<NbtftNet>();
                if (!cpu->load(path, &err)) {
                    if (error) *error = path + ": " + err;
                    return false;
                }
                auto gpu = std::make_unique<CudaNbtftNet>();
                if (!gpu->load(path, &err)) {
                    if (error) *error = path + ": " + err;
                    return false;
                }
                slot.planes = cpu->inputPlanes();
                slot.globals = cpu->globalFeatures();
                slot.channels = cpu->channels();
                slot.blocks = cpu->blockCount();
                slot.ruleset = cpu->ruleset();
                slot.aInput = true;    // v5 always reads A
                slot.scoreHead = true; // and always carries a score head
                slot.cpuV5 = std::move(cpu);
                slot.gpuV5 = std::move(gpu);
            } else {
                auto cpu = std::make_unique<PolicyValueNet>();
                if (!cpu->load(path, &err)) {
                    if (error) *error = path + ": " + err;
                    return false;
                }
                // Models may use different feature layouts (19-plane legacy vs
                // 37-plane hand planes) or different widths; each one builds its
                // own planes.  Refusing to mix them would make a single rating
                // pool impossible.
                auto gpu = std::make_unique<CudaPolicyValueNet>();
                if (!gpu->load(*cpu, &err)) {
                    if (error) *error = path + ": " + err;
                    return false;
                }
                slot.planes = cpu->modelInputPlanes();
                slot.globals = cpu->globalFeatures();
                slot.channels = cpu->channels();
                slot.blocks = cpu->blocks();
                slot.ruleset = cpu->ruleset();
                slot.aInput = cpu->aInput();
                slot.scoreHead = cpu->hasScoreHead();
                slot.cpu = std::move(cpu);
                slot.gpu = std::move(gpu);
            }
            slots_.push_back(std::move(slot));
        }
        return true;
    }

    int count() const { return static_cast<int>(slots_.size()); }
    int planes() const { return slots_[0].planes; }
    const std::string& name(int index) const { return slots_[index].name; }
    int channels() const { return slots_[0].channels; }
    Ruleset rulesetOf(int index) const { return slots_[index].ruleset; }
    int blocks() const { return slots_[0].blocks; }
    const std::string& device() const {
        static const std::string empty;
        return slots_.empty() ? empty : (slots_[0].v5 ? slots_[0].gpuV5->deviceName()
                                                       : slots_[0].gpu->deviceName());
    }
    int globals(int index) const { return slots_[index].globals; }
    // The A value the network is asked about.  v4 models consume it; v3 models
    // ignore it (their `aInput()` is false), so a mixed pool is still coherent.
    void setA(double a) { a_ = a; }
    double a() const { return a_; }
    bool aInput() const { return slots_[0].aInput; }
    bool hasScoreHead(int index) const { return slots_[index].scoreHead; }
    bool isV5(int index) const { return slots_[index].v5; }

    int planes(int index) const { return slots_[index].planes; }

    // CPU reference for the parity and export paths.  v5 goes through its own
    // reader; the shape of the answer is the same, so the callers do not branch.
    NnOutput reference(int index, const Position& position) const {
        if (slots_[index].v5) return slots_[index].cpuV5->evaluate(position, a_);
        return slots_[index].cpu->evaluate(position, a_);
    }

    // Evaluates nodes[0..count) with net `index`.  logits: [count][kNnPolicy].
    // scores is optional and only filled for models with a score head.
    void eval(int index, const Node* nodes, int count, float* logits, float* values,
              float* scores = nullptr) {
        if (count <= 0) return;
        ModelSlot& slot = slots_[index];
        const int planes = slot.planes;
        const int width = slot.globals;
        const int chunk = std::min<int>(chunk_, count);
        features_.resize(static_cast<std::size_t>(chunk) * planes * kCells);
        globals_.resize(static_cast<std::size_t>(chunk) * width);
        for (int base = 0; base < count; base += chunk) {
            const int m = std::min(chunk, count - base);
            for (int i = 0; i < m; ++i) {
                const Node& node = nodes[base + i];
                float* featureRow = features_.data() + static_cast<std::size_t>(i) * planes * kCells;
                float* globalRow = globals_.data() + static_cast<std::size_t>(i) * width;
                if (slot.v5) {
                    // Same encoding, free function: a v5 file has no
                    // PolicyValueNet to ask.
                    buildFeaturePlanes(node.board, node.ply, planes, featureRow);
                    buildGlobals(node.board, node.ply, node.raw, a_, width, globalRow);
                } else {
                    slot.cpu->buildFeaturePlanes(node.board, node.ply, featureRow);
                    slot.cpu->buildGlobals(node.board, node.ply, node.raw, a_, globalRow);
                }
            }
            float* logitsOut = logits + static_cast<std::size_t>(base) * kNnPolicy;
            float* scoreOut = scores ? scores + base : nullptr;
            if (slot.v5) {
                slot.gpuV5->evaluate(features_.data(), globals_.data(), m, logitsOut, values + base,
                                     scoreOut);
            } else {
                slot.gpu->evaluate(features_.data(), globals_.data(), m, logitsOut, values + base,
                                   scoreOut);
            }
        }
    }

private:
    std::vector<ModelSlot> slots_;
    std::vector<float> features_;
    std::vector<float> globals_;
    int chunk_ = 1024;
    double a_ = 1.0;
};
// --------------------------------------------------------------- samples ---

struct Sample {
    std::uint8_t side = 0;
    std::array<std::int8_t, kCells> board{};
    std::array<std::uint8_t, 18> hand{};
    std::array<float, kNnPolicy> policy{};
    float value = 0.5f;
    std::uint32_t game = 0;
    std::uint8_t ply = 0;
    // Final raw score of the game from the mover's perspective, clamped to the
    // int8 range.  It rides in the shard's reserved byte so the format stays
    // compatible; it is the target of the score head.
    std::int8_t finalScore = 0;
    // The search's root value at this position, from the mover's perspective.
    // v5 only: v4 shards simply have no such field.
    float rootValue = 0.5f;
    // v6: the board the game actually ended on, the target of the per-cell
    // ownership head.  The final board determines the score (each cell scores
    // its neighbourhood's highest red number minus the black one) but does not
    // sum to it.
    // 81 bytes, signed like `board` (positive = Red).
    std::array<std::int8_t, kCells> finalBoard{};
    // The A this game was played at, in half points (-1 = -0.5, 1 = +0.5,
    // 3 = +1.5).  The v6 shard had no such field and the trainer had to guess:
    // it relabelled one game played at A=0.5 into the other two, which is why
    // the network's A input was only ever a threshold shift.  int8 is exact for
    // every A the engine plays.
    std::int8_t aHalf = 1;
    // KL(target || root prior) at this position.  Used to decide how many times
    // the row is written, never what it says.
    float surprise = 0.0f;
};

std::int8_t clampScoreByte(int score) {
    if (score > 127) return 127;
    if (score < -128) return -128;
    return static_cast<std::int8_t>(score);
}

bool writeShard(const std::string& path, const std::vector<Sample>& samples, Ruleset ruleset) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream out = openOutUtf8(path);
    if (!out) return false;
    out.write(kMagic, sizeof(kMagic));
    const std::uint32_t version = kVersion;
    const std::uint32_t count = static_cast<std::uint32_t>(samples.size());
    const std::uint8_t rulesetByte = static_cast<std::uint8_t>(ruleset);
    const std::uint8_t reserved[3] = {0, 0, 0};
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&rulesetByte), sizeof(rulesetByte));
    out.write(reinterpret_cast<const char*>(reserved), sizeof(reserved));
    for (const Sample& s : samples) {
        out.write(reinterpret_cast<const char*>(&s.side), sizeof(s.side));
        out.write(reinterpret_cast<const char*>(s.board.data()), s.board.size());
        out.write(reinterpret_cast<const char*>(s.hand.data()), s.hand.size());
        out.write(reinterpret_cast<const char*>(s.policy.data()),
                  static_cast<std::streamsize>(s.policy.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(&s.value), sizeof(s.value));
        out.write(reinterpret_cast<const char*>(&s.game), sizeof(s.game));
        out.write(reinterpret_cast<const char*>(&s.ply), sizeof(s.ply));
        out.write(reinterpret_cast<const char*>(&s.finalScore), sizeof(s.finalScore));
        out.write(reinterpret_cast<const char*>(&s.rootValue), sizeof(s.rootValue));
        out.write(reinterpret_cast<const char*>(s.finalBoard.data()), s.finalBoard.size());
        // v7 uses the byte the v6 writer reserved: the A the game was played
        // at, in half points.
        out.write(reinterpret_cast<const char*>(&s.aHalf), sizeof(s.aHalf));
    }
    return static_cast<bool>(out);
}

// Entropy of the policy target is the single number that says whether a shard
// can teach anything at all.  The failure this reports on: with a flat prior and
// a small visit budget the target put 98% of its mass on one *number* and spread
// the rest arbitrarily over cells, so the policy head learned "which number"
// (2.7% top-1) and nothing about the board.  `cell_ratio` is that diagnosis as a
// number: entropy over the cells of the most likely number, divided by uniform.
// Near 1.0 means the cells carry no information.
void reportTargets(const std::vector<Sample>& samples, Ruleset ruleset) {
    if (samples.empty()) return;
    double entropy = 0.0;
    double maxProb = 0.0;
    double top5 = 0.0;
    double legalTotal = 0.0;
    double valueMean = 0.0;
    double support = 0.0;
    double numberMass = 0.0;
    double cellRatio = 0.0;
    std::array<double, 9> massByNumber{};
    for (const Sample& s : samples) {
        std::array<int, 9> legalCells{};
        int legal = 0;
        for (int cell = 0; cell < kCells; ++cell) {
            if (s.board[cell] != 0) continue;
            int reach = 0;
            if (ruleset != Ruleset::Classic) {
                // Same four-neighbour reach the move generator uses.  Only Classic
                // has no placement restriction: NoPass keeps Blocking's rule and only
                // changes what happens when a side cannot place.  Testing for
                // Blocking alone counted every NoPass position with the unrestricted
                // move generator, i.e. ~23% more legal moves than the game allows,
                // which inflated the `legal` in TARGET_STATS and loosened every
                // quality gate that divides by it.
                const int x = cell % 9;
                const int y = cell / 9;
                const int mySign = (s.side == 0) ? 1 : -1;
                const auto consider = [&](int xx, int yy) {
                    if (xx < 0 || xx > 8 || yy < 0 || yy > 8) return;
                    const int v = s.board[yy * 9 + xx];
                    if (v == 0 || v * mySign > 0) return;
                    reach = std::max(reach, v > 0 ? v : -v);
                };
                consider(x - 1, y);
                consider(x + 1, y);
                consider(x, y - 1);
                consider(x, y + 1);
            }
            for (int number = 0; number < 9; ++number) {
                if (number + 1 <= reach) continue;
                if (s.hand[s.side * 9 + number] == 0) continue;
                ++legal;
                ++legalCells[number];
            }
        }
        double sum = 0.0;
        double ent = 0.0;
        double top1 = 0.0;
        int nonZero = 0;
        std::array<double, 5> best{};
        std::array<double, 9> byNumber{};
        for (int cell = 0; cell < kCells; ++cell) {
            for (int number = 0; number < 9; ++number) {
                const double p = s.policy[cell * 9 + number];
                if (p <= 0.0) continue;
                ++nonZero;
                sum += p;
                ent -= p * std::log(p);
                byNumber[number] += p;
                if (p > top1) top1 = p;
                for (int k = 0; k < 5; ++k) {
                    if (p > best[k]) {
                        for (int j = 4; j > k; --j) best[j] = best[j - 1];
                        best[k] = p;
                        break;
                    }
                }
            }
        }
        if (sum <= 0.0) continue;
        int topNumber = 0;
        for (int number = 1; number < 9; ++number) {
            if (byNumber[number] > byNumber[topNumber]) topNumber = number;
        }
        // Cell distribution conditioned on the most likely number.
        double cellEnt = 0.0;
        const double cellMass = byNumber[topNumber];
        const int cellsForNumber = legalCells[topNumber];
        for (int cell = 0; cell < kCells; ++cell) {
            const double p = s.policy[cell * 9 + topNumber];
            if (p <= 0.0) continue;
            cellEnt -= (p / cellMass) * std::log(p / cellMass);
        }
        const double cellUniform =
            cellsForNumber > 1 ? std::log(static_cast<double>(cellsForNumber)) : 1.0;
        cellRatio += cellEnt / cellUniform;
        numberMass += cellMass;
        for (int number = 0; number < 9; ++number) massByNumber[number] += byNumber[number];
        entropy += ent;
        maxProb += top1;
        top5 += best[0] + best[1] + best[2] + best[3] + best[4];
        legalTotal += legal;
        support += nonZero;
        valueMean += s.value;
    }
    const double n = static_cast<double>(samples.size());
    std::printf(
        "TARGET_STATS {\"positions\": %.0f, \"entropy\": %.4f, \"max_prob\": %.4f, "
        "\"top5\": %.4f, \"support\": %.2f, \"legal\": %.2f, \"value_mean\": %.4f, "
        "\"number_mass\": %.4f, \"cell_ratio\": %.4f}\n",
        n, entropy / n, maxProb / n, top5 / n, support / n, legalTotal / n, valueMean / n,
        numberMass / n, cellRatio / n);
    std::printf("number mass:");
    for (int number = 0; number < 9; ++number) {
        std::printf(" %d=%.3f", number + 1, massByNumber[number] / n);
    }
    std::printf("\n");
    std::fflush(stdout);
}

// -------------------------------------------------------------- searching ---

struct Search {
    Tree tree;
    std::mt19937_64 rng;
    std::vector<Sample> samples;
    int modelFor[2] = {0, 0}; // model index playing Red (0) and Black (1)
    // A uniform-random side plays a random legal move instead of the MCTS move.
    // That is the Elo anchor: `random` is budget-independent, so a model rated
    // against it has an absolute number that does not move when other models do.
    bool randomSide[2] = {false, false};
    int net = 0;
};

struct Scratch {
    std::vector<std::vector<std::pair<int, int>>> paths;
    std::vector<int> leaf;
    std::vector<float> logits;
    std::vector<float> values;
    // Persistent per-tick buffers: allocating ~1.5 MB per tick at batch 512 is
    // pure allocator churn and it showed up as the GPU sitting idle 40% of the
    // time during self-play.
    std::vector<Node> group;
    std::vector<int> slot;
    std::vector<float> groupLogits;
    std::vector<float> groupValues;
    std::vector<float> scores;
    std::vector<float> groupScores;
};

void descend(Tree& tree, const Options& o, std::vector<std::pair<int, int>>& path, int& leaf) {
    int node = 0;
    path.clear();
    while (true) {
        if (terminalState(tree.nodes[node]) || tree.terminal[node]) {
            leaf = node;
            return;
        }
        if (tree.edgeCount[node] == 0) {
            leaf = node;
            return;
        }
        const int begin = tree.firstEdge[node];
        const int end = begin + tree.edgeCount[node];
        const double sqrtN = std::sqrt(static_cast<double>(tree.nodeVisits[node]) + 1.0);
        int bestEdge = -1;
        double bestScore = -1e300;
        for (int e = begin; e < end; ++e) {
            const Edge& edge = tree.edges[e];
            double score;
            if (edge.child < 0) {
                score = 1e9 + edge.prior; // first-visit urgency, in prior order
            } else {
                const double q = edgeUtility(edge, o);
                score = q + o.cpuct * edge.prior * sqrtN / (1.0 + edge.visits);
            }
            if (score > bestScore) {
                bestScore = score;
                bestEdge = e;
            }
        }
        if (bestEdge < 0) {
            leaf = node;
            return;
        }
        path.push_back({node, bestEdge});
        if (tree.edges[bestEdge].child < 0) {
            Node child = tree.nodes[node];
            applyMove(child, tree.move[bestEdge], o.ruleset);
            const int index = tree.newNode(child);
            tree.edges[bestEdge].child = index;
            leaf = index;
            return;
        }
        node = tree.edges[bestEdge].child;
    }
}

// One simulation per game: descend, one batched CUDA call for the whole tick,
// then expand and back up.
struct TickTiming {
    double descend = 0.0;
    double eval = 0.0;
    double expand = 0.0;
    long long ticks = 0;
};

void tick(Evaluator& evaluator, std::vector<Search>& games, const std::vector<int>& active,
          Scratch& s, const Options& o, TickTiming* timing = nullptr) {
    const int n = static_cast<int>(active.size());
    if (n == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    s.paths.assign(n, {});
    s.leaf.assign(n, -1);
    // The three per-game phases (descend / expand / back up) touch independent
    // trees, so they parallelise perfectly.  Single-threaded they cost ~4 ms per
    // tick at 512 games while the CUDA call takes ~5 ms, which left the GPU at
    // 27% utilisation; this is what closes that gap.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int i = 0; i < n; ++i) {
        descend(games[active[i]].tree, o, s.paths[i], s.leaf[i]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    s.logits.assign(static_cast<std::size_t>(n) * kNnPolicy, 0.0f);
    s.values.assign(n, 0.5f);
    s.scores.assign(n, 0.0f);

    for (int net = 0; net < evaluator.count(); ++net) {
        s.group.clear();
        s.slot.clear();
        for (int i = 0; i < n; ++i) {
            const Search& g = games[active[i]];
            if (g.net != net) continue;
            const Node& node = g.tree.nodes[s.leaf[i]];
            if (terminalState(node)) continue;
            s.group.push_back(node);
            s.slot.push_back(i);
        }
        if (s.group.empty()) continue;
        s.groupLogits.resize(s.group.size() * kNnPolicy);
        s.groupValues.resize(s.group.size());
        s.groupScores.resize(s.group.size());
        evaluator.eval(net, s.group.data(), static_cast<int>(s.group.size()),
                       s.groupLogits.data(), s.groupValues.data(), s.groupScores.data());
        for (std::size_t k = 0; k < s.slot.size(); ++k) {
            std::memcpy(s.logits.data() + static_cast<std::size_t>(s.slot[k]) * kNnPolicy,
                        s.groupLogits.data() + k * kNnPolicy, kNnPolicy * sizeof(float));
            s.values[s.slot[k]] = s.groupValues[k];
            s.scores[s.slot[k]] = s.groupScores[k];
        }
    }

    const auto t2 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int i = 0; i < n; ++i) {
        // Per-thread scratch: the expansion sort/softmax buffers must not be
        // shared between games running in parallel.
        static thread_local std::vector<Move> tlsMoves;
        static thread_local std::vector<std::pair<float, int>> tlsRanked;
        static thread_local std::vector<float> tlsPriors;
        static thread_local std::vector<double> tlsNz;
        Search& g = games[active[i]];
        Tree& tree = g.tree;
        const int leaf = s.leaf[i];
        Node& state = tree.nodes[leaf];
        double leafValue;
        double leafMargin;
        if (terminalState(state)) {
            leafValue = terminalValue(state, o.komi);
            leafMargin = terminalMargin(state, o.komi);
        } else {
            leafValue = s.values[i];
            leafMargin = s.scores[i];
            if (tree.edgeCount[leaf] == 0) {
                legalMoves(state, tlsMoves, o.ruleset);
                if (tlsMoves.empty()) {
                    // Blocked: the rules force a pass, which is the only move.
                    tlsMoves.emplace_back(kPassCell, kPassNumber);
                }
                {
                    const int limit = leaf == 0 ? o.rootK : o.topK;
                    const int keep =
                        limit <= 0 ? static_cast<int>(tlsMoves.size())
                                   : std::min<int>(limit, static_cast<int>(tlsMoves.size()));
                    tlsRanked.clear();
                    tlsRanked.reserve(tlsMoves.size());
                    for (std::size_t m = 0; m < tlsMoves.size(); ++m) {
                        const int index = tlsMoves[m].cell * kNumbers + (tlsMoves[m].number - 1);
                        tlsRanked.push_back(
                            {s.logits[static_cast<std::size_t>(i) * kNnPolicy + index],
                             static_cast<int>(m)});
                    }
                    if (keep < static_cast<int>(tlsRanked.size())) {
                        std::partial_sort(tlsRanked.begin(), tlsRanked.begin() + keep, tlsRanked.end(),
                                          [](const auto& a, const auto& b) {
                                              return a.first > b.first;
                                          });
                        tlsRanked.resize(keep);
                    }
                    tlsPriors.assign(tlsRanked.size(), 0.0f);
                    float maxLogit = -1e30f;
                    for (const auto& item : tlsRanked) maxLogit = std::max(maxLogit, item.first);
                    double sum = 0.0;
                    for (std::size_t k = 0; k < tlsRanked.size(); ++k) {
                        tlsPriors[k] = std::exp(tlsRanked[k].first - maxLogit);
                        sum += tlsPriors[k];
                    }
                    for (float& p : tlsPriors) p = static_cast<float>(p / sum);
                    if (leaf == 0 && o.noise > 0.0 && tlsPriors.size() > 1) {
                        std::gamma_distribution<double> gamma(o.dirichlet, 1.0);
                        tlsNz.assign(tlsPriors.size(), 0.0);
                        double total = 0.0;
                        for (double& z : tlsNz) {
                            z = gamma(g.rng);
                            total += z;
                        }
                        for (std::size_t k = 0; k < tlsPriors.size(); ++k) {
                            tlsPriors[k] = static_cast<float>((1.0 - o.noise) * tlsPriors[k] +
                                                             o.noise * (tlsNz[k] / total));
                        }
                    }
                    tree.firstEdge[leaf] = static_cast<int>(tree.edges.size());
                    tree.edgeCount[leaf] = static_cast<int>(tlsRanked.size());
                    for (std::size_t k = 0; k < tlsRanked.size(); ++k) {
                        Edge edge;
                        edge.prior = tlsPriors[k];
                        tree.edges.push_back(edge);
                        tree.move.push_back(tlsMoves[tlsRanked[k].second]);
                    }
                }
            }
        }
        double v = leafValue;
        double m = leafMargin;
        for (auto it = s.paths[i].rbegin(); it != s.paths[i].rend(); ++it) {
            v = 1.0 - v; // a child's win probability is the parent's loss probability
            m = -m;      // and its margin is the parent's, negated
            Edge& edge = tree.edges[it->second];
            edge.visits += 1.0f;
            edge.value += static_cast<float>(v);
            edge.score += static_cast<float>(m);
            tree.nodeVisits[it->first] += 1;
        }
        tree.nodeVisits[leaf] += 1;
    }
    if (timing) {
        const auto t3 = std::chrono::steady_clock::now();
        timing->descend += std::chrono::duration<double>(t1 - t0).count();
        timing->eval += std::chrono::duration<double>(t2 - t1).count();
        timing->expand += std::chrono::duration<double>(t3 - t2).count();
        timing->ticks += 1;
    }
}

// Store the root sample, pick a move, and restart the tree at the child.  The
// tree is not reused across moves: the values would come from the same net, so
// reuse is only a speed optimisation, and a fresh tree keeps the bookkeeping
// honest (and makes colour-alternating matches correct).
bool advance(Search& g, const Options& o, int moveNo, bool sample, bool temperature) {
    Tree& tree = g.tree;
    const Node& root = tree.nodes[0];
    if (terminalState(root)) return false;
    const int begin = tree.firstEdge[0];
    const int end = begin + tree.edgeCount[0];
    double total = 0.0;
    int bestEdge = -1;
    for (int e = begin; e < end; ++e) {
        total += tree.edges[e].visits;
        if (bestEdge < 0 || tree.edges[e].visits > tree.edges[bestEdge].visits) bestEdge = e;
    }
    if (bestEdge < 0 || total <= 0.0) return false;

    // A forced pass has no policy entry, so it is not a training position.
    const bool passOnly = end - begin == 1 && isPass(tree.move[begin]);
    if (sample && !passOnly) {
        Sample out;
        out.side = root.side;
        out.board = root.board;
        out.hand = root.rem;
        out.ply = root.ply;
        out.game = 0;
        double valueSum = 0.0;
        for (int e = begin; e < end; ++e) {
            out.policy[tree.move[e].cell * kNumbers + (tree.move[e].number - 1)] =
                static_cast<float>(tree.edges[e].visits / total);
            // edge.value accumulates the child's win probability from this node's
            // point of view, so the visit-weighted mean is the root's own estimate.
            valueSum += tree.edges[e].value;
        }
        const double rootValue = valueSum / total;
        out.rootValue = static_cast<float>(
            rootValue < 0.0 ? 0.0 : (rootValue > 1.0 ? 1.0 : rootValue));
        // KL(target || prior) over the root's expanded moves.  The prior already
        // carries the Dirichlet noise, which is the quantity KataGo weights by.
        double surprise = 0.0;
        for (int e = begin; e < end; ++e) {
            const double target = tree.edges[e].visits / total;
            if (target <= 0.0) continue;
            const double prior = tree.edges[e].prior > 1e-9 ? tree.edges[e].prior : 1e-9;
            surprise += target * static_cast<double>(std::log(target / prior));
        }
        out.surprise = static_cast<float>(surprise < 0.0 ? 0.0 : surprise);
        g.samples.push_back(out);
    }

    int chosen = bestEdge;
    if (g.randomSide[root.side]) {
        // Uniform over the expanded root moves.  The search still ran (its
        // edges have to exist), but its opinion is thrown away.
        std::uniform_int_distribution<int> pick(begin, end - 1);
        chosen = pick(g.rng);
    } else if (temperature && moveNo < o.tempMoves && o.temperature > 1e-3) {
        std::vector<double> weights;
        weights.reserve(end - begin);
        for (int e = begin; e < end; ++e) {
            weights.push_back(std::pow(static_cast<double>(tree.edges[e].visits),
                                       1.0 / std::max(0.05, o.temperature)));
        }
        std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
        chosen = begin + static_cast<int>(dist(g.rng));
    }
    const int child = tree.edges[chosen].child;
    Node next;
    if (child >= 0) {
        next = tree.nodes[child];
    } else {
        next = tree.nodes[0];
        applyMove(next, tree.move[chosen], o.ruleset);
    }
    tree.reset(next);
    g.net = g.modelFor[next.side];
    return true;
}

Node nodeFromPosition(const Position& position) {
    Node node;
    node.rem.fill(0);
    for (int side = 0; side < 2; ++side) {
        for (int number = 1; number <= kNumbers; ++number) {
            node.rem[side * 9 + (number - 1)] =
                static_cast<std::uint8_t>(position.remaining(side == 0 ? Player::Red : Player::Black,
                                                             number));
        }
    }
    for (int cell = 0; cell < kCells; ++cell) {
        node.board[cell] = static_cast<std::int8_t>(position.stoneAt(cell));
    }
    node.raw = static_cast<std::int16_t>(position.rawScore());
    node.ply = static_cast<std::uint8_t>(position.ply());
    node.side = position.sideToMove() == Player::Red ? 0 : 1;
    node.stones = static_cast<std::uint8_t>(position.stones());
    node.passes = static_cast<std::uint8_t>(position.passes());
    return node;
}

void seedOpenings(Search& g, const Options& o, std::uint64_t seed) {
    Node node = makeStart();
    std::mt19937_64 opener(seed);
    std::vector<Move> moves;
    for (int i = 0; i < o.opening; ++i) {
        legalMoves(node, moves, o.ruleset);
        if (moves.empty()) break;
        applyMove(node, moves[opener() % moves.size()], o.ruleset);
    }
    g.tree.reset(node);
    g.net = g.modelFor[node.side];
    g.rng.seed(seed + 104729ULL);
}

// ----------------------------------------------------------------- random ---

// Uniform-random play.  The policy target is uniform over the legal moves, so
// it teaches the network nothing about policy -- that is deliberate.  What it
// gives is the value head: a first estimate of P(Red wins) that is good enough
// for the one-ply scan to rank moves, which is how the first useful policy
// target is bootstrapped without any teacher.
int runRandom(const Options& o) {
    const auto started = std::chrono::steady_clock::now();
    std::vector<Sample> all;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;
    std::vector<Move> moves;

    for (int start = 0; start < o.games; start += o.batchGames) {
        const int count = std::min(o.batchGames, o.games - start);
        std::vector<Node> states(count);
        std::vector<std::vector<Sample>> samples(count);
        std::vector<std::mt19937_64> rngs(count);
        for (int g = 0; g < count; ++g) {
            states[g] = makeStart();
            rngs[g] = std::mt19937_64(o.seed + 104729ULL * static_cast<std::uint64_t>(start + g));
        }
        for (int moveNo = 0; moveNo < kMaxPlies + 4; ++moveNo) {
            for (int g = 0; g < count; ++g) {
                if (terminalState(states[g])) continue;
                legalMoves(states[g], moves, o.ruleset);
                if (moves.empty()) {
                    if (!passTurn(states[g])) noMoveError();
                    continue;
                }
                Sample sample;
                sample.side = states[g].side;
                sample.board = states[g].board;
                sample.hand = states[g].rem;
                sample.ply = states[g].ply;
                sample.game = static_cast<std::uint32_t>(start + g);
                const float uniform = 1.0f / static_cast<float>(moves.size());
                for (const Move& mv : moves) {
                    sample.policy[mv.cell * kNumbers + (mv.number - 1)] = uniform;
                }
                samples[g].push_back(sample);
                applyMove(states[g], moves[rngs[g]() % moves.size()], o.ruleset);
            }
        }
        for (int g = 0; g < count; ++g) {
            const Node& final = states[g];
            const double total = static_cast<double>(final.raw) + o.komi;
            const double red = total > 0.0 ? 1.0 : (total < 0.0 ? 0.0 : 0.5);
            if (red > 0.5) ++redWins;
            else if (red < 0.5) ++blackWins;
            else ++draws;
            for (Sample& sample : samples[g]) {
                sample.value = static_cast<float>(sample.side == 0 ? red : 1.0 - red);
                const int rawScore = static_cast<int>(final.raw);
                sample.finalScore = clampScoreByte(sample.side == 0 ? rawScore : -rawScore);
                sample.finalBoard = final.board;
                all.push_back(sample);
            }
        }
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const int done = std::min(start + count, o.games);
        std::printf("batch games=%d/%d positions=%zu %.1fs\n", done, o.games, all.size(), elapsed);
        std::fflush(stdout);
    }
    if (!writeShard(o.out, all, o.ruleset)) {
        std::cerr << "cannot write " << o.out << "\n";
        return 1;
    }
    std::printf("wrote %zu samples to %s\n", all.size(), o.out.c_str());
    std::printf("games=%d seconds=%.1f games/s=%.3f\n", o.games,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                o.games /
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                        .count());
    std::printf("red=%d black=%d draw=%d\n", redWins, blackWins, draws);
    reportTargets(all, o.ruleset);
    return 0;
}

// -------------------------------------------------------------- self-play ---

// One CUDA batch's worth of games, start to finish.  Self-contained: it owns its
// trees and its RNG (seeded by game index), so several of these can run at once.
struct ChunkResult {
    std::vector<Sample> samples;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;
    TickTiming timing;
};

ChunkResult playSelfplayChunk(Evaluator& evaluator, const Options& o, int start, int count) {
    ChunkResult out;
    std::vector<Search> games(static_cast<std::size_t>(count));
    std::vector<int> active;
    Scratch scratch;
    for (int g = 0; g < count; ++g) {
        seedOpenings(games[static_cast<std::size_t>(g)], o,
                     o.seed + 7919ULL * static_cast<std::uint64_t>(start + g));
    }
    for (int moveNo = 0; moveNo < kMaxPlies + 4; ++moveNo) {
        active.clear();
        for (int g = 0; g < count; ++g) {
            if (!terminalState(games[static_cast<std::size_t>(g)].tree.nodes[0])) active.push_back(g);
        }
        if (active.empty()) break;
        for (int visit = 0; visit < o.visits; ++visit) {
            tick(evaluator, games, active, scratch, o, o.stats ? &out.timing : nullptr);
        }
        for (int g : active) {
            if (!advance(games[static_cast<std::size_t>(g)], o, moveNo, true, true)) {
                games[static_cast<std::size_t>(g)].tree.terminal[0] = 1;
            }
        }
    }
    for (int g = 0; g < count; ++g) {
        const Node& final = games[static_cast<std::size_t>(g)].tree.nodes[0];
        const double total = static_cast<double>(final.raw) + o.komi;
        const double red = total > 0.0 ? 1.0 : (total < 0.0 ? 0.0 : 0.5);
        if (terminalState(final)) {
            if (red > 0.5) ++out.redWins;
            else if (red < 0.5) ++out.blackWins;
            else ++out.draws;
        } else {
            ++out.draws;
        }
        auto& gameSamples = games[static_cast<std::size_t>(g)].samples;
        for (Sample& sample : gameSamples) {
            sample.value = static_cast<float>(sample.side == 0 ? red : 1.0 - red);
            sample.game = static_cast<std::uint32_t>(start + g);
            const int rawScore = static_cast<int>(final.raw);
            sample.finalScore = clampScoreByte(sample.side == 0 ? rawScore : -rawScore);
            sample.finalBoard = final.board;
        }
        // Redistribute this game's write budget: (1-w) uniform, w by surprise.  The
        // weights sum to the number of positions, so the shard keeps its size, and
        // the fractional part is resolved by one coin flip (KataGo does the same).
        const double n = static_cast<double>(gameSamples.size());
        double surpriseSum = 0.0;
        for (const Sample& sample : gameSamples) surpriseSum += sample.surprise;
        std::mt19937_64 rng(o.seed + 104729ULL * static_cast<std::uint64_t>(start + g));
        for (const Sample& sample : gameSamples) {
            double weight = 1.0;
            if (o.surpriseWeight > 0.0 && surpriseSum > 1e-9 && n > 0.0) {
                const double share = sample.surprise / surpriseSum;
                weight = (1.0 - o.surpriseWeight) + o.surpriseWeight * share * n;
            }
            if (weight > o.surpriseCap) weight = o.surpriseCap;
            const int whole = static_cast<int>(weight);
            for (int copy = 0; copy < whole; ++copy) out.samples.push_back(sample);
            const double remainder = weight - static_cast<double>(whole);
            if (remainder > 0.0 &&
                std::uniform_real_distribution<double>(0.0, 1.0)(rng) < remainder) {
                out.samples.push_back(sample);
            }
        }
    }
    // One chunk is one group, and a group has one A: stamping here covers every
    // sample without threading A through each of the record sites.
    const auto stampedA = static_cast<std::int8_t>(std::lround(o.komi * 2.0));
    for (Sample& sample : out.samples) sample.aHalf = stampedA;
    return out;
}

int runSelfplay(Evaluator& evaluator, const Options& o) {
    const auto started = std::chrono::steady_clock::now();
    std::vector<Sample> all;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;
    TickTiming timing;

    // A "batch" is one CUDA call's worth of games.  `--groups` runs several of
    // them at once, each on its own thread with its own model instance and
    // stream: the CPU half of one batch then overlaps the kernels of another.
    // Every game seeds its own RNG from (seed, game index), so the samples are
    // identical to the single-group run; only the order of collection changes,
    // and that is restored below.
    const int chunks = (o.games + o.batchGames - 1) / o.batchGames;
    const int groups = std::min(std::max(1, o.groups), chunks);
    std::vector<ChunkResult> results(static_cast<std::size_t>(chunks));
    std::atomic<int> nextChunk{0};
    std::atomic<int> doneGames{0};
    std::atomic<long long> donePositions{0};
    std::mutex printMutex;

    // `opts` is this group's copy: same run, but its own A.
    auto work = [&](Evaluator& ev, Options opts) {
#ifdef _OPENMP
        if (groups > 1) {
            // The outer groups already provide the parallelism; give each one a
            // slice of the cores instead of letting every batch spawn the lot.
            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            omp_set_num_threads(static_cast<int>(std::max(1u, hw / static_cast<unsigned>(groups))));
        }
#endif
        while (true) {
            const int c = nextChunk.fetch_add(1);
            if (c >= chunks) break;
            const int start = c * opts.batchGames;
            const int count = std::min(opts.batchGames, opts.games - start);
            results[static_cast<std::size_t>(c)] = playSelfplayChunk(ev, opts, start, count);
            const int done = doneGames.fetch_add(count) + count;
            const long long positions =
                donePositions.fetch_add(static_cast<long long>(results[static_cast<std::size_t>(c)].samples.size())) +
                static_cast<long long>(results[static_cast<std::size_t>(c)].samples.size());
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            std::lock_guard<std::mutex> lock(printMutex);
            std::printf("batch games=%d/%d positions=%lld %.1fs %.3f games/s\n", done, o.games,
                        positions, elapsed, done / elapsed);
            std::fflush(stdout);
        }
    };

    // Group g plays at aValues[g % n]; with one A configured this is just komi.
    const auto aForGroup = [&](int group) {
        if (o.aValues.empty()) return o.komi;
        return o.aValues[static_cast<std::size_t>(group) % o.aValues.size()];
    };
    const auto optsForGroup = [&](int group) {
        Options opts = o;
        opts.komi = aForGroup(group);
        return opts;
    };

    if (groups == 1) {
        work(evaluator, optsForGroup(0));
    } else {
        std::vector<std::string> paths;
        for (int i = 0; i < evaluator.count(); ++i) paths.push_back(evaluator.name(i));
        std::vector<std::unique_ptr<Evaluator>> extra;
        for (int g = 1; g < groups; ++g) {
            auto ev = std::make_unique<Evaluator>();
            std::string error;
            if (!ev->init(paths, o.chunk, &error)) {
                std::cerr << "cannot load model for group " << g << ": " << error << "\n";
                return 1;
            }
            ev->setA(aForGroup(g));
            extra.push_back(std::move(ev));
        }
        std::vector<std::thread> workers;
        for (int g = 1; g < groups; ++g) {
            workers.emplace_back(work, std::ref(*extra[static_cast<std::size_t>(g - 1)]),
                                 optsForGroup(g));
        }
        work(evaluator, optsForGroup(0));
        for (std::thread& t : workers) t.join();
    }

    for (ChunkResult& r : results) {
        // Move, not copy: a generation is ~113k samples of 3 KB each, and holding
        // two copies of that is 700 MB for nothing.
        all.insert(all.end(), std::make_move_iterator(r.samples.begin()),
                   std::make_move_iterator(r.samples.end()));
        r.samples.clear();
        r.samples.shrink_to_fit();
        redWins += r.redWins;
        blackWins += r.blackWins;
        draws += r.draws;
        timing.descend += r.timing.descend;
        timing.eval += r.timing.eval;
        timing.expand += r.timing.expand;
        timing.ticks += r.timing.ticks;
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (!writeShard(o.out, all, o.ruleset)) {
        std::cerr << "cannot write " << o.out << "\n";
        return 1;
    }
    std::printf("wrote %zu samples to %s\n", all.size(), o.out.c_str());
    std::printf(
        "games=%d batch=%d groups=%d visits=%d seconds=%.1f games/s=%.3f positions/s=%.1f sims/s=%.0f\n",
        o.games, o.batchGames, groups, o.visits, seconds, o.games / seconds, all.size() / seconds,
        static_cast<double>(all.size()) * o.visits / seconds);
    std::printf("red=%d black=%d draw=%d\n", redWins, blackWins, draws);
    if (timing.ticks > 0) {
        const double per = 1000.0 / static_cast<double>(timing.ticks);
        // `eval` summed over groups is the GPU busy time; dividing by wall time
        // gives the utilisation that this whole option exists to raise.
        std::printf("TICK_MS descend=%.2f eval=%.2f expand=%.2f (batch=%d groups=%d ticks=%lld "
                    "wall=%.1f gpu=%.0f%%)\n",
                    timing.descend * per, timing.eval * per, timing.expand * per, o.batchGames,
                    groups, timing.ticks, seconds,
                    seconds > 0.0 ? 100.0 * timing.eval / seconds : 0.0);
    }
    reportTargets(all, o.ruleset);
    return 0;
}

// ------------------------------------------------------- one-ply full width ---

// Policy from a full-width one-ply value scan.  Every legal move is evaluated,
// so the support of the target is the whole legal set and the supervision is a
// deterministic function of the position -- something a policy head can learn
// before a search prior exists.
int runOneply(Evaluator& evaluator, const Options& o) {
    const auto started = std::chrono::steady_clock::now();
    std::vector<Sample> all;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;

    std::vector<Move> moves;
    std::vector<Node> children;
    std::vector<Move> ownerMove;
    std::vector<std::size_t> offsets;

    for (int start = 0; start < o.games; start += o.batchGames) {
        const int count = std::min(o.batchGames, o.games - start);
        std::vector<Node> states(count);
        std::vector<std::vector<Sample>> samples(count);
        std::vector<std::mt19937_64> rngs(count);
        for (int g = 0; g < count; ++g) {
            std::mt19937_64 opener(o.seed + 7919ULL * static_cast<std::uint64_t>(start + g));
            Node node = makeStart();
            for (int i = 0; i < o.opening; ++i) {
                legalMoves(node, moves, o.ruleset);
                if (moves.empty()) break;
                applyMove(node, moves[opener() % moves.size()], o.ruleset);
            }
            states[g] = node;
            rngs[g] = std::mt19937_64(o.seed + 104729ULL * static_cast<std::uint64_t>(start + g));
        }

        for (int moveNo = 0; moveNo < kMaxPlies + 4; ++moveNo) {
            children.clear();
            ownerMove.clear();
            offsets.assign(count + 1, 0);
            for (int g = 0; g < count; ++g) {
                offsets[g] = children.size();
                if (terminalState(states[g])) continue;
                legalMoves(states[g], moves, o.ruleset);
                for (const Move& mv : moves) {
                    Node child = states[g];
                    play(child, mv, o.ruleset);
                    children.push_back(child);
                    ownerMove.push_back(mv);
                }
            }
            offsets[count] = children.size();
            bool any = false;
            for (int g = 0; g < count; ++g) {
                if (offsets[g + 1] > offsets[g]) any = true;
            }
            if (!any) break;

            const std::size_t slice = 4096;
            std::vector<float> logits(slice * kNnPolicy);
            std::vector<float> values(slice);
            std::vector<double> q(children.size(), 0.0);
            for (std::size_t base = 0; base < children.size(); base += slice) {
                const int m = static_cast<int>(std::min(slice, children.size() - base));
                evaluator.eval(0, children.data() + base, m, logits.data(), values.data());
                for (int k = 0; k < m; ++k) {
                    // The child is the opponent to move, so its win probability is
                    // the mover's loss probability.
                    q[base + k] = 1.0 - static_cast<double>(values[k]);
                }
            }

            for (int g = 0; g < count; ++g) {
                if (terminalState(states[g])) continue;
                const std::size_t begin = offsets[g];
                const std::size_t end = offsets[g + 1];
                if (begin == end) {
                    // Blocked: a forced pass, and no training sample for it.
                    if (!passTurn(states[g])) noMoveError();
                    continue;
                }
                double best = -1e30;
                double sum = 0.0;
                for (std::size_t k = begin; k < end; ++k) {
                    best = std::max(best, q[k]);
                    sum += q[k];
                }
                // Temperature is scaled to the spread of this position's Q values.
                // A fixed temperature makes the target either flat (weak value net,
                // unlearnable) or a one-hot spike (noisy value net, teaches noise);
                // scaling by the standard deviation keeps the target's entropy tied
                // to how much the evaluation actually distinguishes the moves.
                double spread = 0.0;
                if (end - begin > 1) {
                    const double mean = sum / static_cast<double>(end - begin);
                    double var = 0.0;
                    for (std::size_t k = begin; k < end; ++k) {
                        const double d = q[k] - mean;
                        var += d * d;
                    }
                    spread = std::sqrt(var / static_cast<double>(end - begin));
                }
                const double temperature =
                    o.oneplyTempScale > 0.0
                        ? std::max(1e-4, o.oneplyTempScale * spread)
                        : std::max(1e-4, o.oneplyTemperature);
                std::vector<double> p(end - begin);
                double total = 0.0;
                for (std::size_t k = begin; k < end; ++k) {
                    p[k - begin] = std::exp((q[k] - best) / temperature);
                    total += p[k - begin];
                }
                Sample sample;
                sample.side = states[g].side;
                sample.board = states[g].board;
                sample.hand = states[g].rem;
                sample.ply = states[g].ply;
                sample.game = static_cast<std::uint32_t>(start + g);
                for (std::size_t k = begin; k < end; ++k) {
                    const Move& mv = ownerMove[k];
                    sample.policy[mv.cell * kNumbers + (mv.number - 1)] =
                        static_cast<float>(p[k - begin] / total);
                }
                samples[g].push_back(sample);

                std::size_t chosen = begin;
                if (moveNo < o.tempMoves) {
                    std::discrete_distribution<std::size_t> dist(p.begin(), p.end());
                    chosen = begin + dist(rngs[g]);
                } else {
                    for (std::size_t k = begin; k < end; ++k) {
                        if (p[k - begin] > p[chosen - begin]) chosen = k;
                    }
                }
                states[g] = children[chosen];
            }
        }

        for (int g = 0; g < count; ++g) {
            const Node& final = states[g];
            const double total = static_cast<double>(final.raw) + o.komi;
            const double red = total > 0.0 ? 1.0 : (total < 0.0 ? 0.0 : 0.5);
            if (terminalState(final)) {
                if (red > 0.5) ++redWins;
                else if (red < 0.5) ++blackWins;
                else ++draws;
            } else {
                ++draws;
            }
            for (Sample& sample : samples[g]) {
                sample.value = static_cast<float>(sample.side == 0 ? red : 1.0 - red);
                const int rawScore = static_cast<int>(final.raw);
                sample.finalScore = clampScoreByte(sample.side == 0 ? rawScore : -rawScore);
                sample.finalBoard = final.board;
                all.push_back(sample);
            }
        }
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const int done = std::min(start + count, o.games);
        std::printf("batch games=%d/%d positions=%zu %.1fs %.3f games/s\n", done, o.games,
                    all.size(), elapsed, done / elapsed);
        std::fflush(stdout);
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (!writeShard(o.out, all, o.ruleset)) {
        std::cerr << "cannot write " << o.out << "\n";
        return 1;
    }
    std::printf("wrote %zu samples to %s\n", all.size(), o.out.c_str());
    std::printf("games=%d batch=%d seconds=%.1f games/s=%.3f positions/s=%.1f evals/s=%.0f\n",
                o.games, o.batchGames, seconds, o.games / seconds, all.size() / seconds,
                static_cast<double>(all.size()) * kMoves / seconds);
    std::printf("red=%d black=%d draw=%d\n", redWins, blackWins, draws);
    reportTargets(all, o.ruleset);
    return 0;
}

// ------------------------------------------------------------------ match ---

int runMatch(Evaluator& evaluator, const Options& o) {
    const auto started = std::chrono::steady_clock::now();
    Scratch scratch;
    // B 侧那套效用只影响 edgeUtility 和 cpuct，两者都从 Options 读，所以这里做
    // 一份只改这三项的副本，tick 按边取。其余（visits、noise、温度、komi）两边
    // 必须一样，否则比的就不是效用了。
    Options oB = o;
    if (!o.utilityB.empty()) oB.utility = o.utilityB;
    if (o.utilityScoreB >= 0.0) oB.utilityScore = o.utilityScoreB;
    if (o.utilityScaleB > 0.0) oB.utilityScale = o.utilityScaleB;
    if (o.cpuctB > 0.0) oB.cpuct = o.cpuctB;
    const bool perSideUtility = oB.utility != o.utility || oB.utilityScore != o.utilityScore ||
                                oB.utilityScale != o.utilityScale || oB.cpuct != o.cpuct;
    if (perSideUtility) {
        std::printf("utility A=%s (score %.3f at %.1f pts, cpuct %.2f) "
                    "B=%s (score %.3f at %.1f pts, cpuct %.2f)\n",
                    o.utility.c_str(), o.utilityScore, o.utilityScale, o.cpuct,
                    oB.utility.c_str(), oB.utilityScore, oB.utilityScale, oB.cpuct);
        std::fflush(stdout);
    }
    int aWins = 0;
    int bWins = 0;
    int draws = 0;
    std::vector<int> results(o.games, -1); // 1 = A won, 0 = draw, -1 = A lost
    // Red's margin (raw score + komi) per game.  An A-value calibration scores
    // games by the margin as well as by the result, and the win/loss column
    // alone cannot say how far from balanced an A is -- only which side of
    // zero each game fell on.
    std::vector<double> margins(o.games, 0.0);

    for (int start = 0; start < o.games; start += o.batchGames) {
        const int count = std::min(o.batchGames, o.games - start);
        std::vector<Search> games(count);
        std::vector<int> aIsRed(count, 0);
        for (int g = 0; g < count; ++g) {
            aIsRed[g] = ((start + g) % 2 == 0) ? 1 : 0; // alternate colours
            if (o.randomB) {
                // Only one network is loaded; both sides search with it and the
                // random side throws the result away in advance().
                games[g].modelFor[0] = 0;
                games[g].modelFor[1] = 0;
                games[g].randomSide[aIsRed[g] ? 1 : 0] = true;
            } else {
                games[g].modelFor[0] = aIsRed[g] ? 0 : 1;
                games[g].modelFor[1] = aIsRed[g] ? 1 : 0;
            }
            seedOpenings(games[g], o, o.seed + 7919ULL * static_cast<std::uint64_t>(start + g));
        }
        std::vector<int> active;
        for (int moveNo = 0; moveNo < kMaxPlies + 4; ++moveNo) {
            active.clear();
            for (int g = 0; g < count; ++g) {
                if (!terminalState(games[g].tree.nodes[0])) active.push_back(g);
            }
            if (active.empty()) break;
            // Each *player* may get its own budget: the same weights at two visit
            // counts is how one more doubling of search is measured without a
            // pool.  Budgets follow side A/B, not the colour of the stone.
            const int budgetB = o.visitsB > 0 ? o.visitsB : o.visits;
            std::vector<int> group[2];
            for (int g : active) {
                const bool aToMove = (games[g].tree.nodes[0].side == 0) == (aIsRed[g] == 1);
                group[aToMove ? 0 : 1].push_back(g);
            }
            for (int side = 0; side < 2; ++side) {
                const int budget = side == 0 ? o.visits : budgetB;
                // side 0 是 A、1 是 B（由上面 aToMove 分组，跟随 A/B 而不是颜色），
                // 所以 B 侧的效用和 cpuct 只作用在 B 要走的那一半局面上。
                const Options& sideOptions = side == 0 ? o : oB;
                for (int visit = 0; visit < budget; ++visit) {
                    tick(evaluator, games, group[side], scratch, sideOptions);
                }
            }
            for (int g : active) {
                if (!advance(games[g], o, moveNo, false, false)) {
                    games[g].tree.terminal[0] = 1;
                }
            }
        }
        for (int g = 0; g < count; ++g) {
            const Node& final = games[g].tree.nodes[0];
            const double total = static_cast<double>(final.raw) + o.komi;
            const int redResult = total > 0.0 ? 1 : (total < 0.0 ? -1 : 0);
            margins[start + g] = total;
            int a;
            if (!terminalState(final) || redResult == 0) a = 0;
            else a = (redResult > 0) == (aIsRed[g] == 1) ? 1 : -1;
            results[start + g] = a;
            if (a > 0) ++aWins;
            else if (a < 0) ++bWins;
            else ++draws;
        }
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const int done = std::min(start + count, o.games);
        std::printf("match %d/%d A=%d B=%d D=%d %.1fs %.2f games/s\n", done, o.games, aWins,
                    bWins, draws, elapsed, done / elapsed);
        std::fflush(stdout);
    }

    const double games = static_cast<double>(o.games);
    const double score = (static_cast<double>(aWins) + 0.5 * static_cast<double>(draws)) / games;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("MATCH_RESULT {\"a\": \"%s\", \"b\": \"%s\", \"games\": %d, \"a_wins\": %d, "
                "\"b_wins\": %d, \"draws\": %d, \"score_a\": %.4f, \"komi\": %.17g, "
                "\"visits\": %d, \"visits_b\": %d, \"ruleset\": \"%s\", \"seed\": %llu}\n",
                o.nameA.c_str(), o.nameB.c_str(), o.games, aWins, bWins, draws, score, o.komi,
                o.visits, o.visitsB > 0 ? o.visitsB : o.visits, rulesetName(o.ruleset),
                static_cast<unsigned long long>(o.seed));
    std::printf("seconds=%.1f games/s=%.3f sims/s=%.0f\n", seconds, games / seconds,
                games * kMaxPlies * o.visits / seconds);
    if (!o.jsonOut.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path(o.jsonOut).parent_path(), ec);
        std::FILE* f = fopenUtf8(o.jsonOut, "w");
        if (f) {
            // 效用写进报告：同一份 json 既能进排行榜，也说得清这一局比的是什么。
            std::fprintf(f,
                         "{\"a\": \"%s\", \"b\": \"%s\", \"games\": %d, \"a_wins\": %d, "
                         "\"b_wins\": %d, \"draws\": %d, \"score_a\": %.6f, \"komi\": %.17g, "
                         "\"visits\": %d, \"visits_b\": %d, \"ruleset\": \"%s\", "
                         "\"seed\": %llu, \"seconds\": %.1f, "
                         "\"utility\": \"%s\", \"utility_b\": \"%s\", "
                         "\"utility_score\": %.6f, \"utility_score_b\": %.6f, "
                         "\"cpuct\": %.6f, \"cpuct_b\": %.6f}\n",
                         o.nameA.c_str(), o.nameB.c_str(), o.games, aWins, bWins, draws, score,
                         o.komi, o.visits, o.visitsB > 0 ? o.visitsB : o.visits, rulesetName(o.ruleset),
                         static_cast<unsigned long long>(o.seed), seconds,
                         o.utility.c_str(), oB.utility.c_str(), o.utilityScore, oB.utilityScore,
                         o.cpuct, oB.cpuct);
            std::fclose(f);
        }
    }
    if (!o.csvOut.empty()) {
        std::FILE* f = fopenUtf8(o.csvOut, "w");
        if (f) {
            std::fprintf(f, "game,a_is_red,result,red_margin\n");
            for (int g = 0; g < o.games; ++g) {
                std::fprintf(f, "%d,%d,%d,%.3f\n", g, (g % 2 == 0) ? 1 : 0,
                             results[g], margins[g]);
            }
            std::fclose(f);
        }
    }
    std::fflush(stdout);
    return 0;
}

// ---------------------------------------------------------------- serve ---

// A line protocol so a GPU model can sit in the same tournament as the CPU
// engines (training/arena.py).  One game per process:
//
//   ruleset                      -> = classic|blocking
//   set_visits N                 -> = N
//   play red|black a1 5|pass     -> =
//   genmove red|black            -> = a1 5   (or = pass)
//   quit
int runServe(Evaluator& evaluator, const Options& o) {
    Position position;
    position.setRuleset(o.ruleset);
    int visits = o.visits;
    Scratch scratch;
    std::printf("ready ruleset=%s visits=%d\n", rulesetName(o.ruleset), visits);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string command;
        in >> command;
        if (command.empty()) continue;
        if (command == "quit") {
            std::printf("=\n");
            std::fflush(stdout);
            return 0;
        }
        if (command == "ruleset") {
            std::printf("= %s\n", rulesetName(o.ruleset));
            std::fflush(stdout);
            continue;
        }
        if (command == "set_visits") {
            int value = 0;
            in >> value;
            if (value > 0) visits = value;
            std::printf("= %d\n", visits);
            std::fflush(stdout);
            continue;
        }
        if (command == "play") {
            std::string color, vertex;
            int number = 0;
            in >> color >> vertex;
            if (vertex == "pass") {
                if (!position.pass()) {
                    std::printf("? pass not forced\n");
                    std::fflush(stdout);
                    continue;
                }
                std::printf("=\n");
                std::fflush(stdout);
                continue;
            }
            in >> number;
            int cell = 0;
            if (!parseSquare(vertex, cell) || number < 1 || number > 9 ||
                !position.play(Move(cell, number))) {
                std::printf("? illegal move\n");
                std::fflush(stdout);
                continue;
            }
            std::printf("=\n");
            std::fflush(stdout);
            continue;
        }
        if (command == "genmove") {
            std::string color;
            in >> color;
            if (position.gameOver()) {
                std::printf("= pass\n");
                std::fflush(stdout);
                continue;
            }
            const auto moves = position.searchMoves();
            if (moves.empty()) {
                std::printf("= pass\n");
                std::fflush(stdout);
                continue;
            }
            if (moves.size() == 1 && isPass(moves[0])) {
                std::printf("= pass\n");
                std::fflush(stdout);
                continue;
            }
            Search game;
            game.tree.reset(nodeFromPosition(position));
            game.rng.seed(static_cast<std::uint64_t>(position.key()));
            game.net = 0;
            game.modelFor[0] = 0;
            game.modelFor[1] = 0;
            std::vector<Search> games;
            games.push_back(std::move(game));
            std::vector<int> active{0};
            for (int visit = 0; visit < visits; ++visit) {
                tick(evaluator, games, active, scratch, o);
            }
            game = std::move(games[0]);
            // Best root child by visits.
            const int begin = game.tree.firstEdge[0];
            const int end = begin + game.tree.edgeCount[0];
            int best = -1;
            float bestVisits = -1.0f;
            for (int e = begin; e < end; ++e) {
                if (game.tree.edges[e].visits > bestVisits) {
                    bestVisits = game.tree.edges[e].visits;
                    best = e;
                }
            }
            if (best < 0) {
                std::printf("= pass\n");
                std::fflush(stdout);
                continue;
            }
            const Move move = game.tree.move[best];
            if (isPass(move)) {
                std::printf("= pass\n");
            } else {
                std::printf("= %s %d\n", squareName(move.cell).c_str(),
                            static_cast<int>(move.number));
            }
            std::fflush(stdout);
            continue;
        }
        std::printf("? unknown command\n");
        std::fflush(stdout);
    }
    return 0;
}

// ------------------------------------------------------------------ bench ---

int runBench(Evaluator& evaluator, const Options& o) {
    std::vector<Node> pool;
    std::mt19937_64 rng(o.seed);
    for (int g = 0; g < 64; ++g) {
        Node node = makeStart();
        std::vector<Move> moves;
        const int plies = static_cast<int>(rng() % 50);
        for (int i = 0; i < plies; ++i) {
            legalMoves(node, moves, o.ruleset);
            if (moves.empty()) {
                if (!passTurn(node)) noMoveError();
                continue;
            }
            applyMove(node, moves[rng() % moves.size()], o.ruleset);
        }
        pool.push_back(node);
    }
    std::printf("device=%s planes=%d channels=%d blocks=%d\n", evaluator.device().c_str(),
                evaluator.planes(), evaluator.channels(), evaluator.blocks());
    std::printf("%10s %12s %12s\n", "batch", "ms/call", "evals/s");
    for (int batch : {1, 8, 32, 64, 128, 256, 512, 1024}) {
        std::vector<Node> nodes;
        for (int i = 0; i < batch; ++i) nodes.push_back(pool[i % pool.size()]);
        std::vector<float> logits(static_cast<std::size_t>(batch) * kNnPolicy);
        std::vector<float> values(batch);
        for (int warm = 0; warm < 3; ++warm) {
            evaluator.eval(0, nodes.data(), batch, logits.data(), values.data());
        }
        const int reps = batch >= 256 ? 5 : 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep) {
            evaluator.eval(0, nodes.data(), batch, logits.data(), values.data());
        }
        const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                              .count() * 1000.0 / reps;
        std::printf("%10d %12.3f %12.0f\n", batch, ms, batch * 1000.0 / ms);
        std::fflush(stdout);
    }
    return 0;
}

// ------------------------------------------------------------------ check ---

// Crosses the internal CUDA chunk limit (at most 512), regardless of model size.
constexpr int kCheckBatch = 513;

int runCheck(Evaluator& evaluator, const Options& o) {
    std::mt19937_64 rng(7);
    std::vector<Node> nodes;
    std::vector<Position> positions;
    for (int attempt = 0; attempt < kCheckBatch; ++attempt) {
        Node node = makeStart();
        Position position;
        position.setRuleset(o.ruleset);
        std::vector<Move> moves;
        const int plies = static_cast<int>(rng() % 40);
        for (int i = 0; i < plies; ++i) {
            legalMoves(node, moves, o.ruleset);
            if (moves.empty()) break;
            const Move mv = moves[rng() % moves.size()];
            if (!applyMove(node, mv, o.ruleset) || !position.play(mv)) {
                std::printf("rule mismatch at ply %d (move %d,%d)\n", i, mv.cell, mv.number);
                return 1;
            }
            for (int c = 0; c < kCells; ++c) {
                if (node.board[c] != position.stoneAt(c)) {
                    std::printf("board differs at ply %d cell %d\n", i + 1, c);
                    return 1;
                }
            }
            if (node.raw != position.rawScore()) {
                std::printf("score differs at ply %d: node=%d position=%d\n", i + 1,
                            static_cast<int>(node.raw), position.rawScore());
                return 1;
            }
        }
        bool same = node.ply == position.ply() && node.raw == position.rawScore();
        for (int cell = 0; cell < kCells && same; ++cell) {
            same = node.board[cell] == position.stoneAt(cell);
        }
        if (!same) {
            std::printf("board/score mismatch after %d plies\n", plies);
            return 1;
        }
        nodes.push_back(node);
        positions.push_back(position);
    }

    std::vector<float> logits(nodes.size() * kNnPolicy);
    std::vector<float> values(nodes.size());
    std::vector<float> scores(nodes.size(), 0.0f);
    const bool scoreHead = evaluator.hasScoreHead(0);
    evaluator.eval(0, nodes.data(), static_cast<int>(nodes.size()), logits.data(), values.data(),
                   scoreHead ? scores.data() : nullptr);
    double maxLogit = 0.0;
    double maxValue = 0.0;
    double maxScore = 0.0;
    // Sample both ends of the batch for the CPU reference.
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (i >= 32 && i < nodes.size() - 32) continue;
        const NnOutput reference = evaluator.reference(0, positions[i]);
        for (int k = 0; k < kNnPolicy; ++k) {
            maxLogit = std::max(maxLogit, std::fabs(static_cast<double>(
                                              logits[i * kNnPolicy + k] - reference.policy[k])));
        }
        maxValue = std::max(maxValue, std::fabs(static_cast<double>(values[i] - reference.value)));
        if (scoreHead) {
            maxScore = std::max(maxScore,
                                std::fabs(static_cast<double>(scores[i] - reference.expectedScore)));
        }
    }
    std::printf("rules parity OK (%zu positions); cuda vs cpu: logits |max|=%.6f value |max|=%.6f",
                nodes.size(), maxLogit, maxValue);
    if (scoreHead) std::printf(" score |max|=%.6f", maxScore);
    std::printf("%s\n", scoreHead ? "" : " (no score head)");
    if (maxLogit >= 5e-3 || maxValue >= 5e-3 || (scoreHead && maxScore >= 1e-2)) {
        // Where do the logits differ?  A cluster at the board edge means the
        // zero padding of the convolution is wrong; a uniform spread means the
        // GEMM indexes are.
        std::vector<std::pair<double, int>> diffs;
        const NnOutput reference = evaluator.reference(0, positions[0]);
        for (int k = 0; k < kNnPolicy; ++k) {
            diffs.push_back({std::fabs(static_cast<double>(logits[k] - reference.policy[k])), k});
        }
        std::partial_sort(diffs.begin(), diffs.begin() + 8, diffs.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < 8; ++i) {
            const int k = diffs[i].second;
            std::printf("  diff %.4f at cell=(%d,%d) number=%d\n", diffs[i].first, k / 9 % 9,
                        (k / 9) / 9, k % 9 + 1);
        }
    }

    if (!o.dumpFeatures.empty()) {
        const int planes = evaluator.planes();
        std::FILE* f = fopenUtf8(o.dumpFeatures, "wb");
        if (!f) {
            std::cerr << "cannot write " << o.dumpFeatures << "\n";
            return 1;
        }
        const std::uint32_t count = static_cast<std::uint32_t>(nodes.size());
        const std::uint32_t planeCount = static_cast<std::uint32_t>(planes);
        const std::uint32_t globalCount = static_cast<std::uint32_t>(evaluator.globals(0));
        std::fwrite(&count, sizeof(count), 1, f);
        std::fwrite(&planeCount, sizeof(planeCount), 1, f);
        // The global vector is part of the input in v4 (it carries A), so it is
        // dumped too: a plane-only check could not catch the two implementations
        // disagreeing about A.
        std::fwrite(&globalCount, sizeof(globalCount), 1, f);
        std::vector<float> features(static_cast<std::size_t>(planes) * kCells);
        std::vector<float> globals(globalCount);
        for (const Node& node : nodes) {
            const auto ply = static_cast<std::uint8_t>(node.ply);
            std::fwrite(&ply, sizeof(ply), 1, f);
            std::fwrite(node.board.data(), node.board.size(), 1, f);
            std::fwrite(node.rem.data(), node.rem.size(), 1, f);
            buildFeaturePlanes(node.board, node.ply, evaluator.planes(0), features.data());
            std::fwrite(features.data(), sizeof(float), features.size(), f);
            buildGlobals(node.board, node.ply, node.raw, evaluator.a(),
                         static_cast<int>(globalCount), globals.data());
            std::fwrite(globals.data(), sizeof(float), globals.size(), f);
        }
        std::fclose(f);
        std::printf("wrote feature dump %s (%u positions, %u planes, %u globals, A=%.3f)\n",
                    o.dumpFeatures.c_str(), count, planeCount, globalCount,
                    evaluator.a());
    }
    // 5e-3 leaves room for TF32 tensor-core GEMMs on Ampere and newer, where the
    // library is allowed to round mantissas; a real indexing bug is off by ~1.
    return (maxLogit < 5e-3 && maxValue < 5e-3 && (!scoreHead || maxScore < 1e-2)) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    shuyi::Utf8Args utf8Args(argc, argv);
    argv = utf8Args.pointers();
    Options options;
    if (!parse(argc, argv, options)) return 1;
    g_ruleset = options.ruleset;
#ifdef _OPENMP
    // Descend / expand / back up run on the CPU and used to be the reason the
    // GPU sat idle two thirds of the time.
    if (options.threads > 0) omp_set_num_threads(options.threads);
#endif

    if (options.mode == "random") return runRandom(options);

    std::string reason;
    if (!CudaPolicyValueNet::available(&reason)) {
        std::cerr << "cuda unavailable: " << reason << "\n";
        return 1;
    }
    std::vector<std::string> models{options.model};
    // `--model-b random` is the Elo anchor: the second side plays a uniform
    // random legal move and there is no second network to load.
    const bool randomB = options.mode == "match" && options.modelB == "random";
    if (randomB) {
        options.randomB = true;
        if (options.nameB == "B") options.nameB = "random";
    } else if (options.mode == "match") {
        models.push_back(options.modelB);
    }

    Evaluator evaluator;
    std::string error;
    if (!evaluator.init(models, options.check ? kCheckBatch : options.chunk, &error)) {
        std::cerr << "cannot load model: " << error << "\n";
        return 1;
    }
    evaluator.setA(options.komi);
    // A model trained for one rule set has the wrong value semantics for the
    // other, so mixing them is refused rather than silently trusted.  The one
    // exception is a blocking model played under NoPass: every NoPass game is a
    // blocking game up to its earlier end, and that is said out loud.
    for (int i = 0; i < evaluator.count(); ++i) {
        if (!rulesetCompatible(evaluator.rulesetOf(i), options.ruleset)) {
            std::cerr << "model " << evaluator.name(i) << " was trained for the "
                      << rulesetName(evaluator.rulesetOf(i)) << " rule set but --ruleset is "
                      << rulesetName(options.ruleset) << "\n";
            return 1;
        }
        if (evaluator.rulesetOf(i) != options.ruleset) {
            std::cerr << "note: model " << evaluator.name(i) << " was trained for "
                      << rulesetName(evaluator.rulesetOf(i)) << ", played under "
                      << rulesetName(options.ruleset) << "\n";
        }
    }
    std::printf("device=%s planes=%d channels=%d blocks=%d mode=%s ruleset=%s\n",
                evaluator.device().c_str(), evaluator.planes(), evaluator.channels(),
                evaluator.blocks(), options.mode.c_str(), rulesetName(options.ruleset));

    if (options.check) return runCheck(evaluator, options);
    if (options.mode == "serve") return runServe(evaluator, options);
    if (options.mode == "bench") return runBench(evaluator, options);
    if (options.mode == "match") return runMatch(evaluator, options);
    if (options.mode == "oneply") return runOneply(evaluator, options);
    if (options.mode == "selfplay") return runSelfplay(evaluator, options);
    std::cerr << "unknown mode: " << options.mode << "\n";
    return 1;
}
