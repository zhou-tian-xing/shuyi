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
#include "shuyi/endgame.h"
#include "shuyi/nn.h"
#include "shuyi/nn_cuda.h"
#include "shuyi/nn_cuda_v5.h"
#include "shuyi/nn_v5.h"
#include "shuyi/io.h"
#include "shuyi/search_weights.h"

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
#include <stdexcept>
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
    float weight = 0.0f;
    float utilitySum = 0.0f;
    float utilitySquared = 0.0f;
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

    // The corrected self-play path keeps the PUCT counts alongside the edge statistics.
    void promote(int child, bool keepVisits) {
        const int base = keepVisits ? 0 : nodeVisits[child];
        std::vector<int> remap(nodes.size(), -1);
        std::vector<Node> nn;
        std::vector<int> nf, nc, nv;
        std::vector<std::uint8_t> nt;
        std::vector<Edge> ne;
        std::vector<Move> nm;
        std::vector<int> stack{child};
        remap[child] = 0;
        nn.push_back(nodes[child]);
        nf.push_back(0);
        nc.push_back(0);
        nv.push_back(0);
        nt.push_back(terminal[child]);
        while (!stack.empty()) {
            const int old = stack.back();
            stack.pop_back();
            const int nw = remap[old];
            nf[static_cast<std::size_t>(nw)] = static_cast<int>(ne.size());
            const int begin = firstEdge[old];
            const int end = begin + edgeCount[old];
            for (int i = begin; i < end; ++i) {
                Edge edge = edges[i];
                const int oldChild = edge.child;
                if (oldChild >= 0) {
                    if (remap[oldChild] < 0) {
                        remap[oldChild] = static_cast<int>(nn.size());
                        nn.push_back(nodes[oldChild]);
                        nf.push_back(0);
                        nc.push_back(0);
                        nv.push_back(0);
                        nt.push_back(terminal[oldChild]);
                        stack.push_back(oldChild);
                    }
                    edge.child = remap[oldChild];
                }
                ne.push_back(edge);
                nm.push_back(move[i]);
            }
            nc[static_cast<std::size_t>(nw)] = static_cast<int>(ne.size()) - nf[nw];
        }
        for (std::size_t old = 0; old < remap.size(); ++old) {
            const int nw = remap[old];
            if (nw >= 0) nv[static_cast<std::size_t>(nw)] = std::max(0, nodeVisits[old] - base);
        }
        nodes = std::move(nn);
        firstEdge = std::move(nf);
        edgeCount = std::move(nc);
        nodeVisits = std::move(nv);
        terminal = std::move(nt);
        edges = std::move(ne);
        move = std::move(nm);
    }

    void replaceEdges(int node, const std::vector<Move>& legal,
                      const std::vector<std::pair<float, int>>& ranked,
                      const std::vector<float>& priors) {
        const int begin = firstEdge[node];
        const int end = begin + edgeCount[node];
        firstEdge[node] = static_cast<int>(edges.size());
        edgeCount[node] = static_cast<int>(ranked.size());
        for (std::size_t k = 0; k < ranked.size(); ++k) {
            const Move candidate = legal[ranked[k].second];
            Edge edge;
            for (int e = begin; e < end; ++e) {
                if (move[e].cell == candidate.cell && move[e].number == candidate.number) {
                    edge = edges[e];
                    break;
                }
            }
            edge.prior = priors[k];
            edges.push_back(edge);
            move.push_back(candidate);
        }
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
    // 未试过的走法原来给一个压过一切的分数（见 descend 里的 1e9），于是搜索必须把
    // 每个候选各试一次才轮得到比较：128 次访问、32 个根候选，前 32 次（25%）就被
    // 平均分掉了。打开这个开关后，未试过的走法按"跟当前局面一样好"算，只留正常的
    // 探索项，搜索可以把访问集中在有希望的分支上，宽度也就变成访问数的函数。
    // 默认关着，是为了让历史对局和现在可比；`--root-k 0 --top-k 0` 一起用才是完整
    // 的"宽度由访问决定"。
    bool noForcedFirst = false;
    // 按先验质量剪枝（0 = 关，用 root-k/top-k 的按个数剪枝）。0.95 = 只保留累计先验
    // 达到 95% 的那些走法，宽度随网络的把握变化。
    double priorMass = 0.0;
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
    bool depthStats = false; // 访问加权深度，用来说明搜索到底铺开还是钻深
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
    bool uncertaintyWeight = false;
    bool uncertaintyWeightB = false;
    bool dynamicCpuct = true;
    bool dynamicCpuctB = true;
    double uncertaintyReference = 0.15;
    double uncertaintyFloor = 0.05;
    double uncertaintyMinWeight = 0.25;
    double uncertaintyMaxWeight = 3.0;
    double cpuctPriorStd = 0.15;
    double cpuctPriorWeight = 8.0;
    double cpuctMinScale = 0.5;
    double cpuctMaxScale = 3.0;
    double utilityScore = 0.35;        // `mixed`: weight of the margin term
    double utilityScale = 3.0;         // points at which tanh(margin/scale) = 0.76
    // `--mode match` 可以让 B 侧单独用一套效用。引擎的 `search.utility` 是启动
    // 配置，所以“混合 vs 纯目差”这种比较只能在同一个进程里按边给参数：两边本来
    // 就是同一份搜索代码，差别只有 edgeUtility 和 cpuct。cpuct 取 0.25 是实测
    // 出来的（见 docs/UTILITY.md），不是从 Q 的单位推出来的；B 侧仍可单独覆盖。
    // 空/负数 = 与 A 相同。
    std::string utilityB;              // winloss | mixed | score (empty = same as A)
    double utilityScoreB = -1.0;       // <0 = same as A
    double utilityScaleB = 0.0;        // <=0 = same as A
    double cpuctB = 0.0;               // <=0 = same as A
    // B 侧的搜索形状：用来在同一局对局里比"两种搜索"，而不是比两个模型。
    int rootKB = -1;                   // <0 = same as A
    int topKB = -1;                    // <0 = same as A
    bool noForcedFirstB = false;       // A 打开时才需要它
    bool forcedFirstB = false;         // B 显式回到旧行为（A 打开 noForcedFirst 时用）
    double priorMassB = -1.0;          // <0 = same as A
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
    // ---- 两档搜索（仿 KataGo 的 playout cap randomization）----
    // 每个局面先按概率定预算：`full-prob` 的概率做满算（`full-visits`）并**写进语料**，
    // 其余只做快算（`fast-visits`）把棋走下去，**快算的局面不写**。这样语料里每一行都
    // 来自一次满算，而棋局本身仍然便宜：平均每手 0.25*800+0.75*100 = 275 次，比现在
    // 固定 512 便宜近一倍，满算的局面还比 512 强。
    //
    // `full-visits = 0` 就是关掉：老行为（每步 `--visits`，每个局面都写）。
    int fullVisits = 0;
    int fastVisits = 100;
    double fullProb = 0.25;
    // 诊断用：关掉树复用（每手都从当前局面重新建树）。只为 A/B 出语料时可能造成的
    // 目标变宽，不是生产配置。
    bool noReuse = false;
    bool refreshReusedRoot = false;
    // 胜负已分之后降档：同一方连续 `decided-window` 手的胜率达到阈值，此后满算比例降到
    // `decided-full-prob`，快算预算降到 `decided-visits`。一盘棋的后半段往往早就
    // 没有信息量，继续给它 512 次访问是纯烧显卡。
    int decidedWindow = 5;
    double decidedWinRate = 0.05;
    double decidedFullProb = 0.05;
    int decidedVisits = 50;
    int reboundVisits = 0;  // Minimum root visits for a rebound review; zero disables it.
    // 很小概率走一手"非常规分支"（不选访问最多的那一手），并让下一个局面强制满算，
    // 好让少见分支也能产出目标，而不是所有对局都沿着同一条主变。
    double oddProb = 0.025;
    double branchProb = 0.0;
    int exactEndgamePlies = 0;
    int exactEndgameNodes = 4096;
    std::uint64_t seed = 20261122;
    std::string model;
    std::string modelB;
    std::string nameA = "A";
    std::string nameB = "B";
    // --model-b random: side B plays uniform-random moves (the Elo anchor).
    bool randomB = false;
    std::string out = "runs/selfplay.bin";
    std::string jsonOut;
    std::string csvOut;
    std::string dumpFeatures;
    bool check = false;
};

// Edge value under the configured utility.  Same formula as the engine's
// edgeUtility, so a self-play move and an engine move at the same position mean
// the same thing -- which is the point: the search that generates the data has
// to rank moves the way the search that uses the data does.
double searchUtility(double win, double margin, const Options& o) {
    if (o.utility == "winloss") return win;
    if (o.utility == "score") return margin / (o.utilityScale > 0.0 ? o.utilityScale : 1.0);
    const double scale = o.utilityScale > 0.0 ? o.utilityScale : 1.0;
    const double s = 0.5 + 0.5 * std::tanh(margin / scale);
    const double w = 1.0;                                        // utility.winloss
    const double sw = o.utilityScore >= 0.0 ? o.utilityScore : 0.0;
    if (w + sw <= 0.0) return win;
    return (w * win + sw * s) / (w + sw);
}

double edgeUtility(const Edge& edge, const Options& o) {
    return edge.weight > 0.0f
        ? searchUtility(edge.value / edge.weight, edge.score / edge.weight, o)
        : searchUtility(0.5, 0.0, o);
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
        << "  --refresh-reused-root  keep PUCT counts and widen promoted roots in self-play\n"
        << "  --top-k N            interior candidates kept, 0 = all legal moves\n"
        << "  --root-k-b N / --top-k-b N   side B's own width (match)\n"
        << "  --no-forced-first[-b]  score an untried move as no better than the position\n"
        << "                       it is in, instead of forcing one visit on every\n"
        << "                       candidate; pair with --root-k 0 --top-k 0\n"
        << "  --prior-mass F       keep the smallest set of moves covering F of the prior\n"
        << "                       mass (0.95 = 95%), instead of the --root-k/--top-k counts\n"
        << "  --komi X             points added to Red's raw score\n"
        << "  --opening N          random opening plies\n"
        << "  --temp T / --temp-moves N   self-play temperature schedule\n"
        << "  --noise W / --dirichlet A   Dirichlet root noise\n"
        << "  --cpuct C            PUCT constant\n"
        << "  --uncertainty-weight[-b]   weight MCTS by predicted short-term Value error\n"
        << "  --dynamic-cpuct[-b]        scale PUCT by observed utility variance (default on)\n"
        << "  --no-dynamic-cpuct[-b]     use fixed PUCT\n"
        << "  --uncertainty-reference R --uncertainty-floor F\n"
        << "  --uncertainty-min-weight W --uncertainty-max-weight W\n"
        << "  --cpuct-prior-std S --cpuct-prior-weight N\n"
        << "  --cpuct-min-scale S --cpuct-max-scale S\n"
        << "  --utility M / --utility-score F / --utility-scale S\n"
        << "                       what an edge is ranked by: winloss | mixed | score\n"
        << "  --utility-b M / --utility-score-b F / --utility-scale-b S / --cpuct-b C\n"
        << "                       side B's own set in --mode match (default: A's)\n"
        << "  --surprise-weight W  share of the write budget spread by policy surprise\n"
        << "  --full-visits N / --fast-visits N / --full-prob F\n"
        << "                       two-tier search: with probability F a position gets N full\n"
        << "                       visits and is written; otherwise it gets only the fast\n"
        << "                       budget and is NOT written (full-visits 0 = off, old mode)\n"
        << "  --decided-window K / --decided-winrate F / --decided-full-prob P / --decided-visits N\n"
        << "                       lower both tiers after one side has win rate >= 1-F for K plies\n"
        << "  --rebound-visits N   review a 10%-90% rebound at N or full-budget visits, whichever is higher\n"
        << "  --odd-prob P         chance of playing a non-best root move and forcing a\n"
        << "                       full search on the position it leads to (two-tier only)\n"
        << "  --branch-prob P      fork an independent non-best continuation per main-line move\n"
        << "  --exact-endgame-plies N  solve the remaining tail when at most N stones remain\n"
        << "  --exact-endgame-nodes N  maximum solver nodes per tail attempt (default 4096)\n"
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
        } else if (arg == "--root-k-b") {
            o.rootKB = std::max(0, std::stoi(next("--root-k-b")));
        } else if (arg == "--top-k-b") {
            o.topKB = std::max(0, std::stoi(next("--top-k-b")));
        } else if (arg == "--no-forced-first") {
            o.noForcedFirst = true;
        } else if (arg == "--prior-mass") {
            o.priorMass = std::stod(next("--prior-mass"));
        } else if (arg == "--prior-mass-b") {
            o.priorMassB = std::stod(next("--prior-mass-b"));
        } else if (arg == "--no-forced-first-b") {
            o.noForcedFirstB = true;
        } else if (arg == "--forced-first-b") {
            o.forcedFirstB = true;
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
        } else if (arg == "--depth-stats") {
            o.depthStats = true;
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
        } else if (arg == "--full-visits") {
            o.fullVisits = std::max(0, std::stoi(next("--full-visits")));
        } else if (arg == "--fast-visits") {
            o.fastVisits = std::max(1, std::stoi(next("--fast-visits")));
        } else if (arg == "--full-prob") {
            o.fullProb = std::clamp(std::stod(next("--full-prob")), 0.0, 1.0);
        } else if (arg == "--no-reuse") {
            o.noReuse = true;
        } else if (arg == "--refresh-reused-root") {
            o.refreshReusedRoot = true;
        } else if (arg == "--decided-window") {
            o.decidedWindow = std::clamp(std::stoi(next("--decided-window")), 1, 32);
        } else if (arg == "--decided-winrate") {
            o.decidedWinRate = std::clamp(std::stod(next("--decided-winrate")), 0.0, 0.5);
        } else if (arg == "--decided-full-prob") {
            o.decidedFullProb = std::clamp(std::stod(next("--decided-full-prob")), 0.0, 1.0);
        } else if (arg == "--decided-visits") {
            o.decidedVisits = std::max(1, std::stoi(next("--decided-visits")));
        } else if (arg == "--rebound-visits") {
            o.reboundVisits = std::max(0, std::stoi(next("--rebound-visits")));
        } else if (arg == "--odd-prob") {
            o.oddProb = std::clamp(std::stod(next("--odd-prob")), 0.0, 1.0);
        } else if (arg == "--branch-prob") {
            o.branchProb = std::clamp(std::stod(next("--branch-prob")), 0.0, 1.0);
        } else if (arg == "--exact-endgame-plies") {
            o.exactEndgamePlies = std::max(0, std::stoi(next("--exact-endgame-plies")));
        } else if (arg == "--exact-endgame-nodes") {
            o.exactEndgameNodes = std::max(1, std::stoi(next("--exact-endgame-nodes")));
        } else if (arg == "--dirichlet") {
            o.dirichlet = std::stod(next("--dirichlet"));
        } else if (arg == "--uncertainty-weight") {
            o.uncertaintyWeight = true;
        } else if (arg == "--uncertainty-weight-b") {
            o.uncertaintyWeightB = true;
        } else if (arg == "--dynamic-cpuct") {
            o.dynamicCpuct = true;
        } else if (arg == "--dynamic-cpuct-b") {
            o.dynamicCpuctB = true;
        } else if (arg == "--no-dynamic-cpuct") {
            o.dynamicCpuct = false;
        } else if (arg == "--no-dynamic-cpuct-b") {
            o.dynamicCpuctB = false;
        } else if (arg == "--uncertainty-reference") {
            o.uncertaintyReference = std::stod(next("--uncertainty-reference"));
        } else if (arg == "--uncertainty-floor") {
            o.uncertaintyFloor = std::stod(next("--uncertainty-floor"));
        } else if (arg == "--uncertainty-min-weight") {
            o.uncertaintyMinWeight = std::stod(next("--uncertainty-min-weight"));
        } else if (arg == "--uncertainty-max-weight") {
            o.uncertaintyMaxWeight = std::stod(next("--uncertainty-max-weight"));
        } else if (arg == "--cpuct-prior-std") {
            o.cpuctPriorStd = std::stod(next("--cpuct-prior-std"));
        } else if (arg == "--cpuct-prior-weight") {
            o.cpuctPriorWeight = std::stod(next("--cpuct-prior-weight"));
        } else if (arg == "--cpuct-min-scale") {
            o.cpuctMinScale = std::stod(next("--cpuct-min-scale"));
        } else if (arg == "--cpuct-max-scale") {
            o.cpuctMaxScale = std::stod(next("--cpuct-max-scale"));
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
    if (o.model.empty() && o.mode != "random" && o.mode != "searchcheck") {
        std::cerr << "--model is required\n";
        return false;
    }
    if (o.mode == "match" && o.modelB.empty()) {
        std::cerr << "--model-b is required for --mode match\n";
        return false;
    }
    if (o.refreshReusedRoot && (o.mode != "selfplay" || o.noReuse)) {
        std::cerr << "--refresh-reused-root requires self-play with tree reuse\n";
        return false;
    }
    if ((o.branchProb > 0.0 || o.exactEndgamePlies > 0 || o.reboundVisits > 0) && o.mode != "selfplay") {
        std::cerr << "side branches, exact endgame targets and rebound reviews require --mode selfplay\n";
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

// The network predicts raw margin for the mover. Search uses total margin
// for the mover, with komi credited to Red.
double totalMarginFromMover(double rawMargin, int side, double komi) {
    return rawMargin + (side == 0 ? komi : -komi);
}

double terminalMargin(const Node& node, double komi) {
    const double moverRaw = node.side == 0 ? static_cast<double>(node.raw)
                                            : -static_cast<double>(node.raw);
    return totalMarginFromMover(moverRaw, node.side, komi);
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
    bool searchErrorHead = false;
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
                slot.searchErrorHead = cpu->hasSearchError();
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
    bool hasSearchError(int index) const { return slots_[index].searchErrorHead; }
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
              float* scores = nullptr, float* searchErrors = nullptr) {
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
                    buildNbtftInputs(node.board, node.ply, node.raw, a_, planes, width,
                                     featureRow, globalRow, g_ruleset);
                } else {
                    slot.cpu->buildFeaturePlanes(node.board, node.ply, featureRow);
                    slot.cpu->buildGlobals(node.board, node.ply, node.raw, a_, globalRow);
                }
            }
            float* logitsOut = logits + static_cast<std::size_t>(base) * kNnPolicy;
            float* scoreOut = scores ? scores + base : nullptr;
            if (slot.v5) {
                std::string error;
                if (!slot.gpuV5->evaluate(features_.data(), globals_.data(), m, logitsOut,
                                          values + base, scoreOut, nullptr, &error,
                                          searchErrors ? searchErrors + base : nullptr)) {
                    throw std::runtime_error(slot.name + ": CUDA evaluation failed: " + error);
                }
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

enum class ReviewKind : std::uint8_t { None, Rebound, Divergence };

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
    bool exact = false;  // In-memory only; exact rows are always written once.
    bool rebound = false;
    ReviewKind reviewKind = ReviewKind::None;
    float valueBeforeReview = -1.0f;  // In-memory diagnostic for a reviewed root.
};

std::int8_t clampScoreByte(int score) {
    if (score > 127) return 127;
    if (score < -128) return -128;
    return static_cast<std::int8_t>(score);
}

// 分块落盘的名字：shard_000.bin -> shard_000.part003.bin。每一块都是一个完整、可独立
// 读取的分片，所以进程被杀、机器重启时，已经下完的棋不会跟着内存一起消失。
std::string partPath(const std::string& out, int index) {
    std::string base = out;
    const std::string ext = ".bin";
    if (base.size() > ext.size() && base.compare(base.size() - ext.size(), ext.size(), ext) == 0) {
        base.resize(base.size() - ext.size());
    }
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".part%03d.bin", index);
    return base + suffix;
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
    std::vector<Move> history;  // Recorded when the exact solver needs to replay the position.
    int branchFrom = -1;      // Local main-line game index; branches never fork again.
    int modelFor[2] = {0, 0}; // model index playing Red (0) and Black (1)
    // A uniform-random side plays a random legal move instead of the MCTS move.
    // That is the Elo anchor: `random` is budget-independent, so a model rated
    // against it has an absolute number that does not move when other models do.
    bool randomSide[2] = {false, false};
    int net = 0;
    // ---- 两档搜索的每步状态（`--full-visits 0` 时都不用）----
    int budget = 0;          // 本步要 tick 几次
    int ticksDone = 0;       // 本步已经 tick 了几次
    int haveAtMove = 0;      // 本步开始时根已有的访问数（诊断用）
    // 诊断：每个写进语料的行 (ply, 本步开始时已有的访问, 写目标时的总访问, 有访问的走法数)
    std::vector<std::array<float, 4>> dbg;
    bool budgetFull = false; // 本步是否满算（只有满算的局面写进语料）
    bool forceFull = false;  // 上一步走了非常规分支，本步强制满算
    int leadingSide = 0;  // +1 Red, -1 Black, 0 neither.
    int leadingStreak = 0;
    bool decided = false;
    int paidReviews = 0;
    float valueBeforeReview = -1.0f;
    bool confirmedRebound = false;
    ReviewKind reviewKind = ReviewKind::None;
    std::vector<float> policyBeforeReview;
    int top1BeforeReview = -1;
    int reboundRows = 0;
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
    std::vector<float> searchErrors;
    std::vector<float> groupSearchErrors;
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
        double mass = tree.nodeVisits[node];
        double cpuct = o.cpuct;
        if (o.uncertaintyWeight || o.dynamicCpuct) {
            double weight = 0.0, sum = 0.0, squared = 0.0;
            for (int e = begin; e < end; ++e) {
                weight += tree.edges[e].weight;
                sum += tree.edges[e].utilitySum;
                squared += tree.edges[e].utilitySquared;
            }
            if (o.uncertaintyWeight) mass = weight;
            if (o.dynamicCpuct) {
                cpuct *= varianceCpuctScale(weight, sum, squared, o.cpuctPriorStd,
                                             o.cpuctPriorWeight, o.cpuctMinScale,
                                             o.cpuctMaxScale);
            }
        }
        const double sqrtN = std::sqrt(mass + 1.0);
        // 打开 noForcedFirst 时，未试过的走法用"这个局面自己的价值"当 Q，而不是一个
        // 压过一切的常数。nodeQ 就是该节点所有已访问边的访问加权均值（边里存的是
        // 父节点视角的价值），取不到时退回 0.5。
        double nodeQ = 0.5;
        bool haveNodeQ = false;
        int bestEdge = -1;
        double bestScore = -1e300;
        for (int e = begin; e < end; ++e) {
            const Edge& edge = tree.edges[e];
            double score;
            if (edge.child < 0 || edge.visits <= 0.0f) {
                if (!o.noForcedFirst) {
                    // 旧行为：未展开的孩子排在最前，按先验顺序各拿一次访问。
                    if (edge.child < 0) {
                        score = 1e9 + edge.prior;
                    } else {
                        score = edgeUtility(edge, o) +
                                cpuct * edge.prior * sqrtN / (1.0 + edge.weight);
                    }
                } else {
                    if (!haveNodeQ) {
                        double sumValue = 0.0;
                        double sumVisits = 0.0;
                        for (int k = begin; k < end; ++k) {
                            sumValue += tree.edges[k].value;
                            sumVisits += tree.edges[k].weight;
                        }
                        nodeQ = sumVisits > 0.0 ? sumValue / sumVisits : 0.5;
                        haveNodeQ = true;
                    }
                    score = nodeQ + cpuct * edge.prior * sqrtN;
                }
            } else {
                const double q = edgeUtility(edge, o);
                score = q + cpuct * edge.prior * sqrtN / (1.0 + edge.weight);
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

bool needsRootRefresh(const Tree& tree, const Options& o) {
    return o.refreshReusedRoot && o.priorMass == 0.0 && o.topK > 0 &&
           (o.rootK == 0 || o.rootK > o.topK) && tree.edgeCount[0] == o.topK;
}

void expand(Search& g, const Options& o, int leaf, const float* logits, bool refresh = false) {
    static thread_local std::vector<Move> tlsMoves;
    static thread_local std::vector<std::pair<float, int>> tlsRanked;
    static thread_local std::vector<float> tlsPriors;
    static thread_local std::vector<double> tlsNz;
    static thread_local std::array<bool, kMoves> inherited;
    Tree& tree = g.tree;
    const Node& state = tree.nodes[leaf];
    legalMoves(state, tlsMoves, o.ruleset);
    if (tlsMoves.empty()) {
        // Blocked: the rules force a pass, which is the only move.
        tlsMoves.emplace_back(kPassCell, kPassNumber);
    }
    // 剪枝方式：两种，互斥。
    //   1) 按个数：root-k / top-k（历史配方，0 = 不截断）。
    //   2) 按先验质量：prior-mass，取最小的、累计先验达到这个比例的那几个
    //      走法（例如 0.95 = 覆盖 95% 先验）。棋盘上可落子点有 81 × 数字
    //      那么多，固定 16 个要么太宽要么砍掉对的；按质量取，宽度跟着网络
    //      的把握自己变，同样的访问数就能钻得更深。
    if (refresh) {
        inherited.fill(false);
        const int begin = tree.firstEdge[0];
        const int end = begin + tree.edgeCount[0];
        for (int e = begin; e < end; ++e) {
            const Move move = tree.move[e];
            if (!isPass(move)) inherited[move.cell * kNumbers + move.number - 1] = true;
        }
    }
    const int limit = leaf == 0 ? o.rootK : o.topK;
    const double mass = o.priorMass;
    int keep;
    if (mass > 0.0) {
        keep = static_cast<int>(tlsMoves.size());
    } else {
        keep = limit <= 0 ? static_cast<int>(tlsMoves.size())
                          : std::min<int>(limit, static_cast<int>(tlsMoves.size()));
    }
    tlsRanked.clear();
    tlsRanked.reserve(tlsMoves.size());
    for (std::size_t m = 0; m < tlsMoves.size(); ++m) {
        const Move move = tlsMoves[m];
        const float logit = isPass(move) ? 0.0f : logits[move.cell * kNumbers + move.number - 1];
        tlsRanked.emplace_back(logit, static_cast<int>(m));
    }
    if (mass > 0.0 && tlsMoves.size() > 1) {
        std::sort(tlsRanked.begin(), tlsRanked.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        double maxLogit = tlsRanked.front().first;
        double total = 0.0;
        for (const auto& item : tlsRanked) total += std::exp(item.first - maxLogit);
        if (total > 0.0) {
            double cumulative = 0.0;
            int needed = 0;
            for (const auto& item : tlsRanked) {
                cumulative += std::exp(item.first - maxLogit);
                ++needed;
                if (cumulative >= mass * total) break;
            }
            keep = std::max(1, needed);
            if (keep < static_cast<int>(tlsRanked.size())) {
                tlsRanked.resize(static_cast<std::size_t>(keep));
            }
        }
    } else if (keep < static_cast<int>(tlsRanked.size())) {
        const auto isInherited = [&](int index) {
            const Move move = tlsMoves[index];
            return !isPass(move) && inherited[move.cell * kNumbers + move.number - 1];
        };
        std::partial_sort(tlsRanked.begin(), tlsRanked.begin() + keep, tlsRanked.end(),
                          [&](const auto& a, const auto& b) {
                              if (refresh && isInherited(a.second) != isInherited(b.second)) {
                                  return isInherited(a.second);
                              }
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
    tree.replaceEdges(leaf, tlsMoves, tlsRanked, tlsPriors);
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
          Scratch& s, const Options& o, TickTiming* timing = nullptr, bool refreshRoots = false) {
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
        if (refreshRoots) {
            s.leaf[i] = 0;
        } else {
            descend(games[active[i]].tree, o, s.paths[i], s.leaf[i]);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    s.logits.assign(static_cast<std::size_t>(n) * kNnPolicy, 0.0f);
    s.values.assign(n, 0.5f);
    s.scores.assign(n, 0.0f);
    if (o.uncertaintyWeight) s.searchErrors.assign(n, -1.0f);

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
        if (o.uncertaintyWeight) s.groupSearchErrors.assign(s.group.size(), -1.0f);
        evaluator.eval(net, s.group.data(), static_cast<int>(s.group.size()),
                       s.groupLogits.data(), s.groupValues.data(), s.groupScores.data(),
                       o.uncertaintyWeight ? s.groupSearchErrors.data() : nullptr);
        for (std::size_t k = 0; k < s.slot.size(); ++k) {
            std::memcpy(s.logits.data() + static_cast<std::size_t>(s.slot[k]) * kNnPolicy,
                        s.groupLogits.data() + k * kNnPolicy, kNnPolicy * sizeof(float));
            s.values[s.slot[k]] = s.groupValues[k];
            s.scores[s.slot[k]] = s.groupScores[k];
            if (o.uncertaintyWeight) s.searchErrors[s.slot[k]] = s.groupSearchErrors[k];
        }
    }

    const auto t2 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int i = 0; i < n; ++i) {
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
            leafMargin = totalMarginFromMover(s.scores[i], state.side, o.komi);
            if (refreshRoots || tree.edgeCount[leaf] == 0) {
                expand(g, o, leaf, s.logits.data() + static_cast<std::size_t>(i) * kNnPolicy,
                       refreshRoots);
            }
        }
        if (refreshRoots) continue; // Widening evaluates priors without adding a visit.
        double v = leafValue;
        double m = leafMargin;
        const double weight = o.uncertaintyWeight
                ? searchErrorWeight(terminalState(state) ? 0.0 : s.searchErrors[i],
                                    o.uncertaintyReference, o.uncertaintyFloor,
                                    o.uncertaintyMinWeight, o.uncertaintyMaxWeight) : 1.0;
        for (auto it = s.paths[i].rbegin(); it != s.paths[i].rend(); ++it) {
            v = 1.0 - v; // a child's win probability is the parent's loss probability
            m = -m;      // and its margin is the parent's, negated
            Edge& edge = tree.edges[it->second];
            edge.visits += 1.0f;
            edge.weight += static_cast<float>(weight);
            edge.value += static_cast<float>(weight * v);
            edge.score += static_cast<float>(weight * m);
            if (o.dynamicCpuct) {
                const double utility = searchUtility(v, m, o);
                edge.utilitySum += static_cast<float>(weight * utility);
                edge.utilitySquared += static_cast<float>(weight * utility * utility);
            }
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

double meanRootValue(const Tree& tree) {
    double sum = 0.0;
    double weight = 0.0;
    const int end = tree.firstEdge[0] + tree.edgeCount[0];
    for (int e = tree.firstEdge[0]; e < end; ++e) {
        sum += tree.edges[e].value;
        weight += tree.edges[e].weight;
    }
    return weight > 0 ? std::clamp(sum / weight, 0.0, 1.0) : 0.5;
}

struct RootTarget {
    std::array<float, kNnPolicy> policy{};
    double value = 0.5;
    double surprise = 0.0;
    int top1 = -1;
};

RootTarget measureRoot(const Tree& tree) {
    RootTarget out;
    const int begin = tree.firstEdge[0];
    const int end = begin + tree.edgeCount[0];
    double total = 0.0;
    for (int e = begin; e < end; ++e) total += tree.edges[e].visits;
    if (total <= 0.0) return out;
    out.value = meanRootValue(tree);
    for (int e = begin; e < end; ++e) {
        const Move move = tree.move[e];
        if (isPass(move)) continue;
        const int index = move.cell * kNumbers + move.number - 1;
        const double target = tree.edges[e].visits / total;
        out.policy[index] = static_cast<float>(target);
        if (out.top1 < 0 || target > out.policy[out.top1]) out.top1 = index;
        if (target > 0.0) {
            const double prior = tree.edges[e].prior > 1e-9 ? tree.edges[e].prior : 1e-9;
            out.surprise += target * std::log(target / prior);
        }
    }
    out.surprise = std::max(0.0, out.surprise);
    return out;
}

double policyKl(const std::array<float, kNnPolicy>& next,
                const std::vector<float>& previous) {
    if (previous.size() != next.size()) return 0.0;
    double kl = 0.0;
    for (std::size_t i = 0; i < next.size(); ++i) {
        const double p = next[i];
        if (p <= 0.0) continue;
        const double q = std::max(1e-9, static_cast<double>(previous[i]));
        kl += p * std::log(p / q);
    }
    return std::max(0.0, kl);
}

double redWinRate(double moverValue, int mover) {
    return mover == 0 ? moverValue : 1.0 - moverValue;
}

void trackDecided(Search& game, const Options& o, double redValue) {
    if (game.decided) return;
    const int side = redValue >= 1.0 - o.decidedWinRate ? 1 :
                     redValue <= o.decidedWinRate ? -1 : 0;
    game.leadingStreak = side == 0 ? 0 : side == game.leadingSide ? game.leadingStreak + 1 : 1;
    game.leadingSide = side;
    game.decided = game.leadingStreak >= o.decidedWindow;
}

bool reboundCandidate(const Search& game, double redValue) {
    // A direct reversal also leaves the original winner's >=90% region.
    return game.decided && (game.leadingSide > 0 ? redValue <= 0.90 : redValue >= 0.10);
}

void markReboundRow(Search& game, Sample& row) {
    constexpr int maxReboundRows = 4;
    if (!row.exact && !row.rebound && game.reboundRows < maxReboundRows) {
        row.rebound = true;
        ++game.reboundRows;
    }
}

void markPreviousReboundRow(Search& game, int ply) {
    if (!game.samples.empty() && game.samples.back().ply + 1 == ply) {
        markReboundRow(game, game.samples.back());
    }
}

bool confirmRebound(Search& game, double moverValue) {
    if (!reboundCandidate(game, redWinRate(moverValue, game.tree.nodes[0].side))) return false;
    game.decided = false;
    game.leadingSide = 0;
    game.leadingStreak = 0;
    game.confirmedRebound = true;
    return true;
}

// Store the cumulative root policy, pick a move, and promote its subtree when enabled.
bool advance(Search& g, const Options& o, int moveNo, bool sample, bool temperature,
             std::mt19937_64* branchRng = nullptr, Search* branch = nullptr) {
    Tree& tree = g.tree;
    const Node& root = tree.nodes[0];
    if (terminalState(root)) return false;
    const int begin = tree.firstEdge[0];
    const int end = begin + tree.edgeCount[0];
    // 目标用**根节点的累计搜索量**，不是"这一手新增的访问数"（2026-12-10 用户定的）：
    // 树复用之后，根的边的访问数里本来就有上一手继承下来的部分，那同样是"在这个局面上
    // 搜过多少次"的证据，减掉它等于把已经付过钱的搜索扔掉。用累计量还有一个直接好处：
    // 每手不需要再重新攒满一整个预算，目标在只新增很少访问时就已经被历史访问定住了。
    double total = 0.0;
    int bestEdge = -1;
    for (int e = begin; e < end; ++e) {
        total += tree.edges[e].visits;
        if (bestEdge < 0 || tree.edges[e].visits > tree.edges[bestEdge].visits) bestEdge = e;
    }
    if (bestEdge < 0 || total <= 0.0) return false;

    const RootTarget target = measureRoot(tree);
    const double rootValue = target.value;
    if (o.mode == "selfplay") trackDecided(g, o, redWinRate(rootValue, root.side));

    // A forced pass has no policy entry, so it is not a training position.
    const bool passOnly = end - begin == 1 && isPass(tree.move[begin]);
    if (sample && !passOnly) {
        Sample out;
        out.side = root.side;
        out.board = root.board;
        out.hand = root.rem;
        out.ply = root.ply;
        out.game = 0;
        out.policy = target.policy;
        out.rootValue = static_cast<float>(rootValue);
        out.surprise = static_cast<float>(target.surprise);
        if (g.reviewKind != ReviewKind::None) {
            out.reviewKind = g.reviewKind;
            out.valueBeforeReview = g.valueBeforeReview;
        }
        if (g.confirmedRebound) {
            markReboundRow(g, out);
            markPreviousReboundRow(g, root.ply);
        }
        g.samples.push_back(out);
        int touched = 0;
        for (int e = begin; e < end; ++e) {
            if (tree.edges[e].visits > 0.0) ++touched;
        }
        g.dbg.push_back({static_cast<float>(root.ply), static_cast<float>(g.haveAtMove),
                         static_cast<float>(total), static_cast<float>(touched)});
    }

    int chosen = bestEdge;
    bool oddBranch = false;
    if (g.randomSide[root.side]) {
        // Uniform over the expanded root moves.  The search still ran (its
        // edges have to exist), but its opinion is thrown away.
        std::uniform_int_distribution<int> pick(begin, end - 1);
        chosen = pick(g.rng);
    } else if (o.branchProb == 0.0 && o.fullVisits > 0 && o.oddProb > 0.0 &&
               !g.decided && end - begin >= 2 &&
               std::uniform_real_distribution<double>(0.0, 1.0)(g.rng) < o.oddProb) {
        // 非常规分支：在"不是访问最多"的那些走法里均匀挑一手（包括零访问的），
        // 下一个局面强制满算——这样少见的走法也有目标，而不是所有对局都沿同一条主变。
        std::vector<int> others;
        others.reserve(static_cast<std::size_t>(end - begin));
        for (int e = begin; e < end; ++e) {
            if (e != bestEdge && !isPass(tree.move[e])) others.push_back(e);
        }
        if (!others.empty()) {
            std::uniform_int_distribution<int> pick(0, static_cast<int>(others.size()) - 1);
            chosen = others[static_cast<std::size_t>(pick(g.rng))];
            oddBranch = true;
        }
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
    if (branchRng && begin + 1 < end &&
        std::bernoulli_distribution(o.branchProb)(*branchRng)) {
        std::vector<int> alternatives;
        for (int e = begin; e < end; ++e) {
            if (e != chosen && tree.edges[e].visits < tree.edges[bestEdge].visits &&
                !isPass(tree.move[e])) {
                alternatives.push_back(e);
            }
        }
        if (!alternatives.empty()) {
            const int edge = alternatives[std::uniform_int_distribution<std::size_t>(
                0, alternatives.size() - 1)(*branchRng)];
            const Move alternative = tree.move[edge];
            Node next = root;
            if (applyMove(next, alternative, o.ruleset)) {
                branch->tree.reset(next);
                branch->rng.seed((*branchRng)());
                branch->decided = g.decided;
                branch->leadingSide = g.leadingSide;
                branch->leadingStreak = g.leadingStreak;
                if (o.exactEndgamePlies > 0) {
                    branch->history = g.history;
                    branch->history.push_back(alternative);
                }
            }
        }
    }
    const int child = tree.edges[chosen].child;
    if (o.exactEndgamePlies > 0) g.history.push_back(tree.move[chosen]);
    if (child >= 0 && !o.noReuse) {
        // 树复用：把孩子提成新根，子树留着；根的访问数由此累计，不用重新攒。
        tree.promote(child, o.refreshReusedRoot);
    } else {
        Node next = tree.nodes[0];
        applyMove(next, tree.move[chosen], o.ruleset);
        tree.reset(next);
    }
    g.net = g.modelFor[tree.nodes[0].side];
    // 复用之后新根早就展开过了，不会再有 `leaf == 0` 的机会——也就是说 Dirichlet 噪声
    // 只会在开局第一手加一次，而老行为（每手 reset）是**每手**都加。那噪声是语料多样性
    // 的一大来源（也是目标噪声的来源），这里把它补回来：实测复用把重复棋盘从 14% 推到
    // 25%，补噪声是让它回到原样的最直接办法。
    if (!needsRootRefresh(tree, o) && o.noise > 0.0 && tree.edgeCount[0] >= 2) {
        const int rb = tree.firstEdge[0];
        const int re = rb + tree.edgeCount[0];
        std::vector<double> z(static_cast<std::size_t>(re - rb));
        std::gamma_distribution<double> gamma(o.dirichlet, 1.0);
        double sum = 0.0;
        for (double& v : z) {
            v = gamma(g.rng);
            sum += v;
        }
        if (sum > 1e-12) {
            for (int e = rb; e < re; ++e) {
                const double nz = z[static_cast<std::size_t>(e - rb)] / sum;
                tree.edges[e].prior = static_cast<float>((1.0 - o.noise) * tree.edges[e].prior +
                                                         o.noise * nz);
            }
        }
    }
    g.forceFull = oddBranch;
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
        const Move move = moves[opener() % moves.size()];
        applyMove(node, move, o.ruleset);
        if (o.exactEndgamePlies > 0) g.history.push_back(move);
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
struct ReboundStats {
    long long candidates = 0;
    long long reviews = 0;
    long long confirmed = 0;
    long long extraVisits = 0;
    long long extraRows = 0;
    long long exactDisagreements = 0;
    long long labeledReviews = 0;
    double beforeError = 0.0;
    double afterError = 0.0;

    void add(const ReboundStats& other) {
        candidates += other.candidates;
        reviews += other.reviews;
        confirmed += other.confirmed;
        extraVisits += other.extraVisits;
        extraRows += other.extraRows;
        exactDisagreements += other.exactDisagreements;
        labeledReviews += other.labeledReviews;
        beforeError += other.beforeError;
        afterError += other.afterError;
    }
};

struct ReviewStats {
    long long extraVisits = 0;
    long long labeledReviews = 0;
    long long changedTargets = 0;
    long long top1Changes = 0;
    double policyKl = 0.0;
    double valueChange = 0.0;
    double seconds = 0.0;

    void add(const ReviewStats& other) {
        extraVisits += other.extraVisits;
        labeledReviews += other.labeledReviews;
        changedTargets += other.changedTargets;
        top1Changes += other.top1Changes;
        policyKl += other.policyKl;
        valueChange += other.valueChange;
        seconds += other.seconds;
    }
};

struct DivergenceStats {
    long long candidates = 0;
    long long reviews = 0;
    long long missingSearchError = 0;
    long long nonFiniteSearchError = 0;
    long long chunks = 0;
    double surpriseThresholdSum = 0.0;
    double errorThresholdSum = 0.0;

    void add(const DivergenceStats& other) {
        candidates += other.candidates;
        reviews += other.reviews;
        missingSearchError += other.missingSearchError;
        nonFiniteSearchError += other.nonFiniteSearchError;
        chunks += other.chunks;
        surpriseThresholdSum += other.surpriseThresholdSum;
        errorThresholdSum += other.errorThresholdSum;
    }
};

struct ChunkResult {
    std::vector<Sample> samples;
    std::vector<std::array<float, 4>> dbg;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;
    TickTiming timing;
    // 访问的深度分布：访问加权平均深度 = 每次搜索算出来的子树到底有多"深"。
    // 宽度优先的搜索会把这个数压在 1~2 上，再多的访问数也只是把同一层铺宽。
    double visitDepthSum = 0.0;   // Σ(边访问数 × 该边孩子的深度)
    long long visitCount = 0;
    int maxDepth = 0;
    long long moveCount = 0;
    int branches = 0;
    long long branchRows = 0;
    int exactTails = 0;
    int exactFallbacks = 0;
    long long exactRows = 0;
    long long exactNodes = 0;
    double exactSeconds = 0.0;
    ReboundStats rebound;
    ReviewStats review;
    DivergenceStats divergence;
};

bool finishExactTail(Search& game, const Options& o, ChunkResult& stats) {
    Position position;
    position.setRuleset(o.ruleset);
    for (Move move : game.history) {
        if (!position.play(move)) return false;
    }
    const Node& root = game.tree.nodes[0];
    if (position.ply() != root.ply || position.rawScore() != root.raw) return false;
    // Stage every row until the entire optimal continuation has been solved.
    std::vector<Sample> tail;
    long long remaining = o.exactEndgameNodes;
    while (!position.gameOver() && remaining > 0) {
        const EndgameSolution solved = solveEndgame(position, o.komi, remaining);
        stats.exactNodes += solved.nodes;
        remaining -= solved.nodes;
        if (!solved.solved || solved.moves.empty()) return false;
        if (!isPass(solved.best)) {
            const Node node = nodeFromPosition(position);
            Sample row;
            row.side = node.side;
            row.ply = node.ply;
            row.board = node.board;
            row.hand = node.rem;
            row.rootValue = solved.score > 0 ? 1.0f : (solved.score < 0 ? 0.0f : 0.5f);
            const auto optimal = std::count_if(solved.moves.begin(), solved.moves.end(),
                [&](const EndgameMove& move) { return move.score == solved.score; });
            const float weight = 1.0f / static_cast<float>(optimal);
            for (const EndgameMove& move : solved.moves) {
                if (move.score == solved.score) {
                    row.policy[move.move.cell * kNumbers + move.move.number - 1] = weight;
                }
            }
            row.exact = true;
            tail.push_back(row);
        }
        if (!position.play(solved.best)) return false;
    }
    if (!position.gameOver()) return false;
    // A completed minimax tail can refute the predicted winner without a NN
    // check. Keep the exact rows once, and revisit the preceding search row.
    if (o.reboundVisits > 0 && game.decided) {
        const double score = position.finalScore(o.komi);
        if (reboundCandidate(game, score > 0 ? 1.0 : score < 0 ? 0.0 : 0.5)) {
            ++stats.rebound.exactDisagreements;
            markPreviousReboundRow(game, root.ply);
        }
    }
    game.tree.reset(nodeFromPosition(position));
    game.samples.insert(game.samples.end(), tail.begin(), tail.end());
    ++stats.exactTails;
    stats.exactRows += static_cast<long long>(tail.size());
    return true;
}

void labelOutcome(Search& game, double komi, std::uint32_t gameId) {
    const Node& final = game.tree.nodes[0];
    const float value = static_cast<float>(terminalValue(final, komi));
    for (Sample& sample : game.samples) {
        sample.value = sample.side == final.side ? value : 1.0f - value;
        sample.game = gameId;
        sample.finalScore = clampScoreByte(sample.side == 0 ? final.raw : -final.raw);
        sample.finalBoard = final.board;
    }
}

// 从根开始把整棵树的深度标出来，然后按边上的访问数加权。
void accumulateDepth(const Tree& tree, ChunkResult& out) {
    const int nodes = static_cast<int>(tree.nodes.size());
    if (nodes <= 0) return;
    std::vector<int> depth(static_cast<std::size_t>(nodes), -1);
    std::vector<int> stack{0};
    depth[0] = 0;
    int deepest = 0;
    while (!stack.empty()) {
        const int node = stack.back();
        stack.pop_back();
        const int begin = tree.firstEdge[node];
        const int end = begin + tree.edgeCount[node];
        for (int e = begin; e < end; ++e) {
            const int child = tree.edges[e].child;
            const int d = depth[node] + 1;
            if (child >= 0 && depth[static_cast<std::size_t>(child)] < 0) {
                depth[static_cast<std::size_t>(child)] = d;
                stack.push_back(child);
            }
            out.visitDepthSum += static_cast<double>(tree.edges[e].visits) * d;
            out.visitCount += static_cast<long long>(tree.edges[e].visits);
            if (d > deepest) deepest = d;
        }
    }
    if (deepest > out.maxDepth) out.maxDepth = deepest;
    out.moveCount += 1;
}

// 根节点累计吃到过多少次访问。KataGo 的 `maxVisits` 是这个数的上限，不是"每手再加多少"：
// 树复用之后，上一手的搜索已经算在这个数里了，所以一个局面常常只需要补几次甚至零次。
double rootVisits(const Search& s) {
    const Tree& t = s.tree;
    const int begin = t.firstEdge[0];
    const int end = begin + t.edgeCount[0];
    double sum = 0.0;
    for (int e = begin; e < end; ++e) sum += t.edges[e].visits;
    return sum;
}

constexpr int kMaxPaidReviews = 2;
constexpr int kMaxDivergenceReviews = 8;

std::vector<float> rootSearchErrors(Evaluator& evaluator, const std::vector<Search>& games,
                                    const std::vector<int>& active, Scratch& scratch) {
    const int n = static_cast<int>(active.size());
    scratch.searchErrors.assign(n, -1.0f);
    bool anyHead = false;
    for (int net = 0; net < evaluator.count(); ++net) anyHead |= evaluator.hasSearchError(net);
    if (!anyHead || n == 0) return scratch.searchErrors;
    scratch.logits.assign(static_cast<std::size_t>(n) * kNnPolicy, 0.0f);
    scratch.values.assign(n, 0.5f);
    for (int net = 0; net < evaluator.count(); ++net) {
        scratch.group.clear();
        scratch.slot.clear();
        for (int i = 0; i < n; ++i) {
            const Search& game = games[active[i]];
            if (game.net == net) {
                scratch.group.push_back(game.tree.nodes[0]);
                scratch.slot.push_back(i);
            }
        }
        if (scratch.group.empty()) continue;
        scratch.groupLogits.resize(scratch.group.size() * kNnPolicy);
        scratch.groupValues.resize(scratch.group.size());
        scratch.groupSearchErrors.assign(scratch.group.size(), -1.0f);
        evaluator.eval(net, scratch.group.data(), static_cast<int>(scratch.group.size()),
                       scratch.groupLogits.data(), scratch.groupValues.data(), nullptr,
                       scratch.groupSearchErrors.data());
        for (std::size_t k = 0; k < scratch.slot.size(); ++k) {
            scratch.searchErrors[scratch.slot[k]] = scratch.groupSearchErrors[k];
        }
    }
    return scratch.searchErrors;
}

struct DivergenceMetric {
    int index = -1;
    double surprise = 0.0;
    double searchError = -1.0;
    bool eligible = false;
};

std::vector<int> selectDivergenceReviews(const std::vector<DivergenceMetric>& metrics,
                                         DivergenceStats& stats) {
    std::vector<double> surprises;
    std::vector<double> errors;
    for (const DivergenceMetric& metric : metrics) {
        if (!std::isfinite(metric.searchError)) {
            ++stats.nonFiniteSearchError;
        } else if (metric.searchError < 0.0) {
            ++stats.missingSearchError;
        } else {
            surprises.push_back(metric.surprise);
            errors.push_back(metric.searchError);
        }
    }
    std::vector<int> selected;
    if (errors.empty()) return selected;
    std::sort(surprises.begin(), surprises.end());
    std::sort(errors.begin(), errors.end());
    const auto q90 = [](const std::vector<double>& values) {
        return values[static_cast<std::size_t>(0.90 * (values.size() - 1))];
    };
    const double surpriseThreshold = q90(surprises);
    const double errorThreshold = q90(errors);
    ++stats.chunks;
    stats.surpriseThresholdSum += surpriseThreshold;
    stats.errorThresholdSum += errorThreshold;
    std::vector<const DivergenceMetric*> candidates;
    for (const DivergenceMetric& metric : metrics) {
        if (metric.eligible && std::isfinite(metric.searchError) && metric.searchError >= 0.0 &&
            metric.surprise >= surpriseThreshold && metric.searchError >= errorThreshold) {
            candidates.push_back(&metric);
        }
    }
    stats.candidates += static_cast<long long>(candidates.size());
    std::sort(candidates.begin(), candidates.end(), [](const auto* a, const auto* b) {
        const double sa = a->surprise * a->searchError;
        const double sb = b->surprise * b->searchError;
        return sa != sb ? sa > sb : a->index < b->index;
    });
    const int count = std::min<int>(kMaxDivergenceReviews, candidates.size());
    selected.reserve(count);
    for (int i = 0; i < count; ++i) selected.push_back(candidates[i]->index);
    return selected;
}

bool prepareReview(Search& game, ReviewKind kind, int cap, int index, std::vector<int>& pending) {
    const int have = static_cast<int>(rootVisits(game));
    game.budget = std::max(0, cap - have);
    if (game.budget > 0) {
        if (game.paidReviews >= kMaxPaidReviews) return false;
        ++game.paidReviews;
    }
    const RootTarget before = measureRoot(game.tree);
    game.ticksDone = 0;
    game.valueBeforeReview = static_cast<float>(before.value);
    game.reviewKind = kind;
    game.policyBeforeReview.assign(before.policy.begin(), before.policy.end());
    game.top1BeforeReview = before.top1;
    pending.push_back(index);
    return true;
}

void reviewDifficultRoots(Evaluator& evaluator, std::vector<Search>& games,
                          const std::vector<int>& active, std::vector<int>& pending,
                          std::vector<int>& live, Scratch& scratch,
                          const Options& o, ChunkResult& out) {
    const auto started = std::chrono::steady_clock::now();
    pending.clear();
    const int cap = std::max({o.reboundVisits, o.visits, o.fullVisits});
    std::vector<bool> selected(games.size(), false);
    for (int index : active) {
        Search& game = games[index];
        game.confirmedRebound = false;
        game.reviewKind = ReviewKind::None;
        game.valueBeforeReview = -1.0f;
        game.policyBeforeReview.clear();
        game.top1BeforeReview = -1;
        if (!game.decided) continue;
        const int have = static_cast<int>(rootVisits(game));
        if (have <= 0) continue;
        const double value = meanRootValue(game.tree);
        if (!reboundCandidate(game, redWinRate(value, game.tree.nodes[0].side))) continue;
        ++out.rebound.candidates;
        if (prepareReview(game, ReviewKind::Rebound, cap, index, pending)) {
            selected[index] = true;
            ++out.rebound.reviews;
        }
    }

    const std::vector<float> errors = rootSearchErrors(evaluator, games, active, scratch);
    std::vector<DivergenceMetric> metrics;
    metrics.reserve(active.size());
    for (std::size_t i = 0; i < active.size(); ++i) {
        const int index = active[i];
        Search& game = games[index];
        const Tree& tree = game.tree;
        const int begin = tree.firstEdge[0];
        const int end = begin + tree.edgeCount[0];
        const bool passOnly = end - begin == 1 && isPass(tree.move[begin]);
        const RootTarget target = measureRoot(tree);
        if (target.top1 < 0 || passOnly) continue;
        const int have = static_cast<int>(rootVisits(game));
        const bool eligible = !selected[index] && game.budgetFull &&
                              game.paidReviews < kMaxPaidReviews && have < cap;
        metrics.push_back({index, target.surprise, errors[i], eligible});
    }
    for (int index : selectDivergenceReviews(metrics, out.divergence)) {
        Search& game = games[index];
        if (prepareReview(game, ReviewKind::Divergence, cap, index, pending)) {
            selected[index] = true;
            ++out.divergence.reviews;
        }
    }

    while (true) {
        live.clear();
        for (int index : pending) {
            if (games[index].ticksDone < games[index].budget) live.push_back(index);
        }
        if (live.empty()) break;
        tick(evaluator, games, live, scratch, o, o.stats ? &out.timing : nullptr);
        out.review.extraVisits += static_cast<long long>(live.size());
        for (int index : live) {
            Search& game = games[index];
            if (game.reviewKind == ReviewKind::Rebound) ++out.rebound.extraVisits;
            ++game.ticksDone;
        }
    }
    for (int index : pending) {
        Search& game = games[index];
        const RootTarget after = measureRoot(game.tree);
        const double kl = policyKl(after.policy, game.policyBeforeReview);
        const double change = std::fabs(after.value - game.valueBeforeReview);
        out.review.policyKl += kl;
        out.review.valueChange += change;
        if (after.top1 != game.top1BeforeReview) ++out.review.top1Changes;
        if (kl >= 0.05 || change >= 0.05 || after.top1 != game.top1BeforeReview) {
            ++out.review.changedTargets;
        }
        if (game.reviewKind == ReviewKind::Rebound && confirmRebound(game, after.value)) {
            game.budgetFull = true;
            ++out.rebound.confirmed;
        }
    }
    out.review.seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

int runSearchCheck() {
    Options o;
    o.ruleset = g_ruleset = Ruleset::NoPass;
    Search rebound;
    rebound.tree.reset(makeStart());
    for (int i = 0; i < o.decidedWindow * 2; ++i) {
        trackDecided(rebound, o, i % 2 == 0 ? 0.97 : 0.03);
        if (rebound.decided) return 1;
    }
    for (int i = 0; i < o.decidedWindow; ++i) {
        // Alternating mover estimates of the same leading colour count together.
        trackDecided(rebound, o, redWinRate(i % 2 == 0 ? 0.98 : 0.02, i % 2));
    }
    if (!rebound.decided || rebound.leadingSide != 1 || !reboundCandidate(rebound, 0.9) ||
        !reboundCandidate(rebound, 0.01) || confirmRebound(rebound, 0.92) ||
        !rebound.decided || !confirmRebound(rebound, 0.85) || rebound.decided ||
        rebound.leadingStreak != 0) return 1;
    for (int i = 0; i < o.decidedWindow; ++i) trackDecided(rebound, o, 0.02);
    if (!reboundCandidate(rebound, 0.10) || reboundCandidate(rebound, 0.09)) return 1;
    rebound.samples.emplace_back();
    rebound.samples.back().ply = 4;
    markPreviousReboundRow(rebound, 6);  // A missing preceding full-search row must stay missing.
    if (rebound.samples.back().rebound) return 1;
    markPreviousReboundRow(rebound, 5);
    for (int i = 0; i < 5; ++i) {
        rebound.samples.emplace_back();
        markReboundRow(rebound, rebound.samples.back());
    }
    if (!rebound.samples.front().rebound || rebound.reboundRows != 4 ||
        rebound.samples.back().rebound) return 1;

    DivergenceStats divergenceStats;
    std::vector<DivergenceMetric> metrics;
    for (int i = 0; i < 20; ++i) {
        metrics.push_back({i, (i + 1) / 20.0, (i + 1) / 20.0, true});
    }
    const std::vector<int> divergence = selectDivergenceReviews(metrics, divergenceStats);
    if (divergence.empty() || divergence.front() != 19 || divergence.size() > kMaxDivergenceReviews ||
        divergenceStats.candidates != static_cast<long long>(divergence.size())) return 1;
    metrics[0].surprise = 100.0;  // High surprise with low search error is not a candidate.
    metrics[1].searchError = 100.0;  // High search error with low surprise is not one either.
    const std::vector<int> crossed = selectDivergenceReviews(metrics, divergenceStats);
    if (std::find(crossed.begin(), crossed.end(), 0) != crossed.end() ||
        std::find(crossed.begin(), crossed.end(), 1) != crossed.end()) return 1;
    for (DivergenceMetric& metric : metrics) metric.searchError = -1.0;
    if (!selectDivergenceReviews(metrics, divergenceStats).empty() ||
        divergenceStats.missingSearchError != 20) return 1;

    if (totalMarginFromMover(4.0, 0, 0.5) != 4.5 ||
        totalMarginFromMover(4.0, 1, 0.5) != 3.5 ||
        totalMarginFromMover(-4.0, 0, -0.5) != -4.5 ||
        totalMarginFromMover(-4.0, 1, -0.5) != -3.5) {
        std::cerr << "searchcheck: mover-relative komi conversion failed\n";
        return 1;
    }
    o.refreshReusedRoot = true;
    o.noise = 0.35;
    std::array<float, kNnPolicy> logits{};
    Search game;
    Node board;
    board.rem.fill(3);
    Search budgeted;
    budgeted.tree.reset(board);
    std::vector<int> budgetPending;
    if (!prepareReview(budgeted, ReviewKind::Rebound, 512, 0, budgetPending) ||
        !prepareReview(budgeted, ReviewKind::Divergence, 512, 0, budgetPending) ||
        prepareReview(budgeted, ReviewKind::Divergence, 512, 0, budgetPending) ||
        budgeted.paidReviews != kMaxPaidReviews || budgetPending.size() != 2) return 1;
    game.tree.reset(board);
    const int child = game.tree.newNode(board);
    expand(game, o, child, logits.data());
    Tree& tree = game.tree;
    const int oldEdge = tree.firstEdge[child];
    const Move tracked = tree.move[oldEdge];
    const int grandchild = tree.newNode(board);
    tree.edges[oldEdge] = Edge{tree.edges[oldEdge].prior, 7, 4, 2, grandchild};
    tree.nodeVisits[child] = 8;
    tree.nodeVisits[grandchild] = 7;

    tree.promote(child, o.refreshReusedRoot);
    if (!needsRootRefresh(tree, o) || tree.nodeVisits != std::vector<int>{8, 7}) return 1;
    // Make this inherited action fall below the new raw top 32.
    logits[tracked.cell * kNumbers + tracked.number - 1] = -2;
    expand(game, o, 0, logits.data(), true);
    const int begin = tree.firstEdge[0];
    const int end = begin + tree.edgeCount[0];
    if (end - begin != 32 || rootVisits(game) != 7 || needsRootRefresh(tree, o)) return 1;
    double priorSum = 0;
    bool trackedEdge = false;
    for (int e = begin; e < end; ++e) {
        const Edge& edge = tree.edges[e];
        priorSum += edge.prior;
        if (tree.move[e].cell == tracked.cell && tree.move[e].number == tracked.number) {
            trackedEdge = edge.visits == 7 && edge.value == 4 && edge.score == 2 && edge.child == 1;
        }
    }
    if (!trackedEdge || std::abs(priorSum - 1.0) > 1e-6) return 1;
    game.reviewKind = ReviewKind::Divergence;
    game.valueBeforeReview = 0.25f;
    if (!advance(game, o, 0, true, false) || game.samples.size() != 1 ||
        game.samples.front().reviewKind != ReviewKind::Divergence ||
        game.samples.front().valueBeforeReview != 0.25f) return 1;
    const auto& policy = game.samples.front().policy;
    if (std::abs(std::accumulate(policy.begin(), policy.end(), 0.0) - 1.0) > 1e-6) return 1;
    o.branchProb = 1.0;
    o.exactEndgamePlies = 5;
    Search main, branch;
    main.tree.reset(board);
    expand(main, o, 0, logits.data());
    const Move mainMove = main.tree.move[0];
    main.tree.edges[0].visits = 8;
    std::mt19937_64 branchRng(9);
    if (!advance(main, o, 0, true, false, &branchRng, &branch) ||
        branch.tree.nodes.empty() || branch.tree.nodes[0].board == main.tree.nodes[0].board ||
        branch.samples.size() != 0 || main.samples.size() != 1 ||
        main.history.size() != 1 || main.history[0].cell != mainMove.cell) return 1;
    // The sample at the fork keeps the main outcome. Later samples use the
    // branch outcome even though the two lines share a split-group ID.
    main.tree.nodes[0].raw = 1;
    branch.tree.nodes[0].raw = -1;
    branch.samples.emplace_back();
    labelOutcome(main, 0.5, 7);
    labelOutcome(branch, 0.5, 7);
    if (main.samples[0].value != 1.0f || branch.samples[0].value != 0.0f ||
        main.samples[0].finalScore != 1 || branch.samples[0].finalScore != -1 ||
        main.samples[0].finalBoard == branch.samples[0].finalBoard ||
        main.samples[0].game != branch.samples[0].game) return 1;

    Position late;
    o.ruleset = g_ruleset = Ruleset::Classic;
    late.setRuleset(o.ruleset);
    while (pliesRemaining(late) > 2) {
        if (!late.play(late.legalMoves().front())) return 1;
    }
    Search tail;
    tail.tree.reset(nodeFromPosition(late));
    tail.history = late.history();
    ChunkResult stats;
    o.exactEndgameNodes = 1;
    if (finishExactTail(tail, o, stats) || !tail.samples.empty() ||
        tail.tree.nodes[0].ply != late.ply()) return 1;
    o.exactEndgameNodes = 4096;
    if (!finishExactTail(tail, o, stats) || !terminalState(tail.tree.nodes[0]) ||
        tail.samples.size() != 2 || stats.exactRows != 2) return 1;
    labelOutcome(tail, o.komi, 8);
    for (const Sample& sample : tail.samples) {
        if (!sample.exact || sample.value != sample.rootValue ||
            std::abs(std::accumulate(sample.policy.begin(), sample.policy.end(), 0.0) - 1.0) > 1e-6) return 1;
    }
    Search exactRebound;
    exactRebound.tree.reset(nodeFromPosition(late));
    exactRebound.history = late.history();
    exactRebound.decided = true;
    const double finalRed = tail.tree.nodes[0].raw + o.komi;
    exactRebound.leadingSide = finalRed > 0 ? -1 : 1;
    exactRebound.samples.emplace_back();
    exactRebound.samples.back().ply = static_cast<std::uint8_t>(late.ply() - 1);
    o.reboundVisits = 512;
    if (!finishExactTail(exactRebound, o, stats) || stats.rebound.exactDisagreements != 1 ||
        !exactRebound.samples.front().rebound || !exactRebound.samples.back().exact ||
        exactRebound.samples.back().rebound) return 1;
    std::puts("searchcheck: promotion, branch labels, shared reviews, divergence triggers and exact-tail targets passed");
    return 0;
}

ChunkResult playSelfplayChunk(Evaluator& evaluator, const Options& o, int start, int count) {
    ChunkResult out;
    std::vector<Search> games(static_cast<std::size_t>(count));
    std::mt19937_64 branchRng(o.seed ^ (0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(start)));
    std::vector<int> active;
    Scratch scratch;
    for (int g = 0; g < count; ++g) {
        seedOpenings(games[static_cast<std::size_t>(g)], o,
                     o.seed + 7919ULL * static_cast<std::uint64_t>(start + g));
    }
    std::vector<int> live;
    std::vector<int> reviews;
    for (int moveNo = 0; moveNo < kMaxPlies + 4; ++moveNo) {
        active.clear();
        for (int g = 0; g < static_cast<int>(games.size()); ++g) {
            Search& game = games[g];
            const Node& root = game.tree.nodes[0];
            if (terminalState(root)) continue;
            if (kMaxPlies - root.stones <= o.exactEndgamePlies) {
                const auto started = std::chrono::steady_clock::now();
                const bool solved = finishExactTail(game, o, out);
                out.exactSeconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started).count();
                if (solved) continue;
                ++out.exactFallbacks;
            }
            active.push_back(g);
        }
        if (active.empty()) break;
        live.clear();
        for (int g : active) {
            if (needsRootRefresh(games[g].tree, o)) live.push_back(g);
        }
        if (!live.empty()) tick(evaluator, games, live, scratch, o, nullptr, true);
        {
            // 每手先定**上限**（KataGo 的 maxVisits 口径），再减去已经继承的访问数。
            // 两档时上限按 满算/快算 取；`--full-visits 0` 时上限就是 `--visits`，
            // 且每个局面都写语料（老行为）。继承的已经够了的局面，这手一次都不搜。
            int widest = 0;
            for (int g : active) {
                Search& s = games[static_cast<std::size_t>(g)];
                int cap = o.visits;
                bool full = true;
                if (o.fullVisits > 0 && s.branchFrom < 0) {
                    const double fullP = s.decided ? o.decidedFullProb : o.fullProb;
                    full = s.forceFull ||
                           std::uniform_real_distribution<double>(0.0, 1.0)(s.rng) < fullP;
                    cap = full ? o.fullVisits : (s.decided ? o.decidedVisits : o.fastVisits);
                }
                s.budgetFull = full;
                const int have = static_cast<int>(rootVisits(s));
                s.haveAtMove = have;
                s.budget = cap > have ? cap - have : 0;
                s.ticksDone = 0;
                if (s.budget > widest) widest = s.budget;
            }
            for (int visit = 0; visit < widest; ++visit) {
                live.clear();
                for (int g : active) {
                    if (games[static_cast<std::size_t>(g)].ticksDone <
                        games[static_cast<std::size_t>(g)].budget) {
                        live.push_back(g);
                    }
                }
                if (live.empty()) break;
                tick(evaluator, games, live, scratch, o, o.stats ? &out.timing : nullptr);
                for (int g : live) ++games[static_cast<std::size_t>(g)].ticksDone;
            }
        }
        if (o.reboundVisits > 0) {
            reviewDifficultRoots(evaluator, games, active, reviews, live, scratch, o, out);
        }
        if (o.depthStats) {
            for (int g : active) {
                accumulateDepth(games[static_cast<std::size_t>(g)].tree, out);
            }
        }
        for (int g : active) {
            Search& s = games[static_cast<std::size_t>(g)];
            Search branch;
            const bool canFork = g < count && o.branchProb > 0.0;
            if (!advance(s, o, moveNo, s.budgetFull, true, canFork ? &branchRng : nullptr, &branch)) {
                s.tree.terminal[0] = 1;
            }
            if (!branch.tree.nodes.empty()) {
                branch.branchFrom = g;
                games.push_back(std::move(branch));
                ++out.branches;
            }
        }
    }
    for (int g = 0; g < static_cast<int>(games.size()); ++g) {
        Search& game = games[g];
        const Node& final = game.tree.nodes[0];
        const double total = static_cast<double>(final.raw) + o.komi;
        const double red = total > 0.0 ? 1.0 : (total < 0.0 ? 0.0 : 0.5);
        if (g < count && terminalState(final)) {
            if (red > 0.5) ++out.redWins;
            else if (red < 0.5) ++out.blackWins;
            else ++out.draws;
        } else if (g < count) {
            ++out.draws;
        }
        if (!terminalState(final)) continue;
        // Keep a branch and its opening in the same training/validation split.
        labelOutcome(game, o.komi, static_cast<std::uint32_t>(start + (g < count ? g : game.branchFrom)));
        auto& gameSamples = game.samples;
        for (const Sample& sample : gameSamples) {
            if (sample.rebound) {
                out.samples.push_back(sample);
                ++out.rebound.extraRows;
            }
            if (sample.reviewKind != ReviewKind::None) {
                ++out.review.labeledReviews;
            }
            if (sample.reviewKind == ReviewKind::Rebound) {
                ++out.rebound.labeledReviews;
                out.rebound.beforeError += std::fabs(sample.valueBeforeReview - sample.value);
                out.rebound.afterError += std::fabs(sample.rootValue - sample.value);
            }
        }
        if (g >= count) {
            out.branchRows += static_cast<long long>(gameSamples.size());
            out.samples.insert(out.samples.end(), gameSamples.begin(), gameSamples.end());
            continue;
        }
        out.dbg.insert(out.dbg.end(), games[static_cast<std::size_t>(g)].dbg.begin(),
                       games[static_cast<std::size_t>(g)].dbg.end());
        // Redistribute this game's write budget: (1-w) uniform, w by surprise.  The
        // weights sum to the number of positions, so the shard keeps its size, and
        // the fractional part is resolved by one coin flip (KataGo does the same).
        double n = 0.0;
        double surpriseSum = 0.0;
        for (const Sample& sample : gameSamples) {
            if (!sample.exact) {
                ++n;
                surpriseSum += sample.surprise;
            }
        }
        std::mt19937_64 rng(o.seed + 104729ULL * static_cast<std::uint64_t>(start + g));
        for (const Sample& sample : gameSamples) {
            double weight = 1.0;
            if (!sample.exact && o.surpriseWeight > 0.0 && surpriseSum > 1e-9) {
                const double share = sample.surprise / surpriseSum;
                weight = (1.0 - o.surpriseWeight) + o.surpriseWeight * share * n;
            }
            if (sample.rebound || sample.reviewKind != ReviewKind::None) weight = std::max(1.0, weight);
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
    std::vector<std::array<float, 4>> dbgAll;
    int redWins = 0;
    int blackWins = 0;
    int draws = 0;
    TickTiming timing;
    double depthSum = 0.0;
    long long depthVisits = 0;
    int maxDepth = 0;
    long long moves = 0;
    int branches = 0;
    long long branchRows = 0;
    int exactTails = 0;
    int exactFallbacks = 0;
    long long exactRows = 0;
    long long exactNodes = 0;
    double exactSeconds = 0.0;
    ReboundStats rebound;
    ReviewStats review;
    DivergenceStats divergence;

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
    std::atomic<bool> failed{false};
    std::mutex printMutex;
    std::mutex partsMutex;
    std::vector<std::string> parts;

    // `opts` is this group's copy: same run, but its own A.
    auto work = [&](Evaluator& ev, Options opts) {
        try {
            ev.setA(opts.komi);
#ifdef _OPENMP
            if (groups > 1) {
                // The outer groups already provide the parallelism; give each one a
                // slice of the cores instead of letting every batch spawn the lot.
                const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
                omp_set_num_threads(static_cast<int>(std::max(1u, hw / static_cast<unsigned>(groups))));
            }
#endif
            while (!failed.load()) {
                const int c = nextChunk.fetch_add(1);
                if (c >= chunks) break;
                const int start = c * opts.batchGames;
                const int count = std::min(opts.batchGames, opts.games - start);
                results[static_cast<std::size_t>(c)] = playSelfplayChunk(ev, opts, start, count);
                // 这一块下完就立刻落盘（每块都是完整分片）。只在最后写一次的话，进程被
                // kill 或机器重启会让已经烧掉的成小时显卡时间连同内存一起消失——2026-12-10
                // 就因为这一点，3,840 局（7 小时）白跑。
                if (!results[static_cast<std::size_t>(c)].samples.empty()) {
                    const std::string part = partPath(opts.out, c);
                    if (writeShard(part, results[static_cast<std::size_t>(c)].samples, opts.ruleset)) {
                        std::lock_guard<std::mutex> lock(partsMutex);
                        parts.push_back(part);
                    }
                }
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
        } catch (const std::exception& error) {
            failed.store(true);
            std::lock_guard<std::mutex> lock(printMutex);
            std::cerr << error.what() << '\n';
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

    if (failed.load()) return 1;

    for (ChunkResult& r : results) {
        // Move, not copy: a generation is ~113k samples of 3 KB each, and holding
        // two copies of that is 700 MB for nothing.
        all.insert(all.end(), std::make_move_iterator(r.samples.begin()),
                   std::make_move_iterator(r.samples.end()));
        r.samples.clear();
        dbgAll.insert(dbgAll.end(), r.dbg.begin(), r.dbg.end());
        r.dbg.clear();
        r.samples.shrink_to_fit();
        redWins += r.redWins;
        blackWins += r.blackWins;
        draws += r.draws;
        timing.descend += r.timing.descend;
        timing.eval += r.timing.eval;
        timing.expand += r.timing.expand;
        timing.ticks += r.timing.ticks;
        depthSum += r.visitDepthSum;
        depthVisits += r.visitCount;
        if (r.maxDepth > maxDepth) maxDepth = r.maxDepth;
        moves += r.moveCount;
        branches += r.branches;
        branchRows += r.branchRows;
        exactTails += r.exactTails;
        exactFallbacks += r.exactFallbacks;
        exactRows += r.exactRows;
        exactNodes += r.exactNodes;
        exactSeconds += r.exactSeconds;
        rebound.add(r.rebound);
        review.add(r.review);
        divergence.add(r.divergence);
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (!writeShard(o.out, all, o.ruleset)) {
        std::cerr << "cannot write " << o.out << "\n";
        return 1;
    }
    // 合并文件写成功了，分块副本就没用了（每个副本都是 600 MB 级）。
    for (const std::string& p : parts) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    std::printf("wrote %zu samples to %s\n", all.size(), o.out.c_str());
    std::printf(
        "games=%d batch=%d groups=%d visits=%d seconds=%.1f games/s=%.3f positions/s=%.1f sims/s=%.0f\n",
        o.games, o.batchGames, groups, o.visits, seconds, o.games / seconds, all.size() / seconds,
        static_cast<double>(all.size()) * o.visits / seconds);
    std::printf("red=%d black=%d draw=%d\n", redWins, blackWins, draws);
    if (o.fullVisits > 0) {
        std::printf(
            "two-tier full=%d(p=%.2f) fast=%d decided(p=%.2f visits=%d after %d plies of "
            "|v-.5|>%.2f) odd=%.3f expected visits/move=%.0f\n",
            o.fullVisits, o.fullProb, o.fastVisits, o.decidedFullProb, o.decidedVisits,
            o.decidedWindow, 0.5 - o.decidedWinRate, o.oddProb,
            o.fullProb * o.fullVisits + (1.0 - o.fullProb) * o.fastVisits);
        std::fflush(stdout);
    }
    if (o.depthStats && depthVisits > 0) {
        // 访问加权平均深度：一次搜索的访问分布在第几层。宽度优先会把访问压在 1~2，
        // 钻深的能到 5~10；同一个访问数下这个数才是"搜得多深"。
        std::printf("DEPTH visit_weighted_mean=%.2f max=%d moves=%lld\n",
                    depthSum / static_cast<double>(depthVisits), maxDepth, moves);
        std::fflush(stdout);
    }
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
    if (o.branchProb > 0.0 || o.exactEndgamePlies > 0) {
        std::printf("SELFPLAY_EXTRAS branches=%d branch_rows=%lld exact_tails=%d exact_rows=%lld "
                    "exact_fallbacks=%d exact_nodes=%lld exact_worker_seconds=%.3f\n",
                    branches, branchRows, exactTails, exactRows, exactFallbacks, exactNodes, exactSeconds);
    }
    if (o.reboundVisits > 0) {
        std::printf("REBOUND candidates=%lld reviews=%lld confirmed=%lld extra_visits=%lld "
                    "extra_rows=%lld exact_disagreements=%lld labeled_reviews=%lld "
                    "outcome_abs_error_before_sum=%.6f outcome_abs_error_after_sum=%.6f\n",
                    rebound.candidates, rebound.reviews, rebound.confirmed, rebound.extraVisits,
                    rebound.extraRows, rebound.exactDisagreements, rebound.labeledReviews,
                    rebound.beforeError, rebound.afterError);
        std::printf("HARD_REVIEW extra_visits=%lld labeled_reviews=%lld changed_targets=%lld "
                    "top1_changes=%lld policy_kl_sum=%.6f root_value_abs_change_sum=%.6f seconds=%.3f\n",
                    review.extraVisits, review.labeledReviews, review.changedTargets,
                    review.top1Changes, review.policyKl, review.valueChange, review.seconds);
        std::printf("DIVERGENCE candidates=%lld reviews=%lld missing_search_error=%lld "
                    "nonfinite_search_error=%lld chunks=%lld surprise_q90_mean=%.6f "
                    "search_error_q90_mean=%.6f\n",
                    divergence.candidates, divergence.reviews, divergence.missingSearchError,
                    divergence.nonFiniteSearchError, divergence.chunks,
                    divergence.chunks ? divergence.surpriseThresholdSum / divergence.chunks : 0.0,
                    divergence.chunks ? divergence.errorThresholdSum / divergence.chunks : 0.0);
    }
    reportTargets(all, o.ruleset);
    // 诊断（`SHUYI_DBG_SAMPLES=1`）：语料行的目标里有多少访问是"继承来的"。
    // 树复用之后 total = 继承 + 本手新增，继承的那部分是按祖先局面的预算分出来的，
    // 它到底能不能当"这个局面搜了 800 次"的证据，就看这个比例。
    if (std::getenv("SHUYI_DBG_SAMPLES") && !dbgAll.empty()) {
        std::vector<float> share;
        share.reserve(dbgAll.size());
        double touched = 0.0;
        double sum = 0.0;
        int zeroNew = 0;
        for (const std::array<float, 4>& r : dbgAll) {
            const float total = r[2] > 0.0f ? r[2] : 1.0f;
            const float s = std::clamp(r[1] / total, 0.0f, 1.0f);
            share.push_back(s);
            sum += static_cast<double>(s);
            touched += static_cast<double>(r[3]);
            if (r[1] >= total - 0.5f) ++zeroNew;
        }
        std::sort(share.begin(), share.end());
        const auto pick = [&](double p) {
            const auto i = static_cast<std::size_t>(p * static_cast<double>(share.size() - 1));
            return share[i];
        };
        const double n = static_cast<double>(dbgAll.size());
        std::printf("DBG_ROWS rows=%.0f inherited_share p10=%.3f p50=%.3f p90=%.3f mean=%.3f "
                    "zero_new=%.1f%% touched=%.1f\n",
                    n, pick(0.10), pick(0.50), pick(0.90), sum / n,
                    100.0 * zeroNew / n, touched / n);
        std::fflush(stdout);
    }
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
    oB.uncertaintyWeight = o.uncertaintyWeightB;
    oB.dynamicCpuct = o.dynamicCpuctB;
    if (!o.utilityB.empty()) oB.utility = o.utilityB;
    if (o.utilityScoreB >= 0.0) oB.utilityScore = o.utilityScoreB;
    if (o.utilityScaleB > 0.0) oB.utilityScale = o.utilityScaleB;
    if (o.cpuctB > 0.0) oB.cpuct = o.cpuctB;
    if (o.rootKB >= 0) oB.rootK = o.rootKB;
    if (o.topKB >= 0) oB.topK = o.topKB;
    if (o.noForcedFirstB) oB.noForcedFirst = true;
    if (o.forcedFirstB) oB.noForcedFirst = false;
    if (o.priorMassB >= 0.0) oB.priorMass = o.priorMassB;
    const bool perSideUtility = oB.utility != o.utility || oB.utilityScore != o.utilityScore ||
                                oB.utilityScale != o.utilityScale || oB.cpuct != o.cpuct;
    const bool perSideShape = oB.rootK != o.rootK || oB.topK != o.topK ||
                              oB.noForcedFirst != o.noForcedFirst ||
                              oB.priorMass != o.priorMass;
    const bool perSideSampling = oB.uncertaintyWeight != o.uncertaintyWeight ||
                                 oB.dynamicCpuct != o.dynamicCpuct;
    if (perSideSampling) {
        std::printf("search weighting A: uncertainty=%d dynamic_cpuct=%d | "
                    "B: uncertainty=%d dynamic_cpuct=%d\n",
                    o.uncertaintyWeight, o.dynamicCpuct,
                    oB.uncertaintyWeight, oB.dynamicCpuct);
        std::fflush(stdout);
    }
    if (perSideShape) {
        std::printf("search shape A: root-k=%d top-k=%d no-forced-first=%d | "
                    "B: root-k=%d top-k=%d no-forced-first=%d\n",
                    o.rootK, o.topK, o.noForcedFirst ? 1 : 0,
                    oB.rootK, oB.topK, oB.noForcedFirst ? 1 : 0);
        std::fflush(stdout);
    }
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
        std::vector<int> live;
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
                const int cap = side == 0 ? o.visits : budgetB;
                // side 0 是 A、1 是 B（由上面 aToMove 分组，跟随 A/B 而不是颜色），
                // 所以 B 侧的效用和 cpuct 只作用在 B 要走的那一半局面上。
                const Options& sideOptions = side == 0 ? o : oB;
                // `maxVisits` 口径：上限减去继承来的访问数，已经够了就不再搜。
                int widest = 0;
                for (int g : group[side]) {
                    const int have = static_cast<int>(rootVisits(games[g]));
                    const int need = cap > have ? cap - have : 0;
                    games[g].budget = need;
                    games[g].ticksDone = 0;
                    if (need > widest) widest = need;
                }
                for (int visit = 0; visit < widest; ++visit) {
                    live.clear();
                    for (int g : group[side]) {
                        if (games[g].ticksDone < games[g].budget) live.push_back(g);
                    }
                    if (live.empty()) break;
                    tick(evaluator, games, live, scratch, sideOptions);
                    for (int g : live) ++games[g].ticksDone;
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
                         "\"cpuct\": %.6f, \"cpuct_b\": %.6f, "
                         "\"root_k\": %d, \"root_k_b\": %d, \"top_k\": %d, \"top_k_b\": %d, "
                         "\"no_forced_first\": %d, \"no_forced_first_b\": %d, "
                         "\"uncertainty_weight\": %s, \"uncertainty_weight_b\": %s, "
                         "\"dynamic_cpuct\": %s, \"dynamic_cpuct_b\": %s, "
                         "\"cpuct_prior_std\": %.6f, \"cpuct_prior_weight\": %.6f, "
                         "\"cpuct_min_scale\": %.6f, \"cpuct_max_scale\": %.6f, "
                         "\"uncertainty_reference\": %.6f, \"uncertainty_floor\": %.6f, "
                         "\"uncertainty_min_weight\": %.6f, \"uncertainty_max_weight\": %.6f, "
                         "\"tree_reuse\": %s, \"root_noise\": %.6f, \"opening\": %d}\n",
                         o.nameA.c_str(), o.nameB.c_str(), o.games, aWins, bWins, draws, score,
                         o.komi, o.visits, o.visitsB > 0 ? o.visitsB : o.visits, rulesetName(o.ruleset),
                         static_cast<unsigned long long>(o.seed), seconds,
                         o.utility.c_str(), oB.utility.c_str(), o.utilityScore, oB.utilityScore,
                         o.cpuct, oB.cpuct,
                         o.rootK, oB.rootK, o.topK, oB.topK,
                         o.noForcedFirst ? 1 : 0, oB.noForcedFirst ? 1 : 0,
                         o.uncertaintyWeight ? "true" : "false", oB.uncertaintyWeight ? "true" : "false",
                         o.dynamicCpuct ? "true" : "false", oB.dynamicCpuct ? "true" : "false",
                         o.cpuctPriorStd, o.cpuctPriorWeight, o.cpuctMinScale, o.cpuctMaxScale,
                         o.uncertaintyReference, o.uncertaintyFloor,
                         o.uncertaintyMinWeight, o.uncertaintyMaxWeight,
                         o.noReuse ? "false" : "true", o.noise, o.opening);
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
    std::vector<float> searchErrors(nodes.size(), -1.0f);
    const bool scoreHead = evaluator.hasScoreHead(0);
    evaluator.eval(0, nodes.data(), static_cast<int>(nodes.size()), logits.data(), values.data(),
                   scoreHead ? scores.data() : nullptr, searchErrors.data());
    double maxLogit = 0.0;
    double maxValue = 0.0;
    double maxScore = 0.0;
    double maxSearchError = 0.0;
    // Sample both ends of the batch for the CPU reference.
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (i >= 32 && i < nodes.size() - 32) continue;
        const NnOutput reference = evaluator.reference(0, positions[i]);
        if (!std::isfinite(searchErrors[i])) return 1;
        maxSearchError = std::max(maxSearchError,
            std::fabs(static_cast<double>(searchErrors[i]) - reference.searchError));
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
    std::printf(" search error |max|=%.6f", maxSearchError);
    std::printf("%s\n", scoreHead ? "" : " (no score head)");
    if (maxLogit >= 5e-3 || maxValue >= 5e-3 || maxSearchError >= 5e-3 ||
        (scoreHead && maxScore >= 1e-2)) {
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
            buildNbtftInputs(node.board, node.ply, node.raw, evaluator.a(), planes,
                             static_cast<int>(globalCount), features.data(), globals.data(), g_ruleset);
            std::fwrite(features.data(), sizeof(float), features.size(), f);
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

int main(int argc, char** argv) try {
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
    if (options.mode == "searchcheck") return runSearchCheck();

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
    if (options.mode == "selfplay" || options.mode == "match") {
        std::printf("search A uncertainty=%d dynamic_cpuct=%d prior_std=%.3f prior_weight=%.1f scale=[%.2f,%.2f] "
                    "B uncertainty=%d dynamic_cpuct=%d\n",
                    options.uncertaintyWeight, options.dynamicCpuct, options.cpuctPriorStd,
                    options.cpuctPriorWeight, options.cpuctMinScale, options.cpuctMaxScale,
                    options.uncertaintyWeightB, options.dynamicCpuctB);
        std::fflush(stdout);
    }

    if (options.check) return runCheck(evaluator, options);
    if (options.mode == "serve") return runServe(evaluator, options);
    if (options.mode == "bench") return runBench(evaluator, options);
    if (options.mode == "match") return runMatch(evaluator, options);
    if (options.mode == "oneply") return runOneply(evaluator, options);
    if (options.mode == "selfplay") return runSelfplay(evaluator, options);
    std::cerr << "unknown mode: " << options.mode << "\n";
    return 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
