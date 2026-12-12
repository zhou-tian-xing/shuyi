#include "numerith/score_mcts.h"

#include "shuyi/endgame.h"
#include "shuyi/format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace numerith {
namespace {

using Clock = std::chrono::steady_clock;

std::string moveToken(shuyi::Move move) {
    if (shuyi::isPass(move)) return "pass";
    return shuyi::squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
}

}  // namespace

ScoreMcts::ScoreMcts(std::shared_ptr<OnnxNet> net, ScoreMctsConfig config)
    : net_(std::move(net)), config_(config) {
    // KataGo-contract networks read A as a global input; the search adds A to the
    // score itself, so the value handed to the network must be the same A.
    if (net_) net_->setA(config_.aValue);
    resetTree();
}

bool ScoreMcts::ready(std::string* error) const {
    if (!net_ || !net_->loaded()) {
        if (error) *error = "mcts_score needs an ONNX model: set_model <path>";
        return false;
    }
    if (error) error->clear();
    return true;
}

std::string ScoreMcts::modelName() const { return net_ ? net_->modelName() : std::string(); }

void ScoreMcts::resetTree() {
    nodes_.clear();
    edges_.clear();
    root_ = newNode(-1, shuyi::Move{}, false);
    rootKey_ = 0;
    rootValid_ = false;
}

int ScoreMcts::newNode(int parent, shuyi::Move move, bool terminal) {
    const int index = static_cast<int>(nodes_.size());
    Node node;
    node.parent = parent;
    node.move = move;
    node.firstEdge = static_cast<std::int32_t>(edges_.size());
    node.terminal = terminal ? 1 : 0;
    nodes_.push_back(node);
    return index;
}

void ScoreMcts::reset() { resetTree(); }

void ScoreMcts::ensureRoot(const shuyi::Position& position) {
    if (!rootValid_ || rootKey_ != position.key()) {
        resetTree();
        rootKey_ = position.key();
        rootValid_ = true;
    }
}

void ScoreMcts::onPlay(const shuyi::Position& position, shuyi::Move move) {
    if (nodes_.empty()) {
        resetTree();
        return;
    }
    for (std::uint32_t i = 0; i < nodes_[root_].edgeCount; ++i) {
        Edge& edge = edges_[nodes_[root_].firstEdge + i];
        if (edge.move == move && edge.child >= 0) {
            root_ = edge.child;
            rootKey_ = position.key();
            rootValid_ = true;
            return;
        }
    }
    resetTree();
}

double ScoreMcts::terminalScore(const shuyi::Position& position) const {
    const double total = position.finalScore(config_.aValue);
    return position.sideToMove() == shuyi::Player::Red ? total : -total;
}

bool ScoreMcts::expand(int node, const shuyi::Position& position, std::string* error) {
    if (nodes_[node].edgeCount != 0 || nodes_[node].terminal) return true;
    std::vector<shuyi::Move> moves = position.searchMoves();
    if (moves.empty()) {
        nodes_[node].terminal = 1;
        return true;
    }

    std::array<float, kPolicySize> priors{};
    float score10 = 0.0f;
    if (!net_->priors(position, &priors, &score10, error)) return false;
    const double aSign = position.sideToMove() == shuyi::Player::Red ? 1.0 : -1.0;
    nodes_[node].hasNetScore = 1;
    // Every score in the tree is a total (raw margin + A), which keeps the
    // network's samples and exact terminal results on one scale.
    const double netScore = static_cast<double>(score10) * 10.0 + aSign * config_.aValue;

    std::vector<std::pair<int, float>> ranked;
    ranked.reserve(moves.size());
    bool hasPlacement = false;
    for (std::size_t i = 0; i < moves.size(); ++i) {
        float prior = 0.0f;
        if (shuyi::isPass(moves[i])) {
            prior = 1.0f;
        } else {
            const int index = static_cast<int>(moves[i].cell) * 9 + (moves[i].number - 1);
            if (index >= 0 && index < kPolicySize) prior = priors[static_cast<std::size_t>(index)];
            hasPlacement = true;
        }
        ranked.emplace_back(static_cast<int>(i), prior);
    }
    if (!hasPlacement) {
        // Forced pass: it is the only move.
        ranked.front().second = 1.0f;
    }
    const int width = node == root_ ? std::min(rootWidth_, static_cast<int>(ranked.size()))
                                    : std::max(1, config_.innerWidth);
    std::vector<char> selectable(ranked.size(), node != root_ ? 1 : 0);
    if (node == root_) {
        // The policy indexes (cell, number), and the top few numbers of one cell
        // can all outrank every other cell.  Opening those alone would search one
        // square with eight different numbers.  Take the best move of each cell
        // first, then fill any remaining width with the next-best priors.
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.second > b.second; });
        std::array<char, kBoardCells + 1> cellSeen{};
        std::vector<char> taken(ranked.size(), 0);
        std::vector<int> picked;
        picked.reserve(ranked.size());
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            const shuyi::Move move = moves[static_cast<std::size_t>(ranked[i].first)];
            const int cell = shuyi::isPass(move) ? kBoardCells : static_cast<int>(move.cell);
            if (cellSeen[static_cast<std::size_t>(cell)]) continue;
            cellSeen[static_cast<std::size_t>(cell)] = 1;
            taken[i] = 1;
            picked.push_back(static_cast<int>(i));
        }
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            if (!taken[i]) picked.push_back(static_cast<int>(i));
        }
        for (int i = 0; i < width && i < static_cast<int>(picked.size()); ++i) {
            selectable[static_cast<std::size_t>(picked[static_cast<std::size_t>(i)])] = 1;
        }
    } else if (static_cast<int>(ranked.size()) > width) {
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.second > b.second; });
        ranked.resize(static_cast<std::size_t>(width));
        selectable.assign(ranked.size(), 1);
    }
    double sum = 0.0;
    for (const auto& entry : ranked) sum += std::max(0.0f, entry.second);
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        sum = static_cast<double>(ranked.size());
        for (auto& entry : ranked) entry.second = 1.0f;
    }
    const float inverse = static_cast<float>(1.0 / sum);
    nodes_[node].firstEdge = static_cast<std::int32_t>(edges_.size());
    nodes_[node].edgeCount = static_cast<std::uint32_t>(ranked.size());
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        const auto& entry = ranked[i];
        Edge edge;
        edge.move = moves[static_cast<std::size_t>(entry.first)];
        edge.prior = std::max(0.0f, entry.second) * inverse;
        edge.selectable = selectable[i] != 0;
        edges_.push_back(edge);
    }
    nodes_[node].netScore10 = static_cast<float>(netScore / 10.0);
    return true;
}

void ScoreMcts::widenRoot(int spent) {
    if (nodes_.empty()) return;
    const Node& root = nodes_[root_];
    if (root.edgeCount == 0) return;
    const int begin = root.firstEdge;
    const int end = begin + static_cast<int>(root.edgeCount);
    int opened = 0;
    for (int e = begin; e < end; ++e) {
        if (edges_[e].selectable) ++opened;
    }
    rootWidth_ = opened;
    const int ceiling = std::min(static_cast<int>(root.edgeCount),
                                 std::max(1, config_.rootWidth));
    // One new root move per sixteen visits.  Every opened move costs one leaf
    // evaluation before PUCT can compare it, so opening the requested width up
    // front spends a short search on one-visit placeholders instead of a tree.
    const int desired = std::min(ceiling, std::max(opened, spent / kRootWidenPerVisits));
    if (desired <= opened) return;
    std::vector<int> order;
    order.reserve(static_cast<std::size_t>(end - begin));
    for (int e = begin; e < end; ++e) order.push_back(e);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return edges_[a].prior > edges_[b].prior; });
    std::array<char, kBoardCells + 1> cellSeen{};
    std::vector<char> taken(order.size(), 0);
    std::vector<int> picked;
    picked.reserve(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        const shuyi::Move move = edges_[order[i]].move;
        const int cell = shuyi::isPass(move) ? kBoardCells : static_cast<int>(move.cell);
        if (cellSeen[static_cast<std::size_t>(cell)]) continue;
        cellSeen[static_cast<std::size_t>(cell)] = 1;
        taken[i] = 1;
        picked.push_back(order[i]);
    }
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (!taken[i]) picked.push_back(order[i]);
    }
    for (std::size_t i = 0; i < picked.size() && static_cast<int>(i) < desired; ++i) {
        edges_[picked[i]].selectable = true;
    }
    rootWidth_ = desired;
}

int ScoreMcts::chooseUntried(int node) const {
    int best = -1;
    float bestPrior = -1.0f;
    const Node& parent = nodes_[node];
    for (std::uint32_t i = 0; i < parent.edgeCount; ++i) {
        const int e = parent.firstEdge + static_cast<int>(i);
        if (!edges_[e].selectable || edges_[e].child >= 0) continue;
        if (best < 0 || edges_[e].prior > bestPrior) {
            best = e;
            bestPrior = edges_[e].prior;
        }
    }
    return best;
}

double ScoreMcts::edgeMeanScore(const Edge& edge) const {
    if (edge.visits == 0) return -std::numeric_limits<double>::infinity();
    return edge.scoreSum / static_cast<double>(edge.visits);
}

double ScoreMcts::edgeWinrate(const Edge& edge) const {
    const double mean = edgeMeanScore(edge);
    if (!std::isfinite(mean)) return 0.5;
    return scoreToWinrate(mean);
}

int ScoreMcts::chooseChild(int node) const {
    int best = -1;
    double bestScore = -std::numeric_limits<double>::infinity();
    const Node& parent = nodes_[node];
    const double sqrtVisits = std::sqrt(static_cast<double>(parent.visits) + 1.0);
    for (std::uint32_t i = 0; i < parent.edgeCount; ++i) {
        const int e = parent.firstEdge + static_cast<int>(i);
        const Edge& edge = edges_[e];
        if (!edge.selectable || edge.child < 0 || edge.visits == 0) continue;
        // Q in score/10 units; U in the same units, hence cpuct 0.25.
        const double q = edgeMeanScore(edge) / 10.0;
        const double u = config_.cpuct * static_cast<double>(edge.prior) * sqrtVisits /
                         (1.0 + static_cast<double>(edge.visits));
        const double score = q + u;
        if (score > bestScore) {
            bestScore = score;
            best = e;
        }
    }
    return best;
}

bool ScoreMcts::simulate(const shuyi::Position& rootPosition, std::string* error) {
    shuyi::Position position = rootPosition;
    int node = root_;
    std::vector<int> path;
    std::vector<int> nodePath{node};
    double leafScore = 0.0;
    bool haveLeaf = false;

    while (true) {
        if (nodes_[node].terminal) {
            leafScore = terminalScore(position);
            haveLeaf = true;
            break;
        }
        if (nodes_[node].edgeCount == 0) {
            if (!expand(node, position, error)) return false;
            if (nodes_[node].terminal) {
                leafScore = terminalScore(position);
                haveLeaf = true;
                break;
            }
            // The evaluation at a fresh leaf is its value, from its own side.
            leafScore = 0.0;
            haveLeaf = false;
            // The value was stored by expand(); use it instead of the raw
            // network field so A is already folded in.
            leafScore = static_cast<double>(nodes_[node].netScore10) * 10.0;
            haveLeaf = true;
            break;
        }
        const int untried = chooseUntried(node);
        if (untried >= 0) {
            position.play(edges_[untried].move);
            const int child = newNode(node, edges_[untried].move, position.gameOver());
            edges_[untried].child = child;
            path.push_back(untried);
            nodePath.push_back(child);
            node = child;
            continue;
        }
        const int chosen = chooseChild(node);
        if (chosen < 0) {
            // No edge is selectable: the only legal move was a forced pass that
            // has not been created, or the node has no children at all.
            if (nodes_[node].hasNetScore) {
                leafScore = static_cast<double>(nodes_[node].netScore10) * 10.0;
                haveLeaf = true;
            }
            break;
        }
        position.play(edges_[chosen].move);
        path.push_back(chosen);
        node = edges_[chosen].child;
        nodePath.push_back(node);
    }
    if (!haveLeaf) return true;

    // Backprop: path[i] is the edge into the node whose value is `leafScore`.
    // Moving up one level flips the sign, because the value is always from the
    // side to move at that node.
    double value = leafScore;
    for (std::size_t i = path.size(); i > 0; --i) {
        value = -value;
        Edge& edge = edges_[path[i - 1]];
        edge.visits += 1;
        edge.scoreSum += value;
    }
    for (int visited : nodePath) nodes_[visited].visits += 1;
    return true;
}

std::string ScoreMcts::pvFrom(int node) const {
    if (node < 0 || node >= static_cast<int>(nodes_.size())) return {};
    std::string pv;
    for (int depth = 0; depth < 8; ++depth) {
        if (nodes_[node].edgeCount == 0) break;
        int best = -1;
        double bestMean = -std::numeric_limits<double>::infinity();
        std::uint32_t bestVisits = 0;
        for (std::uint32_t i = 0; i < nodes_[node].edgeCount; ++i) {
            const int e = nodes_[node].firstEdge + static_cast<int>(i);
            const Edge& edge = edges_[e];
            if (edge.child < 0 || edge.visits == 0) continue;
            const double mean = edgeMeanScore(edge);
            if (best < 0 || mean > bestMean + 1e-9 ||
                (std::fabs(mean - bestMean) <= 1e-9 && edge.visits > bestVisits)) {
                best = e;
                bestMean = mean;
                bestVisits = edge.visits;
            }
        }
        if (best < 0) break;
        if (!pv.empty()) pv += ',';
        pv += moveToken(edges_[best].move);
        node = edges_[best].child;
        if (node < 0 || nodes_[node].terminal) break;
    }
    return pv;
}

int ScoreMcts::bestRootEdge() const {
    int best = -1;
    double bestMean = -std::numeric_limits<double>::infinity();
    std::uint32_t bestVisits = 0;
    for (std::uint32_t i = 0; i < nodes_[root_].edgeCount; ++i) {
        const int e = nodes_[root_].firstEdge + static_cast<int>(i);
        const Edge& edge = edges_[e];
        if (edge.child < 0 || edge.visits == 0) continue;
        const double mean = edgeMeanScore(edge);
        if (best < 0 || mean > bestMean + 1e-9 ||
            (std::fabs(mean - bestMean) <= 1e-9 && edge.visits > bestVisits)) {
            best = e;
            bestMean = mean;
            bestVisits = edge.visits;
        }
    }
    return best;
}

std::vector<shuyi::PolicyVisit> ScoreMcts::rootPolicy() const {
    std::vector<shuyi::PolicyVisit> visits;
    if (nodes_.empty()) return visits;
    for (std::uint32_t i = 0; i < nodes_[root_].edgeCount; ++i) {
        const Edge& edge = edges_[nodes_[root_].firstEdge + static_cast<int>(i)];
        // Moves outside the current opening are retained for the priors and for
        // widening, but they are not part of the policy the search has produced.
        if (!edge.selectable) continue;
        visits.push_back({edge.move, static_cast<int>(edge.visits), edge.prior});
    }
    return visits;
}

shuyi::Analysis ScoreMcts::exactAnalysis(const shuyi::Position& position) const {
    shuyi::Analysis analysis;
    analysis.kind = shuyi::EngineKind::MctsNn;
    const shuyi::EndgameSolution solved = shuyi::solveEndgame(
        position, config_.aValue, config_.exactEndgameNodes, config_.exactEndgameTimeMs);
    if (!solved.solved) return analysis;
    analysis.valid = true;
    analysis.proven = true;
    analysis.hasScore = true;
    analysis.averageScore = solved.score;
    analysis.score = static_cast<int>(std::lround(solved.score));
    analysis.winrate = solved.score > 0.0 ? 1.0 : (solved.score < 0.0 ? 0.0 : 0.5);
    analysis.best = solved.best;
    analysis.nodes = solved.nodes;
    analysis.visits = 0;
    analysis.depth = 1;
    analysis.pv = moveToken(solved.best);

    std::array<double, kBoardCells> cellBest{};
    std::array<int, kBoardCells> cellNumber{};
    cellBest.fill(-std::numeric_limits<double>::infinity());
    for (const shuyi::EndgameMove& candidate : solved.moves) {
        const int cell = candidate.move.cell;
        if (shuyi::isPass(candidate.move) || cell < 0 || cell >= kBoardCells) continue;
        if (candidate.score > cellBest[cell]) {
            cellBest[cell] = candidate.score;
            cellNumber[cell] = static_cast<int>(candidate.move.number);
        }
    }
    for (int cell = 0; cell < kBoardCells; ++cell) {
        if (!std::isfinite(cellBest[cell])) continue;
        shuyi::CellAnalysis info;
        info.cell = cell;
        info.move = shuyi::Move(cell, static_cast<std::uint8_t>(cellNumber[cell]));
        info.winrate = cellBest[cell] > 0.0 ? 1.0 : (cellBest[cell] < 0.0 ? 0.0 : 0.5);
        info.averageScore = cellBest[cell];
        info.hasScore = true;
        info.hasData = true;
        info.proven = true;
        analysis.cells.push_back(info);

        shuyi::AnalysisCandidate candidate;
        candidate.move = info.move;
        candidate.winrate = info.winrate;
        candidate.averageScore = info.averageScore;
        candidate.score = static_cast<int>(std::lround(info.averageScore));
        analysis.candidates.push_back(candidate);
    }
    std::stable_sort(analysis.candidates.begin(), analysis.candidates.end(),
                     [](const shuyi::AnalysisCandidate& a, const shuyi::AnalysisCandidate& b) {
                         return a.averageScore > b.averageScore;
                     });
    if (analysis.candidates.size() > 8) analysis.candidates.resize(8);
    return analysis;
}

shuyi::Analysis ScoreMcts::snapshot() const {
    shuyi::Analysis analysis;
    analysis.kind = shuyi::EngineKind::MctsNn;
    if (nodes_.empty()) return analysis;
    const int bestEdge = bestRootEdge();
    if (bestEdge < 0) return analysis;
    const Edge& best = edges_[bestEdge];
    const double mean = edgeMeanScore(best);

    analysis.valid = true;
    analysis.proven = false;
    analysis.hasScore = true;
    analysis.best = best.move;
    analysis.visits = static_cast<int>(nodes_[root_].visits);
    analysis.nodes = static_cast<long long>(nodes_.size());
    analysis.depth = 1;
    analysis.winrate = scoreToWinrate(mean);
    analysis.averageScore = mean;
    analysis.score = static_cast<int>(std::lround(mean));
    analysis.pv = pvFrom(root_);

    std::vector<int> order;
    for (std::uint32_t i = 0; i < nodes_[root_].edgeCount; ++i) {
        const int e = nodes_[root_].firstEdge + static_cast<int>(i);
        if (edges_[e].child >= 0 && edges_[e].visits > 0) order.push_back(e);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double meanA = edgeMeanScore(edges_[a]);
        const double meanB = edgeMeanScore(edges_[b]);
        if (std::fabs(meanA - meanB) > 1e-9) return meanA > meanB;
        return edges_[a].visits > edges_[b].visits;
    });
    const int top = std::min<int>(8, static_cast<int>(order.size()));
    for (int i = 0; i < top; ++i) {
        const Edge& edge = edges_[order[i]];
        shuyi::AnalysisCandidate candidate;
        candidate.move = edge.move;
        candidate.visits = static_cast<int>(edge.visits);
        candidate.winrate = edgeWinrate(edge);
        candidate.averageScore = edgeMeanScore(edge);
        candidate.score = static_cast<int>(std::lround(candidate.averageScore));
        analysis.candidates.push_back(candidate);
    }

    // One entry per empty cell that has a searched number.  A cell is the unit a
    // front end draws, so among several numbers at the same cell report the one
    // the search would prefer: more visits, then a better mean score.
    for (int cell = 0; cell < kBoardCells; ++cell) {
        int chosen = -1;
        for (std::uint32_t i = 0; i < nodes_[root_].edgeCount; ++i) {
            const int e = nodes_[root_].firstEdge + static_cast<int>(i);
            const Edge& edge = edges_[e];
            if (edge.move.cell != cell || shuyi::isPass(edge.move)) continue;
            if (edge.child < 0 || edge.visits == 0) continue;
            if (chosen < 0) {
                chosen = e;
                continue;
            }
            const Edge& incumbent = edges_[chosen];
            if (edge.visits > incumbent.visits ||
                (edge.visits == incumbent.visits &&
                 edgeMeanScore(edge) > edgeMeanScore(incumbent))) {
                chosen = e;
            }
        }
        if (chosen < 0) continue;
        const Edge& edge = edges_[chosen];
        shuyi::CellAnalysis info;
        info.cell = cell;
        info.move = edge.move;
        info.visits = static_cast<int>(edge.visits);
        info.winrate = edgeWinrate(edge);
        info.averageScore = edgeMeanScore(edge);
        info.hasScore = true;
        info.hasData = true;
        info.proven = false;
        info.pv = moveToken(edge.move);
        if (edge.child >= 0 && !nodes_[edge.child].terminal) {
            const std::string rest = pvFrom(edge.child);
            if (!rest.empty()) info.pv += "," + rest;
        }
        analysis.cells.push_back(info);
    }
    return analysis;
}

shuyi::Analysis ScoreMcts::search(const shuyi::Position& position,
                                  const shuyi::SearchRequest& request) {
    shuyi::Analysis analysis;
    analysis.kind = shuyi::EngineKind::MctsNn;
    lastError_.clear();
    if (!net_ || !net_->loaded()) {
        lastError_ = "the ONNX model is not loaded";
        return analysis;
    }
    ensureRoot(position);
    if (position.gameOver()) return analysis;

    if (config_.useEndgameSolver && shuyi::pliesRemaining(position) <= config_.exactEndgamePlies) {
        shuyi::Analysis exact = exactAnalysis(position);
        if (exact.valid) {
            if (request.onUpdate) request.onUpdate(exact);
            return exact;
        }
    }

    const int visitLimit = std::max(0, request.visits);
    const int timeLimit = std::max(0, request.timeLimitMs);
    // Same opening for a visit or a clock budget: eight moves, then one more per
    // sixteen visits actually spent.  Sizing it from the requested budget was the
    // bug: a 100-visit move opened sixteen root moves (and a clock search opened
    // the full ceiling), so most of the short search went into one-visit leaves.
    rootWidth_ = std::min(std::max(1, config_.rootWidth), kRootOpeningWidth);
    // A visit budget is a hard total at the root.  The tree can already contain
    // visits on this position from previous moves; if the requested total is
    // reached, answer from that tree instead of adding another 64 simulations.
    if (visitLimit > 0 && nodes_[root_].visits >= static_cast<std::uint32_t>(visitLimit)) {
        analysis = snapshot();
        if (analysis.valid) {
            if (request.onUpdate) request.onUpdate(analysis);
            return analysis;
        }
    }
    const int reportInterval = std::max(1, request.reportIntervalMs);
    const auto started = Clock::now();
    auto lastReport = started - std::chrono::milliseconds(1000);

    int simulated = 0;
    // The first simulation only expands the root; the second creates the first
    // root child.  A time budget that expires after one forward used to return
    // "no legal move" even though the position had plenty.  Never end before a
    // root move exists: one extra visit is cheaper than a lost game.
    constexpr int kMinimumSimulations = 2;
    while (true) {
        if (request.stop && request.stop->load(std::memory_order_relaxed)) break;
        std::string error;
        if (!simulate(position, &error)) {
            lastError_ = error.empty() ? "ONNX inference failed" : error;
            return analysis;
        }
        ++simulated;
        widenRoot(simulated);
        const auto now = Clock::now();
        if (request.onUpdate &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - lastReport).count() >=
                reportInterval) {
            lastReport = now;
            request.onUpdate(snapshot());
        }
        if (visitLimit > 0 &&
            nodes_[root_].visits >= static_cast<std::uint32_t>(visitLimit)) {
            break;
        }
        if (timeLimit > 0 && simulated >= kMinimumSimulations &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - started).count() >=
                timeLimit) {
            break;
        }
        if (visitLimit == 0 && timeLimit == 0) {
            // No budget at all: an analysis that runs until stop.  Keep going.
        }
    }

    analysis = snapshot();
    if (request.onUpdate && analysis.valid) request.onUpdate(analysis);
    return analysis;
}

}  // namespace numerith
