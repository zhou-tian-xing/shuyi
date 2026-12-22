#include "shuyi/endgame.h"
#include "shuyi/engine.h"
#include "shuyi/format.h"
#include "shuyi/nn.h"
#include "shuyi/nn_v5.h"
#include "shuyi/search_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace shuyi {
namespace {

using Clock = std::chrono::steady_clock;

struct Edge {
    Move move{};
    std::int32_t child = -1;
    // Index of the edge that owns the search for this move's symmetry orbit.  It
    // is the edge itself for a representative; a duplicate points at its
    // representative and is never visited, because the position after it is the
    // same game as the representative's, up to a rotation/reflection.
    std::int32_t representative = -1;
    // For a duplicate, the rotation/reflection that maps the representative's
    // position onto this one.  The representative's line is written in its own
    // frame, so this is what puts it back on the board at this cell.
    std::uint8_t transform = 0;
    std::uint32_t visits = 0;
    double valueSum = 0.0;
    double scoreSum = 0.0;
    // How many of those visits carried a real score (exact terminal result or a
    // trained score head).  Without one there is no score to report at all --
    // guessing it from the win probability produced numbers like -15 points on
    // an empty board.
    double scoreWeight = 0.0;
    double valueWeight = 0.0;
    double valueSquaredSum = 0.0;
    double weightSquaredSum = 0.0;
    double utilitySum = 0.0;
    double utilitySquared = 0.0;
    float prior = 0.0f;
    bool searchable = true;
};

// One legal root move while the progressive exact solve is running.  `score` is
// from the root's side to move and includes the A value; `solved` means a full
// minimax of that move's subtree finished, not merely that a win was proved
// somewhere below it.
struct RootMoveState {
    Move move{};
    bool solved = false;
    double score = 0.0;
};

// A root move as a point in the panel's order.  Solved and estimated points are
// kept as separate sequences and merged, so a solved point is placed among the
// estimates by its win rate instead of being forced to the top or the bottom.
struct RootPoint {
    Move move{};
    int state = -1;
    int edge = -1;  // the representative tree edge carrying its numbers, if any
    bool exact = false;
    bool hasData = false;
    bool hasScore = false;
    double winrate = 0.5;
    double score = 0.0;
    int visits = 0;
    double valueSum = 0.0;
    float prior = 0.0f;
};

struct PathStep {
    int node = 0;
    int edge = 0;
    int child = 0;
};

// The exact root solve is progressive by root move: small slices while the search
// runs, with a persistent transposition table between them.  It starts with the
// current AI choice, publishes each solved point, and continues with the current
// choice among the remaining moves until every legal root move is exact.  The
// duty cycle is what makes the total longer than the old single 0.5 s block
// without making any one wait long: over a 10 s analysis the solver may spend
// about 2 s, in slices of at most 25 ms.  There is no separate request total:
// the analysis visit/clock/stop budget ends both MCTS and exact solving.
constexpr long long kEndgameSliceNodes = 25000;
constexpr int kEndgameSliceTimeMs = 25;
constexpr int kEndgameSliceIntervalMs = 50;
constexpr double kEndgameDuty = 0.2;

// The hover preview asks the solver one-shot for a child position.  It is a
// pointer preview, not the analysis, so it keeps its own short budget and never
// starts at the progressively raised endgame gate.
constexpr int kHoverSolvePlies = 6;
constexpr long long kHoverSolveNodes = 250000;
constexpr int kHoverSolveTimeMs = 500;

// Who owns each cell at the end of a solved position: the average over the optimal
// continuations.  The walk re-solves one ply at a time, which costs a fraction of
// the solve it follows (a child is one root move's share of its parent), but a
// position where every move is equally best has an exponential number of
// continuations.  Both limits exist so that case falls back to one line instead of
// stalling the analysis.
constexpr long long kSolvedOwnershipNodes = 400000;
constexpr int kSolvedOwnershipTimeMs = 120;

// The hover preview of a solved position: how deep a line walks and what all of
// them together may cost.  Small on purpose -- the line is what a pointer shows,
// and the exact numbers are already in the analysis.
constexpr long long kSolvedLineNodes = 400000;
constexpr int kSolvedLineTimeMs = 150;
constexpr int kSolvedLinePlies = 8;
// A proven cell in a partially solved root has no expanded tree to read its
// continuation from.  Ask the line solver once per move and cache the answer:
// hovering a proof must still show what follows, not just the first mark.
constexpr long long kProvenCellLineNodes = 200000;
constexpr int kProvenCellLineTimeMs = 80;

enum class ExactSliceResult { None, Partial, Solved };

class MctsEngine final : public Engine {
public:
    MctsEngine(const EngineOptions& options, bool useNn) : options_(options), useNn_(useNn), rng_(options.seed) {
        if (useNn_ && !options_.nnModelPath.empty()) {
            // A v5 file has no PolicyValueNet behind it: it plugs into the same
            // NnOverride seam the CUDA backend uses, and PolicyValueNet::load
            // failing on its magic is expected, not an error.
            if (!options_.nnOverride) {
                options_.nnOverride = nbtftOverride(options_.nnModelPath, nullptr);
            }
            nn_.load(options_.nnModelPath, &loadError_);
        }
        useFasterNn_ = useNn_ && options_.nnOverride && options_.nnOverride->evaluate;
        reportOwnership_ = options_.reportOwnership;
        resetTree();
    }

    EngineKind kind() const override { return useNn_ ? EngineKind::MctsNn : EngineKind::Mcts; }

    // The numerith_onnx mode: Q is the margin, exploration uses scorePuct.
    bool scoreSearch() const {
        return options_.searchUtility == EngineOptions::SearchUtility::Score;
    }

    bool modelHasScoreHead() const {
        if (useFasterNn_ && options_.nnOverride->hasScoreHead) {
            return options_.nnOverride->hasScoreHead();
        }
        return nn_.loaded() && nn_.hasScoreHead();
    }

    bool ready(std::string* error) const override {
        if (!useNn_) return true;
        const bool gpu = options_.nnOverride && options_.nnOverride->evaluate;
        if (options_.nnModelPath.empty()) {
            if (error) *error = "mcts_nn needs a model: set_model <path> first";
            return false;
        }
        if (!nn_.loaded() && !gpu) {
            if (error) {
                *error = loadError_.empty() ? "model failed to load: " + options_.nnModelPath
                                            : loadError_;
            }
            return false;
        }
        // Score mode is the numerith_onnx route and is meaningless without a
        // score head, so it refuses.  Mixed degrades to win/loss for an old
        // model instead of refusing: every b*c net predates the score head and
        // the front end still has to be able to analyse with them.  That
        // degradation is visible in `capabilities` (`utility=` reports the
        // effective one), never silent.
        if (options_.searchUtility == EngineOptions::SearchUtility::Score && !modelHasScoreHead()) {
            if (error) *error = "score search needs a model with a score head";
            return false;
        }
        if (error) error->clear();
        return true;
    }

    std::string modelName() const override {
        if (!useNn_) return {};
        if (useFasterNn_ && options_.nnOverride->modelName) {
            return options_.nnOverride->modelName();
        }
        return nn_.loaded() ? nn_.modelName() : std::string("none");
    }

    // The rule set the *active* weights were trained under.  A v5 model has no
    // PolicyValueNet behind it, so reading it off `nn_` would silently report
    // the default and let an incompatible model be used.
    Ruleset activeRuleset() const {
        if (useFasterNn_ && options_.nnOverride->ruleset) {
            return options_.nnOverride->ruleset();
        }
        return nn_.ruleset();
    }

    std::vector<PolicyVisit> rootPolicy() const override {
        std::vector<PolicyVisit> result;
        if (nodesEmpty() || edgeCount_.empty()) return result;
        // A solved position stops searching after roughly one visit per move, so
        // the raw visit counts are almost uniform.  Handing that to self-play or
        // to a temperature sampler would make it pick a solved loss on purpose, so
        // a solution reports one move: the proven best.
        if (provenValue_[root_] >= 0.0) {
            int bestEdge = -1;
            for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
                const int e = firstEdge_[root_] + i;
                const Edge& edge = edges_[e];
                if (!edgeProven(edge)) continue;
                if (bestEdge < 0) {
                    bestEdge = e;
                    continue;
                }
                const Edge& best = edges_[bestEdge];
                if (edgeValue(edge) > edgeValue(best) + 1e-9 ||
                    (std::fabs(edgeValue(edge) - edgeValue(best)) <= 1e-9 &&
                     edgeScore(edge) > edgeScore(best) + 1e-9)) {
                    bestEdge = e;
                }
            }
            if (bestEdge >= 0) {
                result.push_back({edges_[bestEdge].move, static_cast<int>(visits_[root_]),
                                  edges_[bestEdge].prior});
                return result;
            }
        }
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            const Edge& edge = edges_[firstEdge_[root_] + i];
            // Equivalent moves share one search, so they must share its count:
            // otherwise the policy target would teach the network that one of two
            // identical moves is better than the other.
            const Edge& owner = edges_[edge.representative];
            result.push_back({edge.move, static_cast<int>(owner.visits), edge.prior});
        }
        return result;
    }

    void reset() override {
        resetTree();
        clearExactRoot();
        endgameSolver_.clear();
    }

    void onPlay(const Position& position, Move move) override {
        clearExactRoot();
        if (nodesEmpty() || parent_.empty()) {
            resetTree();
            return;
        }
        if (edgeCount_[root_] == 0) return;
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            const int e = firstEdge_[root_] + i;
            if (edges_[e].move == move && edges_[e].child >= 0) {
                root_ = edges_[e].child;
                rootKey_ = position.key();
                rootNoiseApplied_ = false;
                // The exact cache was cleared on entry: the child is a different
                // position and must not inherit the parent's answer.  The solver's
                // table is kept: its entries are keyed by position, and the child
                // was already one of the children the solver searched.
                return;
            }
        }
        resetTree();
    }

    // Whether the active network can say who controls each cell at the end.
    bool canReportOwnership() const override {
        if (!useNn_) return false;
        if (useFasterNn_ && options_.nnOverride->hasOwnership) {
            return options_.nnOverride->hasOwnership();
        }
        return false;
    }

    void setReportOwnership(bool on) override {
        if (reportOwnership_ == on) return;
        reportOwnership_ = on;
        ownershipValid_ = false;
    }

    // The move a front end has under the pointer, written by the protocol thread
    // and read by the search thread while it publishes.  Packed into one atomic so
    // the two threads never share a struct: nothing here computes anything.
    void setHoveredMove(Move move) override {
        hovered_.store(packHover(move), std::memory_order_relaxed);
    }
    Move hoveredMove() const {
        const std::uint32_t packed = hovered_.load(std::memory_order_relaxed);
        if (packed == kNoHover) return Move{};
        return Move(static_cast<int>(packed >> 8), static_cast<int>(packed & 0xFFu));
    }

    // "Who owns what if I play this": the map of the child position, read in the
    // frame of the board in front of the caller.  Three answers, in that order --
    // the solver when the child can be solved, the node the search already has for
    // it (the same map the board would show after playing there), and the network.
    // `allowCostly` gates the two that are not free: `snapshot` runs on the search
    // thread every few tens of milliseconds and may only take the tree branch,
    // while a one-shot report can afford a solve or a forward.
    bool hoverMap(const Position& position, Move move, bool allowCostly,
                  std::array<float, kCells>& out) const {
        if (!reportOwnership_ || !canReportOwnership()) return false;
        Position child = position;
        if (!child.play(move)) return false;
        const float sign = position.sideToMove() == Player::Red ? 1.0f : -1.0f;
        if (child.gameOver()) {
            for (int cell = 0; cell < kCells; ++cell) {
                out[cell] = static_cast<float>(child.scoreCell(cell)) * sign;
            }
            return true;
        }
        if (allowCostly && options_.exactEndgamePlies > 0 &&
            pliesRemaining(child) <=
                std::min(options_.exactEndgamePlies, kHoverSolvePlies)) {
            const EndgameSolution solution =
                solveEndgame(child, options_.aValue, kHoverSolveNodes, kHoverSolveTimeMs);
            if (solution.solved) {
                const EndgameOwnership ownership =
                    solveEndgameOwnership(child, solution, options_.aValue, kSolvedOwnershipNodes,
                                          kSolvedOwnershipTimeMs);
                if (ownership.solved) {
                    for (int cell = 0; cell < kCells; ++cell) {
                        out[cell] = sign * ownership.cells[static_cast<std::size_t>(cell)];
                    }
                    return true;
                }
            }
        }
        if (!nodesEmpty() && rootValid_ && rootKey_ == position.key()) {
            // The move under the pointer does not have to own the edge the search
            // spent its visits on: the board draws that move from the edge of its
            // mirror image (see the cell loop in `snapshot`), so the hover has to
            // read the same edge, or pointing at the drawn mark answers nothing at
            // all -- which is what every mark of a symmetric position used to do.
            int image = 0;
            const int chosen = rootEdgeForCell(move.cell, move.number, &image);
            if (chosen >= 0) {
                const Edge& own = edges_[chosen];
                const Edge& owner = edges_[own.representative];
                if (owner.child >= 0 && owner.visits > 0) {
                    Position ownerChild = position;
                    if (ownerChild.play(owner.move)) {
                        std::array<float, kCells> map{};
                        expectedOwnership(owner.child, ownerChild, map);
                        const int line =
                            own.transform == 0 || image == 0
                                ? own.transform + image
                                : composeSymmetry(own.transform, image);
                        for (int cell = 0; cell < kCells; ++cell) {
                            const int onto =
                                line == 0 ? cell : Position::transformCell(cell, line);
                            out[onto] = -map[cell];
                        }
                        return true;
                    }
                }
            }
        }
        if (!allowCostly) return false;
        if (!options_.nnOverride || !options_.nnOverride->ownership) return false;
        std::array<float, kCells> map{};
        if (!options_.nnOverride->ownership(child, options_.aValue, map)) return false;
        for (int cell = 0; cell < kCells; ++cell) out[cell] = -map[cell];
        return true;
    }

    // The root edge that answers for `cell`, and the symmetry that carries its
    // representative's frame onto this board.  A node does not have to own the edge
    // it reports -- a move and its mirror image lead to the same game, so the
    // search keeps one of them and the other cell is derived from it.  `number` 0
    // accepts any piece number.  Returns the edge index, or -1 when nothing in the
    // tree maps onto the cell.
    int rootEdgeForCell(int cell, int number, int* image) const {
        const std::uint8_t rootSymmetry = symmetry_[root_];
        int chosen = -1;
        int chosenImage = 0;
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            const int e = firstEdge_[root_] + i;
            if (number != 0 && edges_[e].move.number != number) continue;
            int found = -1;
            if (edges_[e].move.cell == cell) {
                found = 0;
            } else if (rootSymmetry > 1) {
                for (int s = 1; s < Position::kSymmetryCount; ++s) {
                    if (((rootSymmetry >> s) & 1u) == 0) continue;
                    if (Position::transformCell(edges_[e].move.cell, s) == cell) {
                        found = s;
                        break;
                    }
                }
            }
            if (found < 0) continue;
            const Edge& owner = edges_[edges_[e].representative];
            const Edge& incumbent = chosen >= 0 ? edges_[edges_[chosen].representative] : edges_[e];
            if (chosen < 0 || owner.visits > incumbent.visits ||
                (owner.visits == incumbent.visits && edges_[e].prior > edges_[chosen].prior)) {
                chosen = e;
                chosenImage = found;
            }
        }
        if (chosen >= 0 && image) *image = chosenImage;
        return chosen;
    }

    // The rotation that is `first` followed by `second`.
    int composeSymmetry(int first, int second) const {
        for (int symmetry = 1; symmetry < Position::kSymmetryCount; ++symmetry) {
            bool same = true;
            for (int cell = 0; cell < kCells && same; ++cell) {
                if (Position::transformCell(Position::transformCell(cell, first), second) !=
                    Position::transformCell(cell, symmetry)) {
                    same = false;
                }
            }
            if (same) return symmetry;
        }
        return 0;
    }

    // Every legal number at `cell`, with whatever this analysis knows about it:
    // exact when proven, otherwise the MCTS estimate.  Legal numbers the search
    // never looked at stay in the list with hasData=false so a front end can still
    // tell "no data for this number" from "this move is not legal".
    //
    // This is the one place the per-number answer comes from.  It is attached to
    // every published cell, so Ctrl-hover reads it out of the cached analysis and
    // never asks a question of its own.
    std::vector<CellAnalysis> numberDetails(const Position& position, int cell) const {
        std::vector<CellAnalysis> details;
        for (const Move& move : position.legalMoves()) {
            if (move.cell != cell) continue;
            CellAnalysis detail;
            detail.cell = cell;
            detail.move = move;
            details.push_back(detail);
        }
        if (!rootValid_ || rootKey_ != position.key()) return details;
        if (rootMovesPrepared_) {
            const std::vector<RootPoint> points = rootPointInfos();
            for (const RootPoint& point : points) {
                if (point.move.cell != cell || !point.hasData) continue;
                for (CellAnalysis& detail : details) {
                    if (detail.move.number != point.move.number) continue;
                    detail.hasData = true;
                    detail.proven = point.exact;
                    detail.visits = point.visits;
                    detail.winrate = point.winrate;
                    detail.averageScore = point.score;
                    detail.hasScore = point.hasScore;
                    break;
                }
            }
            return details;
        }
        for (CellAnalysis& detail : details) {
            const int chosen = rootEdgeForMove(detail.move);
            if (chosen < 0) continue;
            const Edge& edge = edges_[edges_[chosen].representative];
            detail.visits = static_cast<int>(edge.visits);
            if (edge.child >= 0 && provenValue_[edge.child] >= 0.0) {
                detail.hasData = true;
                detail.proven = true;
                detail.winrate = 1.0 - provenValue_[edge.child];
                detail.hasScore = scoreExact_[edge.child] != 0;
                detail.averageScore = detail.hasScore ? -provenScore_[edge.child] : 0.0;
            } else if (edge.visits > 0) {
                detail.hasData = true;
                detail.winrate = edgeValue(edge);
                detail.hasScore = edgeHasScore(edge);
                detail.averageScore = detail.hasScore ? edgeScore(edge) : 0.0;
            }
        }
        return details;
    }

    // Publish everything tied to the pointer.  The number list is independent of
    // ownership: Ctrl-hover must also work with the ownership overlay switched off.
    void attachHovered(Analysis& analysis, const Position& position,
                       bool allowCostly) const {
        analysis.hoverMove = Move{};
        analysis.hoverMoves.clear();
        analysis.hasHoverOwnership = false;
        const Move hover = hoveredMove();
        if (!hover.valid()) return;
        analysis.hoverMove = hover;
        analysis.hoverMoves = numberDetails(position, hover.cell);

        if (!reportOwnership_) return;
        std::array<float, kCells> map{};
        if (!hoverMap(position, hover, allowCostly, map)) return;
        analysis.hoverOwnership = map;
        analysis.hasHoverOwnership = true;
    }

    // What the search believes the board will look like at the end: the average
    // that turns the children's values into the number in 目差, applied to who owns
    // each cell.  A node averages its children, each child's map read in this
    // node's frame (-x: the child's prediction is made from the other side to move)
    // and weighted by the visits that went through the edge.  A node with no
    // searched child answers with its own network map, or with the board when the
    // game is over -- so a solved subtree, which holds nothing but terminal leaves,
    // publishes the exact final board, and a move nobody searched publishes the
    // network's guess.  The weights are the visits, so the map follows them.
    void expectedOwnership(int node, const Position& position,
                           std::array<float, kCells>& out) const {
        if (terminal_[node] || position.gameOver()) {
            const float sign = position.sideToMove() == Player::Red ? 1.0f : -1.0f;
            for (int cell = 0; cell < kCells; ++cell) {
                out[cell] = static_cast<float>(position.scoreCell(cell)) * sign;
            }
            return;
        }
        std::array<double, kCells> sum{};
        double weight = 0.0;
        for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
            const Edge& edge = edges_[firstEdge_[node] + i];
            if (edge.child < 0 || edge.visits == 0) continue;
            Position child = position;
            if (!child.play(edge.move)) continue;
            std::array<float, kCells> map{};
            expectedOwnership(edge.child, child, map);
            const double visits = edge.visits;
            for (int cell = 0; cell < kCells; ++cell) sum[cell] -= visits * map[cell];
            weight += visits;
        }
        if (weight > 0.0) {
            for (int cell = 0; cell < kCells; ++cell) {
                out[cell] = static_cast<float>(sum[cell] / weight);
            }
            return;
        }
        if (nodeOwnershipValid_[node]) {
            const float* stored = nodeOwnership_.data() + static_cast<std::size_t>(node) * kCells;
            std::copy(stored, stored + kCells, out.begin());
            return;
        }
        // Never evaluated, and nothing under it was either: ask the network about
        // this position.  Rare enough (a proven node the search stopped at, or a
        // model that keeps the head off the evaluation path) to pay a forward.
        if (options_.nnOverride && options_.nnOverride->ownership &&
            options_.nnOverride->ownership(position, options_.aValue, out)) {
            return;
        }
        out.fill(0.0f);
    }

    // The per-cell ownership map the analysis publishes for `position`: the
    // search's answer when there is a tree rooted here, the network's own guess
    // otherwise.  Kept for the position *and* the visits it was computed at -- the
    // map has to move with the search, and a fixed answer for a changing tree is
    // what made this row disagree with 目差 in the first place.
    void ensureOwnership(const Position& position) const {
        if (!reportOwnership_) return;
        const std::uint64_t key = position.key();
        const bool rooted = !nodesEmpty() && rootValid_ && rootKey_ == key;
        const std::uint32_t spent = rooted ? visits_[root_] : 0;
        if (ownershipValid_ && ownershipKey_ == key && ownershipVisits_ == spent) return;
        ownershipValid_ = false;
        ownershipKey_ = key;
        ownershipVisits_ = spent;
        if (!canReportOwnership()) return;
        if (rooted && spent > 0 && edgeCount_[root_] > 0) {
            expectedOwnership(root_, position, ownershipMap_);
            ownershipValid_ = true;
            return;
        }
        // No search: a finished game is still solved -- the board says who owns
        // what, and in the frame the map is published in, from the side to move.
        if (position.gameOver()) {
            const float sign = position.sideToMove() == Player::Red ? 1.0f : -1.0f;
            for (int cell = 0; cell < kCells; ++cell) {
                ownershipMap_[cell] = static_cast<float>(position.scoreCell(cell)) * sign;
            }
            ownershipValid_ = true;
            return;
        }
        if (!useNn_ || !options_.nnOverride || !options_.nnOverride->ownership) return;
        std::array<float, kCells> map{};
        if (!options_.nnOverride->ownership(position, options_.aValue, map)) return;
        ownershipMap_ = map;
        ownershipValid_ = true;
    }

    // Copy the cached map into an analysis of `key`.  A map computed for another
    // position is never attached: the only thing worse than no ownership is
    // ownership of a different position.  A map the analysis already carries came
    // from the solver, which is a better answer than this cache holds.
    void attachOwnership(Analysis& analysis, std::uint64_t key) const {
        if (analysis.hasOwnership) return;
        if (!ownershipValid_ || ownershipKey_ != key) return;
        analysis.ownership = ownershipMap_;
        analysis.hasOwnership = true;
    }

    Analysis report(const Position& position) override {
        // A finished game has no tree to read and nothing left to search: the
        // answer is the board, and it has to come out like any other analysis --
        // this is the last position of every game, and it used to publish nothing
        // at all, so the board lost its numbers and its map exactly at the end.
        if (position.gameOver()) {
            Analysis done = finishedAnalysis(position, options_.aValue);
            done.kind = kind();
            if (!reportOwnership_) done.hasOwnership = false;
            return done;
        }
        if (exactSolved_ && exactRootValid_ && exactRootKey_ == position.key()) {
            ensureOwnership(position);
            return exactToPublish(position);
        }
        // The tree answers only for the position it is rooted at: after a rebuild
        // (`clear_board`, a jump across the record) it holds nothing about this one.
        if (nodesEmpty() || !rootValid_ || rootKey_ != position.key()) {
            // No tree -- a solved position is answered by the solver and never
            // built one.  The move under the pointer is still a question this engine
            // can answer, so a hover report keeps working there.
            Analysis hovered;
            hovered.kind = kind();
            attachHovered(hovered, position, true);
            return hovered;
        }
        ensureOwnership(position);
        // A report is a one-shot read, not a stream: it can afford the solve or the
        // forward that a hovered move the search never reached would need.
        return snapshot(position, true);
    }

    Analysis search(const Position& position, const SearchRequest& request) override {
        ensureOwnership(position);
        beginExactRoot(position);

        // A finished position is the board's answer, not a search or a solve.
        if (position.gameOver()) {
            ensureRoot(position);
            // A finished position still has an answer -- the exact margin -- and
            // a front end learns it from the info stream, not from the return
            // value.  Returning without publishing left the last ply of every
            // game with no numbers at all, which is also why a match tool that
            // reads the final margin had to special-case it.
            Analysis done = finishedAnalysis(position, options_.aValue);
            done.kind = kind();
            if (!reportOwnership_) done.hasOwnership = false;
            if (request.onUpdate) request.onUpdate(done);
            return done;
        }

        // A previous search may already have solved this position.  The answer is
        // final: publish it without spending a visit.
        if (exactSolved_) {
            Analysis exact = exactToPublish(position);
            if (request.onUpdate) request.onUpdate(exact);
            return exact;
        }
        ensureRoot(position);

        // The last few plies are a finite game, not a sampling problem.  Solving
        // them exactly makes the answer deterministic and complete: every legal
        // move gets its own margin, instead of a proof that stops at the first
        // winning line and leaves the margin unpublished.  The solver runs in
        // slices while the search works, so a hard endgame never freezes the
        // stream for its whole budget.  The table survives both the slices and
        // the repeated calls on this position.
        const auto paceStarted = Clock::now();
        const auto started = Clock::now();
        auto lastReport = started - std::chrono::milliseconds(1000);
        const int reportInterval = std::max(1, request.reportIntervalMs);
        const int timeLimit = std::max(0, request.timeLimitMs);
        auto lastSlice = paceStarted;
        double requestSolverMs = 0.0;
        const bool exactGate = options_.exactEndgamePlies > 0 &&
                               pliesRemaining(position) <= options_.exactEndgamePlies;

        const auto runExactSlice = [&](int timeCapMs) -> ExactSliceResult {
            if (!exactGate || exactSolved_) return ExactSliceResult::None;
            constexpr long long sliceNodes = kEndgameSliceNodes;
            const int sliceMs = std::min(kEndgameSliceTimeMs, std::max(1, timeCapMs));
            prepareRootExactMoves(position);
            syncRootMovesFromTree(position);
            if (allRootMovesSolved()) {
                if (assembleRootExact(position)) return ExactSliceResult::Solved;
                return ExactSliceResult::None;
            }
            const auto sliceStarted = Clock::now();
            long long sliceUsedNodes = 0;
            bool solvedAny = false;
            while (sliceUsedNodes < sliceNodes) {
                if (request.stop && request.stop->load(std::memory_order_relaxed)) break;
                const int target = nextRootExactTarget();
                if (target < 0) break;
                const long long usedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                             Clock::now() - sliceStarted)
                                             .count();
                const int msLeft = static_cast<int>(sliceMs - usedMs);
                if (msLeft <= 0) break;
                const long long nodesLeft = sliceNodes - sliceUsedNodes;
                Position child = position;
                if (!child.play(rootMoves_[static_cast<std::size_t>(target)].move)) break;
                const auto callStarted = Clock::now();
                const EndgameSolution solved =
                    endgameSolver_.solve(child, options_.aValue, nodesLeft, msLeft);
                const double callMs =
                    std::chrono::duration<double, std::milli>(Clock::now() - callStarted).count();
                requestSolverMs += callMs;
                exactTotalNodes_ += solved.nodes;
                sliceUsedNodes += solved.nodes;
                if (!solved.solved) break;
                applyRootSolved(position, rootMoves_[static_cast<std::size_t>(target)].move,
                                -solved.score);
                solvedAny = true;
                if (allRootMovesSolved()) {
                    if (assembleRootExact(position)) return ExactSliceResult::Solved;
                    break;
                }
            }
            return solvedAny ? ExactSliceResult::Partial : ExactSliceResult::None;
        };

        // The budget is what the position should hold when the search is over,
        // not what this call may add: `analyze 1000` on a position that inherited
        // 300 visits from its parent spends 700, and the panel reads 1000 when it
        // stops.  A tree already at the budget has nothing to spend, and answering
        // at once is the whole point of "analyse to 1000, then the next point".
        // The numbers still come out: `info` is how a front end learns them, not
        // the return value.
        const int visitLimit = std::max(0, request.visits);

        // With no visit cap, a root proved early by full-width MCTS leaves the
        // rest of the user's clock (or a stop-driven analysis) available for the
        // exact margin.  A visit-capped move never enters this path: reaching its
        // budget is an immediate return, not the start of an exact-solver drain.
        const auto finishTimedExact = [&]() -> bool {
            while (visitLimit == 0 && exactGate && !exactSolved_) {
                if (request.stop && request.stop->load(std::memory_order_relaxed)) break;
                if (timeLimit > 0 &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started)
                            .count() >= timeLimit) {
                    break;
                }
                const long long nodesBefore = exactTotalNodes_;
                const double msBefore = requestSolverMs;
                const ExactSliceResult outcome = runExactSlice(kEndgameSliceTimeMs);
                lastSlice = Clock::now();
                if (outcome == ExactSliceResult::Solved) {
                    Analysis exact = exactToPublish(position);
                    if (request.onUpdate) request.onUpdate(exact);
                    return true;
                }
                const auto now = Clock::now();
                if (request.onUpdate &&
                    (outcome == ExactSliceResult::Partial ||
                     std::chrono::duration_cast<std::chrono::milliseconds>(now - lastReport)
                             .count() >= reportInterval)) {
                    lastReport = now;
                    ensureOwnership(position);
                    request.onUpdate(snapshot(position));
                }
                if (exactTotalNodes_ == nodesBefore && requestSolverMs == msBefore) break;
            }
            return false;
        };

        if (visitLimit > 0 && visits_[root_] >= static_cast<std::uint32_t>(visitLimit)) {
            Analysis held = snapshot(position);
            ensureOwnership(position);
            attachOwnership(held, position.key());
            attachHovered(held, position, false);
            if (request.onUpdate) request.onUpdate(held);
            return held;
        }
        if (options_.rootDirichletAlpha > 0.0 && !rootNoiseApplied_ && edgeCount_.size() > 0 &&
            edgeCount_[root_] > 1) {
            applyRootNoiseToEdges();
        }

        // The root starts narrow and widens with the visits it has actually spent:
        // every searched root move costs one network forward.  Sizing that opening
        // from the *requested* budget opened the whole board for a 10k analysis,
        // so a paused-at-255-visit panel showed 80 moves at one visit each and no
        // search.  `spent / 16` keeps the opening at about 6% of the visits spent
        // at any point, which is the same rule for every command: a visit budget,
        // a clock, or `analyze ... 0` stopped by the front end.  Nothing here
        // expands a root move just because it exists -- a move is opened when the
        // widening reaches it and searched when a visit lands on it.
        // `search.root_children` caps how wide the opening may grow, and
        // `search.root_width` pins it outright.
        const int rootCeiling =
            std::min(std::max(1, options_.mctsRootChildren), kMaxRootChildrenCeiling);
        rootWidthCap_ = options_.mctsRootWidth > 0
                            ? options_.mctsRootWidth
                            : std::min(kRootOpeningWidth, rootCeiling);
        int simulated = 0;
        bool exactSliceStarted = false;
        do {
            if (request.stop && request.stop->load(std::memory_order_relaxed)) break;
            simulate(position);
            ++simulated;
            // Widen by what the position has spent, not by what this call added:
            // a search resumed on an inherited tree is at the same total either
            // way, and the opening must not restart at its narrowest.
            widenRoot(static_cast<int>(visits_[root_]));
            if (options_.proofEveryVisits > 0 && simulated % options_.proofEveryVisits == 0) {
                proveBestMoves(position);
            }
            // The current AI choice is the move the search has just spent its
            // attention on, so the exact solver starts after the first simulation
            // rather than guessing from an unvisited root.  The first slice is not
            // delayed by the pacing interval: an easy endgame is still exact at
            // once, while a hard one gets one bounded slice and then searches on.
            if (exactGate && !exactSolved_ && !exactSliceStarted) {
                exactSliceStarted = true;
                int cap = kEndgameSliceTimeMs;
                if (timeLimit > 0) {
                    const long long used =
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            Clock::now() - started)
                            .count();
                    const int left = timeLimit - static_cast<int>(used);
                    if (left > 0) cap = std::min(cap, left);
                }
                const ExactSliceResult outcome = runExactSlice(cap);
                lastSlice = Clock::now();
                if (outcome == ExactSliceResult::Solved) {
                    Analysis exact = exactToPublish(position);
                    if (request.onUpdate) request.onUpdate(exact);
                    return exact;
                }
                if (outcome == ExactSliceResult::Partial && request.onUpdate) {
                    request.onUpdate(snapshot(position));
                }
            }
            // The position is solved with its exact margin: further visits cannot
            // change the result, so the rest of the budget stays unspent on
            // purpose.  A solved value with an unfinished margin keeps searching,
            // because the score is part of the answer.
            // A proven root is not a leaf for MCTS to visit: simulate() would
            // stop there and only burn the remaining visit counter.  Leave the
            // simulation loop.  A later analysis may continue the exact margin;
            // this request still returns on its own visit/clock/stop budget.
            if (provenValue_[root_] >= 0.0) break;
            if (visitLimit > 0 && visits_[root_] >= static_cast<std::uint32_t>(visitLimit)) break;
            const auto now = Clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastReport).count() >=
                reportInterval) {
                lastReport = now;
                // The map is a search result like the win rate, so it is refreshed
                // with it: a front end drawing "predicted ownership" during an
                // analysis watches the regions firm up with the visits.
                ensureOwnership(position);
                if (request.onUpdate) request.onUpdate(snapshot(position));
            }
            if (timeLimit > 0 &&
                std::chrono::duration_cast<std::chrono::milliseconds>(now - started).count() >= timeLimit) {
                break;
            }
            if (exactGate && !exactSolved_ &&
                now - lastSlice >= std::chrono::milliseconds(kEndgameSliceIntervalMs)) {
                const double elapsedMs =
                    std::chrono::duration<double, std::milli>(now - paceStarted).count();
                if (requestSolverMs + 0.5 < elapsedMs * kEndgameDuty) {
                    int cap = kEndgameSliceTimeMs;
                    if (timeLimit > 0) {
                        const long long used =
                            std::chrono::duration_cast<std::chrono::milliseconds>(now - started)
                                .count();
                        const int left = timeLimit - static_cast<int>(used);
                        if (left > 0) cap = std::min(cap, left);
                    }
                    const ExactSliceResult outcome = runExactSlice(cap);
                    if (outcome == ExactSliceResult::Solved) {
                        Analysis exact = exactToPublish(position);
                        if (request.onUpdate) request.onUpdate(exact);
                        return exact;
                    }
                    if (outcome == ExactSliceResult::Partial && request.onUpdate) {
                        request.onUpdate(snapshot(position));
                    }
                    lastSlice = Clock::now();
                }
            }
        } while (true);

        ensureOwnership(position);
        if (finishTimedExact()) return exactToPublish(position);
        proveBestMoves(position, true);
        if (exactGate && !exactSolved_ && rootMovesPrepared_) {
            syncRootMovesFromTree(position);
            if (allRootMovesSolved() && assembleRootExact(position)) {
                Analysis exact = exactToPublish(position);
                if (request.onUpdate) request.onUpdate(exact);
                return exact;
            }
        }
        Analysis analysis = snapshot(position);
        if (request.onUpdate) request.onUpdate(analysis);
        return analysis;
    }

private:
    // The progressive exact root solve.  The table belongs to the engine and is
    // kept across slices and positions; the cached answer and the node count
    // belong to exactRootKey_, and are dropped when the root moves.
    EndgameSolver endgameSolver_;
    bool exactRootValid_ = false;
    std::uint64_t exactRootKey_ = 0;
    bool exactSolved_ = false;
    Analysis exactCached_{};
    EndgameSolution exactSolution_{};
    long long exactTotalNodes_ = 0;
    // Keyed by cell * 10 + number, valid only for the current root position.
    mutable std::array<std::string, kCells * 10> provenLineCache_{};
    // The root moves the progressive solve is working through.  This list is all
    // legal moves, independent of which of them the search tree has opened (a root
    // carried in from its parent can hold only a subset).
    std::vector<RootMoveState> rootMoves_;
    bool rootMovesPrepared_ = false;

    void clearExactRoot() {
        exactRootValid_ = false;
        exactRootKey_ = 0;
        exactSolved_ = false;
        exactCached_ = Analysis{};
        exactSolution_ = EndgameSolution{};
        exactTotalNodes_ = 0;
        rootMoves_.clear();
        rootMovesPrepared_ = false;
        for (std::string& line : provenLineCache_) line.clear();
    }

    void beginExactRoot(const Position& position) {
        if (exactRootValid_ && exactRootKey_ == position.key()) return;
        clearExactRoot();
        exactRootValid_ = true;
        exactRootKey_ = position.key();
    }

    bool sameMoveBySymmetry(const Position& position, Move a, Move b) const {
        if (a.number != b.number) return false;
        if (isPass(a) || isPass(b)) return isPass(a) && isPass(b);
        if (a.cell == b.cell) return true;
        const std::uint8_t mask = position.symmetryMask();
        for (int symmetry = 1; symmetry < Position::kSymmetryCount; ++symmetry) {
            if (((mask >> symmetry) & 1u) == 0u) continue;
            if (Position::transformCell(a.cell, symmetry) == b.cell) return true;
        }
        return false;
    }

    // The tree edge answering for `move`, including its mirror image.  Pass has no
    // square, so it is matched by kind instead.  `image` is the symmetry that maps
    // the chosen edge's cell onto this move's cell.
    int rootEdgeForMove(Move move, int* image = nullptr) const {
        if (image) *image = 0;
        if (isPass(move)) {
            int chosen = -1;
            for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
                const int e = firstEdge_[root_] + i;
                const Edge& edge = edges_[e];
                if (!isPass(edge.move)) continue;
                if (chosen < 0) {
                    chosen = e;
                    continue;
                }
                const Edge& owner = edges_[edge.representative];
                const Edge& incumbent = edges_[edges_[chosen].representative];
                if (owner.visits > incumbent.visits ||
                    (owner.visits == incumbent.visits && edge.prior > edges_[chosen].prior)) {
                    chosen = e;
                }
            }
            return chosen;
        }
        return rootEdgeForCell(move.cell, static_cast<int>(move.number), image);
    }

    bool markRootMoveSolved(const Position& position, Move move, double score) {
        bool changed = false;
        for (RootMoveState& state : rootMoves_) {
            if (state.solved) continue;
            if (!sameMoveBySymmetry(position, state.move, move)) continue;
            state.solved = true;
            state.score = score;
            changed = true;
        }
        return changed;
    }

    void syncRootMovesFromTree(const Position& position) {
        if (!rootMovesPrepared_) return;
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            const int e = firstEdge_[root_] + i;
            const Edge& edge = edges_[e];
            if (edge.representative != e || edge.child < 0) continue;
            if (provenValue_[edge.child] < 0.0 || scoreExact_[edge.child] == 0) continue;
            markRootMoveSolved(position, edge.move, -provenScore_[edge.child]);
        }
    }

    void prepareRootExactMoves(const Position& position) {
        if (rootMovesPrepared_) return;
        rootMoves_.clear();
        for (const Move& move : position.searchMoves()) {
            rootMoves_.push_back(RootMoveState{move, false, 0.0});
        }
        rootMovesPrepared_ = true;
        syncRootMovesFromTree(position);
    }

    bool allRootMovesSolved() const {
        if (rootMoves_.empty()) return false;
        for (const RootMoveState& state : rootMoves_) {
            if (!state.solved) return false;
        }
        return true;
    }

    // A root move as a point in the panel's order.  A solved move reads its exact
    // win rate and margin; a proven result whose margin is not final reads the
    // exact win rate and no score (never a sampled network value); an estimate
    // reads the edge that carries its search numbers (mirrored, if that is the
    // edge this move shares).
    std::vector<RootPoint> rootPointInfos() const {
        std::vector<RootPoint> points;
        points.reserve(rootMoves_.size());
        for (int i = 0; i < static_cast<int>(rootMoves_.size()); ++i) {
            const RootMoveState& state = rootMoves_[static_cast<std::size_t>(i)];
            RootPoint point;
            point.move = state.move;
            point.state = i;
            const int chosen = rootEdgeForMove(state.move);
            if (chosen >= 0) {
                const int ownerIndex = edges_[chosen].representative;
                const Edge& owner = edges_[ownerIndex];
                point.edge = ownerIndex;
                point.visits = static_cast<int>(owner.visits);
                point.valueSum = owner.valueSum;
                point.prior = owner.prior;
                if (!state.solved && owner.child >= 0 &&
                    provenValue_[owner.child] >= 0.0) {
                    point.exact = true;
                    point.hasData = true;
                    point.winrate = 1.0 - provenValue_[owner.child];
                    if (scoreExact_[owner.child]) {
                        point.hasScore = true;
                        point.score = -provenScore_[owner.child];
                    }
                } else if (!state.solved && owner.visits > 0) {
                    point.winrate = edgeValue(owner);
                    point.hasScore = edgeHasScore(owner);
                    point.score = point.hasScore ? edgeScore(owner) : 0.0;
                    point.hasData = true;
                }
            }
            if (state.solved) {
                point.exact = true;
                point.hasData = true;
                point.hasScore = true;
                point.score = state.score;
                point.winrate =
                    state.score > 0.0 ? 1.0 : (state.score < 0.0 ? 0.0 : 0.5);
            }
            points.push_back(point);
        }
        return points;
    }

    std::vector<int> rankedRootPoints(const std::vector<RootPoint>& points) const {
        std::vector<int> exact;
        std::vector<int> estimates;
        for (int i = 0; i < static_cast<int>(points.size()); ++i) {
            (points[static_cast<std::size_t>(i)].exact ? exact : estimates).push_back(i);
        }
        std::stable_sort(exact.begin(), exact.end(), [&](int a, int b) {
            const RootPoint& lhs = points[static_cast<std::size_t>(a)];
            const RootPoint& rhs = points[static_cast<std::size_t>(b)];
            if (std::fabs(lhs.winrate - rhs.winrate) > 1e-9) {
                return lhs.winrate > rhs.winrate;
            }
            if (lhs.hasScore != rhs.hasScore) return lhs.hasScore;
            if (lhs.hasScore && std::fabs(lhs.score - rhs.score) > 1e-9) {
                return lhs.score > rhs.score;
            }
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            return lhs.prior > rhs.prior;
        });
        std::stable_sort(estimates.begin(), estimates.end(), [&](int a, int b) {
            const RootPoint& lhs = points[static_cast<std::size_t>(a)];
            const RootPoint& rhs = points[static_cast<std::size_t>(b)];
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            if (std::fabs(lhs.valueSum - rhs.valueSum) > 1e-12) {
                return lhs.valueSum > rhs.valueSum;
            }
            return lhs.prior > rhs.prior;
        });
        std::vector<int> order;
        order.reserve(points.size());
        std::size_t solved = 0;
        std::size_t estimated = 0;
        while (solved < exact.size() || estimated < estimates.size()) {
            if (estimated >= estimates.size()) {
                order.push_back(exact[solved++]);
                continue;
            }
            if (solved >= exact.size()) {
                order.push_back(estimates[estimated++]);
                continue;
            }
            if (points[static_cast<std::size_t>(exact[solved])].winrate + 1e-9 >=
                points[static_cast<std::size_t>(estimates[estimated])].winrate) {
                order.push_back(exact[solved++]);
            } else {
                order.push_back(estimates[estimated++]);
            }
        }
        return order;
    }

    int nextRootExactTarget() const {
        const std::vector<RootPoint> points = rootPointInfos();
        const std::vector<int> order = rankedRootPoints(points);
        for (int index : order) {
            const RootPoint& point = points[static_cast<std::size_t>(index)];
            const int state = point.state;
            // A tree proof settles win/loss, not the margin.  A proven point whose
            // exact score is still missing remains a target: allRootMovesSolved()
            // needs state.solved, which only the exact solver sets here.  Skipping
            // proven points left cells with every number proven but their margins
            // permanently "--".
            if (state >= 0 && !rootMoves_[static_cast<std::size_t>(state)].solved) {
                return state;
            }
        }
        return -1;
    }

    // Mark a root move's tree edge as solved (so visits stop there) and record the
    // result for every legal move in its symmetry orbit.  The tree edge can be
    // absent when the root was carried in as a pruned subtree; the move is still
    // recorded and shown.
    void applyRootSolved(const Position& position, Move move, double score) {
        markRootMoveSolved(position, move, score);
        const int chosen = rootEdgeForMove(move);
        if (chosen >= 0) {
            const int ownerIndex = edges_[chosen].representative;
            Edge& owner = edges_[ownerIndex];
            const bool already =
                owner.child >= 0 && provenValue_[owner.child] >= 0.0 &&
                scoreExact_[owner.child] != 0;
            if (!already) {
                int node = owner.child;
                if (node < 0) {
                    Position child = position;
                    if (child.play(owner.move)) {
                        node = newNode(root_, owner.move, child.gameOver());
                        owner.child = node;
                    }
                }
                if (node >= 0) {
                    const double childScore = -score;
                    provenValue_[node] =
                        childScore > 0.0 ? 1.0 : (childScore < 0.0 ? 0.0 : 0.5);
                    provenScore_[node] = childScore;
                    scoreExact_[node] = 1;
                    complete_[node] = 1;
                }
            }
        }
        updateProof(root_);
        // A solved winning move makes the position a forced win even when the
        // carried-in tree never opened that edge.  The margin can still improve
        // with another winning move, so it stays provisional until all root moves
        // are solved.
        if (score > 0.0) {
            if (provenValue_[root_] < 0.0) {
                provenValue_[root_] = 1.0;
                provenScore_[root_] = score;
                scoreExact_[root_] = 0;
            } else if (provenValue_[root_] > 0.0 + 1e-9 && scoreExact_[root_] == 0 &&
                       score > provenScore_[root_]) {
                provenScore_[root_] = score;
            }
        }
    }

    bool assembleRootExact(const Position& position) {
        if (!allRootMovesSolved()) return false;
        EndgameSolution solution;
        solution.solved = true;
        solution.nodes = exactTotalNodes_;
        double best = -std::numeric_limits<double>::infinity();
        Move bestMove{};
        solution.moves.reserve(rootMoves_.size());
        for (const RootMoveState& state : rootMoves_) {
            solution.moves.push_back(EndgameMove{state.move, state.score});
            if (state.score > best) {
                best = state.score;
                bestMove = state.move;
            }
        }
        if (solution.moves.empty()) return false;
        solution.score = best;
        solution.best = bestMove;
        std::stable_sort(solution.moves.begin(), solution.moves.end(),
                         [](const EndgameMove& a, const EndgameMove& b) {
                             return a.score > b.score;
                         });
        exactSolution_ = solution;
        exactCached_ = solvedAnalysis(position, solution, exactTotalNodes_);
        exactSolved_ = true;
        provenValue_[root_] = best > 0.0 ? 1.0 : (best < 0.0 ? 0.0 : 0.5);
        provenScore_[root_] = best;
        scoreExact_[root_] = 1;
        return true;
    }

    // How many adaptive proof passes have run for this tree; the per-move budget
    // doubles with it.
    int proofRound_ = 0;
    long long proofSpentNodes_ = 0;

    bool nodesEmpty() const { return nodeMove_.empty(); }

    int newNode(int parent, Move move, bool terminal, std::uint8_t symmetry = 1) {
        const int index = static_cast<int>(nodeMove_.size());
        nodeMove_.push_back(move);
        parent_.push_back(parent);
        firstEdge_.push_back(0);
        edgeCount_.push_back(0);
        visits_.push_back(0);
        terminal_.push_back(terminal ? 1 : 0);
        complete_.push_back(0);
        provenValue_.push_back(-1.0);
        provenScore_.push_back(0.0);
        scoreExact_.push_back(0);
        symmetry_.push_back(symmetry ? symmetry : 1);
        // 324 bytes a node, and only for a model that can answer at all: a headless
        // model pays nothing for a field nothing will read.
        if (canReportOwnership()) nodeOwnership_.resize(nodeOwnership_.size() + kCells, 0.0f);
        nodeOwnershipValid_.push_back(0);
        return index;
    }

    void resetTree() {
        proofRound_ = 0;
        proofSpentNodes_ = 0;
        nodeMove_.clear();
        parent_.clear();
        firstEdge_.clear();
        edgeCount_.clear();
        visits_.clear();
        terminal_.clear();
        complete_.clear();
        provenValue_.clear();
        provenScore_.clear();
        scoreExact_.clear();
        symmetry_.clear();
        nodeOwnership_.clear();
        nodeOwnershipValid_.clear();
        edges_.clear();
        root_ = newNode(-1, Move{}, false);
        rootKey_ = 0;
        rootValid_ = false;
        rootNoiseApplied_ = false;
        for (std::string& line : provenLineCache_) line.clear();
    }

    void ensureRoot(const Position& position) {
        // rootKey_ = 0 is also the *empty board's* key, so an explicit validity
        // flag is needed: without it the root of a fresh tree looked like it
        // already matched an empty board.
        if (!rootValid_ || rootKey_ != position.key()) {
            resetTree();
            rootKey_ = position.key();
            rootValid_ = true;
        }
    }

    struct SimulationResult {
        double win = 0.5;
        double score = 0.0;
        bool hasScore = false;  // score is exact (terminal) or from a score head
    };

    SimulationResult outcomeFor(const Position& position, Player player) const {
        const double total = position.finalScore(options_.aValue);
        SimulationResult result;
        if (total > 0.0) result.win = player == Player::Red ? 1.0 : 0.0;
        else if (total < 0.0) result.win = player == Player::Black ? 1.0 : 0.0;
        else result.win = 0.5;
        result.score = player == Player::Red ? total : -total;
        result.hasScore = true;  // a finished game has an exact score
        return result;
    }

    SimulationResult rollout(Position position) const {
        const Player player = position.sideToMove();
        while (!position.gameOver()) {
            const auto moves = position.searchMoves();
            if (moves.empty()) break;
            std::uniform_int_distribution<std::size_t> pick(0, moves.size() - 1);
            position.play(moves[pick(rng_)]);
        }
        return outcomeFor(position, player);
    }

    // The network gives a win probability always, and a score only when the
    // model has a score head.  There is deliberately no "score from win rate"
    // fallback: mapping [0,1] onto +-73 points invented numbers (an empty board
    // came out at -15 points).  No score head -> no score, and the UI shows "--".
    SimulationResult blendNetValue(double value, double netScore, bool netHasScore,
                                   const Position& position) const {
        const double blend = std::clamp(options_.nnValueBlend, 0.0, 1.0);
        SimulationResult result;
        if (blend >= 1.0) {
            result.win = value;
            result.score = netScore;
            result.hasScore = netHasScore;
            return result;
        }
        const SimulationResult playout = rollout(position);
        result.win = blend * value + (1.0 - blend) * playout.win;
        if (netHasScore && playout.hasScore) {
            result.score = netScore * blend + playout.score * (1.0 - blend);
            result.hasScore = true;
        } else if (netHasScore) {
            result.score = netScore;
            result.hasScore = true;
        } else if (playout.hasScore) {
            result.score = playout.score;
            result.hasScore = true;
        }
        return result;
    }

    std::vector<Move> selectExpansionMoves(int node, const Position& position,
                                           std::uint8_t symmetry,
                                           std::vector<float>& priors,
                                           std::vector<std::uint8_t>& searchable,
                                           std::vector<int>& representatives,
                                           std::vector<std::uint8_t>& transforms,
                                           double* valueOut, bool* hasValue,
                                           double* scoreOut = nullptr,
                                           bool* hasScore = nullptr,
                                           bool* complete = nullptr,
                                           std::array<float, kCells>* ownershipOut = nullptr,
                                           bool* hasOwnershipOut = nullptr,
                                           float* searchErrorOut = nullptr) const {
        std::vector<Move> moves = position.searchMoves();
        priors.assign(moves.size(), 1.0f / static_cast<float>(std::max<std::size_t>(1, moves.size())));
        searchable.assign(moves.size(), 1);
        representatives.clear();
        transforms.assign(moves.size(), 0);
        if (complete) *complete = false;
        if (hasOwnershipOut) *hasOwnershipOut = false;
        if (moves.empty()) return moves;

        // A forced pass has no policy entry; keep its prior at 1 (it is the only
        // move) but still take the value from the network.
        const bool forcedPass = moves.size() == 1 && isPass(moves[0]);

        // A network trained for an incompatible rule set would evaluate with the
        // wrong value semantics, so it is ignored rather than trusted.  Equality
        // is not the whole test: a blocking-trained model is valid under NoPass
        // (every NoPass game is a blocking game up to its earlier end), and this
        // gate used to compare for equality only -- so the protocol accepted the
        // model and the search silently ran without it, which reads as "the
        // network got much worse" instead of "the network was not used".
        if (useNn_ && (nn_.loaded() || useFasterNn_) && !forcedPass &&
            rulesetCompatible(activeRuleset(), position.ruleset())) {
            const NnOutput output = (useFasterNn_ && options_.nnOverride->evaluate)
                                        ? options_.nnOverride->evaluate(position, options_.aValue)
                                        : nn_.evaluate(position, options_.aValue);
            if (valueOut) *valueOut = output.value;
            if (hasValue) *hasValue = true;
            // The score head is an extra target; when the model has one its
            // prediction replaces the value-to-score heuristic downstream.
            if (hasScore) {
                *hasScore = (useFasterNn_ && options_.nnOverride->hasScoreHead)
                                ? options_.nnOverride->hasScoreHead()
                                : nn_.hasScoreHead();
            }
            // The map comes with the value: the ownership head is one convolution
            // on the trunk this forward already ran.  It is stored per node because
            // the published map is the visit-weighted average of these, which is
            // what makes it move when the search moves.
            if (ownershipOut && hasOwnershipOut && output.hasOwnership) {
                *ownershipOut = output.ownership;
                *hasOwnershipOut = true;
            }
            // The head predicts the game's *raw* margin, not the total: that is
            // the target the trainer feeds it (the shard's score byte, "final raw
            // score from the mover's perspective"), while the *value* target is
            // rebuilt for a sampled A on every epoch.  Every other score in this
            // file is a total, i.e. raw + A from the side to move, so the A term
            // has to be added here.  Without it the 目差 row ignored the A setting
            // while the win rate -- which is A-conditioned -- moved with it, so the
            // two rows described different games.
            if (searchErrorOut) *searchErrorOut = output.searchError;
            if (scoreOut) {
                const double aSign = position.sideToMove() == Player::Red ? 1.0 : -1.0;
                *scoreOut = output.expectedScore + aSign * options_.aValue;
            }
            float maxLogit = -std::numeric_limits<float>::infinity();
            std::vector<float> weights(moves.size());
            for (std::size_t i = 0; i < moves.size(); ++i) {
                weights[i] = output.policy[nn_.moveIndex(moves[i])];
                maxLogit = std::max(maxLogit, weights[i]);
            }
            double sum = 0.0;
            for (float& w : weights) {
                w = std::exp(w - maxLogit);
                sum += w;
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                for (float& w : weights) w = 1.0f;
                sum = static_cast<double>(weights.size());
            }
            const double blend = std::clamp(options_.nnPriorBlend, 0.0, 1.0);
            const float uniform = 1.0f / static_cast<float>(moves.size());
            for (std::size_t i = 0; i < weights.size(); ++i) {
                priors[i] = static_cast<float>(
                    blend * (weights[i] / sum) + (1.0 - blend) * uniform);
            }
        }

        // Group the moves into symmetry orbits.  `orbit[i]` is the index of the
        // move that owns the search for i's class (i itself when it is the
        // representative).  Two moves related by a rotation/reflection of the
        // current position lead to the same game, so the duplicate is never
        // searched -- it only mirrors the representative's numbers in the report.
        std::vector<int> orbit(moves.size());
        for (std::size_t i = 0; i < moves.size(); ++i) orbit[i] = static_cast<int>(i);
        if (symmetry > 1) {
            std::array<int, kCells * 10> indexOf{};
            indexOf.fill(-1);
            for (std::size_t i = 0; i < moves.size(); ++i) {
                indexOf[moves[i].cell * 10 + moves[i].number] = static_cast<int>(i);
            }
            for (std::size_t i = 0; i < moves.size(); ++i) {
                if (orbit[i] != static_cast<int>(i)) continue;
                for (int s = 0; s < Position::kSymmetryCount; ++s) {
                    if (((symmetry >> s) & 1u) == 0) continue;
                    const int image = indexOf[Position::transformCell(moves[i].cell, s) * 10 +
                                              moves[i].number];
                    if (image > static_cast<int>(i)) orbit[image] = static_cast<int>(i);
                }
            }
            // The member that leads the class is the one the policy likes best;
            // the network's policy is only approximately symmetric, so taking the
            // lowest index could throw away the best-rated representative.
            std::vector<int> leader(moves.size());
            for (std::size_t i = 0; i < moves.size(); ++i) leader[i] = static_cast<int>(i);
            for (std::size_t i = 0; i < moves.size(); ++i) {
                const int owner = orbit[i];
                const int best = leader[owner];
                if (i != static_cast<std::size_t>(owner) && priors[i] > priors[best]) {
                    leader[owner] = static_cast<int>(i);
                }
            }
            for (std::size_t i = 0; i < moves.size(); ++i) {
                orbit[i] = leader[orbit[i]];
            }
            for (std::size_t i = 0; i < moves.size(); ++i) {
                if (orbit[i] != static_cast<int>(i)) searchable[i] = 0;
            }
            // A duplicate reports its representative's numbers, and its line is
            // also the representative's -- written in the representative's frame.
            // Remember the rotation that puts it back on the board here.
            for (std::size_t i = 0; i < moves.size(); ++i) {
                if (orbit[i] == static_cast<int>(i)) continue;
                const std::size_t owner = static_cast<std::size_t>(orbit[i]);
                for (int s = 0; s < Position::kSymmetryCount; ++s) {
                    if (((symmetry >> s) & 1u) == 0) continue;
                    if (Position::transformCell(moves[owner].cell, s) == moves[i].cell) {
                        transforms[i] = static_cast<std::uint8_t>(s);
                        break;
                    }
                }
            }
        }

        // Endgame: do not prune.  A finished game has an exact result, and that
        // result replaces the network estimate whenever the search reaches it --
        // but only if the tree is allowed to expand into the last plies.
        const int pliesLeft = kTotalMoves - position.ply();
        if (options_.mctsFullWidthPlies > 0 && pliesLeft <= options_.mctsFullWidthPlies) {
            if (complete) *complete = true;
            representatives = orbit;
            return moves;
        }

        const int maxChildren = std::max(1, node == root_ ? rootWidthCap_
                                                          : options_.mctsMaxChildren);
        if (static_cast<int>(moves.size()) <= maxChildren) {
            if (complete) *complete = true;
            representatives = orbit;
            return moves;
        }

        if (node == root_) {
            // Keep all root moves for display and policy targets, but only a
            // bounded subset is selectable during search.  This avoids the
            // old 729-root-move bottleneck while still exposing every cell.
            std::vector<int> order(moves.size());
            std::iota(order.begin(), order.end(), 0);
            if (useNn_ && (nn_.loaded() || useFasterNn_)) {
                // `nn_.loaded()` is false when the network arrives through the
                // override hook (the v5 trunk), and testing it alone sent these
                // models down the shuffle branch below: the selectable root set
                // became a random 64 of 81 moves, reshuffled on every search, so
                // the same position gave a different move each time and a game
                // move did not match the analysis of the position it was made in.
                std::stable_sort(order.begin(), order.end(),
                                 [&](int a, int b) { return priors[a] > priors[b]; });
            } else {
                std::shuffle(order.begin(), order.end(), rng_);
            }
            std::fill(searchable.begin(), searchable.end(), 0);
            int chosen = 0;
            for (std::size_t i = 0; i < order.size() && chosen < maxChildren; ++i) {
                const int candidate = order[i];
                if (orbit[candidate] != candidate) continue;  // represented elsewhere
                searchable[candidate] = 1;
                ++chosen;
            }
            representatives = orbit;
            return moves;
        }

        if (useNn_ && (nn_.loaded() || useFasterNn_)) {
            std::vector<int> order(moves.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return priors[a] > priors[b]; });
            std::vector<Move> selected;
            std::vector<float> selectedPriors;
            selected.reserve(maxChildren);
            selectedPriors.reserve(maxChildren);
            for (std::size_t i = 0; i < order.size() && static_cast<int>(selected.size()) < maxChildren; ++i) {
                const int candidate = order[i];
                if (orbit[candidate] != candidate) continue;
                selected.push_back(moves[candidate]);
                selectedPriors.push_back(priors[candidate]);
            }
            priors.swap(selectedPriors);
            searchable.assign(selected.size(), 1);
            representatives.resize(selected.size());
            for (std::size_t i = 0; i < selected.size(); ++i) representatives[i] = static_cast<int>(i);
            return selected;
        }

        std::vector<std::size_t> keep;
        keep.reserve(moves.size());
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (orbit[i] == static_cast<int>(i)) keep.push_back(i);
        }
        std::shuffle(keep.begin(), keep.end(), rng_);
        if (static_cast<int>(keep.size()) > maxChildren) keep.resize(maxChildren);
        std::vector<Move> selected;
        selected.reserve(keep.size());
        for (std::size_t index : keep) selected.push_back(moves[index]);
        moves.swap(selected);
        priors.assign(moves.size(), 1.0f / static_cast<float>(std::max<std::size_t>(1, moves.size())));
        searchable.assign(moves.size(), 1);
        representatives.resize(moves.size());
        for (std::size_t i = 0; i < moves.size(); ++i) representatives[i] = static_cast<int>(i);
        return moves;
    }

    void applyRootNoiseToPriors(std::vector<float>& priors) {
        if (priors.size() < 2) return;
        std::gamma_distribution<double> gamma(options_.rootDirichletAlpha, 1.0);
        std::vector<double> noise(priors.size());
        double sum = 0.0;
        for (double& value : noise) {
            value = gamma(rng_);
            sum += value;
        }
        const double weight = std::clamp(options_.rootNoiseWeight, 0.0, 1.0);
        if (sum > 0.0) {
            for (std::size_t i = 0; i < priors.size(); ++i) {
                priors[i] = static_cast<float>((1.0 - weight) * priors[i] +
                                               weight * (noise[i] / sum));
            }
        }
    }

    void applyRootNoiseToEdges() {
        if (edgeCount_[root_] < 2) return;
        std::vector<float> priors(edgeCount_[root_]);
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            priors[i] = edges_[firstEdge_[root_] + i].prior;
        }
        applyRootNoiseToPriors(priors);
        for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
            edges_[firstEdge_[root_] + i].prior = priors[i];
        }
        rootNoiseApplied_ = true;
    }

    bool expand(int node, const Position& position, double* valueOut, double* scoreOut = nullptr,
                bool* hasScore = nullptr, float* searchErrorOut = nullptr) {
        // No tree-size cap: the tree grows until the budget is spent.  A cap used
        // to sit here and quietly change how leaves were scored once it was hit,
        // which is exactly how a stale build reported a hard 100% at ~35k visits.
        if (edgeCount_[node] != 0 || terminal_[node]) return false;
        std::vector<float> priors;
        std::vector<std::uint8_t> searchable;
        std::vector<int> representatives;
        std::vector<std::uint8_t> transforms;
        double value = 0.0;
        bool hasValue = false;
        bool complete = false;
        std::array<float, kCells> ownership{};
        bool hasOwnership = false;
        // Detect the symmetry of *this* position.  Deriving it from the parent's
        // group plus the move is a nice shortcut but it is one more invariant to
        // trust; the direct check is 8 x 81 comparisons and cannot be wrong.
        symmetry_[node] = position.symmetryMask();
        float searchError = -1.0f;
        std::vector<Move> moves = selectExpansionMoves(node, position, symmetry_[node], priors,
                                                       searchable, representatives, transforms, &value,
                                                       &hasValue, scoreOut, hasScore, &complete,
                                                       &ownership, &hasOwnership, &searchError);
        if (searchErrorOut) *searchErrorOut = searchError;
        if (moves.empty()) {
            terminal_[node] = 1;
            return false;
        }
        if (hasOwnership && nodeOwnership_.size() >= (static_cast<std::size_t>(node) + 1) * kCells) {
            std::copy(ownership.begin(), ownership.end(),
                      nodeOwnership_.begin() + static_cast<std::size_t>(node) * kCells);
            nodeOwnershipValid_[node] = 1;
        }
        complete_[node] = complete ? 1 : 0;
        if (node == root_ && !rootNoiseApplied_ && options_.rootDirichletAlpha > 0.0) {
            applyRootNoiseToPriors(priors);
            rootNoiseApplied_ = true;
        }
        firstEdge_[node] = static_cast<int>(edges_.size());
        edgeCount_[node] = static_cast<std::uint32_t>(moves.size());
        for (std::size_t i = 0; i < moves.size(); ++i) {
            Edge edge;
            edge.move = moves[i];
            edge.prior = priors[i];
            edge.searchable = searchable[i] != 0;
            edge.representative =
                firstEdge_[node] + (i < representatives.size() ? representatives[i]
                                                               : static_cast<int>(i));
            // The line of a duplicate is its representative's, in the
            // representative's frame; `transform` maps it here.  A subset expansion
            // keeps representatives only, so there is nothing to map.
            const bool duplicate = i < representatives.size() &&
                                   representatives[i] != static_cast<int>(i);
            edge.transform = duplicate && i < transforms.size() ? transforms[i] : 0;
            edges_.push_back(edge);
        }
        if (valueOut && hasValue) *valueOut = value;
        return hasValue;
    }

    // Open more root moves as the search spends visits on them.  An opening sized
    // for the requested budget rather than the visits spent turns a 10k analysis
    // paused at 255 visits into 80 marks that all read "1" and no search at all.
    void widenRoot(int spent) {
        if (options_.mctsRootWidth > 0) return;  // the config pinned the width
        if (edgeCount_[root_] == 0) return;      // the root has not been expanded yet
        const int begin = firstEdge_[root_];
        const int end = begin + static_cast<int>(edgeCount_[root_]);
        int opened = 0;
        for (int e = begin; e < end; ++e) {
            // A proven root move no longer competes for simulations, so it
            // must not occupy one of the progressive opening slots either.
            const bool proven = edges_[e].child >= 0 && provenValue_[edges_[e].child] >= 0.0;
            if (edges_[e].searchable && !proven) ++opened;
        }
        const int ceiling = std::min(static_cast<int>(edgeCount_[root_]),
                                     std::min(std::max(1, options_.mctsRootChildren),
                                              kMaxRootChildrenCeiling));
        const int desired =
            std::min(ceiling, std::max(kRootOpeningWidth, spent / 16));
        if (desired <= opened) return;
        std::vector<int> order;
        order.reserve(static_cast<std::size_t>(end - begin));
        for (int e = begin; e < end; ++e) {
            if (edges_[e].representative == e) order.push_back(e);
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return edges_[a].prior > edges_[b].prior; });
        for (std::size_t i = 0; i < order.size() && opened < desired; ++i) {
            const int e = order[i];
            if (edges_[e].child >= 0 && provenValue_[edges_[e].child] >= 0.0) continue;
            if (edges_[e].searchable) continue;
            edges_[e].searchable = true;
            ++opened;
        }
    }

    int chooseUntried(int node) {
        int best = -1;
        float bestPrior = -1.0f;
        const int begin = firstEdge_[node];
        const int end = begin + static_cast<int>(edgeCount_[node]);
        for (int e = begin; e < end; ++e) {
            if (!edges_[e].searchable || edges_[e].child >= 0) continue;
            if (best < 0 || edges_[e].prior > bestPrior) {
                best = e;
                bestPrior = edges_[e].prior;
            }
        }
        return best;
    }

    // What the search maximises on an edge.  All three modes return a number in
    // [0, 1] except Score, which keeps the numerith_onnx convention of
    // margin/scoreScale (and pairs it with scorePuct, not mctsPuct).
    //
    // Mixed is the KataGo shape: win probability plus a bounded function of the
    // expected margin.  The margin term is what separates moves in positions the
    // win term has already saturating at 0.99 / 0.01 -- and, at the other end,
    // what stops a small margin error from looking like a large win-rate error,
    // because tanh(margin/scale) is bounded and smooth where the win head is not.
    double edgeUtility(const Edge& edge) const {
        const double win = edge.valueWeight > 0.0 ? edge.valueSum / edge.valueWeight : 0.5;
        const bool hasScore = edge.scoreWeight > 0.0;
        return searchUtility(win, hasScore ? edge.scoreSum / edge.scoreWeight : 0.0, hasScore);
    }

    double searchUtility(double win, double margin, bool hasScore) const {
        if (options_.searchUtility == EngineOptions::SearchUtility::WinLoss) return win;
        if (options_.searchUtility == EngineOptions::SearchUtility::Score) {
            return hasScore ? margin / options_.scoreScale : win;
        }
        const double scale = options_.scoreUtilityScale > 0.0 ? options_.scoreUtilityScale : 1.0;
        // No score on this edge (a model without a score head, or a leaf the
        // rollout scored): the score term collapses onto the win term, so Mixed
        // degrades to WinLoss for that edge instead of pulling it toward 0.5.
        const double scoreUtility = hasScore ? 0.5 + 0.5 * std::tanh(margin / scale) : win;
        const double w = options_.winLossUtilityFactor > 0.0 ? options_.winLossUtilityFactor : 0.0;
        const double s = options_.scoreUtilityFactor > 0.0 ? options_.scoreUtilityFactor : 0.0;
        if (w + s <= 0.0) return win;
        return (w * win + s * scoreUtility) / (w + s);
    }

    int chooseChild(int node) {
        int best = -1;
        double bestScore = -std::numeric_limits<double>::infinity();
        const int begin = firstEdge_[node];
        const int end = begin + static_cast<int>(edgeCount_[node]);
        // A proven child is finished work, not an option to explore again.  Keep
        // its visits in the published statistics, but remove them from the
        // exploration mass and never pick that edge: every further simulation
        // must go to a move that can still change or refine its answer.
        double unprovenVisits = 0.0;
        double provenVisits = 0.0;
        double nodeValueSum = 0.0;
        double nodeValueWeight = 0.0;
        for (int e = begin; e < end; ++e) {
            const Edge& edge = edges_[e];
            if (edge.child < 0) continue;
            if (provenValue_[edge.child] >= 0.0) {
                provenVisits += static_cast<double>(edge.visits);
            } else {
                unprovenVisits += static_cast<double>(edge.visits);
                nodeValueSum += edge.valueSum;
                nodeValueWeight += edge.valueWeight;
            }
        }
        const double nodeQ = nodeValueWeight > 0.0 ? nodeValueSum / nodeValueWeight : 0.5;
        const double logVisits = std::log(unprovenVisits + 1.0);
        const bool scoreMode = options_.searchUtility == EngineOptions::SearchUtility::Score;
        double puct = scoreMode ? options_.scorePuct : options_.mctsPuct;
        double mass = std::max(0.0, static_cast<double>(visits_[node]) - provenVisits);
        if (useNn_ && (options_.uncertaintyWeight || options_.dynamicCpuct)) {
            double weight = 0.0, sum = 0.0, squared = 0.0;
            for (int e = begin; e < end; ++e) {
                if (edges_[e].child >= 0 && provenValue_[edges_[e].child] >= 0.0) continue;
                weight += edges_[e].valueWeight;
                sum += edges_[e].utilitySum;
                squared += edges_[e].utilitySquared;
            }
            if (options_.uncertaintyWeight) mass = weight;
            if (options_.dynamicCpuct) {
                puct *= varianceCpuctScale(weight, sum, squared, options_.cpuctPriorStd,
                                            options_.cpuctPriorWeight, options_.cpuctMinScale,
                                            options_.cpuctMaxScale);
            }
        }
        for (int e = begin; e < end; ++e) {
            Edge& edge = edges_[e];
            if (!edge.searchable) continue;
            if (edge.child >= 0 && provenValue_[edge.child] >= 0.0) continue;
            const bool unvisited = edge.child < 0 || edge.visits == 0;
            if (!useNn_ && unvisited) continue;
            double exploration;
            double mean;
            if (useNn_) {
                // An unvisited edge has the parent's current value, not an
                // infinite bonus.  This is the self-play no-forced-first rule.
                mean = unvisited ? nodeQ : edgeUtility(edge);
                exploration = puct * edge.prior * std::sqrt(mass + 1.0) /
                              (unvisited ? 1.0 : 1.0 + edge.valueWeight);
            } else {
                mean = edgeUtility(edge);
                exploration = options_.mctsC * std::sqrt(logVisits / edge.visits);
            }
            const double score = mean + exploration;
            if (score > bestScore) {
                bestScore = score;
                best = e;
            }
        }
        return best;
    }

    void simulate(const Position& rootPosition) {
        Position position = rootPosition;
        std::vector<int> nodePath{root_};
        std::vector<PathStep> path;
        int node = root_;

        while (true) {
            // A solved node is not a leaf any more: the answer is final, so the
            // visit stops here instead of asking the network again.  Proving pays
            // for itself only because of this line.
            if (provenValue_[node] >= 0.0) break;
            expand(node, position, nullptr);
            int chosen = useNn_ ? -1 : chooseUntried(node);
            if (chosen < 0) chosen = chooseChild(node);
            if (chosen < 0) break;
            Edge& edge = edges_[chosen];
            position.play(edge.move);
            const bool unvisited = edge.child < 0;
            if (unvisited) edge.child = newNode(node, edge.move, position.gameOver());
            path.push_back({node, chosen, edge.child});
            node = edge.child;
            nodePath.push_back(node);
            if (unvisited || terminal_[node]) break;
        }

        // One network call per simulation: expanding the leaf already computes
        // its value, so there is no second evaluation of the same position.
        SimulationResult result;
        double leafValue = 0.0;
        double leafScore = 0.0;
        bool leafHasScore = false;
        float searchError = -1.0f;
        bool evaluated = false;
        if (terminal_[node]) {
            result = outcomeFor(position, position.sideToMove());
            searchError = 0.0f;
            // A finished game is proven by the rules: no search can change it.
            provenValue_[node] = result.win;
            provenScore_[node] = result.score;
            scoreExact_[node] = 1;
        } else if (provenValue_[node] >= 0.0) {
            // Solved by the prover: no network call, no expansion.
            result.win = provenValue_[node];
            result.score = provenScore_[node];
            result.hasScore = scoreExact_[node] != 0;
        } else if ((evaluated = expand(node, position, &leafValue, &leafScore, &leafHasScore, &searchError))) {
            result = blendNetValue(leafValue, leafScore, leafHasScore, position);
        } else {
            result = rollout(position);
        }
        double value = result.win;
        double score = result.score;
        bool hasScore = result.hasScore;
        const double weight = useNn_ && options_.uncertaintyWeight
            ? searchErrorWeight(searchError, options_.uncertaintyReference,
                                options_.uncertaintyFloor, options_.uncertaintyMinWeight,
                                options_.uncertaintyMaxWeight) : 1.0;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            value = 1.0 - value;
            score = -score;
            Edge& edge = edges_[it->edge];
            edge.visits++;
            edge.valueWeight += weight;
            edge.valueSum += weight * value;
            // Use the parent's perspective for both moments.
            edge.valueSquaredSum += weight * value * value;
            edge.weightSquaredSum += weight * weight;
            if (hasScore) {
                edge.scoreSum += weight * score;
                edge.scoreWeight += weight;
            }
            if (useNn_ && options_.dynamicCpuct) {
                const double utility = searchUtility(value, score, hasScore);
                edge.utilitySum += weight * utility;
                edge.utilitySquared += weight * utility * utility;
            }
        }
        for (int n : nodePath) ++visits_[n];
        // Now let the proof climb: a terminal leaf can make its parent a forced
        // win, that parent can make the grandparent one, and so on.  Stop at the
        // first node that stays unsolved -- its parent cannot be solved either.
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            if (!updateProof(it->node)) break;
            if (provenValue_[root_] >= 0.0) break;
        }
    }

    // Legacy adaptive prover: spend proof budget on the most visited root moves.
    // A solved child is marked proven with its exact margin, the ordinary proof
    // machinery lifts it to the root, and every later visit returns at that node
    // instead of touching the network.  These are synchronous solveEndgame calls,
    // so with proofTopMoves enabled they block the search and its info stream;
    // it is opt-in (default 0) since the progressive exact root solve took over.
    // A failed attempt costs its whole budget and leaves nothing (the solver keeps
    // no state), so the budget starts small and doubles on each pass.
    // Prove a few of the moves the search likes, each with a budget that doubles
    // while it keeps failing.  `finalPass` is the one that runs when the search is
    // over: it is the ranking the panel shows, so it gets its own half of the
    // allowance.  Without that, the first passes (on a ranking nobody sees yet) spent
    // the whole allowance and the final ranking was never attempted at all.
    void proveBestMoves(const Position& rootPosition, bool finalPass = false) {
        if (options_.proofTopMoves <= 0 || options_.proofStartNodes <= 0) return;
        if (pliesRemaining(rootPosition) > options_.proofMaxPlies) return;
        if (provenValue_[root_] >= 0.0) return;
        const int count = static_cast<int>(edgeCount_[root_]);
        if (count <= 0) return;

        const long long allowance =
            finalPass ? options_.proofMaxTotalNodes : options_.proofMaxTotalNodes / 2;
        if (proofSpentNodes_ >= allowance) return;
        long long budget = options_.proofStartNodes;
        for (int round = 0; round < proofRound_ && round < 8; ++round) {
            budget = std::min(budget * 2, options_.proofMaxNodes);
        }
        ++proofRound_;

        std::vector<int> candidates;
        candidates.reserve(count);
        for (int i = 0; i < count; ++i) {
            const int e = firstEdge_[root_] + i;
            if (edges_[e].child < 0) continue;                        // never searched
            if (provenValue_[edges_[e].child] >= 0.0) continue;       // already solved
            candidates.push_back(e);
        }
        std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
            return edges_[a].visits > edges_[b].visits;
        });
        if (static_cast<int>(candidates.size()) > options_.proofTopMoves) {
            candidates.resize(static_cast<std::size_t>(options_.proofTopMoves));
        }
        for (int e : candidates) {
            if (proofSpentNodes_ >= allowance) return;
            proofSpentNodes_ += budget;
            Position child = rootPosition;
            child.play(edges_[e].move);
            const EndgameSolution solved =
                solveEndgame(child, options_.aValue, budget, options_.proofTimeMs);
            if (!solved.solved) continue;
            const int node = edges_[e].child;
            // Value from the child's side to move: the solver's score is too.
            provenValue_[node] = solved.score > 0.0 ? 1.0 : (solved.score < 0.0 ? 0.0 : 0.5);
            provenScore_[node] = solved.score;
            scoreExact_[node] = 1;
            complete_[node] = 1;
            updateProof(root_);
            if (provenValue_[root_] >= 0.0) break;
        }
    }

    // Try to solve `node` from its children.  Returns true when the node is (or
    // already was) proven, i.e. when its parent may now be provable too.  A node
    // that is already proven is re-examined so the margin can become exact later.
    // Only orbit representatives are examined: a duplicate leads to the same game
    // as its representative, so it can neither add nor remove a proof.
    bool updateProof(int node) {
        if (terminal_[node]) return true;
        if (edgeCount_[node] == 0) return false;
        if (provenValue_[node] < 0.0) {
            // A single reply that is a proven loss for the opponent is a forced
            // win: no other reply matters, and the move list need not be complete.
            int winner = -1;
            double winnerScore = 0.0;
            for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
                const int e = firstEdge_[node] + i;
                if (edges_[e].representative != e) continue;
                const Edge& edge = edges_[e];
                if (edge.child < 0) continue;
                const double child = provenValue_[edge.child];
                if (child < 0.0 || child > 0.0 + 1e-9) continue;
                // The child lost, so this move wins.  Among several wins keep the
                // one with the best (highest) score for us.
                const double candidate = -provenScore_[edge.child];
                if (winner < 0 || candidate > winnerScore) {
                    winner = edge.child;
                    winnerScore = candidate;
                }
            }
            if (winner >= 0) {
                provenValue_[node] = 1.0;
                provenScore_[node] = winnerScore;
                // The margin is only final when no remaining reply can beat it, so
                // it stays private until recomputeProvenScore has seen every reply.
                // Publishing it here produced "+3" on a position whose true best
                // reply was worth "+6".
                scoreExact_[node] = 0;
            } else {
                // Otherwise every reply must exist and be proven before "all
                // replies are bad" can be concluded.  That needs the complete move
                // list: a node whose width was pruned has replies the tree never
                // generated.
                if (!complete_[node]) return false;
                for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
                    const int e = firstEdge_[node] + i;
                    if (edges_[e].representative != e) continue;  // covered by its class
                    const Edge& edge = edges_[e];
                    if (edge.child < 0 || provenValue_[edge.child] < 0.0) return false;
                }
                recomputeProvenScore(node);
                return true;
            }
        }
        // Solved in value; the margin may still become exact once every reply is.
        if (!scoreExact_[node] && complete_[node]) recomputeProvenScore(node);
        return true;
    }

    // Maximin over every reply; does nothing unless all replies are proven.
    void recomputeProvenScore(int node) {
        double bestValue = -1.0;
        double bestScore = 0.0;
        for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
            const int e = firstEdge_[node] + i;
            if (edges_[e].representative != e) continue;
            const Edge& edge = edges_[e];
            if (edge.child < 0 || provenValue_[edge.child] < 0.0) return;
            const double value = 1.0 - provenValue_[edge.child];
            const double score = -provenScore_[edge.child];
            if (value > bestValue + 1e-9 ||
                (std::fabs(value - bestValue) <= 1e-9 && score > bestScore)) {
                bestValue = value;
                bestScore = score;
            }
        }
        provenValue_[node] = bestValue;
        provenScore_[node] = bestScore;
        // The margin is exact when every reply that reaches this result has an
        // exact margin of its own.
        bool exact = true;
        for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
            const int e = firstEdge_[node] + i;
            if (edges_[e].representative != e) continue;
            const Edge& edge = edges_[e];
            const double value = 1.0 - provenValue_[edge.child];
            if (std::fabs(value - bestValue) <= 1e-9 && !scoreExact_[edge.child]) {
                exact = false;
                break;
            }
        }
        scoreExact_[node] = exact ? 1 : 0;
    }

    // The moves the engine would play from `node`, in that node's own frame.
    // `symmetry` maps that frame into the caller's (0 = the same frame), which is
    // what a duplicate cell's line needs: its subtree was searched on the
    // representative's position, mirrored.
    //
    // Each step takes the move a front end would put first (rankedEdges): a solved
    // win is first, solved moves are ordered by their exact margin, and estimates
    // keep the visits they spent.  A solved move is inserted into the estimate
    // order by its win rate.  Following the confidence bound instead drew a line
    // whose first move was sometimes not the move the panel called best, which is
    // the one thing a preview must not do.
    std::string pvFrom(int node, int symmetry) const {
        if (nodesEmpty() || node < 0 || edgeCount_[node] == 0) return {};
        std::string pv;
        for (int depth = 0; depth < 8; ++depth) {
            // The same rule as the move list and as `best` (rankedEdges): the line a
            // preview draws has to start with the move the panel calls best, and a
            // solved loss is not it.
            const std::vector<int> order = rankedEdges(node, false);
            if (order.empty()) break;
            const int best = order.front();
            if (!pv.empty()) pv += ",";
            const Move move = edges_[best].move;
            const int cell = symmetry == 0 ? move.cell : Position::transformCell(move.cell, symmetry);
            pv += squareName(cell) + ":" + std::to_string(static_cast<int>(move.number));
            node = edges_[best].child;
            if (terminal_[node]) break;
        }
        return pv;
    }

    std::string pvFromRoot() const { return pvFrom(root_, 0); }

    // The continuation after a move whose subtree the solver proved.  Unlike an
    // ordinary searched cell this subtree may never have been expanded, in which
    // case pvFor() can only return the move itself.  The exact solver can walk
    // its own answer, so use that for a proof (including non-full-width proofs)
    // and cache it for later snapshots/hover reports at this root.
    std::string provenPvFor(const Position& position, Move move) const {
        const auto token = [](Move step) {
            if (isPass(step)) return std::string("pass");
            return squareName(step.cell) + ":" +
                   std::to_string(static_cast<int>(step.number));
        };
        std::string pv = token(move);
        const bool cacheable = !isPass(move) && move.cell < kCells &&
                               move.number >= 1 && move.number <= 9;
        const int key = cacheable ? move.cell * 10 + static_cast<int>(move.number) : -1;
        if (cacheable && !provenLineCache_[key].empty()) return provenLineCache_[key];
        Position child = position;
        if (child.play(move)) {
            const EndgameLine line =
                solveEndgameLine(child, options_.aValue, kSolvedLinePlies,
                                 kProvenCellLineNodes, kProvenCellLineTimeMs);
            for (const Move& step : line.moves) {
                pv += ',';
                pv += token(step);
            }
        }
        if (cacheable) provenLineCache_[key] = pv;
        return pv;
    }

    // Value of an edge for the side to move at its parent.  A solved subtree
    // returns the exact result; anything else returns the sampled average, so an
    // unproven line can never be reported as a certainty.
    bool edgeProven(const Edge& edge) const {
        return edge.child >= 0 && provenValue_[edge.child] >= 0.0;
    }
    bool edgeScoreExact(const Edge& edge) const {
        return edge.child >= 0 && scoreExact_[edge.child] != 0;
    }
    double edgeValue(const Edge& edge) const {
        if (edgeProven(edge)) return 1.0 - provenValue_[edge.child];
        return edge.valueWeight > 0.0 ? edge.valueSum / edge.valueWeight : 0.5;
    }
    bool edgeHasScore(const Edge& edge) const {
        if (edgeProven(edge)) return edgeScoreExact(edge);
        return edge.scoreWeight > 0.0;
    }
    double edgeScore(const Edge& edge) const {
        // A proven line with an unfinished margin reports nothing rather than a
        // lower bound that looks like a result.
        if (edgeProven(edge)) return edgeScoreExact(edge) ? -provenScore_[edge.child] : 0.0;
        return edge.scoreWeight > 0.0 ? edge.scoreSum / edge.scoreWeight : 0.0;
    }
    // Where a move belongs in the list, and which move the position plays: one
    // question, two users.
    //
    //   * solved moves: exact win rate first, and the exact margin breaks a tie
    //     between them (so a solved win is first, and among wins the larger margin
    //     leads);
    //   * estimates: the visits the search spent, so its favourite stays above the
    //     other estimates;
    //   * a solved move is inserted into the estimate order by its win rate: merge
    //     takes the solved point while its rate is at least the next estimate's,
    //     and otherwise takes that estimate; estimates keep their visit order.
    //
    // The two sequences are sorted by different keys, so they are merged instead of
    // compared pairwise: a pairwise "value, except that two estimates compare by
    // visits" has cycles, and a sort given one is undefined.
    std::vector<int> rankedEdges(int node, bool includeUnopened) const {
        std::vector<int> exact;
        std::vector<int> estimates;
        for (int i = 0; i < static_cast<int>(edgeCount_[node]); ++i) {
            const int e = firstEdge_[node] + i;
            const Edge& edge = edges_[e];
            if (edge.representative != e) continue;
            if (edge.child < 0 && !includeUnopened) continue;
            (edgeProven(edge) ? exact : estimates).push_back(e);
        }
        std::stable_sort(exact.begin(), exact.end(), [&](int a, int b) {
            const Edge& lhs = edges_[a];
            const Edge& rhs = edges_[b];
            const double lhsRate = edgeValue(lhs);
            const double rhsRate = edgeValue(rhs);
            if (std::fabs(lhsRate - rhsRate) > 1e-9) return lhsRate > rhsRate;
            const double lhsScore = edgeScore(lhs);
            const double rhsScore = edgeScore(rhs);
            if (std::fabs(lhsScore - rhsScore) > 1e-9) return lhsScore > rhsScore;
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            return lhs.prior > rhs.prior;
        });
        std::stable_sort(estimates.begin(), estimates.end(), [&](int a, int b) {
            const Edge& lhs = edges_[a];
            const Edge& rhs = edges_[b];
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            if (std::fabs(edgeValue(lhs) - edgeValue(rhs)) > 1e-12) {
                return edgeValue(lhs) > edgeValue(rhs);
            }
            return lhs.prior > rhs.prior;
        });
        std::vector<int> order;
        order.reserve(exact.size() + estimates.size());
        std::size_t solved = 0;
        std::size_t estimated = 0;
        while (solved < exact.size() || estimated < estimates.size()) {
            if (estimated >= estimates.size()) {
                order.push_back(exact[solved++]);
                continue;
            }
            if (solved >= exact.size()) {
                order.push_back(estimates[estimated++]);
                continue;
            }
            if (edgeValue(edges_[exact[solved]]) + 1e-9 >=
                edgeValue(edges_[estimates[estimated]])) {
                order.push_back(exact[solved++]);
            } else {
                order.push_back(estimates[estimated++]);
            }
        }
        return order;
    }

    // The exact answer in the same shape as a search result: proven, with a
    // margin on every cell.  `visits` stays 0 because the solver did not
    // simulate; `nodes` is the cumulative solver work behind the answer.
    Analysis solvedAnalysis(const Position& position, const EndgameSolution& solved,
                            long long nodes) const {
        Analysis analysis;
        analysis.kind = kind();
        if (!solved.solved) return analysis;
        analysis.valid = true;
        analysis.proven = true;
        analysis.hasScore = true;
        analysis.averageScore = solved.score;
        analysis.score = static_cast<int>(std::lround(solved.score));
        analysis.winrate = solved.score > 0.0 ? 1.0 : (solved.score < 0.0 ? 0.0 : 0.5);
        analysis.best = solved.best;
        analysis.nodes = nodes;
        analysis.visits = 0;
        analysis.depth = 1;

        // One entry per cell: the best number for that cell and its exact margin.
        std::array<double, kCells> cellBest{};
        std::array<int, kCells> cellNumber{};
        std::array<int, kCells> cellMoveCount{};
        cellBest.fill(-std::numeric_limits<double>::infinity());
        for (const EndgameMove& candidate : solved.moves) {
            const int cell = candidate.move.cell;
            if (cell < 0 || cell >= kCells) continue;
            ++cellMoveCount[static_cast<std::size_t>(cell)];
            if (candidate.score > cellBest[cell]) {
                cellBest[cell] = candidate.score;
                cellNumber[cell] = static_cast<int>(candidate.move.number);
            }
        }
        for (int cell = 0; cell < kCells; ++cell) {
            if (!std::isfinite(cellBest[cell])) continue;
            CellAnalysis info;
            info.cell = cell;
            info.move = Move(cell, static_cast<std::uint8_t>(cellNumber[cell]));
            info.winrate = cellBest[cell] > 0.0 ? 1.0 : (cellBest[cell] < 0.0 ? 0.0 : 0.5);
            info.averageScore = cellBest[cell];
            info.hasScore = true;
            info.hasData = true;
            info.proven = true;
            info.moveCount = cellMoveCount[static_cast<std::size_t>(cell)];
            info.provenCount = info.moveCount;
            analysis.cells.push_back(info);

            AnalysisCandidate candidate;
            candidate.move = info.move;
            candidate.winrate = info.winrate;
            candidate.averageScore = info.averageScore;
            candidate.score = static_cast<int>(std::lround(info.averageScore));
            analysis.candidates.push_back(candidate);
        }
        std::stable_sort(analysis.candidates.begin(), analysis.candidates.end(),
                         [](const AnalysisCandidate& a, const AnalysisCandidate& b) {
                             return a.averageScore > b.averageScore;
                         });
        if (analysis.candidates.size() > 8) analysis.candidates.resize(8);

        // The solved answer already holds every legal number's exact result.  Put
        // the whole list into its cell so Ctrl-hover reads it from the snapshot
        // (the same rule the streamed tree snapshots follow).
        std::array<int, kCells> cellAt{};
        cellAt.fill(-1);
        for (int i = 0; i < static_cast<int>(analysis.cells.size()); ++i) {
            cellAt[static_cast<std::size_t>(analysis.cells[static_cast<std::size_t>(i)].cell)] = i;
        }
        for (const EndgameMove& candidate : solved.moves) {
            const int cell = candidate.move.cell;
            if (cell < 0 || cell >= kCells) continue;
            const int at = cellAt[static_cast<std::size_t>(cell)];
            if (at < 0) continue;
            CellAnalysis detail;
            detail.cell = cell;
            detail.move = candidate.move;
            detail.winrate =
                candidate.score > 0.0 ? 1.0 : (candidate.score < 0.0 ? 0.0 : 0.5);
            detail.averageScore = candidate.score;
            detail.hasScore = true;
            detail.hasData = true;
            detail.proven = true;
            analysis.cells[static_cast<std::size_t>(at)].numbers.push_back(detail);
        }

        // The hover preview.  The network path publishes one line per cell, so a
        // solved position has to as well -- the board would otherwise go quiet in
        // exactly the phase where the answer is exact.  There is no tree to read it
        // off, so the solver walks its own answer once per move, under one budget:
        // a line is a look-ahead for the pointer, not a second analysis.
        const auto token = [](Move move) {
            if (isPass(move)) return std::string("pass");
            return squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
        };
        long long lineNodes = kSolvedLineNodes;
        const auto lineStarted = Clock::now();
        const auto timeLeft = [&]() {
            const auto used = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  Clock::now() - lineStarted).count();
            return kSolvedLineTimeMs - used;
        };
        const auto walkLine = [&](Move move) {
            std::string pv = token(move);
            const long long left = timeLeft();
            if (lineNodes <= 0 || left <= 0) return pv;
            Position child = position;
            if (!child.play(move)) return pv;
            const EndgameLine line = solveEndgameLine(child, options_.aValue, kSolvedLinePlies,
                                                      lineNodes, static_cast<int>(left));
            lineNodes -= line.nodes;
            for (const Move& step : line.moves) {
                pv += ',';
                pv += token(step);
            }
            return pv;
        };
        if (solved.best.valid()) analysis.pv = walkLine(solved.best);
        // Highest score first: a budget that runs out truncates the moves a front
        // end is least likely to be pointing at.
        std::vector<int> order;
        order.reserve(analysis.cells.size());
        for (int index = 0; index < static_cast<int>(analysis.cells.size()); ++index) {
            order.push_back(index);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return analysis.cells[static_cast<std::size_t>(a)].averageScore >
                   analysis.cells[static_cast<std::size_t>(b)].averageScore;
        });
        for (int index : order) {
            CellAnalysis& info = analysis.cells[static_cast<std::size_t>(index)];
            if (analysis.best.valid() && info.move.cell == analysis.best.cell &&
                info.move.number == analysis.best.number) {
                info.pv = analysis.pv;
                continue;
            }
            info.pv = walkLine(info.move);
        }

        // Who owns each cell is the solver's answer too.  A solved position has as
        // many final boards as there are optimal continuations, so the map is their
        // average -- the network's forecast is a guess about a position whose
        // future is known, and `report` must not replace this with that guess, so
        // it goes into the cache as well.
        if (reportOwnership_ && canReportOwnership()) {
            const EndgameOwnership ownership = solveEndgameOwnership(
                position, solved, options_.aValue, kSolvedOwnershipNodes, kSolvedOwnershipTimeMs);
            if (ownership.solved) {
                const float sign = position.sideToMove() == Player::Red ? 1.0f : -1.0f;
                for (int cell = 0; cell < kCells; ++cell) {
                    ownershipMap_[cell] = sign * ownership.cells[static_cast<std::size_t>(cell)];
                }
                ownershipKey_ = position.key();
                ownershipValid_ = true;
                analysis.ownership = ownershipMap_;
                analysis.hasOwnership = true;
            }
        }
        return analysis;
    }

    // The cached exact analysis may have been built with ownership off.  A front
    // end that turns it on afterwards gets the solver's map without re-solving
    // the position; the map is part of the answer, not a search-tree result.
    void ensureSolvedOwnership(Analysis& analysis, const Position& position) const {
        if (!reportOwnership_) {
            analysis.hasOwnership = false;
            return;
        }
        if (!canReportOwnership() || analysis.hasOwnership) return;
        if (!exactSolved_ || exactRootKey_ != position.key()) return;
        const EndgameOwnership ownership = solveEndgameOwnership(
            position, exactSolution_, options_.aValue, kSolvedOwnershipNodes, kSolvedOwnershipTimeMs);
        if (!ownership.solved) return;
        const float sign = position.sideToMove() == Player::Red ? 1.0f : -1.0f;
        for (int cell = 0; cell < kCells; ++cell) {
            ownershipMap_[cell] = sign * ownership.cells[static_cast<std::size_t>(cell)];
        }
        ownershipKey_ = position.key();
        ownershipValid_ = true;
        analysis.ownership = ownershipMap_;
        analysis.hasOwnership = true;
    }

    // A copy of the cached exact answer for publishing: the current ownership
    // choice and the move under the pointer are attached at the moment it is
    // sent, never frozen into the cache.
    Analysis exactToPublish(const Position& position) const {
        Analysis analysis = exactCached_;
        ensureSolvedOwnership(analysis, position);
        attachOwnership(analysis, position.key());
        attachHovered(analysis, position, true);
        return analysis;
    }

    Analysis snapshot(const Position& position, bool allowCostlyHover = false) const {
        Analysis analysis;
        analysis.kind = kind();
        if (nodesEmpty() || edgeCount_[root_] == 0) {
            attachHovered(analysis, position, allowCostlyHover);
            return analysis;
        }

        const bool exactMap =
            rootMovesPrepared_ && exactRootValid_ && exactRootKey_ == position.key();
        const auto token = [](Move move) {
            if (isPass(move)) return std::string("pass");
            return squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
        };
        const auto pvFor = [&](Move move) {
            std::string pv = token(move);
            int image = 0;
            const int chosen = rootEdgeForMove(move, &image);
            if (chosen < 0) return pv;
            const Edge& own = edges_[chosen];
            const Edge& edge = edges_[own.representative];
            if (edge.child >= 0 && !terminal_[edge.child]) {
                const int line = own.transform == 0 || image == 0
                                     ? own.transform + image
                                     : composeSymmetry(own.transform, image);
                const std::string rest = pvFrom(edge.child, line);
                if (!rest.empty()) pv += "," + rest;
            }
            return pv;
        };
        int bestEdge = -1;
        std::vector<RootPoint> points;
        std::vector<int> pointOrder;
        if (exactMap) {
            points = rootPointInfos();
            pointOrder = rankedRootPoints(points);
            if (pointOrder.empty()) return analysis;
        } else {
            const std::vector<int> order = rankedEdges(root_, false);
            if (order.empty()) return analysis;
            bestEdge = order.front();
        }
        const RootPoint* topPoint =
            exactMap ? &points[static_cast<std::size_t>(pointOrder.front())] : nullptr;

        const bool rootProven = provenValue_[root_] >= 0.0;
        analysis.valid = true;
        analysis.proven = rootProven;
        analysis.best = exactMap ? topPoint->move : edges_[bestEdge].move;
        const int valueEdge = exactMap ? topPoint->edge : bestEdge;
        if (!rootProven && valueEdge >= 0 && !(topPoint && topPoint->exact)) {
            const Edge& edge = edges_[valueEdge];
            if (!edgeProven(edge) && edge.valueWeight > 0.0 && edge.weightSquaredSum > 0.0) {
                const double weight = edge.valueWeight;
                const double ess = weight * weight / edge.weightSquaredSum;
                const double mean = edge.valueSum / weight;
                const double variance = std::max(0.0, edge.valueSquaredSum / weight - mean * mean);
                // KataGo's low-sample variance prior, in win-probability units.
                const double priorWeight = weight / (ess * ess * ess);
                const double totalWeight = weight + priorWeight;
                const double adjustedEss = totalWeight * totalWeight /
                    (edge.weightSquaredSum + priorWeight * priorWeight);
                analysis.hasValueUncertainty = true;
                analysis.valueUncertainty = std::sqrt(
                    (variance + 0.25 * priorWeight / totalWeight) / adjustedEss);
            }
        }
        // Simulations actually run, not the sum of root-edge visits: the first
        // simulation only expands the root and lands on no edge, so the edge sum
        // is one short.  A rating needs "how much search did this move get",
        // which is exactly the number of simulations.
        analysis.visits = static_cast<int>(visits_[root_]);
        analysis.nodes = static_cast<long long>(edges_.size());
        analysis.depth = 1;
        // The position's win rate is the value of the line the engine would play,
        // not an average over moves it rejects.
        if (exactMap) {
            if (rootProven) {
                analysis.winrate = provenValue_[root_];
                if (scoreExact_[root_]) {
                    analysis.hasScore = true;
                    analysis.averageScore = provenScore_[root_];
                } else if (topPoint->exact && topPoint->hasScore) {
                    // Only another solved move's exact margin may stand in for
                    // the provisional root score.  A sampled estimate here used
                    // to be printed as the margin of a "proven" position.
                    analysis.hasScore = true;
                    analysis.averageScore = topPoint->score;
                } else {
                    analysis.hasScore = false;
                    analysis.averageScore = 0.0;
                }
            } else {
                analysis.winrate = topPoint->winrate;
                analysis.hasScore = topPoint->hasScore;
                analysis.averageScore = topPoint->hasScore ? topPoint->score : 0.0;
            }
        } else {
            analysis.winrate = rootProven ? provenValue_[root_] : edgeValue(edges_[bestEdge]);
            if (rootProven) {
                // The margin is published only when it is a true minimax margin: the
                // whole tree when that is solved, otherwise the margin of the line the
                // engine would actually play.  A win proven without that margin has no
                // score -- a sampled network value is an estimate, not the solved value.
                analysis.hasScore = scoreExact_[root_] != 0 || edgeScoreExact(edges_[bestEdge]);
                if (!analysis.hasScore) {
                    analysis.averageScore = 0.0;
                } else if (scoreExact_[root_]) {
                    analysis.averageScore = provenScore_[root_];
                } else {
                    analysis.averageScore = edgeScore(edges_[bestEdge]);
                }
            } else if (scoreSearch()) {
                // The score search plays the best estimated margin, so publish that
                // line's margin rather than an average over moves it rejects.
                analysis.hasScore = edgeHasScore(edges_[bestEdge]);
                analysis.averageScore =
                    analysis.hasScore ? edgeScore(edges_[bestEdge]) : 0.0;
            } else {
                // A score is reported only when some visits carried a real one: an
                // exact terminal result or a trained score head.  Otherwise the third
                // row of the UI stays empty instead of showing a guess.
                double weighted = 0.0;
                double weight = 0.0;
                for (int i = 0; i < static_cast<int>(edgeCount_[root_]); ++i) {
                    const Edge& edge = edges_[firstEdge_[root_] + i];
                    if (!edgeHasScore(edge)) continue;
                    const double w = std::max(1.0, static_cast<double>(edge.visits));
                    weighted += edgeScore(edge) * w;
                    weight += w;
                }
                analysis.hasScore = weight > 0.0;
                analysis.averageScore = weight > 0.0 ? weighted / weight : 0.0;
            }
        }
        analysis.score = analysis.hasScore
                             ? static_cast<int>(std::lround(analysis.averageScore))
                             : 0;
        const bool bestIsProven =
            exactMap ? topPoint->exact
                     : (bestEdge >= 0 && edgeScoreExact(edges_[bestEdge]));
        analysis.pv = bestIsProven ? provenPvFor(position, analysis.best)
                                   : (exactMap ? pvFor(analysis.best) : pvFromRoot());
        // The positional overlays the front end asked for (if any): the network's
        // per-cell control of this same position, not of the line, and the map of
        // the move under its pointer so the board can paint what that move leads
        // to without asking a question of its own.
        attachOwnership(analysis, rootKey_);
        attachHovered(analysis, position, allowCostlyHover);

        if (exactMap) {
            // One recommendation per cell: the highest-ranked point on that cell.
            // Solved points are in the same order as the estimates, so they appear
            // where their win rate puts them instead of in a separate block.
            std::array<int, kCells> chosenPoint{};
            std::array<int, kCells> moveCounts{};
            std::array<int, kCells> provenCounts{};
            chosenPoint.fill(-1);
            for (int index : pointOrder) {
                const RootPoint& point = points[static_cast<std::size_t>(index)];
                const int cell = point.move.cell;
                if (cell < 0 || cell >= kCells) continue;
                ++moveCounts[static_cast<std::size_t>(cell)];
                if (point.exact) ++provenCounts[static_cast<std::size_t>(cell)];
                if (!point.hasData) continue;
                if (chosenPoint[static_cast<std::size_t>(cell)] < 0) {
                    chosenPoint[static_cast<std::size_t>(cell)] = index;
                }
            }
            for (int cell = 0; cell < kCells; ++cell) {
                const int index = chosenPoint[static_cast<std::size_t>(cell)];
                if (index < 0) continue;
                const RootPoint& point = points[static_cast<std::size_t>(index)];
                CellAnalysis cellInfo;
                cellInfo.cell = cell;
                cellInfo.move = Move(cell, point.move.number);
                cellInfo.proven = point.exact;
                cellInfo.pv = point.exact ? provenPvFor(position, cellInfo.move)
                                          : pvFor(point.move);
                cellInfo.hasData = true;
                cellInfo.visits = point.visits;
                cellInfo.winrate = point.winrate;
                cellInfo.averageScore = point.score;
                cellInfo.hasScore = point.hasScore;
                cellInfo.moveCount = moveCounts[static_cast<std::size_t>(cell)];
                cellInfo.provenCount = provenCounts[static_cast<std::size_t>(cell)];
                analysis.cells.push_back(cellInfo);
            }
        } else {
            // One recommendation for every empty cell, even if that particular
            // (cell, number) edge was not selected for search.  Unvisited cells
            // retain their prior and are marked hasData=false.
            //
            // A cell does not have to own the edge it reports.  Two moves related by a
            // symmetry of this position lead to the same game, so the search keeps one
            // of them; the other point has to read the representative's numbers or it
            // shows a one-visit leftover instead -- f1 holding the 628 visits and its
            // mirror i4 showing a 1-visit 3 is what that looked like.  The root can also
            // hold a *subset* of its moves (a node the parent's search expanded as an
            // interior node and `play` carried into the root position); then the
            // representative is the only edge of its class that exists at all, and the
            // image has to be derived from the position's symmetry, not from an edge.
            // `rootEdgeForCell` is that rule, and the hovered map reads it too.
            for (int cell = 0; cell < kCells; ++cell) {
                int chosenSymmetry = 0;
                const int chosen = rootEdgeForCell(cell, 0, &chosenSymmetry);
                if (chosen < 0) continue;
                const Edge& own = edges_[chosen];
                const Edge& edge = edges_[own.representative];
                CellAnalysis cellInfo;
                cellInfo.cell = cell;
                // By symmetry the equivalent move carries the same number at this
                // cell; the transforms preserve stone numbers.
                cellInfo.move = Move(cell, edge.move.number);
                // A cell the search never opened and the solver did not prove has
                // nothing to report: it used to ride along in the vector with
                // `hasData = false` and the serializer dropped it, which made the
                // protocol and the engine's own view of `cells` disagree.
                cellInfo.proven = edgeProven(edge);
                if (cellInfo.proven) {
                    cellInfo.pv = provenPvFor(position, cellInfo.move);
                }
                cellInfo.hasData = edge.visits > 0 || cellInfo.proven;
                if (!cellInfo.hasData) continue;
                // The line the engine expects after this move, starting with the move
                // itself.  A duplicate has no subtree of its own: the representative's
                // was searched on the mirrored position, so `transform` maps it back --
                // and an image reached through the position's symmetry adds its own
                // rotation on top of that.
                cellInfo.pv = squareName(cell) + ":" +
                              std::to_string(static_cast<int>(edge.move.number));
                if (edge.child >= 0 && !terminal_[edge.child]) {
                    const int line = own.transform == 0 || chosenSymmetry == 0
                                         ? own.transform + chosenSymmetry
                                         : composeSymmetry(own.transform, chosenSymmetry);
                    const std::string rest = pvFrom(edge.child, line);
                    if (!rest.empty()) cellInfo.pv += "," + rest;
                }
                cellInfo.visits = static_cast<int>(edge.visits);
                cellInfo.winrate = edgeValue(edge);
                cellInfo.averageScore = edgeScore(edge);
                cellInfo.hasScore = edgeHasScore(edge);
                // A solved move has an exact margin even when no visit carried a
                // score: the line ends in a terminal value.  Without this a move that
                // loses by 18 reported the sampled 0.0 -- the same number as a drawn
                // position -- because a scoreless network never fills scoreSum.
                if (cellInfo.proven && edge.child >= 0 && scoreExact_[edge.child] &&
                    provenValue_[edge.child] >= 0.0) {
                    cellInfo.averageScore = -provenScore_[edge.child];
                    cellInfo.hasScore = true;
                }
                analysis.cells.push_back(cellInfo);
            }
        }

        // Every cell the snapshot publishes carries its complete number list.  That
        // makes the Ctrl-hover card a lookup in the analysis the window already
        // holds: the engine's stream updates it, and pointing at a cell never has
        // to travel to the engine and back.
        for (CellAnalysis& cellInfo : analysis.cells) {
            cellInfo.numbers = numberDetails(position, cellInfo.cell);
        }

        // The candidate list is the same order as the panel: solved points by
        // exact win rate then margin, estimates by visits, and a solved point
        // inserted among the estimates by its win rate.
        std::vector<int> exactCells;
        std::vector<int> estimateCells;
        for (int i = 0; i < static_cast<int>(analysis.cells.size()); ++i) {
            (analysis.cells[static_cast<std::size_t>(i)].proven ? exactCells : estimateCells)
                .push_back(i);
        }
        std::stable_sort(exactCells.begin(), exactCells.end(), [&](int a, int b) {
            const CellAnalysis& lhs = analysis.cells[static_cast<std::size_t>(a)];
            const CellAnalysis& rhs = analysis.cells[static_cast<std::size_t>(b)];
            if (std::fabs(lhs.winrate - rhs.winrate) > 1e-9) return lhs.winrate > rhs.winrate;
            if (lhs.hasScore != rhs.hasScore) return lhs.hasScore;
            if (lhs.hasScore && std::fabs(lhs.averageScore - rhs.averageScore) > 1e-9) {
                return lhs.averageScore > rhs.averageScore;
            }
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            return lhs.move == analysis.best && rhs.move != analysis.best;
        });
        std::stable_sort(estimateCells.begin(), estimateCells.end(), [&](int a, int b) {
            const CellAnalysis& lhs = analysis.cells[static_cast<std::size_t>(a)];
            const CellAnalysis& rhs = analysis.cells[static_cast<std::size_t>(b)];
            if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
            if ((lhs.move == analysis.best) != (rhs.move == analysis.best)) {
                return lhs.move == analysis.best;
            }
            return lhs.winrate > rhs.winrate;
        });
        std::vector<int> cellOrder;
        cellOrder.reserve(analysis.cells.size());
        std::size_t exactAt = 0;
        std::size_t estimateAt = 0;
        while (exactAt < exactCells.size() || estimateAt < estimateCells.size()) {
            if (estimateAt >= estimateCells.size()) {
                cellOrder.push_back(exactCells[exactAt++]);
                continue;
            }
            if (exactAt >= exactCells.size()) {
                cellOrder.push_back(estimateCells[estimateAt++]);
                continue;
            }
            const double exactRate =
                analysis.cells[static_cast<std::size_t>(exactCells[exactAt])].winrate;
            const double estimateRate =
                analysis.cells[static_cast<std::size_t>(estimateCells[estimateAt])].winrate;
            if (exactRate + 1e-9 >= estimateRate) {
                cellOrder.push_back(exactCells[exactAt++]);
            } else {
                cellOrder.push_back(estimateCells[estimateAt++]);
            }
        }
        const int top = std::min<int>(8, static_cast<int>(cellOrder.size()));
        for (int i = 0; i < top; ++i) {
            const CellAnalysis& info = analysis.cells[static_cast<std::size_t>(cellOrder[i])];
            AnalysisCandidate candidate;
            candidate.move = info.move;
            candidate.visits = info.visits;
            candidate.winrate = info.winrate;
            candidate.averageScore = info.averageScore;
            candidate.score = static_cast<int>(std::lround(candidate.averageScore));
            analysis.candidates.push_back(candidate);
        }
        return analysis;
    }

    EngineOptions options_;
    bool useNn_ = false;
    bool useFasterNn_ = false;  // a GPU (or other) evaluator replaces the CPU forward
    std::string loadError_;
    mutable std::mt19937_64 rng_;
    PolicyValueNet nn_;
    // Per-cell ownership, published with an analysis only when a front end asked
    // for it (protocol: `set_ownership`).  `ownershipKey_` is the position the
    // cached map belongs to and `ownershipVisits_` the number of visits the tree
    // had when it was computed: the map is a search result, so a cache that
    // outlived new visits would be the old fixed answer again.
    // The protocol thread may flip the display switch while the search thread is
    // publishing, so it is atomic like hovered_ below.  The map and its cache key
    // stay search-thread state: report/snapshot only touch them after the worker
    // has been joined.
    std::atomic<bool> reportOwnership_{false};
    // The move under the front end's pointer, packed into one atomic: the protocol
    // thread writes it, the search thread reads it while it publishes, and nothing
    // waits for anything.
    static constexpr std::uint32_t kNoHover = 0xFFFFFFFFu;
    static std::uint32_t packHover(Move move) {
        if (!move.valid()) return kNoHover;
        return (static_cast<std::uint32_t>(move.cell) << 8) | move.number;
    }
    std::atomic<std::uint32_t> hovered_{kNoHover};
    mutable std::array<float, kCells> ownershipMap_{};
    mutable std::atomic<bool> ownershipValid_{false};
    mutable std::uint64_t ownershipKey_ = 0;
    mutable std::uint32_t ownershipVisits_ = 0;

    // SoA node arrays.
    std::vector<Move> nodeMove_;
    std::vector<std::int32_t> parent_;
    std::vector<std::int32_t> firstEdge_;
    std::vector<std::uint32_t> edgeCount_;
    std::vector<std::uint32_t> visits_;
    // The game is over here: the exact result is known from the rules alone.
    std::vector<std::uint8_t> terminal_;
    // All legal moves were expanded (nothing was pruned by width).  Only then
    // can "every reply loses for the opponent" be concluded -- a proof is only
    // valid over a complete move list.
    std::vector<std::uint8_t> complete_;
    // Proven ("solved") nodes.  provenValue_ is the exact game-theoretic result
    // for the side to move and provenScore_ the exact terminal score that the
    // best defence leads to; both are undefined (-1) until the node is proven.
    // A terminal leaf is proven by the rules, and a node is proven as soon as
    // one reply is a proven loss for the opponent, or every reply is proven.
    // Until 2026-11 a leaf value was all there was, which is exactly why the
    // engine could claim ~99% on a line whose refutation it had never searched.
    std::vector<double> provenValue_;
    std::vector<double> provenScore_;
    // Whether provenScore_ is the true minimax margin rather than the best one
    // seen so far.  A win proven through one reply is exact in value but its
    // margin can still improve when the other replies are solved, so the score is
    // only published once every reply that achieves the result is solved too.
    std::vector<std::uint8_t> scoreExact_;
    // Bitmask of the symmetries that map this node's position onto itself.
    std::vector<std::uint8_t> symmetry_;
    // The network's ownership map at each node, in that node's own frame: kCells
    // floats per node.  It comes with the node's evaluation (one convolution on a
    // trunk that was computed anyway), and `expectedOwnership` averages these down
    // the tree by visits -- a map that had to be recomputed per node is what made
    // the published one ignore the search.  A model without the 3-class head
    // leaves the flags at zero and pays only the empty vector.
    std::vector<float> nodeOwnership_;
    std::vector<std::uint8_t> nodeOwnershipValid_;
    std::vector<Edge> edges_;
    int root_ = 0;
    // Root width for the current search: the opening width at the start, then
    // grown by `widenRoot` to about one move per 16 visits spent, up to
    // `search.root_children`.  `rootWidthCap_` is what the root expansion hands to
    // `chooseChildren`; the widening moves that number itself.
    int rootWidthCap_ = 8;
    static constexpr int kRootOpeningWidth = 8;
    // A sanity bound on `search.root_children`: a typo must not turn the root into
    // a list of every legal move and spend the whole budget on the first pass.
    static constexpr int kMaxRootChildrenCeiling = 4096;
    std::uint64_t rootKey_ = 0;
    bool rootValid_ = false;
    bool rootNoiseApplied_ = false;
};

} // namespace

std::unique_ptr<Engine> makeMctsEngine(const EngineOptions& options, bool useNn) {
    return std::make_unique<MctsEngine>(options, useNn);
}

std::unique_ptr<Engine> makeMctsNnEngine(const EngineOptions& options) {
    // The root is sized from the visit budget inside search(), so there is no
    // separate NN width cap any more.
    return std::make_unique<MctsEngine>(options, true);
}

} // namespace shuyi
