#include "shuyi_nnue/search.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace shuyi::nnue {
namespace {

// One env-var override, used by the tuning sweeps without recompiling.
void readLimit(int& field, const char* name) {
    const char* text = std::getenv(name);
    if (!text || !*text) return;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end && *end == '\0') field = static_cast<int>(value);
}

inline int clampScore(int v) {
    if (v > kScoreLimit) return kScoreLimit;
    if (v < -kScoreLimit) return -kScoreLimit;
    return v;
}

// Insert `value` into the descending-sorted array of at most `capacity`
// entries.  Used for the cell shortlist: almost every cell is rejected by the
// very first comparison, which is the whole point.
inline void insertDescending(int* cells, float* scores, int& count, int capacity, int cell,
                             float score) {
    if (count == capacity && score <= scores[capacity - 1]) return;
    const int n = count < capacity ? count : capacity - 1;
    int i = n;
    while (i > 0 && scores[i - 1] < score) {
        scores[i] = scores[i - 1];
        cells[i] = cells[i - 1];
        --i;
    }
    scores[i] = score;
    cells[i] = cell;
    if (count < capacity) ++count;
}

}  // namespace

Searcher::Searcher() {
    frames_ = std::make_unique<PlyFrame[]>(kMaxPly);
    history_.assign(2 * kMaxMoves, 0);
    tt_.resize(64);
    for (int i = 0; i < kMaxPly; ++i) {
        frames_[i].killers[0] = kMoveNone;
        frames_[i].killers[1] = kMoveNone;
    }
}

Searcher::~Searcher() = default;

void Searcher::setNet(const Net* net) { net_ = net; }

void Searcher::setHashMb(std::size_t megabytes) {
    tt_.resize(megabytes);
    tt_.clear();
}

void Searcher::clear() {
    tt_.clear();
    std::fill(history_.begin(), history_.end(), 0);
}

void applyLimitOverrides(SearchLimits& limits) {
    readLimit(limits.cellsBase, "SHUYI_NNUE_CELLS_BASE");
    readLimit(limits.cellsPerDepth, "SHUYI_NNUE_CELLS_PER_DEPTH");
    readLimit(limits.cellsMax, "SHUYI_NNUE_CELLS_MAX");
    readLimit(limits.movesBase, "SHUYI_NNUE_MOVES_BASE");
    readLimit(limits.movesPerDepth, "SHUYI_NNUE_MOVES_PER_DEPTH");
    readLimit(limits.movesMax, "SHUYI_NNUE_MOVES_MAX");
    readLimit(limits.rootCells, "SHUYI_NNUE_ROOT_CELLS");
    readLimit(limits.rootMoveLimit, "SHUYI_NNUE_ROOT_MOVES");
    readLimit(limits.exactPlies, "SHUYI_NNUE_EXACT_PLIES");
}

int Searcher::cellWidth(int depth, bool pvNode) const {
    int width = limits_.cellsBase + limits_.cellsPerDepth * (depth - 1);
    if (width > limits_.cellsMax) width = limits_.cellsMax;
    if (pvNode) width = width * 3 / 2;
    if (width > kCells) width = kCells;
    if (width < 2) width = 2;
    return width;
}

void Searcher::checkLimits() {
    if (stopped_) return;
    if (stopRequested_.load(std::memory_order_relaxed)) {
        stopped_ = true;
        return;
    }
    if (nodeLimit_ != 0 && nodes_ >= nodeLimit_) {
        stopped_ = true;
        return;
    }
    if (timeLimitMs_ > 0) {
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count();
        if (elapsed >= timeLimitMs_) stopped_ = true;
    }
}

// One network pass per internal node: it fills the value head, the policy
// context and the 81 cell logits at once, and the frame caches all of it.
// The leaf utility.  With objective 0 the search maximises the score head's
// expected total, in half-points.  With objective 1 it maximises the win head's
// probability, scaled to the same half-point range so that every pruning
// constant keeps its meaning; a terminal win then equals +kScoreLimit, which is
// at least any reachable probability.
int Searcher::utility(float score, float win) const {
    if (objective_ == 0) return clampScore(static_cast<int>(std::lround(score * 2.0f)));
    return clampScore(static_cast<int>(std::lround((2.0f * win - 1.0f) * kScoreLimit)));
}

int Searcher::terminalValue(const Board& board) const {
    const int total2 = board.terminalScore2(a2_);
    if (objective_ == 0) return clampScore(total2);
    if (total2 > 0) return kScoreLimit;
    if (total2 < 0) return -kScoreLimit;
    return 0;
}

int Searcher::ensureEval(Board& board, int ply) {
    PlyFrame& frame = frames_[ply];
    if (frame.hasEval) return frame.staticEval;
    buildGlobals(board, a2_, globals_);
    net_->prepare(features_, globals_, frame.node);
    frame.staticEval = utility(frame.node.score, frame.node.win);
    frame.hasEval = true;
    return frame.staticEval;
}

int Searcher::evaluateLeaf(Board& board) {
    buildGlobals(board, a2_, globals_);
    NetOut out;
    net_->valueOnly(features_, globals_, out);
    return utility(out.score, out.win);
}

void Searcher::updateKillers(PlyFrame& frame, std::uint16_t move) {
    if (frame.killers[0] == move) return;
    frame.killers[1] = frame.killers[0];
    frame.killers[0] = move;
}

void Searcher::recordHistory(int side, std::uint16_t move, int depth) {
    if (move >= kMaxMoves) return;
    std::int32_t& h = history_[side * kMaxMoves + move];
    h += depth * depth;
    if (h > (1 << 20)) {
        for (std::int32_t& v : history_) v >>= 1;
    }
}

// Build the ordered move list for one node.
//
// Order: TT move, the two killers, then a round-robin over the shortlisted
// cells (each cell's numbers sorted by the number policy).  The round-robin is
// what keeps breadth: emitted cell by cell, a width of 24 moves would only ever
// see the best three cells.
int Searcher::buildMoves(Board& board, int ply, int cellWidth, std::uint16_t ttMove) {
    PlyFrame& frame = frames_[ply];
    const int side = board.side();
    const int maxAvail = board.maxAvail(side);
    const bool blocks = rulesetBlocks(board.ruleset());

    ensureEval(board, ply);
    const float* cellLogit = frame.node.cell;

    // 1. Shortlist cells by the cell policy, but only cells that have a legal
    //    number (reach below the largest number still in hand).
    int cellScoresDummy[kCellSlots];
    float cellScores[kCellSlots];
    int cellCount = 0;
    const int capacity = (cellWidth <= 0) ? kCells : std::min(cellWidth, kCells);
    for (int c = 0; c < kCells; ++c) {
        if (board.stoneAt(c) != 0) continue;
        const int lo = blocks ? board.blockReach(side, c) + 1 : 1;
        if (lo > maxAvail) continue;
        insertDescending(cellScoresDummy, cellScores, cellCount, capacity, c, cellLogit[c]);
    }
    auto* cells = cellScoresDummy;
    // The TT move and the killers always get a slot, even outside the shortlist.
    auto ensureCell = [&](std::uint16_t move) {
        if (move >= kMaxMoves) return;
        const int c = moveCell(move);
        if (board.stoneAt(c) != 0) return;
        for (int i = 0; i < cellCount; ++i)
            if (cells[i] == c) return;
        if (cellCount < kCellSlots) {
            cells[cellCount] = c;
            cellScores[cellCount] = -1e9f;
            ++cellCount;
        }
    };
    ensureCell(ttMove);
    ensureCell(frame.killers[0]);
    ensureCell(frame.killers[1]);

    // 2. Numbers per cell, ordered by the number policy.
    int maxRank = 0;
    for (int i = 0; i < cellCount; ++i) {
        const int c = cells[i];
        float logits[9];
        net_->numberLogits(features_, frame.node, c, logits);
        const int lo = blocks ? board.blockReach(side, c) + 1 : 1;
        int order[9];
        float orderScore[9];
        int n = 0;
        for (int number = lo; number <= 9; ++number) {
            if (board.remaining(side, number) == 0) continue;
            const float score = logits[number - 1];
            int pos = n;
            while (pos > 0 && orderScore[pos - 1] < score) {
                orderScore[pos] = orderScore[pos - 1];
                order[pos] = order[pos - 1];
                --pos;
            }
            orderScore[pos] = score;
            order[pos] = number;
            ++n;
        }
        frame.numCount[i] = static_cast<std::uint8_t>(n);
        for (int k = 0; k < n; ++k) {
            frame.numOrder[i][k] = static_cast<std::uint8_t>(order[k]);
            frame.numScore[i][k] = orderScore[k];
        }
        if (n > maxRank) maxRank = n;
    }

    // 3. Emit: TT move, killers, then rank-major round-robin.
    int count = 0;
    auto push = [&](std::uint16_t move, float score) {
        if (count >= kMaxMoves + 2) return;
        frame.moves[count] = move;
        frame.score[count] = score;
        ++count;
    };
    if (ttMove != kMoveNone && board.isLegal(ttMove)) push(ttMove, 1e9f);
    for (int k = 0; k < 2; ++k) {
        const std::uint16_t move = frame.killers[k];
        if (move == kMoveNone || move == ttMove) continue;
        if (!board.isLegal(move)) continue;
        push(move, 1e8f - static_cast<float>(k) * 1e6f);
    }
    for (int rank = 0; rank < maxRank; ++rank) {
        for (int i = 0; i < cellCount; ++i) {
            if (rank >= frame.numCount[i]) continue;
            const std::uint16_t move = makeMove(cells[i], frame.numOrder[i][rank]);
            bool duplicate = false;
            for (int k = 0; k < count && k < 3; ++k)
                if (frame.moves[k] == move) duplicate = true;
            if (duplicate) continue;
            push(move, frame.numScore[i][rank] + history_[side * kMaxMoves + move] * 1e-4f);
        }
    }
    frame.count = count;
    return count;
}

int Searcher::negamax(Board& board, int depth, int alpha, int beta, int ply, bool pvNode) {
    // Check the clock often enough that a slow evaluation cannot overshoot the
    // move budget by more than a few tens of milliseconds.
    if ((++nodes_ & 511) == 0) checkLimits();
    if (stopped_) return 0;

    if (board.gameOver()) return terminalValue(board);
    if (ply >= kMaxPly - 2) depth = 0;

    PlyFrame& frame = frames_[ply];
    frame.hasEval = false;

    if (depth <= 0) return evaluateLeaf(board);

    const bool exactZone =
        !limits_.pruning || (kTotalMoves - board.stones() <= limits_.exactPlies);
    const bool usePruning = limits_.pruning && !exactZone;

    const TTProbe probe = tt_.probe(board.key());
    const std::uint16_t ttMove = probe.hasMove ? probe.move : kMoveNone;
    int staticEval = 0;
    bool haveStatic = false;

    if (probe.hit && !pvNode && probe.depth >= depth) {
        if (probe.bound == kTtExact) return probe.score;
        if (probe.bound == kTtLower && probe.score >= beta) return probe.score;
        if (probe.bound == kTtUpper && probe.score <= alpha) return probe.score;
    }
    if (probe.hasEval) {
        staticEval = probe.eval;
        haveStatic = true;
    }

    if (usePruning && !pvNode) {
        if (!haveStatic) {
            staticEval = ensureEval(board, ply);
            haveStatic = true;
        }
        // Reverse futility: even the opponent's best reply will not come back
        // below beta.  The margin grows with depth (one more swing per ply).
        if (depth <= 4 && staticEval - 30 * depth >= beta) {
            tt_.store(board.key(), kMoveNone, staticEval, staticEval, depth, kTtLower, true);
            return staticEval;
        }
        if (depth <= 1 && staticEval + 120 <= alpha) {
            tt_.store(board.key(), kMoveNone, staticEval, staticEval, depth, kTtUpper, true);
            return staticEval;
        }
    }

    if (board.mustPass()) {
        board.pass();
        const int value = -negamax(board, depth - 1, -beta, -alpha, ply + 1, pvNode);
        board.undo();
        if (!stopped_) {
            const int bound = value >= beta ? kTtLower : (value > alpha ? kTtExact : kTtUpper);
            tt_.store(board.key(), kMovePass, value, haveStatic ? staticEval : value, depth, bound,
                      haveStatic);
        }
        return value;
    }

    const int width = exactZone ? 0 : cellWidth(depth, pvNode);
    const int count = buildMoves(board, ply, width, ttMove);
    if (count == 0) return terminalValue(board);

    const int alphaOrig = alpha;
    int best = -kScoreInf;
    std::uint16_t bestMove = kMoveNone;
    int moveLimit = count;
    if (usePruning) {
        int limit = limits_.movesBase + limits_.movesPerDepth * (depth - 1 > 0 ? depth - 1 : 0);
        if (pvNode) limit = limit * 3 / 2;
        if (limit > limits_.movesMax) limit = limits_.movesMax;
        moveLimit = std::min(count, limit);
    }

    for (int i = 0; i < moveLimit; ++i) {
        const std::uint16_t move = frame.moves[i];
        if (move == kMoveNone) continue;

        // Futility: moves are ordered best-first, so once the static score is far
        // enough below alpha the rest will not rescue the node.
        if (usePruning && i > 0 && haveStatic && depth <= 2 &&
            staticEval + 60 + 40 * depth <= alpha) {
            break;
        }

        int reduction = 0;
        if (usePruning && depth >= 3 && i >= 3) {
            reduction = 1;
            if (i >= 8) ++reduction;
            if (i >= 16) ++reduction;
            if (i >= 32) ++reduction;
            if (depth >= 8) ++reduction;
            if (pvNode) --reduction;
            if (reduction < 0) reduction = 0;
            const int cap = depth - 2 > 0 ? depth - 2 : 0;
            if (reduction > cap) reduction = cap;
        }

        board.play(move);
        const int cell = moveCell(move);
        features_.refresh(board, cell);
        net_->pushTrunk(features_);

        int value;
        if (i == 0) {
            value = -negamax(board, depth - 1, -beta, -alpha, ply + 1, pvNode);
        } else {
            value = -negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, false);
            if (value > alpha && reduction > 0)
                value = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, false);
            if (value > alpha && value < beta)
                value = -negamax(board, depth - 1, -beta, -alpha, ply + 1, pvNode);
        }

        board.undo();
        features_.refresh(board, cell);
        net_->popTrunk(features_);
        if (stopped_) return 0;

        if (value > best) {
            best = value;
            bestMove = move;
            if (value > alpha) {
                alpha = value;
                if (pvNode) {
                    pvTable_[ply][0] = move;
                    const int childLength = std::min(pvLength_[ply + 1], kMaxPly - ply - 1);
                    for (int k = 0; k < childLength; ++k)
                        pvTable_[ply][k + 1] = pvTable_[ply + 1][k];
                    pvLength_[ply] = childLength + 1;
                }
            }
            if (alpha >= beta) {
                if (i > 0) {
                    updateKillers(frame, move);
                    recordHistory(board.side(), move, depth);
                }
                break;
            }
        }
    }

    if (!stopped_) {
        const int bound = best >= beta ? kTtLower : (best > alphaOrig ? kTtExact : kTtUpper);
        tt_.store(board.key(), bestMove, best, haveStatic ? staticEval : best, depth, bound,
                  haveStatic);
    }
    return best;
}

int Searcher::evaluatePosition(Board& board) {
    features_.reset(board, net_->codebook());
    return evaluateLeaf(board);
}

SearchResult Searcher::search(Board& board, const SearchLimits& limits) {
    SearchResult result;
    if (net_ == nullptr) return result;
    limits_ = limits;
    objective_ = limits.objective;
    result.objective = objective_;
    a2_ = static_cast<int>(std::llround(limits.aValue * 2.0));
    nodes_ = 0;
    stopped_ = false;
    stopRequested_.store(false, std::memory_order_relaxed);
    start_ = Clock::now();
    timeLimitMs_ = limits.maxTimeMs;
    nodeLimit_ = limits.maxNodes;
    tt_.newSearch();

    features_.reset(board, net_->codebook());
    net_->resetTrunkState();
    for (int i = 0; i < kMaxPly; ++i) {
        frames_[i].hasEval = false;
        frames_[i].killers[0] = kMoveNone;
        frames_[i].killers[1] = kMoveNone;
    }

    std::uint16_t moves[kMaxMoves + 2];
    const int count = board.searchMoves(moves);
    if (count == 0) {
        result.score2 = board.gameOver() ? terminalValue(board) : 0;
        return result;
    }

    // Root ordering by the policy, plus the root cell shortlist.  Moves outside
    // the shortlist are not searched at all: at 729 moves a full-width root would
    // starve every candidate at short budgets, which is the same reason the
    // interior is width-limited.
    {
        float cellLogit[kCells];
        buildGlobals(board, a2_, globals_);
        NodeEval root;
        net_->prepare(features_, globals_, root);
        result.rootScore = root.score;
        result.rootWin = root.win;
        std::memcpy(cellLogit, root.cell, sizeof(cellLogit));
        int rootCells = limits.rootCells <= 0 ? kCells : std::min(limits.rootCells, kCells);
        // Keep the `rootCells` best cells (only cells that have a legal move).
        int bestCells[kCells];
        float bestScores[kCells];
        int bestCount = 0;
        for (int c = 0; c < kCells; ++c) {
            if (board.stoneAt(c) != 0) continue;
            insertDescending(bestCells, bestScores, bestCount, rootCells, c, cellLogit[c]);
        }
        std::vector<std::uint8_t> keep(kCells, 0);
        for (int i = 0; i < bestCount; ++i) keep[bestCells[i]] = 1;

        std::vector<std::pair<float, std::uint16_t>> scored;
        scored.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const std::uint16_t move = moves[i];
            if (move == kMovePass) {
                scored.emplace_back(-1e6f, move);
                continue;
            }
            const int cell = moveCell(move);
            if (!keep[cell]) continue;
            float logits[9];
            net_->numberLogits(features_, root, cell, logits);
            scored.emplace_back(logits[moveNumber(move) - 1] + cellLogit[cell], move);
        }
        if (scored.empty()) {
            for (int i = 0; i < count; ++i) scored.emplace_back(0.0f, moves[i]);
        }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        rootMoves_.clear();
        for (const auto& entry : scored) rootMoves_.push_back(entry.second);
        if (limits_.rootMoveLimit > 0 &&
            rootMoves_.size() > static_cast<std::size_t>(limits_.rootMoveLimit))
            rootMoves_.resize(static_cast<std::size_t>(limits_.rootMoveLimit));
    }
    const int rootCount = static_cast<int>(rootMoves_.size());
    rootScores_.assign(rootCount, -kScoreInf);

    for (int depth = 1; depth <= limits.maxDepth; ++depth) {
        int alpha = -kScoreInf;
        const int beta = kScoreInf;
        int bestScore = -kScoreInf;
        std::uint16_t bestMove = kMoveNone;
        bool completed = true;
        std::fill(rootScores_.begin(), rootScores_.end(), -kScoreInf);
        rootNodes_.assign(static_cast<std::size_t>(rootCount), 0);

        for (int i = 0; i < rootCount; ++i) {
            const std::uint16_t move = rootMoves_[i];
            const std::int64_t nodesBefore = nodes_;
            board.play(move);
            if (move != kMovePass) {
                features_.refresh(board, moveCell(move));
                net_->pushTrunk(features_);
            }
            int value;
            if (i == 0) {
                value = -negamax(board, depth - 1, -beta, -alpha, 1, true);
            } else {
                value = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, false);
                if (value > alpha) value = -negamax(board, depth - 1, -beta, -alpha, 1, true);
            }
            board.undo();
            if (move != kMovePass) {
                features_.refresh(board, moveCell(move));
                net_->popTrunk(features_);
            }
            if (stopped_) {
                completed = false;
                break;
            }
            rootScores_[i] = value;
            rootNodes_[static_cast<std::size_t>(i)] = nodes_ - nodesBefore;
            if (value > bestScore) {
                bestScore = value;
                bestMove = move;
            }
            if (value > alpha) alpha = value;
        }
        if (!completed) {
            result.aborted = true;
            break;
        }
        result.depth = depth;
        result.best = bestMove;
        result.score2 = bestScore;

        struct Ordered {
            int score;
            std::int64_t nodes;
            std::uint16_t move;
        };
        std::vector<Ordered> ordered;
        ordered.reserve(static_cast<std::size_t>(rootCount));
        for (int i = 0; i < rootCount; ++i)
            ordered.push_back(Ordered{rootScores_[i], rootNodes_[static_cast<std::size_t>(i)],
                                      rootMoves_[i]});
        std::stable_sort(ordered.begin(), ordered.end(),
                         [](const Ordered& a, const Ordered& b) { return a.score > b.score; });
        result.moves.clear();
        for (int i = 0; i < rootCount; ++i) {
            rootMoves_[i] = ordered[i].move;
            RootMoveInfo info;
            info.move = ordered[i].move;
            info.score2 = ordered[i].score;
            info.nodes = ordered[i].nodes;
            result.moves.push_back(info);
        }

        if (depth >= limits.maxDepth) break;
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count();
        if (timeLimitMs_ > 0 && elapsed * 10 >= timeLimitMs_ * 9) break;
        if (nodeLimit_ != 0 && nodes_ > nodeLimit_ / 2) break;
    }

    result.nodes = nodes_;
    result.elapsedMs = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count());

    if (result.best != kMoveNone) {
        const std::uint16_t rootBest = result.best;
        result.pv.push_back(rootBest);
        Board walk = board;
        std::uint16_t cursor = rootBest;
        for (int guard = 0; guard < 24; ++guard) {
            walk.play(cursor);
            const TTProbe probe = tt_.probe(walk.key());
            if (!probe.hasMove || !walk.isLegal(probe.move)) break;
            cursor = probe.move;
            result.pv.push_back(cursor);
            if (walk.gameOver()) break;
        }
    }
    return result;
}

}  // namespace shuyi::nnue
