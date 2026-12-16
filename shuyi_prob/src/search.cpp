#include "shuyi_prob/search.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace shuyi::prob {
namespace {

constexpr double kInfinity = 1e9;

inline bool scoreGreater(const Searcher::ScoredMove& a, const Searcher::ScoredMove& b) {
    return a.score > b.score;
}

inline bool usesV4Ordering(const SearchLimits& limits) {
    return limits.eval.mode == EvalMode::Probability && limits.eval.gamma != 0.0;
}

std::uint64_t mixKey(std::uint64_t hash, std::uint64_t value) {
    hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 6) + (hash >> 2);
    return hash;
}

std::uint64_t mixDouble(std::uint64_t hash, double value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "double must be 64 bits");
    std::memcpy(&bits, &value, sizeof(bits));
    return mixKey(hash, bits);
}

// Every parameter that can change a searched value must be here: a cache hit
// from a different evaluation or width would silently mix two engines.
std::uint64_t computeConfigKey(const SearchLimits& limits) {
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.eval.mode));
    hash = mixDouble(hash, limits.eval.q);
    hash = mixDouble(hash, limits.eval.lambda);
    hash = mixDouble(hash, limits.eval.aValue);
    hash = mixDouble(hash, limits.eval.gamma);
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.eval.synergyEarlyOnly));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.eval.corrections.withoutReplacement));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.eval.corrections.lockCells));
    hash = mixDouble(hash, limits.eval.corrections.lockWeight);
    hash = mixDouble(hash, limits.eval.corrections.lockTaperPower);
    hash = mixDouble(hash, limits.eval.corrections.centerKappa);
    hash = mixDouble(hash, limits.eval.corrections.edgeBeta);
    hash = mixDouble(hash, limits.eval.corrections.crossEta);
    hash = mixDouble(hash, limits.eval.corrections.edgePenalty);
    hash = mixDouble(hash, limits.eval.corrections.overlapPenalty1);
    hash = mixDouble(hash, limits.eval.corrections.overlapPenalty2);
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.topK));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.order));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.fullWidthPieces));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.fullWidthDepthOne));
    hash = mixKey(hash, static_cast<std::uint64_t>(limits.synergyOrderPlies));
    return hash;
}

}  // namespace

const char* orderModeName(OrderMode mode) {
    return mode == OrderMode::ChildEval ? "child-eval" : "static";
}

bool parseOrderMode(std::string_view text, OrderMode& out) {
    if (text == "static" || text == "s") {
        out = OrderMode::Static;
        return true;
    }
    if (text == "childeval" || text == "child-eval" || text == "eval" || text == "e") {
        out = OrderMode::ChildEval;
        return true;
    }
    return false;
}

Searcher::Searcher() { frames_ = std::make_unique<Frame[]>(nnue::kMaxPly + 2); }
Searcher::~Searcher() = default;

void Searcher::clear() {
    ttClear();
    generation_ = 1;
}

void Searcher::ttResize(std::size_t bytes) {
    std::size_t entries = bytes / sizeof(TTEntry);
    if (entries < 1024) entries = 1024;
    std::size_t power = 1;
    while (power * 2 <= entries) power *= 2;
    tt_.assign(power, TTEntry{});
    ttMask_ = power - 1;
}

void Searcher::ttClear() {
    std::fill(tt_.begin(), tt_.end(), TTEntry{});
}

const Searcher::TTEntry* Searcher::ttProbe(std::uint64_t key) const {
    if (tt_.empty()) return nullptr;
    const TTEntry& entry = tt_[key & ttMask_];
    if (entry.key != key || entry.generation != generation_) return nullptr;
    return &entry;
}

void Searcher::ttStore(std::uint64_t key, double value, int depth, int flag, std::uint16_t move) {
    if (tt_.empty()) return;
    TTEntry& entry = tt_[key & ttMask_];
    if (entry.key == key && entry.generation == generation_ && entry.depth > depth) return;
    entry.key = key;
    entry.value = static_cast<std::int32_t>(std::lround(value * 1000.0));
    entry.depth = static_cast<std::int16_t>(depth);
    entry.flag = static_cast<std::uint8_t>(flag);
    entry.move = move;
    entry.generation = generation_;
    ++stats_.ttStores;
}

double Searcher::terminalValue() const {
    const double total = static_cast<double>(state_.board().rawScore()) + limits_.eval.aValue;
    return state_.side() == 0 ? total : -total;
}

int Searcher::remainingPieces() const {
    return nnue::kTotalMoves - state_.board().stones();
}

void Searcher::checkClock() {
    if (stopRequested_.load(std::memory_order_relaxed)) stopped_ = true;
    if (hasDeadline_ && Clock::now() >= deadline_) stopped_ = true;
}

// A front end that streams gets the last completed iteration, not a half-built
// one: its best move and PV are a finished depth's answer while `nodes` keeps
// growing.  Throttled here rather than in every caller, and skipped entirely
// when nobody is listening, so a search without a callback is unchanged.
void Searcher::emitProgress(bool force) {
    if (!progressCallback_) return;
    const Clock::time_point now = Clock::now();
    if (!force && now - lastProgress_ < std::chrono::milliseconds(100)) return;
    progress_.stats = stats_;
    progress_.elapsedMs = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count());
    progressCallback_(progress_);
    lastProgress_ = now;
}

void Searcher::computeOrbitMin(int* orbitMin) const {
    const std::uint8_t mask = state_.symmetryMask();
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        int best = cell;
        for (int symmetry = 1; symmetry < 8; ++symmetry) {
            if ((mask & (1u << symmetry)) == 0) continue;
            const int mapped = kSymmetryCell[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)];
            if (mapped < best) best = mapped;
        }
        orbitMin[cell] = best;
    }
}

void Searcher::orderMoves(ScoredMove* moves, int count, std::uint16_t ttMove,
                          std::uint16_t preferred, bool useChildEval) {
    const double hand = handWeight(limits_.eval);
    for (int i = 0; i < count; ++i) {
        const std::uint16_t move = moves[i].move;
        double score = 0.0;
        if (ttMove != nnue::kMoveNone && move == ttMove) {
            score = 1e9;
        } else if (preferred != nnue::kMoveNone && move == preferred) {
            score = 1e8;
        } else if (useChildEval) {
            if (evalLimit_ > 0 && stats_.evals >= evalLimit_) {
                score = -kInfinity;
            } else if (state_.play(move)) {
                if (state_.board().gameOver()) {
                    score = -terminalValue();
                } else {
                    ++stats_.evals;
                    score = -state_.evaluate(limits_.eval);
                }
                state_.undo();
            } else {
                score = -kInfinity;
            }
        } else {
            score = state_.fastOrderScore(move, hand);
        }
        moves[i].score = score;
    }
}

double Searcher::negamax(int depth, double alpha, double beta, int ply) {
    ++stats_.nodes;
    if (nodeLimit_ > 0 && stats_.nodes > nodeLimit_) {
        stopped_ = true;
        return 0.0;
    }
    if ((stats_.nodes & 31) == 0) checkClock();
    if (stopped_) return 0.0;
    if (progressCallback_ && (stats_.nodes & 8191) == 0) emitProgress(false);

    if (ply < nnue::kMaxPly + 2) pvLength_[ply] = ply;
    const nnue::Board& board = state_.board();
    if (board.gameOver()) return terminalValue();
    if (depth <= 0) {
        if (evalLimit_ > 0 && stats_.evals >= evalLimit_) {
            stopped_ = true;
            return 0.0;
        }
        ++stats_.evals;
        return state_.evaluate(limits_.eval);
    }

    const std::uint64_t key = board.key() ^ configKey_;
    const TTEntry* entry = limits_.useTT ? ttProbe(key) : nullptr;
    std::uint16_t ttMove = nnue::kMoveNone;
    if (entry) {
        ttMove = entry->move;
        if (entry->depth >= depth) {
            ++stats_.ttHits;
            const double value = static_cast<double>(entry->value) * 0.001;
            if (entry->flag == 0) return value;
            if (entry->flag == 1 && value >= beta) return value;
            if (entry->flag == 2 && value <= alpha) return value;
        }
    }
    const double alphaOriginal = alpha;
    const double betaOriginal = beta;

    Frame& frame = frames_[ply];
    int count = board.searchMoves(frame.moves);
    if (count == 0) return terminalValue();

    const bool useSymmetry = limits_.useSymmetry && state_.symmetryMask() != 1;
    if (useSymmetry) computeOrbitMin(frame.orbitMin);
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        const std::uint16_t move = frame.moves[i];
        if (useSymmetry && move != nnue::kMovePass) {
            const int cell = nnue::moveCell(move);
            if (frame.orbitMin[cell] != cell) {
                ++stats_.symmetrySkips;
                continue;
            }
        }
        frame.scored[kept].move = move;
        ++kept;
    }
    if (kept == 0) return terminalValue();

    const bool fullWidth = limits_.topK <= 0 ||
                           remainingPieces() <= limits_.fullWidthPieces ||
                           (depth == 1 && limits_.fullWidthDepthOne);
    const int keep = fullWidth ? kept : std::min(kept, limits_.topK);
    const bool v4Order = usesV4Ordering(limits_) && ply < limits_.synergyOrderPlies;

    double best = -kInfinity;
    std::uint16_t bestMove = nnue::kMoveNone;
    const auto consider = [&](std::uint16_t move, double value) {
        if (value > best) {
            best = value;
            bestMove = move;
            if (ply < nnue::kMaxPly + 2) {
                pvTable_[ply][ply] = move;
                for (int j = ply + 1; j < pvLength_[ply + 1]; ++j) pvTable_[ply][j] = pvTable_[ply + 1][j];
                pvLength_[ply] = pvLength_[ply + 1];
            }
            if (value > alpha) alpha = value;
        }
    };

    // A transposition-table move is always tried first.  If it is good enough
    // to cut off, the remaining moves never need to be scored: this is the
    // same search order as before, without paying for child evaluations that
    // the cutoff discards.
    bool triedTtMove = false;
    if (ttMove != nnue::kMoveNone) {
        bool present = false;
        for (int i = 0; i < kept; ++i) {
            if (frame.scored[i].move == ttMove) {
                present = true;
                break;
            }
        }
        if (present && state_.play(ttMove)) {
            ++stats_.ttMoveTries;
            const double value = -negamax(depth - 1, -beta, -alpha, ply + 1);
            state_.undo();
            if (stopped_) return 0.0;
            consider(ttMove, value);
            triedTtMove = true;
            if (alpha >= beta) {
                ++stats_.cutoffs;
                ++stats_.ttMoveCutoffs;
                if (limits_.useTT) {
                    int flag = 0;
                    if (best <= alphaOriginal) flag = 2;
                    else if (best >= betaOriginal) flag = 1;
                    ttStore(key, best, depth, flag, bestMove);
                }
                return best;
            }
        }
    }

    if (!(triedTtMove && keep <= 1)) {
        orderMoves(frame.scored, kept, ttMove, nnue::kMoveNone,
                   limits_.order == OrderMode::ChildEval || v4Order);
        std::partial_sort(frame.scored, frame.scored + keep, frame.scored + kept, scoreGreater);
        for (int i = 0; i < keep; ++i) {
            const std::uint16_t move = frame.scored[i].move;
            if (triedTtMove && move == ttMove) continue;
            if (!state_.play(move)) continue;
            const double value = -negamax(depth - 1, -beta, -alpha, ply + 1);
            state_.undo();
            if (stopped_) return 0.0;
            consider(move, value);
            if (alpha >= beta) {
                ++stats_.cutoffs;
                break;
            }
        }
    }
    if (bestMove == nnue::kMoveNone) return terminalValue();

    if (limits_.useTT) {
        int flag = 0;  // exact
        if (best <= alphaOriginal) flag = 2;
        else if (best >= betaOriginal) flag = 1;
        ttStore(key, best, depth, flag, bestMove);
    }
    return best;
}

SearchResult Searcher::search(const State& root, const SearchLimits& limits) {
    SearchResult result;
    stats_ = SearchStats{};
    limits_ = limits;
    state_ = root;
    stopped_ = false;
    stopRequested_.store(false, std::memory_order_relaxed);
    previousBest_ = nnue::kMoveNone;
    start_ = Clock::now();
    hasDeadline_ = limits_.timeLimitMs > 0;
    deadline_ = start_ + std::chrono::milliseconds(limits_.timeLimitMs);
    nodeLimit_ = limits_.maxNodes;
    evalLimit_ = limits_.maxEvals;
    progress_ = SearchResult{};
    lastProgress_ = start_;
    configKey_ = computeConfigKey(limits_);
    ++generation_;
    if (generation_ == 0) {
        ttClear();
        generation_ = 1;
    }
    if (limits_.useTT && tt_.empty()) ttResize(limits_.ttMegabytes * 1024 * 1024);

    if (state_.board().gameOver()) {
        result.score = terminalValue();
        result.elapsedMs = 0;
        result.stats = stats_;
        return result;
    }

    // Exact play when the end is close enough.  The solver is full width and
    // uses the monotonicity bounds; it returns "not solved" rather than a wrong
    // answer when its budget runs out.
    if (limits_.exactPieces > 0 && remainingPieces() <= limits_.exactPieces) {
        ExactLimits exact;
        exact.maxPieces = limits_.exactPieces;
        exact.maxNodes = limits_.exactNodeBudget;
        exact.maxTimeMs = hasDeadline_ ? std::max(1, limits_.timeLimitMs / 2) : 0;
        const ExactResult solved = solveExact(state_, limits_.eval, exact);
        stats_.exactNodes = solved.nodes;
        stats_.exactSolved = solved.solved;
        if (solved.solved) {
            result.exact = true;
            result.best = solved.best;
            result.score = solved.score;
            result.depth = solved.terminal ? 0 : remainingPieces();
            result.elapsedMs = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count());
            result.stats = stats_;
            for (const ExactMove& move : solved.moves)
                result.moves.push_back(RootMoveInfo{move.move, move.score, 0});
            return result;
        }
    }

    Frame& frame = frames_[0];
    int count = state_.board().searchMoves(frame.moves);
    if (count == 0) {
        result.score = terminalValue();
        result.stats = stats_;
        return result;
    }
    const bool useSymmetry = limits_.useSymmetry && state_.symmetryMask() != 1;
    if (useSymmetry) computeOrbitMin(frame.orbitMin);
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        const std::uint16_t move = frame.moves[i];
        if (useSymmetry && move != nnue::kMovePass) {
            const int cell = nnue::moveCell(move);
            if (frame.orbitMin[cell] != cell) {
                ++stats_.symmetrySkips;
                continue;
            }
        }
        frame.scored[kept].move = move;
        ++kept;
    }
    if (kept == 0) {
        result.score = terminalValue();
        result.stats = stats_;
        return result;
    }

    const bool fullWidth = limits_.topK <= 0 || remainingPieces() <= limits_.fullWidthPieces;
    const int keep = fullWidth ? kept : std::min(kept, limits_.topK);
    // The root always uses the full V4 value, even when the deeper ordering
    // is the cheap one: a skeleton move must not be cut by a V0-only top-K.
    const bool v4RootOrder = usesV4Ordering(limits_);
    orderMoves(frame.scored, kept, nnue::kMoveNone, nnue::kMoveNone,
               limits_.order == OrderMode::ChildEval || v4RootOrder);
    std::partial_sort(frame.scored, frame.scored + keep, frame.scored + kept, scoreGreater);
    // A legal move is available even if the clock expires during depth 1.
    result.best = frame.scored[0].move;
    progress_.best = result.best;

    std::uint16_t lastCompletedBest = nnue::kMoveNone;    for (int depth = 1; depth <= limits_.maxDepth; ++depth) {
        for (int i = 0; i < kept; ++i) {
            if (frame.scored[i].move == previousBest_) frame.scored[i].score += 1e7;
        }
        std::partial_sort(frame.scored, frame.scored + keep, frame.scored + kept, scoreGreater);

        double alpha = -kInfinity;
        const double beta = kInfinity;
        double best = -kInfinity;
        std::uint16_t bestMove = nnue::kMoveNone;
        pvLength_[0] = 0;
        std::vector<RootMoveInfo> moveScores;
        moveScores.reserve(static_cast<std::size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            const std::uint16_t move = frame.scored[i].move;
            const long long before = stats_.nodes;
            if (!state_.play(move)) continue;
            const double value = -negamax(depth - 1, -beta, -alpha, 1);
            state_.undo();
            if (stopped_) break;
            const long long used = stats_.nodes - before;
            moveScores.push_back(RootMoveInfo{move, value, used});
            if (value > best) {
                best = value;
                bestMove = move;
                pvTable_[0][0] = move;
                for (int j = 1; j < pvLength_[1]; ++j) pvTable_[0][j] = pvTable_[1][j];
                pvLength_[0] = pvLength_[1];
                if (value > alpha) alpha = value;
            }
        }
        if (stopped_) {
            result.aborted = true;
            break;
        }
        if (bestMove == nnue::kMoveNone) break;
        result.best = bestMove;
        result.score = best;
        result.depth = depth;
        previousBest_ = bestMove;
        lastCompletedBest = bestMove;
        std::sort(moveScores.begin(), moveScores.end(),
                  [](const RootMoveInfo& a, const RootMoveInfo& b) { return a.score > b.score; });
        result.moves = std::move(moveScores);
        result.pv.clear();
        for (int j = 0; j < pvLength_[0]; ++j) result.pv.push_back(pvTable_[0][j]);
        result.stats = stats_;
        result.elapsedMs = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count());
        progress_ = result;
        emitProgress(true);
    }
    (void)lastCompletedBest;
    result.stats = stats_;
    result.elapsedMs = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count());
    return result;
}

}  // namespace shuyi::prob
