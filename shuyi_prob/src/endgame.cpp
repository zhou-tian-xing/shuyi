#include "shuyi_prob/endgame.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace shuyi::prob {
namespace {

inline int sign(int value) { return (value > 0) - (value < 0); }

using Clock = std::chrono::steady_clock;

}  // namespace

RawBounds rawBounds(const nnue::Board& board,
                    const std::uint8_t crossMaxIn[2][nnue::kCells]) {
    std::uint8_t computed[2][nnue::kCells] = {};
    const std::uint8_t(*crossMax)[nnue::kCells] = crossMaxIn;
    if (!crossMaxIn) {
        computeCrossMax(board, computed);
        crossMax = computed;
    }

    // Largest number still in hand, and the largest legal-looking number for a
    // given blocking reach.  "Legal-looking" uses the current reach: reach can
    // only grow, so a number that is too small now stays too small.
    int handMax[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        for (int n = 9; n >= 1; --n) {
            if (board.remaining(s, n) > 0) {
                handMax[s] = n;
                break;
            }
        }
    }
    std::uint8_t usable[2][10] = {};
    const bool blocks = rulesetBlocks(board.ruleset());
    for (int s = 0; s < 2; ++s) {
        for (int reach = 0; reach <= 9; ++reach) {
            int best = 0;
            for (int n = handMax[s]; n > reach; --n) {
                if (board.remaining(s, n) > 0) {
                    best = n;
                    break;
                }
            }
            usable[s][reach] = static_cast<std::uint8_t>(best);
        }
    }

    int lower = 0;
    int upper = 0;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int red = crossMax[0][cell];
        const int black = crossMax[1][cell];
        int redUpper = red;
        int blackUpper = black;
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            if (board.stoneAt(e) != 0) continue;
            const int redPossible = usable[0][blocks ? board.blockReach(0, e) : 0];
            const int blackPossible = usable[1][blocks ? board.blockReach(1, e) : 0];
            if (redPossible > redUpper) redUpper = redPossible;
            if (blackPossible > blackUpper) blackUpper = blackPossible;
        }
        lower += sign(red - blackUpper);
        upper += sign(redUpper - black);
    }
    RawBounds result;
    result.lower = lower;
    result.upper = upper;
    return result;
}

namespace {

class Solver {
public:
    Solver(State& state, const EvalParams& params, const ExactLimits& limits)
        : state_(state), params_(params), limits_(limits) {
        tt_.resize(1u << 15);
        if (limits.maxTimeMs > 0) {
            deadline_ = Clock::now() + std::chrono::milliseconds(limits.maxTimeMs);
            hasDeadline_ = true;
        }
    }

    ExactResult run() {
        ExactResult result;
        result.attempted = true;
        const nnue::Board& board = state_.board();
        if (board.gameOver()) {
            result.terminal = true;
            result.solved = true;
            result.score = terminal();
            result.nodes = 0;
            result.elapsedMs = 0;
            return result;
        }
        if (remainingPieces() > limits_.maxPieces) {
            result.elapsedMs = 0;
            return result;
        }

        // Every root move gets its own exact value, so a caller can see the
        // margin over the alternative rather than only the best line.
        std::uint16_t moves[nnue::kMaxMoves + 2];
        const int count = state_.board().searchMoves(moves);
        if (count == 0) {
            result.terminal = true;
            result.solved = true;
            result.score = terminal();
            return result;
        }
        OrderEntry ordered[nnue::kMaxMoves + 2];
        for (int i = 0; i < count; ++i) {
            ordered[i].move = moves[i];
            ordered[i].score = state_.fastOrderScore(moves[i], 0.0);
        }
        std::sort(ordered, ordered + count, [](const OrderEntry& a, const OrderEntry& b) {
            return a.score > b.score;
        });

        double best = -kInfinity;
        std::uint16_t bestMove = nnue::kMoveNone;
        for (int i = 0; i < count; ++i) {
            const std::uint16_t move = ordered[i].move;
            if (!state_.play(move)) continue;
            // A full window for every root move: `moves` promises an exact score
            // per move, and a narrow window would turn the non-best entries into
            // bounds.
            const double value = -negamax(-kInfinity, kInfinity, 1);
            state_.undo();
            if (aborted_) {
                result.nodes = nodes_;
                result.elapsedMs = elapsedMs();
                result.score = best;
                result.best = bestMove;
                return result;
            }
            ExactMove entry;
            entry.move = move;
            entry.score = value;
            result.moves.push_back(entry);
            if (value > best) {
                best = value;
                bestMove = move;
            }
        }
        result.solved = true;
        result.score = best;
        result.best = bestMove;
        result.nodes = nodes_;
        result.elapsedMs = elapsedMs();
        std::sort(result.moves.begin(), result.moves.end(),
                  [](const ExactMove& a, const ExactMove& b) { return a.score > b.score; });
        return result;
    }

    long long nodes() const { return nodes_; }

private:
    struct OrderEntry {
        std::uint16_t move = nnue::kMoveNone;
        double score = 0.0;
    };

    static constexpr double kInfinity = 1e9;

    struct TtEntry {
        std::uint64_t key = 0;
        double lower = -1e9;
        double upper = 1e9;
        bool valid = false;
    };

    void storeTt(std::uint64_t key, double lower, double upper) {
        TtEntry& entry = tt_[static_cast<std::size_t>(key) & (tt_.size() - 1)];
        if (!entry.valid || entry.key != key) {
            entry.key = key;
            entry.lower = lower;
            entry.upper = upper;
            entry.valid = true;
            return;
        }
        if (lower > entry.lower) entry.lower = lower;
        if (upper < entry.upper) entry.upper = upper;
    }

    int remainingPieces() const {
        int total = 0;
        for (int s = 0; s < 2; ++s)
            for (int n = 1; n <= 9; ++n) total += state_.board().remaining(s, n);
        return total;
    }

    double terminal() const {
        const double total = static_cast<double>(state_.board().rawScore()) + params_.aValue;
        return state_.side() == 0 ? total : -total;
    }

    int elapsedMs() const {
        return static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count());
    }

    bool outOfTime() {
        if (!hasDeadline_) return false;
        if ((nodes_ & 1023) != 0) return false;
        return Clock::now() >= deadline_;
    }

    double negamax(double alpha, double beta, int /*ply*/) {
        ++nodes_;
        if (nodes_ > limits_.maxNodes) {
            aborted_ = true;
            return 0.0;
        }
        if (outOfTime()) {
            aborted_ = true;
            return 0.0;
        }
        if (state_.board().gameOver()) return terminal();

        // A position can be reached by many move orders.  Store both-sided
        // bounds on the exact terminal score; a transposition may then cut
        // immediately or tighten the monotonic bounds below.
        const std::uint64_t key = state_.key();
        TtEntry& cached = tt_[static_cast<std::size_t>(key) & (tt_.size() - 1)];
        if (cached.valid && cached.key == key) {
            if (cached.lower == cached.upper) return cached.lower;
            if (cached.lower >= beta) return cached.lower;
            if (cached.upper <= alpha) return cached.upper;
        }

        // The monotonicity bounds.  They bound the *real* terminal score, so
        // returning one as a fail-soft bound is sound alpha-beta, not a
        // heuristic cut.
        const RawBounds raw = rawBounds(state_.board(), nullptr);
        const double redLower = static_cast<double>(raw.lower) + params_.aValue;
        const double redUpper = static_cast<double>(raw.upper) + params_.aValue;
        const double lower = state_.side() == 0 ? redLower : -redUpper;
        const double upper = state_.side() == 0 ? redUpper : -redLower;
        storeTt(key, lower, upper);
        if (lower >= beta) return lower;
        if (upper <= alpha) return upper;
        if (lower == upper) return lower;

        std::uint16_t moves[nnue::kMaxMoves + 2];
        const int count = state_.board().searchMoves(moves);
        if (count == 0) return terminal();

        OrderEntry ordered[nnue::kMaxMoves + 2];
        for (int i = 0; i < count; ++i) {
            ordered[i].move = moves[i];
            ordered[i].score = state_.fastOrderScore(moves[i], 0.0);
        }
        std::sort(ordered, ordered + count, [](const OrderEntry& a, const OrderEntry& b) {
            return a.score > b.score;
        });

        const double alphaOriginal = alpha;
        const double betaOriginal = beta;
        double best = -kInfinity;
        for (int i = 0; i < count; ++i) {
            const std::uint16_t move = ordered[i].move;
            if (!state_.play(move)) continue;
            const double value = -negamax(-beta, -alpha, 1);
            state_.undo();
            if (aborted_) return 0.0;
            if (value > best) best = value;
            if (best > alpha) alpha = best;
            if (alpha >= beta) break;
        }
        if (best >= betaOriginal) {
            storeTt(key, best, kInfinity);
        } else if (best <= alphaOriginal) {
            storeTt(key, -kInfinity, best);
        } else {
            storeTt(key, best, best);
        }
        return best;
    }

    State& state_;
    EvalParams params_;
    ExactLimits limits_;
    Clock::time_point start_ = Clock::now();
    Clock::time_point deadline_{};
    bool hasDeadline_ = false;
    long long nodes_ = 0;
    bool aborted_ = false;
    std::vector<TtEntry> tt_;
};

}  // namespace

ExactResult solveExact(const State& root, const EvalParams& params, const ExactLimits& limits) {
    State work = root;
    Solver solver(work, params, limits);
    return solver.run();
}

}  // namespace shuyi::prob
