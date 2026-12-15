#include "shuyi/endgame.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace shuyi {
namespace {

using Clock = std::chrono::steady_clock;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr int kMaxEndgameMoves = kCells * 9 + 2;
constexpr std::size_t kTTCapacity = 1u << 20;
constexpr long long kClockEvery = 1024;
constexpr std::uint16_t kMoveNoneCode = 0xFFFF;
constexpr std::uint16_t kMovePassCode = 0xFFFE;

inline int sign(int value) { return (value > 0) - (value < 0); }

int crossCells(int cell, int* out) {
    const int x = cell % kSize;
    const int y = cell / kSize;
    int count = 0;
    out[count++] = cell;
    if (x > 0) out[count++] = cell - 1;
    if (x < kSize - 1) out[count++] = cell + 1;
    if (y > 0) out[count++] = cell - kSize;
    if (y < kSize - 1) out[count++] = cell + kSize;
    return count;
}

// 0 = exact, 1 = lower bound, 2 = upper bound, 3 = unused.  The "unused" value
// is what makes the empty board's zero Zobrist key harmless: a fresh table must
// not answer a position it has never searched.
struct TTEntry {
    std::uint64_t key = 0;
    std::int16_t value = 0;  // raw score, side to move, before A
    std::uint16_t move = kMoveNoneCode;
    std::uint8_t flag = 3;
    std::uint8_t passes = 0;
    std::uint8_t ruleset = 0;
    std::uint8_t pad = 0;
};

struct MoveOrder {
    Move move{};
    double score = 0.0;
};

std::uint16_t encodeMove(Move move) {
    if (isPass(move)) return kMovePassCode;
    if (!move.valid()) return kMoveNoneCode;
    return static_cast<std::uint16_t>(move.cell * 9 + (move.number - 1));
}

Move decodeMove(std::uint16_t code) {
    if (code == kMovePassCode) return Move(kPassCell, kPassNumber);
    if (code == kMoveNoneCode) return Move{};
    return Move(code / 9, code % 9 + 1);
}

// The exact solver.  It searches the same terminal score the old solver did, but
// prunes with two things the old one did not have:
//
//   * the monotonicity bounds: stones are never removed, so a cell's red/black
//     maxima can only grow and a blocked placement can never become legal;
//   * a static move order (the mover's raw score after the move), with the
//     transposition table's move first.  Bounds only cut once an alpha-beta window
//     is tight, so without ordering they cost more than they save.
//
// A position here is searched to the terminal, so its value does not depend on a
// depth; the table stores raw values and needs no depth field.  The table is
// optional: solveEndgame() runs without one, EndgameSolver keeps one between
// calls so a position can be solved in several slices.
class ExactSolver {
public:
    ExactSolver(const Position& root, double aValue, std::vector<TTEntry>* table)
        : aValue_(aValue), table_(table) {
        pos_ = root;
        initialiseCross();
        stack_.reserve(64);
    }

    EndgameSolution solve(long long nodeBudget, int timeLimitMs) {
        EndgameSolution out;
        nodeLimit_ = nodeBudget;
        if (timeLimitMs > 0) {
            hasDeadline_ = true;
            deadline_ = Clock::now() + std::chrono::milliseconds(timeLimitMs);
        }
        if (pos_.gameOver()) {
            out.solved = true;
            out.score = fullTerminal();
            return out;
        }
        Move moves[kMaxEndgameMoves];
        const int count = searchMoves(moves);
        if (count == 0) {
            out.solved = true;
            out.score = fullTerminal();
            return out;
        }
        MoveOrder ordered[kMaxEndgameMoves];
        orderMoves(moves, count, ordered, Move{}, false);

        const bool rootRed = pos_.sideToMove() == Player::Red;
        const double offset = rootRed ? aValue_ : -aValue_;
        double best = -kInfinity;
        Move bestMove{};
        out.moves.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const Move move = ordered[i].move;
            if (!play(move)) continue;
            const double value = -negamax(-kInfinity, kInfinity);
            undo();
            if (aborted_) {
                out.moves.clear();
                out.nodes = nodes_;
                return out;
            }
            out.moves.push_back(EndgameMove{move, value + offset});
            if (value > best) {
                best = value;
                bestMove = move;
            }
        }
        if (out.moves.empty()) {
            out.nodes = nodes_;
            return out;
        }
        out.solved = true;
        out.score = best + offset;
        out.best = bestMove;
        out.nodes = nodes_;
        std::stable_sort(out.moves.begin(), out.moves.end(),
                         [](const EndgameMove& a, const EndgameMove& b) {
                             return a.score > b.score;
                         });
        return out;
    }

    EndgameBounds bounds() const {
        int handMax[2] = {0, 0};
        for (int side = 0; side < 2; ++side) {
            for (int number = 9; number >= 1; --number) {
                if (pos_.remaining(static_cast<Player>(side), number) > 0) {
                    handMax[side] = number;
                    break;
                }
            }
        }
        int usable[2][10] = {};
        for (int side = 0; side < 2; ++side) {
            for (int reach = 0; reach <= 9; ++reach) {
                int best = 0;
                for (int number = handMax[side]; number > reach; --number) {
                    if (pos_.remaining(static_cast<Player>(side), number) > 0) {
                        best = number;
                        break;
                    }
                }
                usable[side][reach] = best;
            }
        }

        const bool blocking = rulesetBlocks(pos_.ruleset());
        int blockReach[2][kCells] = {};
        if (blocking) {
            for (int cell = 0; cell < kCells; ++cell) {
                if (pos_.stoneAt(cell) != 0) continue;
                const int x = cell % kSize;
                const int y = cell / kSize;
                int redNeighbor = 0;
                int blackNeighbor = 0;
                const auto add = [&](int xx, int yy) {
                    if (xx < 0 || xx >= kSize || yy < 0 || yy >= kSize) return;
                    const int value = pos_.stoneAt(index(xx, yy));
                    if (value > 0) redNeighbor = std::max(redNeighbor, value);
                    else if (value < 0) blackNeighbor = std::max(blackNeighbor, -value);
                };
                add(x - 1, y);
                add(x + 1, y);
                add(x, y - 1);
                add(x, y + 1);
                blockReach[0][cell] = blackNeighbor;  // red here is blocked by black
                blockReach[1][cell] = redNeighbor;    // black here is blocked by red
            }
        }

        EndgameBounds out;
        for (int cell = 0; cell < kCells; ++cell) {
            const int red = crossMax_[cell];
            const int black = crossMax_[kCells + cell];
            int redUpper = red;
            int blackUpper = black;
            int cells[5];
            const int count = crossCells(cell, cells);
            for (int j = 0; j < count; ++j) {
                const int empty = cells[j];
                if (pos_.stoneAt(empty) != 0) continue;
                if (blocking) {
                    redUpper = std::max(redUpper, usable[0][blockReach[0][empty]]);
                    blackUpper = std::max(blackUpper, usable[1][blockReach[1][empty]]);
                } else {
                    redUpper = std::max(redUpper, handMax[0]);
                    blackUpper = std::max(blackUpper, handMax[1]);
                }
            }
            out.lower += sign(red - blackUpper);
            out.upper += sign(redUpper - black);
        }
        return out;
    }

private:
    struct Record {
        Move move{};
        std::uint8_t mover = 0;
        std::uint8_t old[5] = {};
    };

    void initialiseCross() {
        for (int side = 0; side < 2; ++side) {
            for (int cell = 0; cell < kCells; ++cell) {
                int best = 0;
                int cells[5];
                const int count = crossCells(cell, cells);
                for (int j = 0; j < count; ++j) {
                    const int value = pos_.stoneAt(cells[j]);
                    if (side == 0 && value > 0) best = std::max(best, value);
                    if (side == 1 && value < 0) best = std::max(best, -value);
                }
                crossMax_[side * kCells + cell] = static_cast<std::uint8_t>(best);
            }
        }
    }

    // The score of the finished game from the side to move, before A.  The A term
    // is a constant at every node of one search, so it is added at the root only;
    // pruning decisions are identical either way.
    double terminalRaw() const {
        const double raw = static_cast<double>(pos_.rawScore());
        return pos_.sideToMove() == Player::Red ? raw : -raw;
    }

    double fullTerminal() const {
        const double total = pos_.finalScore(aValue_);
        return pos_.sideToMove() == Player::Red ? total : -total;
    }

    bool play(Move move) {
        const std::uint8_t mover = static_cast<std::uint8_t>(pos_.sideToMove());
        if (!pos_.play(move)) return false;
        stack_.push_back(Record{});
        Record& record = stack_.back();
        record.move = move;
        record.mover = mover;
        if (isPass(move)) return true;
        int cells[5];
        const int count = crossCells(move.cell, cells);
        for (int j = 0; j < count; ++j) {
            const int cell = cells[j];
            record.old[j] = crossMax_[mover * kCells + cell];
            if (move.number > crossMax_[mover * kCells + cell]) {
                crossMax_[mover * kCells + cell] = move.number;
            }
        }
        return true;
    }

    void undo() {
        if (stack_.empty()) return;
        const Record record = stack_.back();
        stack_.pop_back();
        pos_.undo();
        if (isPass(record.move)) return;
        int cells[5];
        const int count = crossCells(record.move.cell, cells);
        for (int j = 0; j < count; ++j) {
            crossMax_[record.mover * kCells + cells[j]] = record.old[j];
        }
    }

    // A placement changes only the crosses of its own cell, so the raw score
    // after it can be read off the cross maxima without making the move.
    int rawAfter(Move move) const {
        if (isPass(move)) return pos_.rawScore();
        const int side = static_cast<int>(pos_.sideToMove());
        int raw = pos_.rawScore();
        int cells[5];
        const int count = crossCells(move.cell, cells);
        for (int j = 0; j < count; ++j) {
            const int cell = cells[j];
            const int red = crossMax_[cell];
            const int black = crossMax_[kCells + cell];
            const int before = sign(red - black);
            const int nextRed = side == 0 ? std::max(red, static_cast<int>(move.number)) : red;
            const int nextBlack = side == 1 ? std::max(black, static_cast<int>(move.number)) : black;
            raw += sign(nextRed - nextBlack) - before;
        }
        return raw;
    }

    void orderMoves(const Move* moves, int count, MoveOrder* ordered, Move preferred,
                    bool hasPreferred) const {
        const int side = static_cast<int>(pos_.sideToMove());
        for (int i = 0; i < count; ++i) {
            ordered[i].move = moves[i];
            if (isPass(moves[i])) {
                ordered[i].score = -1e18;
            } else {
                const int raw = rawAfter(moves[i]);
                ordered[i].score = static_cast<double>(side == 0 ? raw : -raw);
            }
            if (hasPreferred && moves[i] == preferred) ordered[i].score = 1e18;
        }
        std::sort(ordered, ordered + count, [](const MoveOrder& a, const MoveOrder& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.move.number > b.move.number;
        });
    }

    int searchMoves(Move* out) const {
        if (pos_.stones() >= kTotalMoves || pos_.passes() >= 2) return 0;
        const Player side = pos_.sideToMove();
        const bool blocking = rulesetBlocks(pos_.ruleset());
        int count = 0;
        for (int cell = 0; cell < kCells; ++cell) {
            if (pos_.stoneAt(cell) != 0) continue;
            const int reach = blocking ? pos_.blockingReach(cell) : 0;
            for (int number = reach + 1; number <= 9; ++number) {
                if (pos_.remaining(side, number) <= 0) continue;
                out[count++] = Move(cell, number);
            }
        }
        if (count == 0 && rulesetHasPass(pos_.ruleset())) {
            out[count++] = Move(kPassCell, kPassNumber);
        }
        return count;
    }

    TTEntry* ttProbe(std::uint64_t key) {
        if (!table_) return nullptr;
        TTEntry& entry = (*table_)[key & (kTTCapacity - 1)];
        if (entry.flag == 3) return nullptr;
        if (entry.key != key) return nullptr;
        if (entry.passes != pos_.passes()) return nullptr;
        if (entry.ruleset != static_cast<std::uint8_t>(pos_.ruleset())) return nullptr;
        return &entry;
    }

    void ttStore(std::uint64_t key, double value, int flag, Move move) {
        if (!table_) return;
        TTEntry& entry = (*table_)[key & (kTTCapacity - 1)];
        entry.key = key;
        entry.value = static_cast<std::int16_t>(std::lround(value));
        entry.move = encodeMove(move);
        entry.flag = static_cast<std::uint8_t>(flag);
        entry.passes = static_cast<std::uint8_t>(pos_.passes());
        entry.ruleset = static_cast<std::uint8_t>(pos_.ruleset());
    }

    double negamax(double alpha, double beta) {
        ++nodes_;
        if (nodes_ > nodeLimit_) {
            aborted_ = true;
            return 0.0;
        }
        if (hasDeadline_ && (nodes_ % kClockEvery) == 0 && Clock::now() >= deadline_) {
            aborted_ = true;
            return 0.0;
        }

        const std::uint64_t key = pos_.key();
        Move preferred{};
        bool hasPreferred = false;
        if (TTEntry* entry = ttProbe(key)) {
            const double value = entry->value;
            if (entry->flag == 0) return value;
            if (entry->flag == 1 && value >= beta) return value;
            if (entry->flag == 2 && value <= alpha) return value;
            if (entry->move != kMoveNoneCode) {
                preferred = decodeMove(entry->move);
                hasPreferred = true;
            }
        }
        const double alphaOriginal = alpha;
        const double betaOriginal = beta;

        Move moves[kMaxEndgameMoves];
        const int count = searchMoves(moves);
        if (count == 0) return terminalRaw();

        const bool red = pos_.sideToMove() == Player::Red;
        const EndgameBounds bound = bounds();
        const double lower = red ? static_cast<double>(bound.lower) : -static_cast<double>(bound.upper);
        const double upper = red ? static_cast<double>(bound.upper) : -static_cast<double>(bound.lower);
        if (lower >= beta) {
            ttStore(key, lower, 1, Move{});
            return lower;
        }
        if (upper <= alpha) {
            ttStore(key, upper, 2, Move{});
            return upper;
        }
        if (lower == upper) {
            ttStore(key, lower, 0, Move{});
            return lower;
        }

        MoveOrder ordered[kMaxEndgameMoves];
        orderMoves(moves, count, ordered, preferred, hasPreferred);
        double best = -kInfinity;
        Move bestMove{};
        for (int i = 0; i < count; ++i) {
            const Move move = ordered[i].move;
            if (!play(move)) continue;
            const double value = -negamax(-beta, -alpha);
            undo();
            if (aborted_) return 0.0;
            if (value > best) {
                best = value;
                bestMove = move;
            }
            if (best > alpha) alpha = best;
            if (alpha >= beta) break;
        }
        if (best > -1e9) {
            int flag = 0;
            if (best <= alphaOriginal) flag = 2;
            else if (best >= betaOriginal) flag = 1;
            ttStore(key, best, flag, bestMove);
        }
        return best;
    }

    Position pos_;
    double aValue_ = 1.0;
    std::uint8_t crossMax_[2 * kCells] = {};
    std::vector<Record> stack_;
    std::vector<TTEntry>* table_ = nullptr;
    long long nodes_ = 0;
    long long nodeLimit_ = 0;
    bool aborted_ = false;
    bool hasDeadline_ = false;
    Clock::time_point deadline_{};
};

} // namespace

EndgameBounds endgameRawBounds(const Position& position) {
    EndgameBounds out;
    if (position.gameOver()) {
        out.lower = position.rawScore();
        out.upper = position.rawScore();
        return out;
    }
    ExactSolver solver(position, 0.0, nullptr);
    return solver.bounds();
}

struct EndgameSolver::Impl {
    std::vector<TTEntry> table;

    Impl() : table(kTTCapacity) {}
    void clear() { std::fill(table.begin(), table.end(), TTEntry{}); }
};

EndgameSolver::EndgameSolver() = default;
EndgameSolver::~EndgameSolver() = default;
EndgameSolver::EndgameSolver(EndgameSolver&&) noexcept = default;
EndgameSolver& EndgameSolver::operator=(EndgameSolver&&) noexcept = default;

EndgameSolution EndgameSolver::solve(const Position& position, double aValue,
                                     long long nodeBudget, int timeLimitMs) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    ExactSolver solver(position, aValue, &impl_->table);
    return solver.solve(nodeBudget, timeLimitMs);
}

void EndgameSolver::clear() {
    if (impl_) impl_->clear();
}

int pliesRemaining(const Position& position) {
    return std::max(0, kTotalMoves - position.stones());
}

EndgameSolution solveEndgame(const Position& position, double aValue, long long nodeBudget,
                             int timeLimitMs) {
    ExactSolver solver(position, aValue, nullptr);
    return solver.solve(nodeBudget, timeLimitMs);
}

// Absolute control of a finished position: the same clampScore the score is
// summed from, so the 81 cells add up to the final margin before A.
EndgameOwnership terminalControl(const Position& position) {
    EndgameOwnership out;
    out.solved = true;
    for (int cell = 0; cell < kCells; ++cell) {
        out.cells[static_cast<std::size_t>(cell)] = static_cast<float>(position.scoreCell(cell));
    }
    return out;
}

// Averages the final boards of optimal play, one node at a time.  `width` is the
// fallback switch: 0 expands every optimal move (the mixture), 1 only the first
// one (one line to the end).  Play/undo on the caller's copy, so a node costs no
// allocation -- the same reason `negamax` walks instead of copying.
struct OwnershipWalk {
    double aValue = 0.0;
    long long budget = 0;
    long long spent = 0;
    int timeLimitMs = 0;
    Clock::time_point started{};

    int remainingMs() const {
        if (timeLimitMs <= 0) return 0;
        const auto used =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
        return static_cast<int>(std::max<long long>(0, timeLimitMs - used));
    }
    bool stuck() const { return spent > budget || (timeLimitMs > 0 && remainingMs() <= 0); }

    // Solve `position` and add its continuation to `sum`; false when the budget or
    // the clock ran out first.
    bool descend(Position& position, double weight, std::array<double, kCells>& sum, int width) {
        if (stuck()) return false;
        if (position.gameOver()) {
            const EndgameOwnership end = terminalControl(position);
            for (int cell = 0; cell < kCells; ++cell) {
                sum[static_cast<std::size_t>(cell)] += weight * end.cells[static_cast<std::size_t>(cell)];
            }
            return true;
        }
        const EndgameSolution solution =
            solveEndgame(position, aValue, budget - spent, remainingMs());
        spent += solution.nodes;
        if (!solution.solved) return false;
        return walk(position, solution, weight, sum, width);
    }

    // `position` is already solved: average its optimal continuations.
    bool walk(Position& position, const EndgameSolution& solution, double weight,
              std::array<double, kCells>& sum, int width) {
        const double best = solution.score;
        int count = 0;
        for (const EndgameMove& move : solution.moves) {
            if (move.score >= best - 1e-9) ++count;
        }
        if (count == 0) return false;
        if (width > 0) count = std::min(count, width);
        const double share = weight / static_cast<double>(count);
        int taken = 0;
        for (const EndgameMove& move : solution.moves) {
            if (move.score < best - 1e-9) continue;
            if (taken++ >= count) break;
            if (!position.play(move.move)) return false;
            const bool ok = descend(position, share, sum, width);
            position.undo();
            if (!ok) return false;
        }
        return true;
    }
};

EndgameOwnership solveEndgameOwnership(const Position& position, const EndgameSolution& solution,
                                       double aValue, long long nodeBudget, int timeLimitMs) {
    EndgameOwnership out;
    if (!solution.solved) return out;
    if (position.gameOver()) return terminalControl(position);

    // The walk plays and undoes its way down, so it needs its own copy: the caller
    // may be holding `position` for something else.
    Position work = position;
    std::array<double, kCells> sum{};
    OwnershipWalk walk;
    walk.aValue = aValue;
    walk.budget = nodeBudget;
    walk.timeLimitMs = timeLimitMs;
    walk.started = Clock::now();
    if (!walk.walk(work, solution, 1.0, sum, 0)) {
        // Too wide (every move equally best) or out of budget: one optimal line
        // still says where the game ends, and it is what an equal-probability
        // mixture degenerates to when there is nothing to mix.
        sum.fill(0.0);
        OwnershipWalk line;
        line.aValue = aValue;
        line.budget = nodeBudget;
        line.timeLimitMs = timeLimitMs;
        line.started = Clock::now();
        if (!line.walk(work, solution, 1.0, sum, 1)) return out;
    }
    out.solved = true;
    for (int cell = 0; cell < kCells; ++cell) {
        out.cells[static_cast<std::size_t>(cell)] = static_cast<float>(sum[static_cast<std::size_t>(cell)]);
    }
    return out;
}

EndgameLine solveEndgameLine(const Position& position, double aValue, int maxPlies,
                             long long nodeBudget, int timeLimitMs) {
    EndgameLine line;
    Position work = position;
    long long spent = 0;
    const auto started = Clock::now();
    for (int ply = 0; ply < maxPlies; ++ply) {
        if (work.gameOver() || spent >= nodeBudget) break;
        int remaining = 0;
        if (timeLimitMs > 0) {
            const auto used =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
            remaining = static_cast<int>(std::max<long long>(0, timeLimitMs - used));
            if (remaining <= 0) break;
        }
        const EndgameSolution solution = solveEndgame(work, aValue, nodeBudget - spent, remaining);
        spent += solution.nodes;
        if (!solution.solved || !solution.best.valid()) break;
        if (!work.play(solution.best)) break;
        line.moves.push_back(solution.best);
    }
    line.nodes = spent;
    return line;
}

} // namespace shuyi
