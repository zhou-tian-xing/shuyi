// V4's strict high/low formation term.
//
// The task's definitions are geometric, so the implementation is a small
// 81-bit board and four direction shifts.  The shifts carry explicit column
// masks: a left/right shift must not wrap from file i to file a.  Every
// complement is masked back to 81 bits for the same reason.
//
// The evaluator never plays a move.  It reads the board, reuses the cross
// maxima the probability model already maintains, and folds the result into
// E = P + lambda H + gamma J + A.
#include "shuyi_prob/eval.h"

#include <algorithm>
#include <cstdint>

namespace shuyi::prob {
namespace {

constexpr std::uint64_t kHiMask = (1ULL << 17) - 1;

struct Bits81 {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    constexpr bool empty() const { return lo == 0 && hi == 0; }
    constexpr bool test(int cell) const {
        return cell < 64 ? ((lo >> cell) & 1ULL) != 0
                         : ((hi >> (cell - 64)) & 1ULL) != 0;
    }
    constexpr void set(int cell) {
        if (cell < 64) lo |= 1ULL << cell;
        else hi |= 1ULL << (cell - 64);
    }
    constexpr void clear(int cell) {
        if (cell < 64) lo &= ~(1ULL << cell);
        else hi &= ~(1ULL << (cell - 64));
    }
    constexpr int first() const {
        if (lo != 0) return __builtin_ctzll(lo);
        return 64 + __builtin_ctzll(hi);
    }
};

constexpr Bits81 operator|(Bits81 a, Bits81 b) { return {a.lo | b.lo, a.hi | b.hi}; }
constexpr Bits81 operator&(Bits81 a, Bits81 b) { return {a.lo & b.lo, a.hi & b.hi}; }
constexpr Bits81 operator~(Bits81 a) { return {~a.lo, (~a.hi) & kHiMask}; }
constexpr Bits81 operator-(Bits81 a, Bits81 b) { return {a.lo & ~b.lo, a.hi & ~b.hi}; }

constexpr Bits81 makeColumn(int x) {
    Bits81 out;
    for (int y = 0; y < 9; ++y) out.set(y * 9 + x);
    return out;
}
inline constexpr Bits81 kCol0 = makeColumn(0);
inline constexpr Bits81 kCol8 = makeColumn(8);

// Index grows with x, then y: shifting by one is east/west, by nine is
// south/north.  The source-column masks stop a file from wrapping into its
// neighbour.
constexpr Bits81 east(Bits81 a) {
    const std::uint64_t lo = a.lo & ~kCol8.lo;
    const std::uint64_t hi = a.hi & ~kCol8.hi;
    return {(lo << 1), (hi << 1) | (lo >> 63)};
}
constexpr Bits81 west(Bits81 a) {
    const std::uint64_t lo = a.lo & ~kCol0.lo;
    const std::uint64_t hi = a.hi & ~kCol0.hi;
    return {(lo >> 1) | (hi << 63), hi >> 1};
}
constexpr Bits81 south(Bits81 a) {
    return {a.lo << 9, ((a.hi << 9) | (a.lo >> 55)) & kHiMask};
}
constexpr Bits81 north(Bits81 a) {
    return {(a.lo >> 9) | (a.hi << 55), a.hi >> 9};
}

constexpr Bits81 adjacent(Bits81 a) { return east(a) | west(a) | south(a) | north(a); }
constexpr Bits81 cross(Bits81 a) { return a | adjacent(a); }

int sideOf(int stone) { return stone > 0 ? 0 : 1; }
int digitOf(int stone) { return stone > 0 ? stone : -stone; }

struct Context {
    Bits81 empty;
    Bits81 stones[2][10];
    Bits81 high[2];   // Cov(s, 7)
    Bits81 possible[2];
    Bits81 realLegal[2];  // empty & ~Cov(s, M)
    Bits81 cfLegal[2];    // empty & ~Cov_nohigh(s, M)
    Bits81 candidate[2];
    int maxEnemy[2] = {0, 0};  // M
};

Context buildContext(const std::int8_t* stones, const std::uint8_t remaining[2][10],
                     const std::uint8_t crossMax[2][nnue::kCells]) {
    Context ctx;
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int stone = stones[cell];
        if (stone == 0) {
            ctx.empty.set(cell);
        } else {
            ctx.stones[sideOf(stone)][digitOf(stone)].set(cell);
        }
    }
    for (int s = 0; s < 2; ++s) {
        int m = 0;
        for (int n = 9; n >= 1; --n) {
            if (remaining[s ^ 1][n] > 0) {
                m = n;
                break;
            }
        }
        ctx.maxEnemy[s] = m;
        if (m <= 1) continue;

        // One pass builds both threshold sets: high coverage and the enemy's
        // real legal cells.  crossMax already contains the maximum own stone
        // in each cell's cross, so neither set needs a stone scan.
        for (int cell = 0; cell < nnue::kCells; ++cell) {
            const int influence = crossMax[s][cell];
            if (influence >= 7) ctx.high[s].set(cell);
            if (influence < m && ctx.empty.test(cell)) ctx.realLegal[s].set(cell);
        }
        if (ctx.high[s].empty()) continue;

        ctx.possible[s] = adjacent(ctx.high[s]) - ctx.high[s];

        // Counterfactual: keep the own 7..9 stones on the board but remove the
        // blocking they contribute.  Only own digits in [M, 6] still block.
        Bits81 cfBlocked;
        if (m <= 6) {
            Bits81 blockers;
            for (int n = m; n <= 6; ++n) blockers = blockers | ctx.stones[s][n];
            cfBlocked = cross(blockers);
        }
        ctx.cfLegal[s] = ctx.empty - cfBlocked;
        ctx.candidate[s] = ctx.possible[s] & (adjacent(ctx.cfLegal[s]) - adjacent(ctx.realLegal[s]));
    }
    return ctx;
}

SynergyBreakdown evaluateSide(const std::int8_t* stones, const std::uint8_t remaining[2][10],
                              const Context& ctx, int s,
                              const std::uint8_t crossMax[2][nnue::kCells]) {
    SynergyBreakdown out;
    const int e = s ^ 1;
    const int m = ctx.maxEnemy[s];
    if (m <= 1 || ctx.high[s].empty()) return out;

    // J_realized: a low stone of ours already sits in a strict-candidate cell,
    // controls its own cell, and no other friendly neighbour already supplies
    // that control.
    for (int n = 1; n <= 3; ++n) {
        if (n >= m) continue;
        Bits81 own = ctx.stones[s][n] & ctx.candidate[s];
        while (!own.empty()) {
            const int x = own.first();
            own.clear(x);
            const int enemyInfluence = crossMax[e][x];
            if (enemyInfluence >= n) continue;

            bool redundant = false;
            const int cx = x % 9;
            const int cy = x / 9;
            const int neighbours[4] = {
                cx > 0 ? x - 1 : -1,
                cx + 1 < 9 ? x + 1 : -1,
                cy > 0 ? x - 9 : -1,
                cy + 1 < 9 ? x + 9 : -1,
            };
            for (int y : neighbours) {
                if (y < 0) continue;
                const int stone = stones[y];
                if (stone == 0 || sideOf(stone) != s) continue;
                if (digitOf(stone) > enemyInfluence) {
                    redundant = true;
                    break;
                }
            }
            if (!redundant) out.realized += 1.0;
        }
    }

    // J_potential: greedy matching, smallest digit first.  A cell can be used
    // once and a digit can be used at most `remaining` times.
    Bits81 available[4];
    const Bits81 openCandidate = ctx.empty & ctx.candidate[s];
    for (int n = 1; n <= 3; ++n) {
        if (n >= m || remaining[s][n] == 0) continue;
        Bits81 cells = openCandidate;
        while (!cells.empty()) {
            const int x = cells.first();
            cells.clear(x);
            if (crossMax[e][x] >= n) continue;
            if (crossMax[s][x] > crossMax[e][x]) continue;
            available[n].set(x);
        }
    }
    Bits81 used;
    for (int n = 1; n <= 3; ++n) {
        int hand = remaining[s][n];
        while (hand > 0) {
            Bits81 choices = available[n] - used;
            if (choices.empty()) break;
            const int x = choices.first();
            used.set(x);
            --hand;
            out.potential += 1.0;
        }
    }
    return out;
}

SynergyEval evaluateArrays(const std::int8_t* stones, const std::uint8_t remaining[2][10],
                           const std::uint8_t crossMax[2][nnue::kCells]) {
    SynergyEval out;
    const Context ctx = buildContext(stones, remaining, crossMax);
    out.red = evaluateSide(stones, remaining, ctx, 0, crossMax);
    out.black = evaluateSide(stones, remaining, ctx, 1, crossMax);
    return out;
}

void boardCounts(const nnue::Board& board, std::uint8_t remaining[2][10]) {
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n)
            remaining[s][n] = static_cast<std::uint8_t>(board.remaining(s, n));
}

}  // namespace

double synergyWeight(const EvalParams& params, int ply) {
    if (params.gamma == 0.0) return 0.0;
    if (!params.synergyEarlyOnly) return params.gamma;
    double t = (static_cast<double>(ply) - 14.0) / 8.0;
    t = std::max(0.0, std::min(1.0, t));
    return params.gamma * (1.0 - t);
}

SynergyEval evaluateSynergy(const nnue::Board& board,
                            const std::uint8_t crossMax[2][nnue::kCells]) {
    SynergyEval out;
    if (board.gameOver()) return out;  // terminal uses raw + A only
    std::uint8_t remaining[2][10] = {};
    boardCounts(board, remaining);
    return evaluateArrays(board.stoneData(), remaining, crossMax);
}

SynergyEval evaluateSynergy(const nnue::Board& board) {
    std::uint8_t crossMax[2][nnue::kCells] = {};
    computeCrossMax(board, crossMax);
    return evaluateSynergy(board, crossMax);
}

SynergyEval evaluateSynergyView(const PositionView& view) {
    std::uint8_t crossMax[2][nnue::kCells] = {};
    for (int cell = 0; cell < nnue::kCells; ++cell) {
        const int m = kCross.count[static_cast<std::size_t>(cell)];
        int red = 0;
        int black = 0;
        for (int j = 0; j < m; ++j) {
            const int e = kCross.cells[static_cast<std::size_t>(cell)][static_cast<std::size_t>(j)];
            const int stone = view.stones[static_cast<std::size_t>(e)];
            if (stone > 0) red = std::max(red, stone);
            else if (stone < 0) black = std::max(black, -stone);
        }
        crossMax[0][cell] = static_cast<std::uint8_t>(red);
        crossMax[1][cell] = static_cast<std::uint8_t>(black);
    }
    return evaluateArrays(view.stones.data(),
                          reinterpret_cast<const std::uint8_t(*)[10]>(view.remaining.data()),
                          crossMax);
}

SynergyBreakdown strictSynergy(const nnue::Board& board, int side,
                               const std::uint8_t crossMax[2][nnue::kCells]) {
    if (side != 0 && side != 1) return {};
    if (board.gameOver()) return {};
    std::uint8_t remaining[2][10] = {};
    boardCounts(board, remaining);
    const Context ctx = buildContext(board.stoneData(), remaining, crossMax);
    return evaluateSide(board.stoneData(), remaining, ctx, side, crossMax);
}

SynergyBreakdown strictSynergy(const nnue::Board& board, int side) {
    std::uint8_t crossMax[2][nnue::kCells] = {};
    computeCrossMax(board, crossMax);
    return strictSynergy(board, side, crossMax);
}

}  // namespace shuyi::prob
