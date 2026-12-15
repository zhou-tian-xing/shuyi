// Small 81-bit board sets used by the strict-synergy evaluator and by the
// incremental evaluation cache.
//
// Cells are indexed row-major, x first: cell = y * 9 + x.  The low 64 cells
// live in `lo`, cells 64..80 live in the low 17 bits of `hi`.  Every operation
// that could set bits outside the 81-cell board (complement, shifts) masks
// them back in, so board bitsets remain consistent.
#pragma once

#include <cstdint>

namespace shuyi::prob {

inline constexpr std::uint64_t kHiMask = (1ULL << 17) - 1;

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

inline constexpr Bits81 kAllCells81 = Bits81{~0ULL, kHiMask};

constexpr Bits81 operator|(Bits81 a, Bits81 b) { return {a.lo | b.lo, a.hi | b.hi}; }
constexpr Bits81 operator&(Bits81 a, Bits81 b) { return {a.lo & b.lo, a.hi & b.hi}; }
constexpr Bits81 operator~(Bits81 a) { return {~a.lo, (~a.hi) & kHiMask}; }
constexpr Bits81 operator-(Bits81 a, Bits81 b) { return {a.lo & ~b.lo, a.hi & ~b.hi}; }
inline int popcount(Bits81 a) {
    return __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi);
}

constexpr Bits81 makeColumn(int x) {
    Bits81 out;
    for (int y = 0; y < 9; ++y) out.set(y * 9 + x);
    return out;
}
inline constexpr Bits81 kCol0 = makeColumn(0);
inline constexpr Bits81 kCol8 = makeColumn(8);

// Shift one step east/west/north/south with explicit column masks, so a file
// cannot wrap into its neighbour.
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

}  // namespace shuyi::prob
