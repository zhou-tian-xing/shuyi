// Bit-identical to shuyi::core's Zobrist table.
//
// The search keeps its own board (no heap allocation in the hot path), but it
// deliberately shares the key *values* of the reference rules
// (`core/src/position.cpp`): a test can then play the same random game through
// both and compare incremental keys, which catches any play/undo bookkeeping
// mistake that a score comparison would miss.
#pragma once

#include <cstdint>

namespace shuyi::nnue::zobrist {

namespace detail {

inline std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Table {
    std::uint64_t piece[2][10][81]{};
    std::uint64_t side = 0;
    Table() {
        std::uint64_t state = 0x5EED5EED12345678ULL;
        for (int s = 0; s < 2; ++s)
            for (int n = 1; n <= 9; ++n)
                for (int c = 0; c < 81; ++c) piece[s][n][c] = splitmix64(state);
        side = splitmix64(state);
    }
};

inline const Table& table() {
    static const Table t;
    return t;
}

}  // namespace detail

inline std::uint64_t piece(int side, int number, int cell) {
    return detail::table().piece[side][number][cell];
}
inline std::uint64_t sideKey() { return detail::table().side; }

}  // namespace shuyi::nnue::zobrist
