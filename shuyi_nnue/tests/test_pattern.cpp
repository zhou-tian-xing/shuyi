// The pattern encoding: range, canonicalisation and bijectivity.
//
// The cross index is the interface between the C++ evaluator, the Python
// trainer and the model file.  Three properties must hold, and each one has
// silently broken a codebook design before:
//
//   * the index is inside [0, 177100);
//   * it is invariant under the eight symmetries of the square (the arms are
//     stored as a sorted multiset, so a rotated or mirrored board produces the
//     same feature for the correspondingly rotated or mirrored cell);
//   * the map from canonical cross patterns to indices is injective and total:
//     enumerating every 20^5 slot assignment yields exactly 177100 distinct
//     indices.
#include "harness.h"

#include "shuyi_nnue/pattern.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

using namespace shuyi::nnue;

namespace {

// Mirror the board left-right and re-index: the cell (x,y) moves to (8-x,y).
void mirrorBoard(const std::int8_t* in, std::int8_t* out) {
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) out[y * 9 + (8 - x)] = in[y * 9 + x];
}

void rotateBoard(const std::int8_t* in, std::int8_t* out) {
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) out[x * 9 + (8 - y)] = in[y * 9 + x];
}

}  // namespace

TEST_CASE(patternRange) {
    std::int8_t board[81] = {0};
    for (int c = 0; c < 81; ++c) {
        const int idx = pattern::crossIndex(board, c);
        CHECK(idx >= 0);
        CHECK(idx < pattern::kCodebookSize);
    }
    // A full board also stays in range.
    for (int c = 0; c < 81; ++c) board[c] = static_cast<std::int8_t>((c % 9) + 1);
    for (int c = 0; c < 81; ++c) {
        const int idx = pattern::crossIndex(board, c);
        CHECK(idx >= 0);
        CHECK(idx < pattern::kCodebookSize);
    }
}

TEST_CASE(patternSymmetryInvariant) {
    // A deterministic pseudo-random position with a mix of colours and digits.
    std::int8_t board[81] = {0};
    std::uint32_t state = 0x12345678u;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (int c = 0; c < 81; ++c) {
        const std::uint32_t r = next() % 7;
        if (r == 0) board[c] = static_cast<std::int8_t>(1 + next() % 9);
        else if (r == 1) board[c] = static_cast<std::int8_t>(-(1 + next() % 9));
    }

    std::int8_t mirrored[81];
    std::int8_t rotated[81];
    mirrorBoard(board, mirrored);
    rotateBoard(board, rotated);

    int mismatches = 0;
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 9; ++x) {
            const int cell = y * 9 + x;
            const int mcell = y * 9 + (8 - x);
            const int rcell = x * 9 + (8 - y);
            if (pattern::crossIndex(board, cell) != pattern::crossIndex(mirrored, mcell)) ++mismatches;
            if (pattern::crossIndex(board, cell) != pattern::crossIndex(rotated, rcell)) ++mismatches;
        }
    }
    CHECK_MSG(mismatches == 0, "the canonical index must not depend on arm order");
}

TEST_CASE(patternWidth) {
    // The codebook is 20 * C(23,4); check the combinatorial rank is a bijection
    // onto [0, 8855) over sorted arm multisets.
    std::set<int> ranks;
    for (int a = 0; a < 20; ++a)
        for (int b = a; b < 20; ++b)
            for (int c = b; c < 20; ++c)
                for (int d = c; d < 20; ++d) {
                    const int rank = pattern::armRank(a, b, c, d);
                    CHECK(rank >= 0);
                    CHECK(rank < pattern::kArmMultisets);
                    ranks.insert(rank);
                }
    CHECK_MSG(static_cast<int>(ranks.size()) == pattern::kArmMultisets,
              "sorted arm multisets must map one-to-one onto ranks");
}

TEST_CASE(patternInjective) {
    // Every canonical cross pattern (centre 0..19, four sorted arms 0..19) is a
    // distinct codebook index, and there are exactly kCodebookSize of them.
    std::vector<char> seen(static_cast<std::size_t>(pattern::kCodebookSize), 0);
    int count = 0;
    for (int centre = 0; centre < 20; ++centre) {
        for (int a = 0; a < 20; ++a)
            for (int b = a; b < 20; ++b)
                for (int c = b; c < 20; ++c)
                    for (int d = c; d < 20; ++d) {
                        const int idx =
                            centre * pattern::kArmMultisets + pattern::armRank(a, b, c, d);
                        CHECK(idx >= 0);
                        CHECK(idx < pattern::kCodebookSize);
                        if (!seen[static_cast<std::size_t>(idx)]) {
                            seen[static_cast<std::size_t>(idx)] = 1;
                            ++count;
                        }
                    }
    }
    CHECK_MSG(count == pattern::kCodebookSize, "the index map must be injective");
}

TEST_CASE(patternCrossCells) {
    // A cross is the cell plus its orthogonal neighbours, clipped at the border.
    int cells[5];
    CHECK(pattern::crossCells(40, cells) == 5);  // centre
    CHECK(pattern::crossCells(0, cells) == 3);   // corner a1
    CHECK(pattern::crossCells(8, cells) == 3);   // corner i1
    CHECK(pattern::crossCells(4, cells) == 4);   // edge
    // Ordering is fixed: the cell itself first.
    int n = pattern::crossCells(40, cells);
    CHECK(cells[0] == 40);
    for (int i = 1; i < n; ++i) CHECK(cells[i] != 40);

    // Every cell appears in exactly as many crosses as its own cross has cells.
    int appearances[81] = {0};
    for (int c = 0; c < 81; ++c) {
        n = pattern::crossCells(c, cells);
        for (int i = 0; i < n; ++i) ++appearances[cells[i]];
    }
    for (int c = 0; c < 81; ++c) CHECK(appearances[c] == pattern::crossCells(c, cells));
}
