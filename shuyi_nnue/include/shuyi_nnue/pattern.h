// The one geometric primitive of 数弈, turned into a codebook index.
//
// Scoring reads a cell plus its four orthogonal neighbours ("the cross"), and
// so does the blocking rule.  Range-1 is therefore the only interaction range
// in the game: two stones that never share a cross never influence each other's
// cell score, and every legal-placement question is answered by a single cross.
// That is what makes a pattern codebook the right input for this game -- not a
// 15x15 line of five-in-a-row, but the 5-cell cross.
//
// This header is the *specification* of the encoding.  The Python side
// (`shuyi_nnue/python/shuyi_nnue/patterns.py`) reproduces it bit for bit, and
// `tests/test_pattern.cpp` plus the cross-language parity test pin the two
// together.  Change one, change the other, bump `version` in net.cpp.
//
// Encoding of one slot:
//     0        empty
//     1..9     red stone with that number
//     10..18   black stone with that number   (10 + n - 1)
//     19       off board
//
// The four arms are unordered: every one of the eight symmetries of the square
// permutes them and leaves both the score and the placement rule unchanged, so
// the codebook stores the sorted multiset.  That keeps the table at
// 20 * C(20+4-1, 4) = 177,100 entries instead of 20 * 20^4 = 3.2M, and it halves
// the table's parameters -- the difference between a codebook that can be
// trained on a few million positions and one that cannot.
#pragma once

#include <cstdint>

namespace shuyi::nnue::pattern {

constexpr int kBoardSize = 9;
constexpr int kCells = kBoardSize * kBoardSize;

constexpr int kOffBoard = 19;
constexpr int kStates = 20;
constexpr int kArms = 4;
// Multisets of size 4 drawn from 20 symbols: C(23, 4).
constexpr int kArmMultisets = 8855;
constexpr int kCodebookSize = kStates * kArmMultisets;  // 177100

constexpr int binom(int n, int k) {
    int r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - (k - i)) / i;
    return r;
}

struct RankTable {
    int c[24][5]{};
    constexpr RankTable() {
        for (int n = 0; n < 24; ++n)
            for (int k = 0; k < 5; ++k) c[n][k] = binom(n, k);
    }
};
inline constexpr RankTable kRank{};

// Board value (-9..9) -> pattern slot value (0..19).
inline constexpr int encodeSlot(int v) { return v > 0 ? v : (v < 0 ? 9 - v : 0); }

// Sorted arms -> rank in [0, 8855).  Combinadic numbering with repetition:
// map the sorted values w_i = v_i + i to a strictly increasing 4-subset of
// {0..22} and rank that.
inline int armRank(int v0, int v1, int v2, int v3) {
    const int w0 = v0;
    const int w1 = v1 + 1;
    const int w2 = v2 + 2;
    const int w3 = v3 + 3;
    return kRank.c[w0][1] + kRank.c[w1][2] + kRank.c[w2][3] + kRank.c[w3][4];
}

inline void sort4(int* a) {
    // 4-element sorting network, 5 compare-exchanges.
    if (a[0] > a[1]) { const int t = a[0]; a[0] = a[1]; a[1] = t; }
    if (a[2] > a[3]) { const int t = a[2]; a[2] = a[3]; a[3] = t; }
    if (a[0] > a[2]) { const int t = a[0]; a[0] = a[2]; a[2] = t; }
    if (a[1] > a[3]) { const int t = a[1]; a[1] = a[3]; a[3] = t; }
    if (a[1] > a[2]) { const int t = a[1]; a[1] = a[2]; a[2] = t; }
}

// Codebook index of the cross centred on `cell`.  `board` is the 81-byte
// signed stone array (0 empty, +n red, -n black), the same layout as
// Board::stoneAt.
inline int crossIndex(const std::int8_t* board, int cell) {
    const int x = cell % kBoardSize;
    const int y = cell / kBoardSize;
    int a[4];
    a[0] = (y + 1 < kBoardSize) ? encodeSlot(board[cell + kBoardSize]) : kOffBoard;
    a[1] = (y > 0) ? encodeSlot(board[cell - kBoardSize]) : kOffBoard;
    a[2] = (x > 0) ? encodeSlot(board[cell - 1]) : kOffBoard;
    a[3] = (x + 1 < kBoardSize) ? encodeSlot(board[cell + 1]) : kOffBoard;
    sort4(a);
    return encodeSlot(board[cell]) * kArmMultisets + armRank(a[0], a[1], a[2], a[3]);
}

// The cells whose cross contains `cell`: the cell itself plus its four
// orthogonal neighbours, clipped at the border.  These are exactly the cells
// whose pattern -- and therefore whose feature -- a stone at `cell` changes.
// Returns how many were written (3..5) and always in the same order.
inline int crossCells(int cell, int* out) {
    const int x = cell % kBoardSize;
    const int y = cell / kBoardSize;
    int n = 0;
    out[n++] = cell;
    if (y + 1 < kBoardSize) out[n++] = cell + kBoardSize;
    if (y > 0) out[n++] = cell - kBoardSize;
    if (x > 0) out[n++] = cell - 1;
    if (x + 1 < kBoardSize) out[n++] = cell + 1;
    return n;
}

// 3x3 regions used by the value head's grouped pooling.
constexpr int kGroupsForHead = 9;

// 3x3 region index (row-major) used by the value head's grouped pooling.
inline constexpr int groupOf(int cell) {
    return ((cell / kBoardSize) / 3) * 3 + ((cell % kBoardSize) / 3);
}

}  // namespace shuyi::nnue::pattern
