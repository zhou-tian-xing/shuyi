// The search board against the reference rules.
//
// `shuyi::Position` (core/) is the authoritative implementation of the rules.
// This board keeps the same rules with every derived value maintained
// incrementally, which is the part that can drift.  These tests play random
// games through both boards -- all three rule sets -- and compare the stone
// array, the raw score, the Zobrist key, the legal move set, the terminal
// status and the pass rule after *every* move.  A play/undo round trip must also
// land back on a fresh board exactly.
#include "harness.h"

#include "shuyi/position.h"
#include "shuyi_nnue/board.h"

#include <algorithm>
#include <random>
#include <string>
#include <vector>

using namespace shuyi::nnue;

namespace {

std::vector<std::uint16_t> legalSet(const Board& board) {
    std::uint16_t moves[kMaxMoves + 2];
    const int n = board.searchMoves(moves);
    std::vector<std::uint16_t> out(moves, moves + n);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::uint16_t> legalSet(const shuyi::Position& position) {
    std::vector<std::uint16_t> out;
    for (const shuyi::Move& m : position.searchMoves()) {
        out.push_back(m.number == shuyi::kPassNumber ? kMovePass : makeMove(m.cell, m.number));
    }
    std::sort(out.begin(), out.end());
    return out;
}

void compareState(const Board& board, const shuyi::Position& position) {
    std::string error;
    const int code = board.validate(&error);
    CHECK_MSG(code == 0, error.c_str());
    CHECK(board.stones() == position.stones());
    CHECK(board.ply() == position.ply());
    CHECK(board.rawScore() == position.rawScore());
    CHECK(board.key() == position.key());
    CHECK(board.gameOver() == position.gameOver());
    CHECK(board.mustPass() == position.mustPass());
    CHECK(board.side() == static_cast<int>(position.sideToMove()));
    for (int c = 0; c < kCells; ++c) {
        if (board.stoneAt(c) != position.stoneAt(c)) {
            CHECK_MSG(false, "stone array diverged");
            break;
        }
    }
    for (int s = 0; s < 2; ++s)
        for (int n = 1; n <= 9; ++n) CHECK(board.remaining(s, n) == position.remaining(
                                                    static_cast<shuyi::Player>(s), n));
    const std::vector<std::uint16_t> mine = legalSet(board);
    const std::vector<std::uint16_t> theirs = legalSet(position);
    CHECK_MSG(mine == theirs, "legal move sets diverged");
}

}  // namespace

TEST_CASE(boardMatchesCoreOnRandomGames) {
    std::mt19937 rng(20261213u);
    const shuyi::Ruleset rulesets[3] = {shuyi::Ruleset::Classic, shuyi::Ruleset::Blocking,
                                        shuyi::Ruleset::NoPass};
    for (const shuyi::Ruleset ruleset : rulesets) {
        for (int game = 0; game < 12; ++game) {
            Board board;
            board.reset(ruleset);
            shuyi::Position position;
            position.setRuleset(ruleset);
            int plies = 0;
            while (!board.gameOver() && plies < 60) {
                compareState(board, position);
                std::vector<shuyi::Move> moves = position.searchMoves();
                REQUIRE(!moves.empty());
                const shuyi::Move move = moves[rng() % moves.size()];
                if (move.number == shuyi::kPassNumber) {
                    CHECK(board.pass());
                    CHECK(position.pass());
                } else {
                    CHECK(board.play(makeMove(move.cell, move.number)));
                    CHECK(position.play(move));
                }
                ++plies;
            }
            compareState(board, position);
        }
    }
}

TEST_CASE(boardPlayUndoRoundTrip) {
    std::mt19937 rng(777u);
    for (int game = 0; game < 30; ++game) {
        Board board;
        board.reset(rng() % 2 ? shuyi::Ruleset::NoPass : shuyi::Ruleset::Blocking);
        std::vector<std::uint16_t> played;
        std::uint16_t move = kMoveNone;
        int plies = 5 + static_cast<int>(rng() % 40);
        for (int i = 0; i < plies; ++i) {
            std::uint16_t moves[kMaxMoves + 2];
            const int n = board.searchMoves(moves);
            if (n == 0) break;
            move = moves[rng() % n];
            CHECK(board.play(move));
            played.push_back(move);
        }
        while (!played.empty()) {
            board.undo();
            played.pop_back();
        }
        std::string error;
        CHECK_MSG(board.validate(&error) == 0, error.c_str());
        CHECK(board.stones() == 0);
        CHECK(board.ply() == 0);
        CHECK(board.rawScore() == 0);
        CHECK(board.key() == 0);
        CHECK(board.emptyCount() == kCells);
    }
}

TEST_CASE(boardIllegalMoves) {
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    // Occupied cell.
    CHECK(board.play(makeMove(40, 5)));
    CHECK(!board.play(makeMove(40, 3)));
    // Three copies per number and side: red's fourth 5 does not exist.
    CHECK(board.play(makeMove(10, 1)));  // black
    CHECK(board.play(makeMove(41, 5)));  // red
    CHECK(board.play(makeMove(11, 1)));  // black
    CHECK(board.play(makeMove(42, 5)));  // red, third
    CHECK(board.play(makeMove(12, 1)));  // black
    CHECK(board.remaining(0, 5) == 0);
    CHECK(!board.isLegal(makeMove(20, 5)));
    CHECK(board.isLegal(makeMove(20, 6)));

    // Blocking: a black 1 may not be placed next to a red 5, but a black 6 may.
    board.reset(shuyi::Ruleset::NoPass);
    CHECK(board.play(makeMove(40, 5)));  // red 5 at the centre
    CHECK(board.play(makeMove(10, 1)));  // black somewhere else
    CHECK(board.play(makeMove(41, 1)));  // red 1 next to it (own stones never block)
    CHECK(board.side() == 1);
    CHECK(!board.isLegal(makeMove(39, 5)));
    CHECK(!board.isLegal(makeMove(39, 4)));
    CHECK(board.isLegal(makeMove(39, 6)));

    // Classic ignores the blocking rule entirely.
    board.reset(shuyi::Ruleset::Classic);
    CHECK(board.play(makeMove(40, 5)));
    CHECK(board.play(makeMove(10, 1)));
    CHECK(board.isLegal(makeMove(39, 1)));
}

TEST_CASE(boardTerminalScore) {
    Board board;
    board.reset(shuyi::Ruleset::NoPass);
    // One red 9 at the centre: the cell and its four neighbours score +1, P = +5.
    CHECK(board.play(makeMove(40, 9)));
    CHECK(board.rawScore() == 5);
    // Black to move after one placement, so the score is negated for it.
    CHECK(board.side() == 1);
    CHECK(board.terminalScore2(1) == -11);  // -(2*5 + 1)
    CHECK(board.play(makeMove(0, 1)));      // black 1 in the corner: three cells -1
    CHECK(board.rawScore() == 2);
    CHECK(board.side() == 0);
    CHECK(board.terminalScore2(1) == 5);  // 2*2 + 1
}
