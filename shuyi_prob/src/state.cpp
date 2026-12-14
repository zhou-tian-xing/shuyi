#include "shuyi_prob/state.h"

#include <algorithm>

namespace shuyi::prob {
namespace {

inline int sign(int value) { return (value > 0) - (value < 0); }

}  // namespace

void State::reset(Ruleset ruleset) {
    board_.reset(ruleset);
    for (int s = 0; s < 2; ++s)
        for (int cell = 0; cell < nnue::kCells; ++cell) crossMax_[s][cell] = 0;
    // The empty board is invariant under every isometry of the square.
    symmetryMask_ = 0xFF;
    undos_ = 0;
}

void State::rebuild() {
    computeCrossMax(board_, crossMax_);
    symmetryMask_ = computeSymmetryMask(board_);
}

bool State::play(std::uint16_t move) {
    const int mover = board_.side();
    const bool isPass = move == nnue::kMovePass;
    if (isPass) {
        if (!board_.pass()) return false;
        if (undos_ >= nnue::kMaxPly + 2) {
            board_.undo();
            return false;
        }
        UndoRecord& record = undo_[undos_++];
        record.move = move;
        record.symmetryMask = symmetryMask_;
        return true;
    }
    if (!board_.play(move)) return false;
    if (undos_ >= nnue::kMaxPly + 2) {
        board_.undo();
        return false;
    }

    const int cell = nnue::moveCell(move);
    const int number = nnue::moveNumber(move);
    std::uint8_t cells[5];
    const int count = crossCells(cell, cells);
    UndoRecord& record = undo_[undos_++];
    record.move = move;
    record.symmetryMask = symmetryMask_;
    for (int j = 0; j < count; ++j) {
        const int c = cells[j];
        record.oldMax[j] = crossMax_[mover][c];
        if (number > crossMax_[mover][c]) crossMax_[mover][c] = static_cast<std::uint8_t>(number);
    }

    // A placed stone can only break symmetries.  Every other stone is where it
    // was, so checking the image of the new stone is sufficient.
    if (symmetryMask_ != 1) {
        const int stone = board_.stoneAt(cell);
        for (int symmetry = 1; symmetry < 8; ++symmetry) {
            if ((symmetryMask_ & (1u << symmetry)) == 0) continue;
            const int mapped = kSymmetryCell[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(cell)];
            if (board_.stoneAt(mapped) != stone) symmetryMask_ &= static_cast<std::uint8_t>(~(1u << symmetry));
        }
    }
    return true;
}

void State::undo() {
    if (undos_ == 0) return;
    const UndoRecord record = undo_[--undos_];
    const int mover = board_.side() ^ 1;  // before the undo, the mover is the opponent
    board_.undo();
    if (record.move == nnue::kMovePass) {
        symmetryMask_ = record.symmetryMask;
        return;
    }
    const int cell = nnue::moveCell(record.move);
    std::uint8_t cells[5];
    const int count = crossCells(cell, cells);
    for (int j = 0; j < count; ++j) {
        crossMax_[mover][cells[j]] = record.oldMax[j];
    }
    symmetryMask_ = record.symmetryMask;
}

int State::rawScoreAfter(std::uint16_t move) const {
    if (move == nnue::kMovePass) return board_.rawScore();
    const int side = board_.side();
    const int number = nnue::moveNumber(move);
    const int cell = nnue::moveCell(move);
    std::uint8_t cells[5];
    const int count = crossCells(cell, cells);
    int raw = board_.rawScore();
    for (int j = 0; j < count; ++j) {
        const int c = cells[j];
        const int red = crossMax_[0][c];
        const int black = crossMax_[1][c];
        const int oldSign = sign(red - black);
        const int newRed = (side == 0 && number > red) ? number : red;
        const int newBlack = (side == 1 && number > black) ? number : black;
        const int newSign = sign(newRed - newBlack);
        raw += newSign - oldSign;
    }
    return raw;
}

double State::fastOrderScore(std::uint16_t move, double lambda) const {
    if (move == nnue::kMovePass) return -1e9;
    const int side = board_.side();
    const int raw = rawScoreAfter(move);
    const double stm = side == 0 ? static_cast<double>(raw) : -static_cast<double>(raw);
    // Spending number n costs the mover n points of hand option, from the
    // mover's point of view, under the E = P + lambda*H model.
    return stm - lambda * static_cast<double>(nnue::moveNumber(move));
}

}  // namespace shuyi::prob
