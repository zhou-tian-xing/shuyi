// The searcher's board plus the two derived quantities the probability model
// needs and the rules board does not keep: the red/black maximum of every
// cell's cross, and the isometries of the current stone layout.
//
// Both are maintained incrementally across play/undo.  A stone at `cell` only
// changes the crosses of the (at most five) cells in `cell`'s own cross, and it
// can only destroy a symmetry, never create one -- so play() touches five
// maxima and at most eight symmetry bits, and undo() restores them from the
// record.  The records are a fixed array; the search never allocates.
#pragma once

#include "shuyi_prob/eval.h"

#include <cstdint>

namespace shuyi::prob {

class State {
public:
    void reset(Ruleset ruleset = kDefaultRuleset);

    const nnue::Board& board() const { return board_; }
    int side() const { return board_.side(); }
    int ply() const { return board_.ply(); }
    int stones() const { return board_.stones(); }
    int rawScore() const { return board_.rawScore(); }
    std::uint64_t key() const { return board_.key(); }
    bool gameOver() const { return board_.gameOver(); }

    int crossMax(int sideIndex, int cell) const {
        return crossMax_[sideIndex][static_cast<std::size_t>(cell)];
    }
    const std::uint8_t (*crossMaxPtr() const)[nnue::kCells] { return crossMax_; }
    std::uint8_t symmetryMask() const { return symmetryMask_; }
    const EvalBits& evalBits() const { return bits_; }

    // Plays (or, for the two pass-capable rule sets, passes) and updates the
    // incremental caches.  Returns false and leaves everything unchanged when
    // the move is illegal.
    bool play(std::uint16_t move);
    void undo();
    void rebuild();

    // Red-positive raw score after `move`, without playing it: only the crosses
    // of the played cell can change.
    int rawScoreAfter(std::uint16_t move) const;

    // The value used to order children in `OrderMode::Static`: the mover's
    // static score after the move, with the remaining-piece value loss of spending `n`
    // included.  The constant part (A and the current hand) is irrelevant to a
    // ranking and is omitted.
    double fastOrderScore(std::uint16_t move, double lambda) const;

    double evaluate(const EvalParams& params) const {
        return evaluateStmCross(board_, crossMax_, params, &bits_);
    }
    ProbEval evaluateRed(const EvalParams& params) const {
        return evaluateRedCross(board_, crossMax_, params, &bits_);
    }

private:
    void changeCrossMax(int sideIndex, int cell, int value);
    void rebuildBits();

    struct UndoRecord {
        std::uint16_t move = 0;
        std::uint8_t symmetryMask = 0;
        // Old cross maxima of the played cell's cross, for the side that moved.
        std::uint8_t oldMax[5] = {0, 0, 0, 0, 0};
    };

    nnue::Board board_;
    std::uint8_t crossMax_[2][nnue::kCells] = {};
    EvalBits bits_;
    std::uint8_t symmetryMask_ = 0xFF;
    UndoRecord undo_[nnue::kMaxPly + 2] = {};
    int undos_ = 0;
};

}  // namespace shuyi::prob
