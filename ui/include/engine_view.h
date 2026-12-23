// The analysis a front end displays, and the parser that fills it from the
// engine's JSON.
//
// One object per `info` line.  The view keeps exactly what the window draws:
// the global verdict plus one entry per board cell.  Anything the engine does
// not send stays empty -- no value here is invented by the UI.
#pragma once

#include "shuyi/position.h"

#include <array>
#include <string>
#include <vector>

namespace shuyi {

struct AnalysisCandidateView {
    Move move{};
    double winrate = 0.5;
    int visits = 0;
    double averageScore = 0.0;
};

struct CellAnalysisView {
    Move move{};
    double winrate = 0.5;
    int visits = 0;
    double averageScore = 0.0;
    bool hasData = false;
    int moveCount = 0;
    int provenCount = 0;
    // The moves the engine expects after this one, this move first.  The board
    // draws them, faded, while the mark is under the cursor; empty when the engine
    // did not publish a line, and then there is nothing to preview.
    std::vector<Move> line;
    // The engine solved this move's subtree: win rate and score are exact, so a
    // small visit count does not turn them into a guess.
    bool proven = false;
    // This cell carries a real score: the exact margin of a solved line, or an
    // average that some visit measured.  Without it the cell shows "--"; 0.0
    // from "no score source" is not "the game is even".
    bool hasScore = false;
    // Every legal number at this cell as the engine last published it: all of them,
    // with hasData=false for the ones it has not looked at.  This is the Ctrl-hover
    // card's only source.  It rides in the analysis snapshot the window already
    // caches, so showing the card never asks the engine anything.
    std::vector<CellAnalysisView> numbers;
};

struct EngineAnalysisView {
    bool valid = false;
    bool hasScore = false;
    bool proven = false;
    std::string backend;
    std::string kind;
    std::string turn;
    std::string nn;
    // The engine's own mode name (`v0`, `v4`, `v4e`, `v5` for the traditional engine).
    // Empty when the engine has no mode switch.
    std::string mode;
    bool hasValueUncertainty = false;
    double valueUncertainty = 0.0; // Estimated standard error of the reported win probability.
    Move best{};
    int depth = 0;
    long long nodes = 0;
    int visits = 0;
    double winrate = 0.5;
    int score = 0;
    double averageScore = 0.0;
    long long elapsedMs = 0;
    std::string pv;
    // The same principal variation as moves, best move first.  `pv` is the
    // engine's spelling kept for the record; `pvLine` is what the board draws
    // when the best point is under the cursor.
    std::vector<Move> pvLine;
    std::vector<AnalysisCandidateView> candidates;
    std::array<CellAnalysisView, kCells> cells{};
    std::array<bool, kCells> hasCell{};
    // Per-cell ownership, one number per square in the engine's cell order:
    // +1 where the side to move is expected to control the cell at the end (the
    // cell is worth a point to it), -1 where the opponent is.  The window paints
    // it as a background; a position the engine did not send a map for has none.
    std::array<float, kCells> ownership{};
    bool hasOwnership = false;
    // The position after the move the window is pointing at, in this position's
    // frame: the engine publishes it with every analysis (the stream while it
    // searches, a report when it is idle), so a hover does not have to be asked
    // for on its own.  `hoverMove` names the move it answers for -- the pointer may
    // have moved on since -- and no map means the engine had nothing to say.
    Move hoverMove{};
    std::vector<CellAnalysisView> hoverMoves;
    bool hasHoverMoves = false;
    std::array<float, kCells> hoverOwnership{};
    bool hasHoverOwnership = false;
};

std::vector<int> rankAnalysisCells(const EngineAnalysisView& view, const Position& position);
// Every visited cell, plus every proven point even when the exact solver used no
// visits.  Ranking controls their order and colour, never whether a result is hidden.
std::vector<int> visibleAnalysisMarks(const EngineAnalysisView& view,
                                      const std::vector<int>& rankedCells);
// True only when every legal number at this cell is proven.  The chosen marker's
// `proven` flag describes one number, so a cell can have a proven recommendation
// and still be only partially proven.  The complete per-number list is preferred;
// the engine counts cover old records that did not carry the list.
bool analysisCellFullyProven(const CellAnalysisView& cell);
// The same ranking with symmetric equivalents collapsed to their best
// representative: for a list of moves, not for the board.
std::vector<int> distinctSymmetricCells(const std::vector<int>& ranked,
                                        const EngineAnalysisView& view,
                                        const Position& position);

// "c8:3" (the engine's compact form), "c8 3" (the protocol's move reply) or
// "pass".  Returns an invalid Move when the text is not a move.
Move parseMoveToken(const std::string& text);

// Parses the JSON object of an `info` line (without the `info ` prefix).
bool parseAnalysis(const std::string& json, EngineAnalysisView& out, std::string* error);

// Whether a fresh snapshot may replace the one cached for a position.  Visits are
// only comparable inside one analysis run: a run is one search tree, and the tree
// is gone once the board is rebuilt, so the next run begins again from zero.  A
// snapshot that searched less is therefore stale only when it comes from the same
// run; across runs the newer numbers are the ones the search actually has.  A
// complete exact answer is different: it is proven, carries its exact score, and
// has no visits because the solver did not simulate.  It replaces any partial
// proof the same run showed, and once cached it is never replaced by a non-complete
// snapshot (whose smaller visit count would otherwise make it look stale).
bool analysisIsExact(const EngineAnalysisView& view);
bool analysisReplaces(const EngineAnalysisView& fresh, int freshRun,
                      const EngineAnalysisView& cached, int cachedRun);

} // namespace shuyi
