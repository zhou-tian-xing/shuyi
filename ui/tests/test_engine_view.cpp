// Unit tests for the analysis parser: the engine's JSON, as the window reads it.
//
// The fixture is a real `info` line (trimmed to two cells) from shuyi_engine.
// If this test fails, the window would show an empty board even though the
// engine answered correctly, which is exactly the failure mode worth a test.
#include "engine_view.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using namespace shuyi;

namespace {

int sq(const char* name) {
    int cell = -1;
    parseSquare(name, cell);
    return cell;
}

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::printf("FAIL %s\n", what);
    ++failures;
}

const char* kAnalysis =
    "{\"engine\":\"mcts_nn\",\"turn\":\"red\",\"backend\":\"cuda\","
    "\"visits\":512,\"nodes\":984,\"depth\":0,\"proven\":false,"
    "\"winrate\":0.5312,\"has_score\":true,\"score\":1.234,"
    "\"value_uncertainty\":0.084,"
    "\"best\":\"e5:3\",\"elapsed_ms\":412,\"nn\":\"b4c32-s34760-d470705.bin\","
    "\"pv\":[\"e5:3\",\"d4:1\"],"
    "\"moves\":[{\"move\":\"e5:3\",\"winrate\":0.5312,\"visits\":210,\"score\":1.234}],"
    // Per-cell has_score: a solved cell (a1) has an exact margin, a sampled one
    // without a score head (c3) has none, and e5's average came from a score head.
    "\"cells\":[{\"cell\":\"e5\",\"number\":3,\"winrate\":0.5312,\"visits\":210,"
    "\"score\":1.234,\"has_score\":true,\"proven\":false,"
    "\"pv\":[\"e5:3\",\"d4:1\"]},"
    "{\"cell\":\"a1\",\"number\":1,\"winrate\":0.0,\"visits\":7,\"score\":-12.0,"
    "\"has_score\":true,\"proven\":true},"
    "{\"cell\":\"c3\",\"number\":2,\"winrate\":0.48,\"visits\":3,\"score\":0.0,"
    "\"has_score\":false,\"proven\":false}]}";

void testAnalysis() {
    EngineAnalysisView view;
    std::string error;
    check(parseAnalysis(kAnalysis, view, &error), "a real info line must parse");
    check(view.valid, "analysis is valid");
    check(view.kind == "mcts_nn", "engine name");
    check(view.turn == "red", "turn");
    check(view.backend == "cuda", "backend");
    check(view.visits == 512 && view.nodes == 984, "visit counts");
    check(view.proven == false, "not proven");
    check(view.hasScore, "score head present");
    check(view.hasValueUncertainty &&
              std::fabs(view.valueUncertainty - 0.084) < 1e-9,
          "the model's short-term value uncertainty parses");
    check(view.best.valid() && view.best.cell == sq("e5") && view.best.number == 3,
          "best move");
    check(view.pv == "e5:3,d4:1", "principal variation");
    check(view.candidates.size() == 1 && view.candidates[0].visits == 210, "candidates");
    check(view.hasCell[sq("e5")] && view.cells[sq("e5")].visits == 210,
          "cell e5");
    check(view.hasCell[sq("a1")] && view.cells[sq("a1")].proven,
          "proven cell");
    check(view.cells[sq("e5")].hasScore, "a score-head cell carries its average");
    check(view.cells[sq("a1")].proven && view.cells[sq("a1")].hasScore &&
              view.cells[sq("a1")].averageScore == -12.0,
          "a solved cell carries its exact margin");
    check(!view.cells[sq("c3")].hasScore, "a cell without a score source has none");
    check(view.cells[sq("e5")].line.size() == 2 && view.cells[sq("e5")].line[0].cell == sq("e5"),
          "a cell carries the line after its move");
    check(view.cells[sq("a1")].line.empty(), "a cell without a line has nothing to preview");
    check(!view.hasCell[sq("b2")], "a cell without data stays empty");
}

// The exact endgame solver answers with `visits: 0` and a proven, exact margin on
// every legal move: no simulation ran, the answer is a full minimax.  The board
// must still draw those cells -- requiring a visit count here threw the whole
// solved position away and left the board blank at the end of the game.
const char* kExactAnalysis =
    "{\"engine\":\"mcts_nn\",\"turn\":\"red\",\"backend\":\"cpu\","
    "\"visits\":0,\"nodes\":41,\"depth\":1,\"proven\":true,"
    "\"winrate\":1.0,\"has_score\":true,\"score\":3.0,"
    "\"best\":\"e5:3\",\"elapsed_ms\":1,\"nn\":\"b4c32-s42012-d595499.bin\","
    "\"a_input\":1,"
    "\"cells\":[{\"cell\":\"e5\",\"number\":3,\"winrate\":1.0,\"visits\":0,"
    "\"score\":3.0,\"has_score\":true,\"proven\":true},"
    "{\"cell\":\"a1\",\"number\":1,\"winrate\":0.0,\"visits\":0,"
    "\"score\":-12.0,\"has_score\":true,\"proven\":true},"
    "{\"cell\":\"c3\",\"number\":2,\"winrate\":0.5,\"visits\":0,"
    "\"score\":0.0,\"has_score\":true,\"proven\":true}]}";

void testExactAnalysisCells() {
    EngineAnalysisView view;
    std::string error;
    check(parseAnalysis(kExactAnalysis, view, &error), "an exact solve must parse");
    check(view.valid && view.proven, "the position is proven");
    check(view.visits == 0, "an exact solve carries no visits");
    check(view.best.valid() && view.best.cell == sq("e5"), "best move survives");
    check(view.hasCell[sq("e5")] && view.hasCell[sq("a1")] && view.hasCell[sq("c3")],
          "every solved cell is present");
    check(view.cells[sq("e5")].hasData, "a solved cell with zero visits is data");
    check(view.cells[sq("a1")].hasData, "a losing solved cell is data too");
    check(view.cells[sq("a1")].proven && view.cells[sq("a1")].averageScore == -12.0,
          "the losing cell keeps its exact margin");
    check(view.cells[sq("c3")].winrate == 0.5 && view.cells[sq("c3")].hasScore,
          "a drawn cell is 50% with an exact zero margin");
}

void testRankAnalysisCells() {
    const char* payload =
        R"({"engine":"mcts_nn","best":"b1:1","visits":27382,"cells":[)"
        R"({"cell":"b1","number":1,"winrate":0.18,"visits":166},)"
        R"({"cell":"c7","number":1,"winrate":0.25,"visits":5900},)"
        R"({"cell":"f5","number":1,"winrate":0.30,"visits":4500},)"
        R"({"cell":"a2","number":1,"winrate":1.0,"visits":1},)"
        R"({"cell":"d1","number":1,"winrate":1.0,"visits":0},)"
        R"({"cell":"e3","number":1,"winrate":1.0,"visits":5000}]})";
    EngineAnalysisView view;
    Position position;
    check(parseAnalysis(payload, view, nullptr), "mixed search snapshot parses");
    check(position.play(Move(sq("e3"), 2)), "occupy the stale suggestion's cell");
    check(rankAnalysisCells(view, position) ==
              std::vector<int>{sq("c7"), sq("f5"), sq("b1"), sq("a2")},
          "ranks by visits -- the engine's own pick");

    view.cells[sq("d1")].proven = true;
    const auto solvedOrder = rankAnalysisCells(view, position);
    check(!solvedOrder.empty() && solvedOrder.front() == sq("d1"),
          "a proven win with zero visits uses its exact win rate");

    // A solved loss is certain, not good: it sinks below the estimates that are
    // better, and it stays in the list (the panel pins it when the rows are cut).
    view.cells[sq("b1")].proven = true;
    view.cells[sq("b1")].winrate = 0.0;
    const auto losingOrder = rankAnalysisCells(view, position);
    check(losingOrder.size() >= 2 && losingOrder.front() == sq("d1") &&
              losingOrder.back() == sq("b1"),
          "a solved loss ranks below every estimate that is better");

    // A solved draw is inserted among the estimates by its win rate: after the
    // solved win and before the first estimate with a lower rate.  Estimates keep
    // their visit order relative to each other.
    view.hasCell[sq("c4")] = true;
    view.cells[sq("c4")].move = Move(sq("c4"), 2);
    view.cells[sq("c4")].hasData = true;
    view.cells[sq("c4")].proven = true;
    view.cells[sq("c4")].hasScore = true;
    view.cells[sq("c4")].winrate = 0.5;
    view.cells[sq("c4")].averageScore = 0.0;
    const auto drawOrder = rankAnalysisCells(view, position);
    check(drawOrder == std::vector<int>{sq("d1"), sq("c4"), sq("c7"), sq("f5"), sq("a2"),
                                        sq("b1")},
          "a solved draw sits between estimates by win rate, not at the top or bottom");

    // A solved cell with no visits and no hasData flag is still a row: the endgame
    // solver answers without simulating anything.
    view.hasCell[sq("i9")] = true;
    view.cells[sq("i9")] = CellAnalysisView{};
    view.cells[sq("i9")].move = Move(sq("i9"), 1);
    view.cells[sq("i9")].proven = true;
    view.cells[sq("i9")].winrate = 1.0;
    const auto noDataOrder = rankAnalysisCells(view, position);
    check(noDataOrder.size() == drawOrder.size() + 1 && noDataOrder[1] == sq("i9"),
          "a proven cell without visits is still shown, and ranks with the solved moves");
}

void testRankTiedAnalysisCells() {
    EngineAnalysisView view;
    check(parseAnalysis(kExactAnalysis, view, nullptr), "exact search snapshot parses");
    auto& other = view.cells[sq("a1")];
    other.winrate = 1.0;
    other.averageScore = 4.0;
    check(rankAnalysisCells(view, Position{}) ==
              std::vector<int>{sq("a1"), sq("e5"), sq("c3")},
          "proven wins are ranked by margin when their rates match");
    other.averageScore = 3.0;
    check(rankAnalysisCells(view, Position{}) ==
              std::vector<int>{sq("e5"), sq("a1"), sq("c3")},
          "an exact tie keeps the engine's representative");
}

void testDistinctSymmetricCells() {
    // An empty board is symmetric under all eight isometries, so the four
    // corners holding the same number are one move.  A number used on a
    // different orbit is a different move even when the cells are symmetric.
    const char* payload =
        R"({"engine":"mcts_nn","turn":"red","visits":400,"winrate":0.5,"best":"a1:4",)"
        R"("cells":[{"cell":"a1","number":4,"winrate":0.52,"visits":100},)"
        R"({"cell":"i1","number":4,"winrate":0.52,"visits":100},)"
        R"({"cell":"a9","number":4,"winrate":0.52,"visits":100},)"
        R"({"cell":"i9","number":4,"winrate":0.52,"visits":100},)"
        R"({"cell":"b1","number":5,"winrate":0.48,"visits":90}]})";
    EngineAnalysisView view;
    check(parseAnalysis(payload, view, nullptr), "symmetric fixture parses");
    const Position empty;
    const auto ranked = rankAnalysisCells(view, empty);
    check(ranked.size() == 5, "the ranking keeps every sampled cell for the board");
    const auto rows = distinctSymmetricCells(ranked, view, empty);
    check(rows.size() == 2, "one row per move, not per symmetric cell");
    check(view.cells[rows[0]].move.number == 4 && view.cells[rows[1]].move.number == 5,
          "the surviving rows are the two distinct moves");

    // One stone breaks the symmetry: only the identity is left, and the cells
    // are genuinely different moves again.  The stone has to sit off every axis
    // -- a centre or a corner stone still fixes part of the board.
    Position played;
    check(played.play(Move(sq("d3"), 9)), "occupy an off-axis cell");
    check(distinctSymmetricCells(ranked, view, played).size() == 5,
          "an asymmetric position keeps every cell");
}

// A position whose only symmetry is a diagonal mirror: two stones on the
// anti-diagonal (h2 and f4) leave that mirror as a symmetry, and it maps f1 to i4
// and b2 to h8.  The two cells of a pair must be one row even though the search
// preferred a different number at each -- that is what a symmetric position looks
// like after a few hundred visits, and requiring the same number listed both.
void testDiagonalSymmetry() {
    Position position;
    check(position.play(Move(sq("h2"), 9)), "red stone on the anti-diagonal");
    check(position.play(Move(sq("f4"), 4)), "black stone on the anti-diagonal");
    check((position.symmetryMask() & (1u << 7)) != 0, "the anti-diagonal mirror is a symmetry");
    check(Position::transformCell(sq("f1"), 7) == sq("i4"), "the mirror maps f1 to i4");
    check(Position::transformCell(sq("b2"), 7) == sq("h8"), "the mirror maps b2 to h8");

    EngineAnalysisView view;
    const int cells[] = {sq("f1"), sq("i4"), sq("i1"), sq("b2"), sq("h8")};
    const int numbers[] = {2, 3, 1, 8, 9};
    for (int i = 0; i < 5; ++i) {
        view.hasCell[cells[i]] = true;
        view.cells[cells[i]].move = Move(cells[i], numbers[i]);
        view.cells[cells[i]].hasData = true;
        view.cells[cells[i]].visits = 100 - i * 10;
        view.cells[cells[i]].winrate = 0.5;
    }
    const std::vector<int> ranked(cells, cells + 5);
    const auto rows = distinctSymmetricCells(ranked, view, position);
    check(rows.size() == 3, "one row per pair and one for the mirror's fixed point");
    check(!rows.empty() && rows.front() == sq("f1"), "the pair keeps its better-ranked cell");
}

// Visits are only comparable inside one analysis run: a run is one search tree, and
// a run that starts after the board was rebuilt begins again from zero.  Refusing a
// smaller snapshot across runs froze the panel on 14,000 visits while the engine
// was at 300.
void testAnalysisReplaces() {
    EngineAnalysisView cached;
    check(parseAnalysis(kAnalysis, cached, nullptr), "fixture parses");
    EngineAnalysisView richer = cached;
    richer.visits = 4096;
    check(analysisReplaces(richer, 7, cached, 7), "more visits in the same run replaces fewer");
    check(analysisReplaces(cached, 7, cached, 7), "the same snapshot replaces itself");
    EngineAnalysisView restart = cached;
    restart.visits = 12;
    check(!analysisReplaces(restart, 7, cached, 7), "a smaller snapshot in the same run is stale");
    check(analysisReplaces(restart, 8, cached, 7), "a new run replaces the old numbers whatever they were");
    check(analysisReplaces(restart, 8, cached, -1), "numbers from a file belong to no run");
    check(!analysisReplaces(EngineAnalysisView{}, 8, cached, 7), "an empty snapshot replaces nothing");
    EngineAnalysisView solved = restart;
    solved.proven = true;
    check(analysisReplaces(solved, 7, cached, 7), "a proof beats a larger sample in the same run");
    EngineAnalysisView provedCached = cached;
    provedCached.proven = true;
    check(!analysisReplaces(solved, 7, provedCached, 7), "a proof does not replace a larger proof");
    EngineAnalysisView exact = solved;
    exact.visits = 0;
    check(analysisIsExact(exact), "the complete solver answer has no visits");
    check(analysisReplaces(exact, 7, provedCached, 7),
          "the complete exact answer replaces a larger partial proof");

    // The complete answer is final even though its visits count is zero.  An older
    // partial proof used to win the visits comparison against that zero and replace
    // it, turning solved margins back into "--".  No non-complete snapshot may do so;
    // only another complete answer may repeat it.
    EngineAnalysisView stale = provedCached;
    stale.visits = 4096;
    check(!analysisReplaces(stale, 7, exact, 7),
          "a stale partial proof does not replace the complete answer");
    stale.hasScore = false;
    check(!analysisReplaces(stale, 8, exact, 7),
          "a non-complete snapshot does not replace the complete answer, even from a new run");
    check(analysisReplaces(exact, 8, exact, 7),
          "the complete answer may repeat across runs");
    EngineAnalysisView noMargin = exact;
    noMargin.hasScore = false;
    check(!analysisIsExact(noMargin),
          "a proven win/loss without its exact margin is not completely exact");
    check(!analysisReplaces(noMargin, 7, exact, 7),
          "a scoreless proof does not replace the complete answer");
}

// The ownership array is 81 numbers in the engine's own cell order, and a board
// painted from a partial one would be a picture of nothing: it is accepted whole
// or not at all.
const char* kOwnership =
    "{\"engine\":\"mcts_nn\",\"turn\":\"red\",\"backend\":\"cuda\","
    "\"visits\":64,\"nodes\":100,\"depth\":1,\"proven\":false,"
    "\"winrate\":0.6,\"has_score\":true,\"score\":2.5,\"best\":\"e5:3\","
    "\"elapsed_ms\":3,\"nn\":\"m.bin\",\"a_input\":1,"
    "\"ownership\":[0.9,-0.4,0.0,{\"x\":1}],"
    "\"cells\":[]}";

void testOwnership() {
    EngineAnalysisView view;
    std::string error;
    check(parseAnalysis(kOwnership, view, &error), "an analysis with an ownership array parses");
    // Four entries is not a board: the whole array is dropped.
    check(!view.hasOwnership, "a partial ownership array is not a board");

    std::string full = kOwnership;
    const std::size_t at = full.find("\"ownership\"");
    const std::size_t end = full.find(']', at);
    std::string array = "[";
    for (int index = 0; index < kCells; ++index) {
        if (index) array += ",";
        array += std::to_string(index == sq("e5") ? 0.75 : (index == sq("a1") ? -0.5 : 0.0));
    }
    array += "]";
    full.replace(full.find('[', at), end - full.find('[', at) + 1, array);
    EngineAnalysisView board;
    check(parseAnalysis(full, board, &error), "a full ownership array parses");
    check(board.hasOwnership, "81 numbers are a board");
    check(std::fabs(board.ownership[sq("e5")] - 0.75f) < 1e-6, "ownership arrives per cell");
    check(std::fabs(board.ownership[sq("a1")] + 0.5f) < 1e-6, "the sign is kept");
    check(std::fabs(board.ownership[sq("b2")]) < 1e-6, "a neutral cell is zero");
}

// The hovered move's map rides on the analysis, so it is read by the same entry
// point and has the same rule: a partial board is refused, and a map that names no
// move is not a map -- the window would not know which prediction it is holding.
void testHoverOwnership() {
    auto array = [] {
        std::string out = "[";
        for (int index = 0; index < kCells; ++index) {
            if (index) out += ",";
            out += index == sq("e5") ? "0.75" : (index == sq("a1") ? "-0.5" : "0");
        }
        out += "]";
        return out;
    };
    const std::string map = array();
    EngineAnalysisView view;
    std::string error;
    const std::string good =
        "{\"engine\":\"mcts_nn\",\"best\":\"e5:3\",\"turn\":\"red\",\"hover\":\"e5:3\""
        ",\"hover_ownership\":" + map + "}";
    check(parseAnalysis(good, view, &error), "a hovered map parses");
    check(view.hasHoverOwnership, "81 numbers are a board");
    check(view.hoverMove.cell == sq("e5") && view.hoverMove.number == 3, "the move it answers for");
    check(std::fabs(view.hoverOwnership[sq("e5")] - 0.75f) < 1e-6, "the map arrives per cell");
    check(std::fabs(view.hoverOwnership[sq("a1")] + 0.5f) < 1e-6, "the sign is kept");

    EngineAnalysisView without_move;
    check(parseAnalysis("{\"engine\":\"mcts_nn\",\"best\":\"e5:3\",\"turn\":\"red\""
                        ",\"hover_ownership\":" + map + "}",
                        without_move, &error),
          "a map with no move still parses");
    check(!without_move.hasHoverOwnership, "but it is not used: nothing names the move");

    EngineAnalysisView partial;
    check(parseAnalysis("{\"engine\":\"mcts_nn\",\"best\":\"e5:3\",\"turn\":\"red\""
                        ",\"hover\":\"e5:3\",\"hover_ownership\":[0.1,0.2]}",
                        partial, &error),
          "a partial array still parses as an analysis");
    check(!partial.hasHoverOwnership, "a partial array is refused");

    EngineAnalysisView plain;
    check(parseAnalysis("{\"engine\":\"mcts_nn\",\"best\":\"e5:3\",\"turn\":\"red\"}", plain,
                        &error),
          "an analysis without a hover parses");
    check(!plain.hasHoverOwnership, "and carries no map");
}

void testHoverMoveDetails() {
    const char* payload =
        R"({"engine":"mcts","best":"e5:3","hover":"e5:3",)"
        R"("cells":[{"cell":"e5","number":3,"winrate":0.62,"visits":80,)"
        R"("score":1.5,"has_score":true,"proven":false,"move_count":3,"proven_count":1}],)"
        R"("hover_moves":[)"
        R"({"number":1,"has_data":true,"proven":true,"winrate":0.0,"visits":0,"score":-4.0,"has_score":true},)"
        R"({"number":3,"has_data":true,"proven":false,"winrate":0.62,"visits":80,"score":1.5,"has_score":true},)"
        R"({"number":7,"has_data":false,"proven":false,"winrate":0.5,"visits":0,"score":0.0,"has_score":false}]})";
    EngineAnalysisView view;
    check(parseAnalysis(payload, view, nullptr), "hover move details parse");
    check(view.cells[sq("e5")].moveCount == 3 &&
              view.cells[sq("e5")].provenCount == 1,
          "the main mark carries the cell's proof counts");
    check(view.hasHoverMoves && !view.hasHoverOwnership,
          "number details do not depend on ownership");
    check(view.hoverMove == Move(sq("e5"), 3) && view.hoverMoves.size() == 3,
          "details retain the cell identity");
    check(view.hoverMoves[0].proven && view.hoverMoves[0].averageScore == -4.0,
          "a solved number keeps its exact result");
    check(!view.hoverMoves[1].proven && view.hoverMoves[1].visits == 80,
          "an estimated number keeps its MCTS result");
    check(!view.hoverMoves[2].hasData && !view.hoverMoves[2].hasScore &&
              view.hoverMoves[2].move.number == 7,
          "an unvisited legal number is present without invented data");

    EngineAnalysisView unidentified;
    check(parseAnalysis(R"({"engine":"mcts","hover_moves":[{"number":1,"has_data":false}]})",
                        unidentified, nullptr),
          "details without a hover identity still parse");
    check(!unidentified.hasHoverMoves && unidentified.hoverMoves.empty(),
          "details without a cell identity are not used");

    // The snapshot carries every published cell's number list.  This is what the
    // Ctrl-hover card reads out of the window's cache -- no hover needed.
    EngineAnalysisView snapshot;
    check(parseAnalysis(
              R"({"engine":"mcts","best":"e5:3","turn":"red","visits":80,)"
              R"("cells":[{"cell":"e5","number":3,"winrate":0.62,"visits":80,"score":1.5,)"
              R"("has_score":true,"proven":false,"move_count":3,"proven_count":1,)"
              R"("numbers":[)"
              R"({"number":1,"has_data":true,"proven":true,"winrate":0.0,"visits":0,"score":-4.0,"has_score":true},)"
              R"({"number":3,"has_data":true,"proven":false,"winrate":0.62,"visits":80,"score":1.5,"has_score":true},)"
              R"({"number":7,"has_data":false,"proven":false,"winrate":0.5,"visits":0,"score":0.0,"has_score":false}]}]})",
              snapshot, nullptr),
          "a snapshot's cell numbers parse without any hover");
    check(!snapshot.hasCell[sq("i1")], "cells the engine did not publish stay absent");
    const auto& nums = snapshot.cells[sq("e5")].numbers;
    check(nums.size() == 3, "all three legal numbers are kept");
    check(nums[0].move == Move(sq("e5"), 1) && nums[0].proven && nums[0].hasScore &&
              nums[0].averageScore == -4.0,
          "a solved number keeps its exact result in the cached list");
    check(nums[1].move == Move(sq("e5"), 3) && !nums[1].proven && nums[1].visits == 80,
          "an estimated number keeps its MCTS result");
    check(nums[2].move == Move(sq("e5"), 7) && !nums[2].hasData && !nums[2].hasScore,
          "a legal but unvisited number is present with hasData=false");
    check(view.cells[sq("e5")].numbers.empty(),
          "hover_moves alone does not invent a cached number list");
}

void testSearchOnlyAnalysis() {
    // A traditional alpha-beta search publishes best/PV/nodes/depth/score and
    // nothing else.  The parser must keep those fields and must not turn the
    // missing MCTS data into a zero-valued candidate or cell.
    const char* payload =
        R"({"engine":"shuyi_prob","mode":"v4","turn":"red","backend":"cpu",)"
        R"("visits":1500,"nodes":1500,"depth":4,"proven":false,"has_score":true,)"
        R"("score":1.636,"best":"b2:9","elapsed_ms":18,)"
        R"("pv":["b2:9","f4:1","g3:2","d3:1"]})";
    EngineAnalysisView view;
    std::string error;
    check(parseAnalysis(payload, view, &error), "search-only info parses");
    check(view.valid && view.best.cell == sq("b2") && view.best.number == 9, "best move");
    check(view.mode == "v4", "engine mode");
    check(view.nodes == 1500 && view.visits == 1500, "search amount");
    check(view.depth == 4, "search depth");
    check(view.hasScore && view.averageScore == 1.636, "search score");
    check(view.pv == "b2:9,f4:1,g3:2,d3:1", "principal variation");
    check(view.pvLine.size() == 4 && view.pvLine[0] == view.best &&
              view.pvLine[1] == Move(sq("f4"), 1),
          "principal variation is parsed for the hover preview");
    check(view.candidates.empty(), "no invented candidate rows");
    check(rankAnalysisCells(view, Position{}).empty(), "no invented board cells");
}

// The last position of every game: decided, no move to recommend, and still an
// analysis -- it is what the board draws the final map from.  Reading it as "no
// analysis" is why the finished position used to show no ownership at all.
void testFinishedPosition() {
    const char* payload =
        R"({"engine":"mcts_nn","turn":"black","backend":"cuda","visits":0,"nodes":0,)"
        R"("depth":0,"proven":true,"has_score":true,"score":-1.0,"winrate":0.0,)"
        R"("elapsed_ms":0,"ownership":[1.0,-1.0,0.0]})";
    EngineAnalysisView view;
    std::string error;
    check(parseAnalysis(payload, view, &error), "a finished position parses");
    check(!view.best.valid(), "there is no move to play");
    check(view.proven && view.hasScore && view.score == -1, "the result is the analysis");
    check(view.valid, "a decided position still answers for the board");
}

void testBrokenInput() {    EngineAnalysisView view;
    std::string error;
    check(!parseAnalysis("{\"engine\":", view, &error), "truncated JSON must fail");
    check(!error.empty(), "the failure has a reason");
    check(!parseAnalysis("not json", view, &error), "garbage must fail");
    check(!parseAnalysis("[]", view, &error), "an array is not an analysis");
}

void testMoveTokens() {
    check(parseMoveToken("e5:3").cell == sq("e5"), "compact move");
    check(parseMoveToken("e5 3").cell == sq("e5"), "protocol move");
    check(!parseMoveToken("pass").valid(), "pass is not a placement");
    check(!parseMoveToken("none").valid(), "none is not a move");
    check(!parseMoveToken("e5:10").valid(), "number out of range");
    check(!parseMoveToken("z9:1").valid(), "cell out of board");
}

void testEveryProvenMarkIsVisible() {
    EngineAnalysisView view;
    view.valid = true;
    view.best = Move(sq("a1"), 1);
    const int ordinary[] = {sq("b1"), sq("c1"), sq("d1"), sq("e1"),
                            sq("f1"), sq("g1"), sq("h1")};
    for (int i = 0; i < 7; ++i) {
        view.hasCell[ordinary[i]] = true;
        CellAnalysisView& cell = view.cells[ordinary[i]];
        cell.move = Move(ordinary[i], 1);
        cell.hasData = true;
        cell.visits = 1000 - i * 10;
        cell.winrate = 0.95 - i * 0.01;
    }
    view.cells[sq("h1")].visits = 1;
    view.cells[sq("h1")].winrate = 0.01;
    // A proven loss also remains visible at zero visits.
    view.hasCell[sq("i9")] = true;
    CellAnalysisView& loss = view.cells[sq("i9")];
    loss.move = Move(sq("i9"), 1);
    loss.hasData = true;
    loss.proven = true;
    loss.hasScore = true;
    loss.visits = 0;
    loss.winrate = 0.0;
    loss.averageScore = -6.0;

    const auto ranked = rankAnalysisCells(view, Position{});
    const auto visible = visibleAnalysisMarks(view, ranked);
    check(std::find(visible.begin(), visible.end(), sq("i9")) != visible.end(),
          "every proven cell is visible regardless of win rate, visits or rank");
    check(std::find(visible.begin(), visible.end(), sq("h1")) != visible.end(),
          "even one visit keeps a low-winrate result visible");
    check(visible.size() == 8, "no visited or proven mark is hidden by a display budget");
}

// The board marker reports the chosen number, not the whole cell.  Hiding its
// visits needs every legal number at that cell to be proven; a proven
// recommendation on a partially proven cell still has estimates around it.
void testFullyProvenCellPredicate() {
    CellAnalysisView partial;
    partial.proven = true;
    partial.visits = 500;
    partial.moveCount = 3;
    partial.provenCount = 2;
    partial.numbers.resize(3);
    partial.numbers[0].proven = true;
    partial.numbers[1].proven = true;
    partial.numbers[2].hasData = true;
    partial.numbers[2].visits = 90;
    check(!analysisCellFullyProven(partial),
          "a proven recommendation with one unproven number is still a partial cell");

    partial.provenCount = 3;
    partial.numbers[2].proven = true;
    partial.numbers[2].visits = 0;
    check(analysisCellFullyProven(partial), "all numbers proven is a fully proven cell");

    CellAnalysisView oldRecord = partial;
    oldRecord.numbers.clear();
    check(analysisCellFullyProven(oldRecord), "the counts alone can identify a fully proven record");
    oldRecord.provenCount = 2;
    check(!analysisCellFullyProven(oldRecord), "the counts alone keep a partial cell from hiding visits");

    CellAnalysisView onlyChosen;
    onlyChosen.proven = true;
    check(!analysisCellFullyProven(onlyChosen),
          "a proven recommendation without a complete number list is not assumed to prove the cell");
}

} // namespace

int main() {
    testAnalysis();
    testExactAnalysisCells();
    testRankAnalysisCells();
    testRankTiedAnalysisCells();
    testDistinctSymmetricCells();
    testDiagonalSymmetry();
    testAnalysisReplaces();
    testOwnership();
    testHoverOwnership();
    testHoverMoveDetails();
    testSearchOnlyAnalysis();
    testFinishedPosition();
    testBrokenInput();
    testMoveTokens();
    testEveryProvenMarkIsVisible();
    testFullyProvenCellPredicate();
    if (failures == 0) std::printf("engine view tests passed\n");
    return failures == 0 ? 0 : 1;
}
