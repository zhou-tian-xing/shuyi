// Unit tests for the record tree: navigation, variation reuse, deletion, the
// saved text, and the colour delta the tree view draws from.
//
// These are the rules the window depends on and that nothing else checks: a tree
// that quietly loses a branch, or loses the analysis of one, cannot be seen in a
// screenshot.
#include "game_record.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

using namespace shuyi;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::printf("FAIL %s\n", what);
    ++failures;
}

Move moveAt(const char* label) {
    Move move;
    parseMoveLabel(label, move);
    return move;
}

EngineAnalysisView evaluated(double winrate, double score = 0.0) {
    EngineAnalysisView view;
    view.valid = true;
    view.winrate = winrate;
    view.averageScore = score;
    view.hasScore = true;
    view.visits = 100;
    return view;
}

void testNavigation() {
    GameRecord record;
    check(record.count() == 1, "a fresh record is just the root");
    check(record.depth(0) == 0, "the root is depth 0");
    check(record.up() == -1, "there is nothing above the root");
    check(record.down() == -1, "there is nothing below the root");

    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    check(record.count() == 3, "two moves make three nodes");
    check(record.current() == b, "the last move is current");
    check(record.depth(b) == 2, "depth counts the plies");
    check(record.line(b) == std::vector<int>({a, b}), "the line is root -> node");
    check(record.up() == a, "up goes to the parent");
    check(record.up() == 0, "up again reaches the root");
    check(record.down() == a, "down follows the trunk");
    check(record.select(b) == b, "select moves to a node");
    check(record.select(99) == b, "select ignores an unknown node");
}

void testVariationReuse() {
    GameRecord record;
    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    record.setAnalysis(b, evaluated(0.75));
    // A different move at the same node is a new branch, not a replacement.
    const int c = record.play(a, moveAt("c3-1"));
    check(record.childrenOf(a).size() == 2, "two children at the branch point");
    check(record.childrenOf(a).front() == b, "the trunk stays first");
    check(record.current() == c, "the new move becomes current");

    // Replaying the trunk reaches the *same* node again: the cached analysis is
    // the reason the tree exists, so it must survive the detour.
    check(record.play(a, moveAt("b2-5")) == b, "an existing move reuses its node");
    check(record.count() == 4, "no duplicate node was created");
    check(record.node(b).analysis.valid && record.node(b).analysis.winrate == 0.75,
          "the reused node keeps its analysis");

    // The trunk is the line played first, and Down follows it.
    record.select(a);
    check(record.down() == b, "down follows the first child");
    check(record.line(b) == std::vector<int>({a, b}), "the trunk's line");
}

void testErase() {
    GameRecord record;
    // The empty board has an analysis of its own; deleting a move must not take it.
    record.setAnalysis(0, evaluated(0.61, 1.5));
    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    record.play(b, moveAt("c3-1"));
    const int other = record.play(a, moveAt("d4-7"));
    record.setAnalysis(other, evaluated(0.9));
    // Ids are remapped by the rebuild, so the assertions go through the tree, not
    // through an id captured before the delete.
    check(!record.erase(0), "the root cannot be deleted");
    check(record.erase(b), "a branch can be deleted");
    check(record.count() == 3, "the whole subtree went with it");  // root, a4-2, d4-7
    const int parent = record.current();
    check(record.node(parent).move == moveAt("a4-2"), "the parent becomes current");
    check(record.depth(parent) == 1, "and it is the move above the deleted one");
    check(record.childrenOf(parent).size() == 1, "the surviving branch keeps its place");
    const int survivor = record.childrenOf(parent).front();
    check(record.node(survivor).move == moveAt("d4-7"), "the surviving node is unchanged");
    check(record.node(survivor).analysis.valid, "and keeps its analysis");
    check(record.node(0).analysis.valid, "the root keeps its analysis");
    check(std::fabs(record.node(0).analysis.winrate - 0.61) < 1e-9, "the root's numbers are its own");
}

void testSaveLoad() {
    GameRecord record;
    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    // An analysis rich enough to exercise every field the file carries: a proven
    // verdict, a score, a cell with its own margin, and a candidate.
    EngineAnalysisView view = evaluated(0.62, 1.5);
    view.visits = 1200;
    view.nodes = 2400000;
    view.depth = 5;
    view.elapsedMs = 950;
    view.backend = "cuda";
    view.kind = "mcts_nn";
    view.mode.clear();
    view.turn = "red";
    view.pv = "b2:5,c3:4";
    view.best = moveAt("b2-5");
    view.hasValueUncertainty = true;
    view.valueUncertainty = 0.12;
    CellAnalysisView cell;
    cell.move = moveAt("b2-5");
    cell.winrate = 0.62;
    cell.visits = 1200;
    cell.averageScore = 1.5;
    cell.hasData = true;
    cell.hasScore = true;
    cell.moveCount = 4;
    cell.provenCount = 1;
    cell.line = {moveAt("b2-5"), moveAt("c3-4")};
    view.cells[cell.move.cell] = cell;
    view.hasCell[cell.move.cell] = true;
    CellAnalysisView solved;
    solved.move = moveAt("c3-4");
    solved.winrate = 1.0;
    solved.proven = true;
    solved.hasData = true;
    solved.hasScore = true;
    solved.averageScore = 7.0;
    solved.moveCount = 3;
    solved.provenCount = 3;
    view.cells[solved.move.cell] = solved;
    view.hasCell[solved.move.cell] = true;
    AnalysisCandidateView candidate;
    candidate.move = moveAt("b2-5");
    candidate.winrate = 0.62;
    candidate.visits = 1200;
    candidate.averageScore = 1.5;
    view.candidates.push_back(candidate);
    record.setAnalysis(a, view);
    record.setAnalysis(b, evaluated(0.6, 2.0));
    record.play(a, moveAt("c3-1"));            // a variation beside the trunk
    record.play(b, moveAt("d4-7"));
    const std::string text = record.save(Ruleset::Blocking);
    check(text.find("#node a4:2 wr 0.6200") != std::string::npos,
          "the analysis is written with its move path");
    check(text.find(" winrate_se 0.12000") != std::string::npos,
          "the model's value uncertainty is written with the analysis");
    check(text.find("#cell a4:2 b2:5 0.6200 1200") != std::string::npos, "cells are written");

    GameRecord loaded;
    Ruleset ruleset = Ruleset::Classic;
    std::string error;
    check(loaded.load(text, &ruleset, &error), "a saved record loads back");
    check(ruleset == Ruleset::Blocking, "the rule set travels with the record");
    check(loaded.count() == record.count(), "every node came back");
    // Structure: root -> a4-2, then two children (b2-5 trunk, c3-1 variation),
    // and b2-5 has d4-7 under it.
    const int root = loaded.root();
    check(loaded.childrenOf(root).size() == 1, "one first move");
    const int first = loaded.childrenOf(root).front();
    check(loaded.node(first).move == moveAt("a4-2"), "the first move survives");
    check(loaded.childrenOf(first).size() == 2, "the variation survives");
    const int trunk = loaded.childrenOf(first).front();
    check(loaded.node(trunk).move == moveAt("b2-5"), "the trunk is still first");
    check(loaded.childrenOf(trunk).size() == 1 &&
              loaded.node(loaded.childrenOf(trunk).front()).move == moveAt("d4-7"),
          "the continuation under the trunk survives");
    check(loaded.node(loaded.childrenOf(first).back()).move == moveAt("c3-1"),
          "the variation is still a sibling");
    // The analysis came back with it, on the right nodes.
    const EngineAnalysisView& back = loaded.node(first).analysis;
    check(back.valid, "the analysis survives");
    check(back.visits == 1200 && back.nodes == 2400000 && back.elapsedMs == 950,
          "effort survives");
    check(back.depth == 5, "depth survives");
    check(back.kind == "mcts_nn" && back.mode.empty() && back.turn == "red" &&
              back.pv == "b2:5,c3:4",
          "the engine, its mode, the turn and the line survive");
    check(std::fabs(back.winrate - 0.62) < 1e-9 && back.hasScore &&
              std::fabs(back.averageScore - 1.5) < 1e-9,
          "the verdict survives");
    check(back.hasValueUncertainty &&
              std::fabs(back.valueUncertainty - 0.12) < 1e-9,
          "the model's value uncertainty survives");
    check(back.backend == "cuda" && back.best == moveAt("b2-5"), "backend and best move survive");
    check(back.hasCell[cell.move.cell] && back.cells[cell.move.cell].visits == 1200,
          "a cell survives");
    check(back.cells[cell.move.cell].line.size() == 2 &&
              back.cells[cell.move.cell].line[1] == moveAt("c3-4"),
          "the line after a move survives, so a saved game can still preview it");
    check(back.cells[cell.move.cell].moveCount == 4 &&
              back.cells[cell.move.cell].provenCount == 1,
          "a cell's partial proof badge survives");
    check(back.hasCell[solved.move.cell] && back.cells[solved.move.cell].proven &&
              std::fabs(back.cells[solved.move.cell].averageScore - 7.0) < 1e-9,
          "a solved cell keeps its exact margin");
    check(back.cells[solved.move.cell].moveCount == 3 &&
              back.cells[solved.move.cell].provenCount == 3 &&
              back.cells[solved.move.cell].line.empty(),
          "proof counts survive without inventing a hover line");
    check(back.candidates.size() == 1 && back.candidates.front().move == moveAt("b2-5"),
          "candidates survive");
    check(loaded.node(trunk).analysis.valid, "the other analysed node came back too");
    // The text is canonical: saving the loaded tree gives the same bytes.
    check(loaded.save(Ruleset::Blocking) == text, "save/load round trips to the same text");
    // Loading starts at the end of the main line, not at the last token read.
    check(loaded.current() == loaded.childrenOf(trunk).front(),
          "the current node is the end of the trunk");

    // The file is still readable by a reader that knows only the moves: the
    // analysis lines are comments, so dropping them gives the old record.
    std::string plain;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.rfind("#node ", 0) == 0 || line.rfind("#cell ", 0) == 0 ||
            line.rfind("#cand ", 0) == 0) {
            continue;
        }
        plain += line;
        plain += "\n";
    }
    GameRecord noAnalysis;
    check(noAnalysis.load(plain, nullptr, &error), "the same file loads without its analysis");
    check(noAnalysis.count() == record.count() && !noAnalysis.node(first).analysis.valid,
          "the moves are all there and no analysis is invented");

    GameRecord broken;
    check(!broken.load("a4-2 (b2-5", nullptr, &error), "an unbalanced '(' is refused");
    check(!error.empty(), "the refusal has a reason");
    check(!broken.load("a4-2 zz-1", nullptr, &error), "a bad move is refused");
    check(!broken.load("# nothing here\n", nullptr, &error), "an empty record is refused");
    check(broken.load("#node a4:2 wr 0.5\nmoves a4:2\n", nullptr, &error),
          "an analysis line for a move in the record is accepted");
    check(!broken.load("moves a4:2\n#node b2:5 wr 0.5\n", nullptr, &error),
          "an analysis line for a move that is not there is refused");

    // A bare move list without a header is accepted.
    GameRecord bare;
    check(bare.load("a4-2 b2-5", nullptr, &error), "a bare move list loads");
    check(bare.count() == 3, "three nodes from two moves");
}

void testPasses() {
    GameRecord record;
    const int a = record.play(0, moveAt("pass"));
    check(record.node(a).move == moveAt("pass"), "a pass is a move");
    check(record.save(Ruleset::Blocking).find("pass") != std::string::npos,
          "a pass is written out");
    GameRecord loaded;
    check(loaded.load(record.save(Ruleset::Blocking), nullptr, nullptr), "a pass loads back");
    check(loaded.node(loaded.childrenOf(0).front()).move == moveAt("pass"), "and stays a pass");
}

void testMoveVerdict() {
    GameRecord record;
    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    // The mover is Red: the position was worth 0.7 to Red, and after the move Black
    // is to move with 0.25, i.e. Red has 0.75.  The margin went from +2 to +1.5.
    record.setAnalysis(a, evaluated(0.7, 2.0));
    record.setAnalysis(b, evaluated(0.25, -1.5));

    MoveVerdict verdict;
    check(moveVerdict(record.node(a), record.node(b), &verdict), "both sides have numbers");
    check(std::fabs(verdict.winrate - 0.05) < 1e-9, "the mover's win rate rose by five points");
    check(verdict.hasScore && std::fabs(verdict.score + 0.5) < 1e-9,
          "the mover's margin fell by half a point");

    record.setAnalysis(b, evaluated(0.9, -1.5));
    check(moveVerdict(record.node(a), record.node(b), &verdict), "still computable");
    check(std::fabs(verdict.winrate + 0.6) < 1e-9, "a losing move is negative");

    // What the parent's search predicted for that particular move is not the
    // baseline: the question is what the move did to the position.
    EngineAnalysisView predicted = evaluated(0.7, 2.0);
    AnalysisCandidateView candidate;
    candidate.move = moveAt("b2-5");
    candidate.winrate = 0.4;
    predicted.candidates.push_back(candidate);
    record.setAnalysis(a, predicted);
    record.setAnalysis(b, evaluated(0.25, -1.5));
    check(moveVerdict(record.node(a), record.node(b), &verdict), "a candidate does not disturb it");
    check(std::fabs(verdict.winrate - 0.05) < 1e-9, "the forecast is not the baseline");

    // A position without a score makes the score delta unknown, not zero.
    record.setAnalysis(b, evaluated(0.25));
    EngineAnalysisView scoreless = evaluated(0.7, 2.0);
    scoreless.hasScore = false;
    record.setAnalysis(a, scoreless);
    check(moveVerdict(record.node(a), record.node(b), &verdict), "a scoreless pair still has a rate");
    check(!verdict.hasScore, "no score on both sides, no score delta");

    record.setAnalysis(b, EngineAnalysisView{});
    check(!moveVerdict(record.node(a), record.node(b), &verdict), "no child analysis, no verdict");
    record.setAnalysis(b, evaluated(0.25, -1.5));
    record.setAnalysis(a, EngineAnalysisView{});
    check(!moveVerdict(record.node(a), record.node(b), &verdict), "no parent analysis, no verdict");
}

void testMainLine() {
    GameRecord record;
    const int a = record.play(0, moveAt("a4-2"));
    const int b = record.play(a, moveAt("b2-5"));
    const int last = record.play(b, moveAt("c3-1"));
    const int variation = record.play(a, moveAt("e5-4"));
    // The chart draws one column per entry of this list.  Standing at a move that
    // is not the last one has to cover the rest of the game *once*: appending the
    // tail to a list that already reaches the end drew it twice.
    check(record.mainLine(a) == std::vector<int>({a, b, last}), "the line runs to the end of the game");
    check(record.mainLine(b) == std::vector<int>({a, b, last}), "from a later node the tail is the same");
    check(record.mainLine(last) == std::vector<int>({a, b, last}), "a leaf is the whole line");
    check(record.mainLine(variation) == std::vector<int>({a, variation}),
          "a variation ends its own line");
    check(record.mainLine(0) == std::vector<int>({a, b, last}), "the root starts at the first move");
    check(record.mainLine(99).empty(), "an unknown node has no line");

    const std::vector<int> line = record.mainLine(a);
    bool repeated = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        for (std::size_t j = i + 1; j < line.size(); ++j) repeated = repeated || line[i] == line[j];
    }
    check(!repeated, "no node appears twice in the line");
}

void testVerdictCost() {
    MoveVerdict verdict;
    verdict.winrate = -0.20;
    check(std::fabs(verdictCost(verdict) - 1.0) < 1e-9, "twenty points of win rate is one red");
    verdict.winrate = -0.40;
    check(std::fabs(verdictCost(verdict) - 2.0) < 1e-9, "forty points is purple");
    verdict.winrate = -0.10;
    check(std::fabs(verdictCost(verdict) - 0.5) < 1e-9, "ten points is half a red, not a red");
    verdict.winrate = 0.10;
    check(verdictCost(verdict) == 0.0, "a gain costs nothing");

    // The margin is its own ramp, and the worse of the two decides: a move can hold
    // the win rate and still be red.
    verdict.winrate = -0.02;
    verdict.hasScore = true;
    verdict.score = -5.0;
    check(std::fabs(verdictCost(verdict) - 1.0) < 1e-9, "five points of margin is red on its own");
    verdict.score = -10.0;
    check(std::fabs(verdictCost(verdict) - 2.0) < 1e-9, "ten points of margin is purple");
    verdict.score = -1.0;
    check(std::fabs(verdictCost(verdict) - 0.2) < 1e-9, "the worse measurement wins");
    verdict.hasScore = false;
    check(std::fabs(verdictCost(verdict) - 0.1) < 1e-9, "no score, no margin ramp");
    verdict.winrate = -0.55;
    check(std::fabs(verdictCost(verdict) - 2.0) < 1e-9, "the ramp stops at purple");
}

void testLabels() {
    check(moveLabel(moveAt("a4-2")) == L"a4-2", "the record spells a move a4-2");
    check(moveProtocolText(moveAt("a4-2")) == "a4:2", "the protocol spells it a4:2");
    check(moveLabel(moveAt("pass")) == L"pass", "a pass is spelled pass");
    Move move;
    check(parseMoveLabel("a4:2", move) && move == moveAt("a4-2"), "the protocol form parses");
    check(!parseMoveLabel("a4", move), "a move without a number is refused");
    check(!parseMoveLabel("a4-0", move), "number 0 is refused");
}

void testPlayers() {
    // Who played each side is optional metadata: the window writes what it knows
    // when a game starts, the file keeps it, and a record that predates the lines
    // simply has neither.
    GameRecord record;
    record.play(0, moveAt("a4-2"));
    record.setPlayers("you (red)", "tf2-b4c128nbt-s721707.bin");
    const std::string text = record.save(Ruleset::NoPass);
    check(text.find("#red you (red)\n") != std::string::npos, "the red side is written");
    check(text.find("#black tf2-b4c128nbt-s721707.bin\n") != std::string::npos,
          "the black side is written");

    GameRecord loaded;
    Ruleset ruleset = Ruleset::Classic;
    std::string error;
    check(loaded.load(text, &ruleset, &error), "a record with players loads");
    check(loaded.redName() == "you (red)" && loaded.blackName() == "tf2-b4c128nbt-s721707.bin",
          "both names come back whole, spaces included");

    // A record from before these lines existed: no `#red` / `#black`, so both stay
    // empty and the window draws nothing rather than guessing.
    const std::string without =
        "# shuyi record v2\nruleset nopass\nmoves a4:2 b2:5\n";
    GameRecord old;
    check(old.load(without, &ruleset, &error), "an older record still loads");
    check(old.redName().empty() && old.blackName().empty(), "an older record has no players");

    // One side can be known without the other: a human game against an engine that
    // was started before the window knew which model it would load.
    GameRecord half;
    check(half.load("# shuyi record v2\nruleset nopass\n#red you\nmoves a4:2\n", &ruleset,
                    &error),
          "a half-annotated record loads");
    check(half.redName() == "you" && half.blackName().empty(), "only the side that was set");

    // Loading clears whatever the record held before: a second load must not keep
    // the first file's names.
    check(half.load(without, &ruleset, &error), "a second load works");
    check(half.redName().empty() && half.blackName().empty(), "loading forgets the old names");
}

// A traditional search has no win rate.  Saving it must not turn the view's
// default 0.5 into a number the engine never sent, while the fields it did send
// (best, line, depth, mode) have to survive a round trip.
void testSaveSearchOnlyAnalysis() {
    GameRecord record;
    const int first = record.play(0, moveAt("a4-2"));
    EngineAnalysisView view = evaluated(0.5, 1.0);
    view.kind = "shuyi_prob";
    view.mode = "v4";
    view.turn = "black";
    view.depth = 4;
    view.visits = 1500;
    view.nodes = 1500;
    view.elapsedMs = 18;
    view.pv = "b2:5,c3:4";
    view.best = moveAt("b2-5");
    record.setAnalysis(first, view);

    const std::string text = record.save(Ruleset::NoPass);
    check(text.find("#node a4:2 wr ") == std::string::npos,
          "a search-only analysis does not write a win rate it never had");
    check(text.find("engine shuyi_prob") != std::string::npos, "the engine name is saved");
    check(text.find("mode v4") != std::string::npos, "the traditional mode is saved");
    check(text.find("depth 4") != std::string::npos, "the search depth is saved");
    check(text.find("pv b2:5,c3:4") != std::string::npos, "the principal variation is saved");

    GameRecord loaded;
    Ruleset ruleset = Ruleset::NoPass;
    std::string error;
    check(loaded.load(text, &ruleset, &error), "a search-only record loads back");
    const EngineAnalysisView& back = loaded.node(loaded.childrenOf(loaded.root()).front()).analysis;
    check(back.valid && back.kind == "shuyi_prob" && back.mode == "v4" && back.depth == 4,
          "the search-only analysis keeps its engine and depth");
    check(back.pv == "b2:5,c3:4" && back.best == moveAt("b2-5"),
          "the line and best move keep the search panel populated");
    check(back.pvLine.size() == 2 && back.pvLine[0] == moveAt("b2-5") &&
              back.pvLine[1] == moveAt("c3-4"),
          "the loaded line is available to the hover preview");
}

} // namespace

int main() {
    // `SHUYI_TEST_TRACE=1` names each test before it runs, so a crash points at
    // the test that caused it.
    const bool trace = std::getenv("SHUYI_TEST_TRACE") != nullptr;
    const auto step = [&](const char* name) {
        if (trace) std::fprintf(stderr, "[test] %s\n", name);
    };
    step("navigation");
    testNavigation();
    step("variation reuse");
    testVariationReuse();
    step("erase");
    testErase();
    step("save/load");
    testSaveLoad();
    testSaveSearchOnlyAnalysis();
    step("passes");
    testPasses();
    step("move verdict");
    testMoveVerdict();
    step("main line");
    testMainLine();
    step("verdict cost");
    testVerdictCost();
    step("labels");
    testLabels();
    step("players");
    testPlayers();
    if (failures == 0) std::printf("game record tests passed\n");
    return failures == 0 ? 0 : 1;
}
