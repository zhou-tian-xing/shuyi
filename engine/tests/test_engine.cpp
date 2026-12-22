#include "shuyi/endgame.h"
#include "shuyi/engine.h"
#include "shuyi/nn.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace shuyi;

namespace {
int failures = 0;
// These tests exercise the base game (scoring, witnesses), which is rule-set
// independent; the placements they use are only legal under Classic.
inline Position classicStart() {
    Position position;
    position.setRuleset(Ruleset::Classic);
    return position;
}

void checkImpl(bool condition, const char* expression, int line) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL line " << line << ": " << expression << "\n";
    }
}
#define CHECK(expr) checkImpl((expr), #expr, __LINE__)

EngineOptions optionsFor(std::uint64_t seed) {
    EngineOptions options;
    options.seed = seed;
    options.mctsMaxChildren = 24;
    options.aValue = 1.0;
    return options;
}

// A rating must spend the same search effort on every machine, so every engine
// kind has to honour a visit budget instead of a clock.
// A finished game has an exact result, and near the end the search must reach
// those results instead of trusting the network.  Two things are asserted:
//   * early positions with a head-less network report "no score" (the old code
//     invented one with a +-73 point linear map and the UI showed -15 on an
//     empty board);
//   * with two plies left the search reaches terminals, so a score exists even
//     without a score head.
void testEndgameExactScore() {
    const std::string headless = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";
    Position opening = classicStart();

    EngineOptions options = optionsFor(4242);
    options.nnModelPath = headless;
    options.nnValueBlend = 1.0;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest request;
    request.visits = 128;
    const Analysis early = engine->search(opening, request);
    CHECK(early.valid);
    CHECK(!early.hasScore);           // no score head, no terminal: no score at all
    CHECK(early.averageScore == 0.0); // and certainly not a fabricated one

    // Walk a legal game down to two plies left.
    Position late = classicStart();
    std::uint64_t seed = 99;
    while (kTotalMoves - late.ply() > 2) {
        const std::vector<Move> moves = late.legalMoves();
        CHECK(!moves.empty());
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    CHECK(kTotalMoves - late.ply() == 2);

    EngineOptions lateOptions = optionsFor(4243);
    lateOptions.nnModelPath = headless;
    lateOptions.nnValueBlend = 1.0;
    auto lateEngine = makeEngine(EngineKind::MctsNn, lateOptions);
    SearchRequest lateRequest;
    lateRequest.visits = 300;
    const Analysis finish = lateEngine->search(late, lateRequest);
    CHECK(finish.valid);
    CHECK(late.isLegal(finish.best));
    CHECK(finish.hasScore);
}

// A search must never report a hard 1.0/0.0 value for an unsolved position.  The
// old tree-size cap did exactly that: once the cap was reached it scored the leaf
// with rawScore() as if the game were over, which produced a solid 100% win at
// ~35k visits on an empty board.  There is no cap any more, so this pins the
// invariant instead: without a proof, values stay samples.
void testNoHardValueWithoutProof() {
    const std::string headless = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";
    EngineOptions options = optionsFor(24680);
    options.nnModelPath = headless;
    options.nnValueBlend = 1.0;  // value head only: it cannot output exactly 1.0 here
    auto engine = makeEngine(EngineKind::MctsNn, options);
    // classicStart(), not a default Position: the fixture is a classic model and
    // the product default is nopass, where the search would ignore the model and
    // fall back to rollouts -- which still has a score, so this test would pass
    // while measuring nothing it says it measures.
    Position opening = classicStart();
    SearchRequest request;
    request.timeLimitMs = 0;
    request.visits = 600;
    const Analysis analysis = engine->search(opening, request);
    CHECK(analysis.valid);
    CHECK(opening.isLegal(analysis.best));
    CHECK(!analysis.proven);
    CHECK(analysis.winrate < 0.999);
    CHECK(analysis.winrate > 0.001);
    for (const CellAnalysis& info : analysis.cells) {
        CHECK(!info.proven);
        if (info.visits == 0) continue;
        CHECK(info.winrate < 0.999);
        CHECK(info.winrate > 0.001);
        // This network has no score head and nothing here is solved, so there is
        // no score.  Reporting 0.0 would look like an even position (the old
        // behaviour: every cell of a lost position read "0").
        CHECK(!info.hasScore);
    }
}

// Every analysed cell carries the line the search expects after it, and that line
// is legal *at that cell*.  A cell whose move is a symmetry duplicate of a searched
// one reports the representative's line, which was searched on the mirrored
// position: playing the line out is the only way to check that it was mapped back,
// and a preview drawn from there would otherwise put stones on the wrong squares.
void testCellLine() {
    EngineOptions options = optionsFor(13579);
    auto engine = makeEngine(EngineKind::Mcts, options);
    Position position = classicStart();
    SearchRequest request;
    request.timeLimitMs = 0;
    request.visits = 400;
    const Analysis analysis = engine->search(position, request);
    CHECK(analysis.valid);
    CHECK(!analysis.cells.empty());
    int checked = 0;
    for (const CellAnalysis& info : analysis.cells) {
        if (!info.hasData) continue;
        CHECK(!info.pv.empty());
        Position walk = position;
        std::size_t start = 0;
        bool first = true;
        while (start < info.pv.size()) {
            const std::size_t comma = info.pv.find(',', start);
            const std::string token =
                info.pv.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            const std::size_t colon = token.find(':');
            int cell = 0;
            const bool square = colon != std::string::npos &&
                                parseSquare(token.substr(0, colon), cell);
            CHECK(square);
            if (!square) break;
            const int number = std::atoi(token.c_str() + colon + 1);
            const Move move(cell, number);
            if (first) {
                // The hovered move is the first stone of its own preview.
                CHECK(move == info.move);
                first = false;
            }
            CHECK(walk.isLegal(move));
            walk.play(move);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        CHECK(!first);
        ++checked;
    }
    CHECK(checked > 0);
}

// A solved position must return the exact result with the right sign, and it
// must stop spending visits once it is solved.  This is the regression test for
// the sign of the terminal value as it travels back up the tree: a loss that
// propagates as a win shows up here as a win rate of 1.0 on a lost position.
// Plain minimax, written here without alpha-beta so the solver's pruning and its
// sign convention are checked against something that shares no code with it.
double bruteForceScore(Position& position, double aValue) {
    Position terminal = position;
    double total = 0.0;
    if (position.gameOver()) {
        total = terminal.finalScore(aValue);
        return position.sideToMove() == Player::Red ? total : -total;
    }
    const std::vector<Move> moves = position.searchMoves();
    if (moves.empty()) {
        total = terminal.finalScore(aValue);
        return position.sideToMove() == Player::Red ? total : -total;
    }
    double best = -1e18;
    for (const Move& move : moves) {
        Position child = position;
        child.play(move);
        best = std::max(best, -bruteForceScore(child, aValue));
    }
    return best;
}

// A deterministic legal game prefix that leaves `plies` stones in hand.
Position randomLate(int plies, std::uint64_t seed, Ruleset ruleset = Ruleset::NoPass) {
    Position late;
    late.setRuleset(ruleset);
    while (kTotalMoves - late.stones() > plies && !late.gameOver()) {
        const std::vector<Move> moves = late.searchMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    return late;
}

// The last plies are solved exactly: every legal move gets its own margin, and the
// number the board shows is the game-theoretic score, not a sample.
void testExactEndgameSolver() {
    int checked = 0;
    for (int game = 0; game < 5; ++game) {
        Position late;
        late.setRuleset(Ruleset::NoPass);
        std::uint64_t seed = 11 + static_cast<std::uint64_t>(game) * 977;
        while (kTotalMoves - late.stones() > 3) {
            const std::vector<Move> moves = late.legalMoves();
            if (moves.empty()) break;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            late.play(moves[seed % moves.size()]);
        }
        if (kTotalMoves - late.stones() > 3) continue;

        const double aValue = 1.0;
        const EndgameSolution solved = solveEndgame(late, aValue);
        CHECK(solved.solved);
        CHECK(!solved.moves.empty());
        CHECK(late.isLegal(solved.best));

        const double expected = bruteForceScore(late, aValue);
        CHECK(std::fabs(solved.score - expected) < 1e-9);
        // Every move's score must match the plain minimax too, not only the best.
        double bestSeen = -1e18;
        for (const EndgameMove& entry : solved.moves) {
            CHECK(late.isLegal(entry.move));
            Position child = late;
            child.play(entry.move);
            const double value = -bruteForceScore(child, aValue);
            CHECK(std::fabs(entry.score - value) < 1e-9);
            bestSeen = std::max(bestSeen, value);
        }
        CHECK(std::fabs(bestSeen - solved.score) < 1e-9);
        // A win is a positive score: if the sign convention were flipped, this
        // would fail on the games that are decided.
        for (const EndgameMove& entry : solved.moves) {
            Position child = late;
            child.play(entry.move);
            if (!child.gameOver()) continue;
            const double total = child.finalScore(aValue);
            const double fromMover = late.sideToMove() == Player::Red ? total : -total;
            CHECK(std::fabs(entry.score - fromMover) < 1e-9);
        }
        ++checked;
    }
    CHECK(checked > 0);
}

// The averaging rule, written out without the solver's walk: at every ply the
// optimal moves share the weight equally, and a finished position contributes its
// own control.  Only usable two plies from the end -- it has no budget.
void bruteForceOwnership(Position& position, double weight, double aValue,
                         std::array<double, kCells>& sum) {
    if (position.gameOver()) {
        for (int cell = 0; cell < kCells; ++cell) {
            sum[static_cast<std::size_t>(cell)] += weight * position.scoreCell(cell);
        }
        return;
    }
    std::vector<std::pair<Move, double>> scored;
    double best = -1e18;
    for (const Move& move : position.searchMoves()) {
        Position child = position;
        CHECK(child.play(move));
        const double value = -bruteForceScore(child, aValue);
        scored.emplace_back(move, value);
        best = std::max(best, value);
    }
    int count = 0;
    for (const auto& entry : scored) {
        if (entry.second >= best - 1e-9) ++count;
    }
    if (count == 0) return;
    const double share = weight / static_cast<double>(count);
    for (const auto& entry : scored) {
        if (entry.second < best - 1e-9) continue;
        CHECK(position.play(entry.first));
        bruteForceOwnership(position, share, aValue, sum);
        position.undo();
    }
}

// A solved position has no single final board: every optimal continuation is as
// good as the others, and they differ in which cells end up whose.  The map is the
// average over them, so it must add up to the exact margin before A, every cell
// must stay a probability-weighted average of +1/0/-1, and the same position must
// always give the same answer.  A finished game has nothing to average.
void testEndgameOwnership() {
    int checked = 0;
    for (int game = 0; game < 4; ++game) {
        Position late;
        late.setRuleset(Ruleset::NoPass);
        std::uint64_t seed = 71 + static_cast<std::uint64_t>(game) * 613;
        while (kTotalMoves - late.stones() > 4) {
            const std::vector<Move> moves = late.legalMoves();
            if (moves.empty()) break;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            late.play(moves[seed % moves.size()]);
        }
        if (kTotalMoves - late.stones() > 4) continue;

        const double aValue = 1.0;
        const EndgameSolution solved = solveEndgame(late, aValue);
        CHECK(solved.solved);
        const EndgameOwnership ownership = solveEndgameOwnership(late, solved, aValue, 400000, 0);
        CHECK(ownership.solved);
        double sum = 0.0;
        for (float value : ownership.cells) {
            CHECK(value >= -1.0f - 1e-6f && value <= 1.0f + 1e-6f);
            sum += value;
        }
        // Absolute (+1 red): the cells add up to the final margin before A.
        const double sign = late.sideToMove() == Player::Red ? 1.0 : -1.0;
        CHECK(std::fabs(sum - (sign * solved.score - aValue)) < 1e-3);
        // Deterministic: a solved position has one answer, not a sample.
        const EndgameOwnership again = solveEndgameOwnership(late, solved, aValue, 400000, 0);
        CHECK(again.solved);
        for (int cell = 0; cell < kCells; ++cell) CHECK(again.cells[cell] == ownership.cells[cell]);
        ++checked;
    }
    CHECK(checked > 0);

    // Two plies from the end the mixture is small enough to write out by hand:
    // every optimal line is enumerated and the answer has to match cell by cell.
    for (int attempt = 0; attempt < 6; ++attempt) {
        Position two;
        two.setRuleset(Ruleset::Classic);
        std::uint64_t seed = 909 + static_cast<std::uint64_t>(attempt) * 7919;
        while (kTotalMoves - two.stones() > 2) {
            const std::vector<Move> moves = two.legalMoves();
            if (moves.empty()) break;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            two.play(moves[seed % moves.size()]);
        }
        if (two.gameOver() || kTotalMoves - two.stones() != 2) continue;
        const double aValue = 1.0;
        const EndgameSolution solved = solveEndgame(two, aValue);
        CHECK(solved.solved);
        const EndgameOwnership ownership = solveEndgameOwnership(two, solved, aValue, 400000, 0);
        CHECK(ownership.solved);
        std::array<double, kCells> expected{};
        bruteForceOwnership(two, 1.0, aValue, expected);
        for (int cell = 0; cell < kCells; ++cell) {
            CHECK(std::fabs(ownership.cells[static_cast<std::size_t>(cell)] -
                            expected[static_cast<std::size_t>(cell)]) < 1e-6);
        }
        break;
    }

    Position done;
    done.setRuleset(Ruleset::Classic);
    while (!done.gameOver()) {
        const std::vector<Move> moves = done.searchMoves();
        if (moves.empty()) break;
        done.play(moves.front());
    }
    CHECK(done.gameOver());
    const EndgameSolution finished = solveEndgame(done, 1.0);
    CHECK(finished.solved);
    const EndgameOwnership map = solveEndgameOwnership(done, finished, 1.0, 400000, 0);
    CHECK(map.solved);
    for (int cell = 0; cell < kCells; ++cell) {
        CHECK(map.cells[cell] == static_cast<float>(done.scoreCell(cell)));
    }
}

// A model whose ownership head learned nothing (every cell 0.5).  A solved
// position must not publish that, and a hover over a move must be the solver's map
// read in the frame of the board on screen -- the child's side to move is the other
// one, which is the sign a front end cannot fix up by itself.
void testSolvedOwnershipFrame() {
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [](const Position&, double) {
        NnOutput out;
        out.policy.fill(1.0f / static_cast<float>(kNnPolicy));
        out.value = 0.5f;
        out.expectedScore = 0.0f;
        return out;
    };
    hook->hasOwnership = [] { return true; };
    hook->ownership = [](const Position&, double, std::array<float, kCells>& out) {
        out.fill(0.5f);
        return true;
    };

    Position late;
    late.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 555;
    while (kTotalMoves - late.stones() > 4) {
        const std::vector<Move> moves = late.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    if (kTotalMoves - late.stones() > 4) return;

    EngineOptions options = optionsFor(9);
    options.nnOverride = hook;
    options.reportOwnership = true;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest request;
    request.visits = 512;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.proven);
    CHECK(analysis.hasOwnership);
    CHECK(!analysis.hasValueUncertainty);

    const double sign = late.sideToMove() == Player::Red ? 1.0 : -1.0;
    double sum = 0.0;
    for (float value : analysis.ownership) {
        CHECK(value >= -1.0f - 1e-6f && value <= 1.0f + 1e-6f);
        sum += value;
    }
    // Sum of the map is the expected margin before A, from the side to move.
    CHECK(std::fabs(sum - (analysis.averageScore - sign * options.aValue)) < 1e-3);

    // Every solved move's child, read back in the parent's frame.  A solved position
    // has no tree, so this is the one report that answers a hover without one.
    for (const CellAnalysis& info : analysis.cells) {
        engine->setHoveredMove(info.move);
        const Analysis hovered = engine->report(late);
        CHECK(hovered.hasHoverOwnership);
        CHECK(hovered.hoverMove == info.move);
        const std::array<float, kCells>& map = hovered.hoverOwnership;
        Position child = late;
        CHECK(child.play(info.move));
        const EndgameSolution solved = solveEndgame(child, options.aValue, 2000000);
        CHECK(solved.solved);
        double childSum = 0.0;
        for (float value : map) childSum += value;
        // The child's score is from the child's side to move; the map is from the
        // parent's, so the two differ by a sign and by the A term.
        CHECK(std::fabs(childSum + (solved.score + sign * options.aValue)) < 1e-3);
        break;
    }
}

// A model whose ownership head says one thing per position, derived from the
// position's key.  That is what makes "the published map follows the tree"
// testable: the root's own answer is a different vector from the average of the
// answers the search actually visited.
std::array<float, kCells> ownershipField(const Position& position) {
    std::array<float, kCells> map{};
    std::uint64_t hash = position.key() ^ 0x9E3779B97F4A7C15ULL;
    for (int cell = 0; cell < kCells; ++cell) {
        hash = hash * 6364136223846793005ULL + 1442695040888963407ULL;
        map[cell] =
            static_cast<float>(static_cast<double>((hash >> 40) & 0xFFFFFFu) / 8388608.0) - 1.0f;
    }
    return map;
}

std::shared_ptr<NnOverride> fieldOwnershipHook() {
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [](const Position& position, double) {
        NnOutput out;
        out.policy.fill(1.0f / static_cast<float>(kNnPolicy));
        out.value = 0.5f;
        out.expectedScore = 0.0f;
        out.ownership = ownershipField(position);
        out.hasOwnership = true;
        return out;
    };
    hook->hasOwnership = [] { return true; };
    hook->ownership = [](const Position& position, double, std::array<float, kCells>& out) {
        out = ownershipField(position);
        return true;
    };
    return hook;
}

// Predicted ownership is a search result, not a one-shot evaluation of the root:
// the wash has to be the map's value average over the tree, so it changes when the
// visits move instead of staying at the position's own prediction.
void testTreeOwnershipFollowsSearch() {
    Position position;
    position.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 2024;
    for (int i = 0; i < 20; ++i) {
        const std::vector<Move> moves = position.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        position.play(moves[seed % moves.size()]);
    }

    EngineOptions options = optionsFor(777);
    options.nnOverride = fieldOwnershipHook();
    options.reportOwnership = true;
    auto engine = makeEngine(EngineKind::MctsNn, options);

    SearchRequest request;
    request.visits = 64;
    engine->search(position, request);
    const Analysis small = engine->report(position);
    CHECK(small.valid);
    CHECK(small.hasOwnership);
    const std::array<float, kCells> staticMap = ownershipField(position);
    double away = 0.0;
    for (int cell = 0; cell < kCells; ++cell) {
        CHECK(std::isfinite(small.ownership[cell]));
        CHECK(small.ownership[cell] >= -1.0f && small.ownership[cell] <= 1.0f);
        away += std::fabs(small.ownership[cell] - staticMap[cell]);
    }
    CHECK(away > 1.0);   // the root's own prediction is not what the tree believes

    request.visits = 512;
    engine->search(position, request);
    const Analysis large = engine->report(position);
    CHECK(large.hasOwnership);
    double moved = 0.0;
    for (int cell = 0; cell < kCells; ++cell) {
        moved += std::fabs(large.ownership[cell] - small.ownership[cell]);
    }
    CHECK(moved > 0.5);   // more visits, different map

    // And it is a function of the tree, not of the clock: two reports with no
    // search in between must agree exactly.
    const Analysis again = engine->report(position);
    for (int cell = 0; cell < kCells; ++cell) {
        CHECK(again.ownership[cell] == large.ownership[cell]);
    }
}

// The row is published from the side to move, like the win rate and the margin.  A
// head that always answers "the side to move controls every cell" is frame
// consistent, so averaging it down a tree of any depth has to give it back
// unchanged -- read in the wrong frame it would arrive negated.
void testTreeOwnershipFrame() {
    const float v = 0.6f;
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [v](const Position& position, double) {
        NnOutput out;
        out.policy.fill(1.0f / static_cast<float>(kNnPolicy));
        out.value = 0.5f;
        out.expectedScore = 0.0f;
        out.ownership.fill(position.sideToMove() == Player::Red ? v : -v);
        out.hasOwnership = true;
        return out;
    };
    hook->hasOwnership = [] { return true; };
    hook->ownership = [v](const Position& position, double, std::array<float, kCells>& out) {
        out.fill(position.sideToMove() == Player::Red ? v : -v);
        return true;
    };

    Position position;
    position.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 8080;
    for (int i = 0; i < 16; ++i) {
        const std::vector<Move> moves = position.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        position.play(moves[seed % moves.size()]);
    }

    EngineOptions options = optionsFor(424);
    options.nnOverride = hook;
    options.reportOwnership = true;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    for (const int visits : {32, 400}) {
        SearchRequest request;
        request.visits = visits;
        engine->search(position, request);
        const Analysis analysis = engine->report(position);
        CHECK(analysis.hasOwnership);
        const float expected = position.sideToMove() == Player::Red ? v : -v;
        for (int cell = 0; cell < kCells; ++cell) {
            CHECK(std::fabs(analysis.ownership[cell] - expected) < 1e-5f);
        }
    }
}

// With one root move the average has a single term, so the published map has to be
// exactly that move's map read in the board's frame.  The whole test is the
// normalisation and the sign: any weighting bug, a missing negation or a forgotten
// division shows up here.
void testTreeOwnershipSingleEdge() {
    Position position;
    position.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 606;
    for (int i = 0; i < 14; ++i) {
        const std::vector<Move> moves = position.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        position.play(moves[seed % moves.size()]);
    }

    EngineOptions options = optionsFor(5);
    options.nnOverride = fieldOwnershipHook();
    options.reportOwnership = true;
    options.mctsRootWidth = 1;   // one move searched: one term in the average
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest request;
    request.visits = 128;
    const Analysis analysis = engine->search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.hasOwnership);
    CHECK(analysis.cells.size() == 1);
    engine->setHoveredMove(analysis.best);
    const Analysis hovered = engine->report(position);
    CHECK(hovered.hasHoverOwnership);
    for (int cell = 0; cell < kCells; ++cell) {
        CHECK(std::fabs(analysis.ownership[cell] - hovered.hoverOwnership[cell]) < 1e-6f);
    }
}

// Hovering a mark the search played reads that node, not a fresh one-shot guess of
// the same position: the board and the pointer must not tell two stories.
void testHoverOwnershipUsesTheTree() {
    Position position;
    position.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 31337;
    for (int i = 0; i < 18; ++i) {
        const std::vector<Move> moves = position.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        position.play(moves[seed % moves.size()]);
    }

    EngineOptions options = optionsFor(99);
    options.nnOverride = fieldOwnershipHook();
    options.reportOwnership = true;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest request;
    request.visits = 512;
    const Analysis analysis = engine->search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.best.valid());

    engine->setHoveredMove(analysis.best);
    const Analysis hovered = engine->report(position);
    CHECK(hovered.hasHoverOwnership);
    CHECK(hovered.hoverMove == analysis.best);
    Position child = position;
    CHECK(child.play(analysis.best));
    const std::array<float, kCells> oneShot = ownershipField(child);
    double away = 0.0;
    for (int cell = 0; cell < kCells; ++cell) {
        away += std::fabs(hovered.hoverOwnership[cell] - oneShot[cell]);
    }
    CHECK(away > 0.5);
}


// Every mark the board draws answers a hover, including the ones whose own edge the
// search never opened.  A mark and its mirror image are the same game, so the search
// keeps one edge per symmetry class and the board derives the other cell from it; the
// map under the pointer has to be derived the same way.  Reading only the edge the
// mark itself owns left every mirrored mark with no map at all while a search was
// running -- and the empty board is nothing but mirrored marks -- so the pointer
// stopped working exactly where it was used most.
void testHoverOwnershipOfMirroredMarks() {
    Position position;   // the empty board: the whole symmetry group
    position.setRuleset(Ruleset::NoPass);
    EngineOptions options = optionsFor(64);
    options.nnOverride = fieldOwnershipHook();
    options.reportOwnership = true;
    options.mctsRootWidth = 8;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest first;
    first.visits = 400;
    const Analysis analysis = engine->search(position, first);
    CHECK(analysis.valid);
    CHECK(analysis.cells.size() >= 4);

    // Two marks in one symmetry class: one owns the edge the search spent its
    // visits on, the other is drawn from that edge.  Hovering has to answer for both.
    int pair[2] = {-1, -1};
    for (const CellAnalysis& a : analysis.cells) {
        for (const CellAnalysis& b : analysis.cells) {
            if (b.cell <= a.cell || a.move.number != b.move.number) continue;
            for (int symmetry = 1; symmetry < Position::kSymmetryCount; ++symmetry) {
                if (Position::transformCell(a.move.cell, symmetry) == b.move.cell) {
                    pair[0] = a.cell;
                    pair[1] = b.cell;
                    break;
                }
            }
            if (pair[0] >= 0) break;
        }
        if (pair[0] >= 0) break;
    }
    CHECK(pair[0] >= 0);
    CHECK(pair[1] >= 0);

    for (const int cell : pair) {
        Move move{};
        for (const CellAnalysis& mark : analysis.cells) {
            if (mark.cell == cell) move = mark.move;
        }
        CHECK(move.valid());
        engine->setHoveredMove(move);
        // A stream update, not a report: `snapshot` may not afford the network, so a
        // map here can only have come from the tree.
        SearchRequest extend;
        extend.visits = 900;
        extend.reportIntervalMs = 1;
        Analysis streamed;
        extend.onUpdate = [&streamed](const Analysis& update) { streamed = update; };
        engine->search(position, extend);
        CHECK(streamed.hasHoverOwnership);
        CHECK(streamed.hoverMove == move);
        // And it is the node the search built, not a fresh guess of the same
        // position: the hook's own map is what an unanswered hover would fall back to.
        Position child = position;
        CHECK(child.play(move));
        const std::array<float, kCells> oneShot = ownershipField(child);
        double away = 0.0;
        for (int index = 0; index < kCells; ++index) {
            away += std::fabs(streamed.hoverOwnership[index] - oneShot[index]);
        }
        CHECK(away > 0.5);
    }
}

// A solved position has no tree, but the hover preview still has to show what
// happens next -- the network path publishes one line per cell and this is the same
// promise.  Every line must start with its own move and every move in it must be a
// best move of the position it is played in, which is checked against the plain
// minimax rather than against the solver that produced it.
void testSolvedLinePreview() {
    Position late;
    late.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 313;
    while (kTotalMoves - late.stones() > 3) {
        const std::vector<Move> moves = late.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    if (late.gameOver() || kTotalMoves - late.stones() != 3) return;

    const double aValue = 1.0;
    EngineOptions options = optionsFor(17);
    options.aValue = aValue;
    auto engine = makeEngine(EngineKind::Mcts, options);  // no model needed
    SearchRequest request;
    request.visits = 512;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.proven);
    CHECK(!analysis.cells.empty());
    CHECK(!analysis.pv.empty());
    CHECK(analysis.pv.rfind(squareName(analysis.best.cell) + ":" +
                                std::to_string(static_cast<int>(analysis.best.number)),
                            0) == 0);

    const auto parseToken = [](const std::string& token, Move& move) {
        const std::size_t colon = token.find(':');
        if (colon == std::string::npos) return false;
        int cell = -1;
        if (!parseSquare(token.substr(0, colon), cell)) return false;
        const int number = std::atoi(token.substr(colon + 1).c_str());
        if (number < 1 || number > 9) return false;
        move = Move(cell, static_cast<std::uint8_t>(number));
        return true;
    };

    int checked = 0;
    for (const CellAnalysis& info : analysis.cells) {
        const std::string head =
            squareName(info.move.cell) + ":" + std::to_string(static_cast<int>(info.move.number));
        CHECK(info.pv.rfind(head, 0) == 0);
        std::vector<std::string> steps;
        std::size_t start = 0;
        while (start <= info.pv.size()) {
            const std::size_t comma = info.pv.find(',', start);
            steps.push_back(info.pv.substr(start, comma == std::string::npos
                                                      ? std::string::npos
                                                      : comma - start));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        CHECK(steps.size() == static_cast<std::size_t>(kTotalMoves - late.stones()));
        Position walk = late;
        for (std::size_t step = 0; step < steps.size(); ++step) {
            Move move;
            CHECK(parseToken(steps[step], move));
            CHECK(walk.isLegal(move));
            // The first move is the cell's own -- it may be a bad one, and the line
            // is what happens after it.  Every move after that is optimal play.
            if (step > 0) {
                const double best = bruteForceScore(walk, aValue);
                Position child = walk;
                CHECK(child.play(move));
                CHECK(std::fabs(-bruteForceScore(child, aValue) - best) < 1e-9);
            }
            CHECK(walk.play(move));
        }
        CHECK(walk.gameOver());  // the line is the whole endgame, not a prefix
        ++checked;
    }
    CHECK(checked > 0);

    // The solved answer also carries every legal number of each published cell,
    // all exact.  Ctrl-hover reads that list from the cached analysis; it never
    // needs a hover report to see the other numbers of a solved cell.
    int multiSolved = 0;
    for (const CellAnalysis& info : analysis.cells) {
        int legal = 0;
        for (const Move& move : late.legalMoves()) {
            if (move.cell == info.cell) ++legal;
        }
        CHECK(legal > 0);
        CHECK(static_cast<int>(info.numbers.size()) == legal);
        if (legal > 1) ++multiSolved;
        bool recommendation = false;
        for (const CellAnalysis& detail : info.numbers) {
            CHECK(detail.cell == info.cell);
            CHECK(late.isLegal(detail.move));
            CHECK(detail.hasData && detail.proven && detail.hasScore);
            if (detail.move == info.move) {
                recommendation = true;
                CHECK(std::fabs(detail.averageScore - info.averageScore) < 1e-9);
            }
        }
        CHECK(recommendation);
    }
    CHECK(multiSolved > 0);
}

// The engine publishes those exact numbers: no visits, every cell solved, and the
// margin on the board equals the minimax score of that move.
void testExactEndgamePublished() {    Position late;
    late.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 4242;
    while (kTotalMoves - late.stones() > 3) {
        const std::vector<Move> moves = late.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    CHECK(kTotalMoves - late.stones() <= 3);

    EngineOptions options = optionsFor(7);
    auto engine = makeEngine(EngineKind::Mcts, options);  // no model needed
    SearchRequest request;
    request.visits = 512;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.proven);
    CHECK(analysis.hasScore);
    CHECK(analysis.visits == 0);                        // solved, not sampled
    CHECK(late.isLegal(analysis.best));
    CHECK(!analysis.cells.empty());
    for (const CellAnalysis& info : analysis.cells) {
        CHECK(info.hasData);
        CHECK(info.proven);
        CHECK(info.hasScore);
        CHECK(late.isLegal(info.move));
        Position child = late;
        child.play(info.move);
        const double value = -bruteForceScore(child, options.aValue);
        CHECK(std::fabs(info.averageScore - value) < 1e-9);
    }
}

// The monotonicity bound is a claim about every possible continuation, so it is
// checked against random playouts, not against the solver it prunes.  The same
// bound is what lets the exact solver cut without seeing a single leaf.
void testEndgameBounds() {
    const Ruleset rulesets[] = {Ruleset::Classic, Ruleset::Blocking, Ruleset::NoPass};
    int checked = 0;
    for (int r = 0; r < 3; ++r) {
        for (int game = 0; game < 2; ++game) {
            const int plies = 4 + game * 2;
            Position late = randomLate(plies, 20261215u + static_cast<std::uint64_t>(r) * 1000u +
                                                  static_cast<std::uint64_t>(game) * 77u,
                                       rulesets[r]);
            if (late.gameOver() || kTotalMoves - late.stones() != plies) continue;
            const EndgameBounds bound = endgameRawBounds(late);
            CHECK(bound.lower <= bound.upper);
            std::uint64_t seed = 991u + static_cast<std::uint64_t>(r) * 17u +
                                 static_cast<std::uint64_t>(game) * 31u;
            for (int trial = 0; trial < 32; ++trial) {
                Position play = late;
                while (!play.gameOver()) {
                    const std::vector<Move> moves = play.searchMoves();
                    if (moves.empty()) break;
                    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                    play.play(moves[seed % moves.size()]);
                }
                CHECK(play.gameOver());
                CHECK(play.rawScore() >= bound.lower);
                CHECK(play.rawScore() <= bound.upper);
            }
            ++checked;
        }
    }
    CHECK(checked > 0);
}

// The solver's terminal/pass handling must hold under every rule set, not only
// the NoPass path the engine usually plays.
void testExactEndgameAllRulesets() {
    const Ruleset rulesets[] = {Ruleset::Classic, Ruleset::Blocking, Ruleset::NoPass};
    int checked = 0;
    for (int r = 0; r < 3; ++r) {
        for (int attempt = 0; attempt < 4; ++attempt) {
            Position late = randomLate(3, 9000u + static_cast<std::uint64_t>(r) * 1013u +
                                             static_cast<std::uint64_t>(attempt) * 77u,
                                       rulesets[r]);
            if (late.gameOver() || kTotalMoves - late.stones() != 3) continue;
            const double aValue = 1.0 + 0.5 * r;
            const EndgameSolution solved = solveEndgame(late, aValue, 4000000, 0);
            CHECK(solved.solved);
            if (!solved.solved) continue;
            CHECK(std::fabs(solved.score - bruteForceScore(late, aValue)) < 1e-9);
            for (const EndgameMove& entry : solved.moves) {
                if (!entry.move.valid()) continue;   // a forced pass has no square
                Position child = late;
                CHECK(child.play(entry.move));
                CHECK(std::fabs(entry.score + bruteForceScore(child, aValue)) < 1e-9);
            }
            ++checked;
        }
    }
    CHECK(checked > 0);
}

// A solve split into two calls must give one answer.  The first slice is too
// small for this 7-ply position; the second uses the table the first filled.
void testEndgameSolverSplits() {
    Position late = randomLate(7, 4242u + 2u * 977u, Ruleset::NoPass);
    if (late.gameOver() || kTotalMoves - late.stones() != 7) return;
    const double aValue = 1.0;
    EndgameSolver solver;
    const EndgameSolution first = solver.solve(late, aValue, 25000, 0);
    CHECK(!first.solved);
    const EndgameSolution second = solver.solve(late, aValue, 1000000, 0);
    CHECK(second.solved);
    const EndgameSolution reference = solveEndgame(late, aValue, 1000000, 0);
    CHECK(reference.solved);
    CHECK(std::fabs(second.score - reference.score) < 1e-9);
    CHECK(second.moves.size() == reference.moves.size());
    for (const EndgameMove& move : reference.moves) {
        bool found = false;
        double score = 0.0;
        for (const EndgameMove& other : second.moves) {
            if (other.move == move.move) {
                found = true;
                score = other.score;
                break;
            }
        }
        CHECK(found);
        if (found) CHECK(std::fabs(score - move.score) < 1e-9);
    }
}

// The search now solves progressively: a request that runs long enough lets the
// solver use several slices while the MCTS keeps publishing, and the answer is
// cached for the next call.  No post-search solve is needed (or allowed) here.
void testProgressiveExactEndgame() {
    Position late = randomLate(7, 4242u + 2u * 977u, Ruleset::NoPass);
    if (late.gameOver() || kTotalMoves - late.stones() != 7) return;
    const double aValue = 1.0;
    const EndgameSolution reference = solveEndgame(late, aValue, 1000000, 0);
    CHECK(reference.solved);

    EngineOptions options = optionsFor(52);
    options.proofTopMoves = 0;   // isolate the solver from the proof pass
    options.proofEveryVisits = 0;
    auto engine = makeEngine(EngineKind::Mcts, options);  // no model needed
    SearchRequest request;
    request.visits = 0;
    request.timeLimitMs = 15000;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.proven);
    CHECK(analysis.hasScore);
    CHECK(analysis.visits == 0);
    CHECK(analysis.nodes > 25000);   // it needed more than the first slice
    CHECK(late.isLegal(analysis.best));
    CHECK(std::fabs(analysis.averageScore - reference.score) < 1e-9);
    CHECK(!analysis.cells.empty());
    std::array<double, kCells> cellBest{};
    cellBest.fill(-1e18);
    for (const EndgameMove& move : reference.moves) {
        if (!move.move.valid()) continue;
        cellBest[move.move.cell] = std::max(cellBest[move.move.cell], move.score);
    }
    for (const CellAnalysis& info : analysis.cells) {
        CHECK(info.proven);
        CHECK(info.hasScore);
        CHECK(std::isfinite(cellBest[info.cell]));
        CHECK(std::fabs(info.averageScore - cellBest[info.cell]) < 1e-9);
        // A complete exact answer has no "proven but no margin" numbers: every
        // legal number the Ctrl-hover card lists carries both its proof and its
        // exact score.  Otherwise a fully proven cell would still show "--".
        for (const CellAnalysis& detail : info.numbers) {
            CHECK(detail.hasData);
            CHECK(detail.proven);
            CHECK(detail.hasScore);
            CHECK(std::isfinite(detail.averageScore));
        }
    }

    // The exact answer belongs to the position: the next request publishes it
    // without another solve.
    SearchRequest againRequest;
    againRequest.visits = 1;
    againRequest.timeLimitMs = 0;
    const Analysis again = engine->search(late, againRequest);
    CHECK(again.proven && again.hasScore);
    CHECK(std::fabs(again.averageScore - analysis.averageScore) < 1e-9);
    CHECK(again.nodes == analysis.nodes);
    const Analysis reported = engine->report(late);
    CHECK(reported.proven && reported.hasScore);
    CHECK(reported.visits == 0);
    CHECK(reported.nodes == analysis.nodes);
}

// A move search ends when its visit budget is reached.  Exact solving may use
// slices while those visits are being spent, but it must not keep the request
// alive afterwards.  Repeating an already-satisfied budget is immediate too:
// it publishes the held tree without another simulation or exact-solver drain.
void testExactSolverStopsAtVisitBudget() {
    Position late = randomLate(7, 4242u + 2u * 977u, Ruleset::NoPass);
    if (late.gameOver() || kTotalMoves - late.stones() != 7) return;
    const EndgameSolution reference = solveEndgame(late, 1.0, 1000000, 0);
    CHECK(reference.solved);

    EngineOptions options = optionsFor(53);
    options.proofTopMoves = 0;
    options.proofEveryVisits = 0;
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.visits = 16;
    request.timeLimitMs = 0;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.visits == request.visits);
    CHECK(late.isLegal(analysis.best));

    const Analysis held = engine->search(late, request);
    CHECK(held.valid);
    CHECK(held.visits == analysis.visits);
    CHECK(held.nodes == analysis.nodes);
    CHECK(late.isLegal(held.best));
}

// The progressive solver's first slice goes to the move the search has just
// chosen, not to the first legal move in the list.  The solved point is visible
// in the cell list with its exact margin even when the rest remain estimates.
void testProgressiveStartsAtSearchChoice() {
    Position late;
    Move chosen{};
    EndgameSolution childSolution;
    bool found = false;
    for (std::uint64_t seed = 1000; seed < 1100 && !found; ++seed) {
        Position candidate = randomLate(4, seed, Ruleset::NoPass);
        if (candidate.gameOver() || kTotalMoves - candidate.stones() != 4) continue;
        EngineOptions base = optionsFor(88);
        base.exactEndgamePlies = 0;
        base.proofTopMoves = 0;
        base.proofEveryVisits = 0;
        auto baseEngine = makeEngine(EngineKind::Mcts, base);
        SearchRequest one;
        one.visits = 1;
        one.timeLimitMs = 0;
        const Analysis first = baseEngine->search(candidate, one);
        if (!first.valid || !first.best.valid()) continue;
        int numbersAtChoice = 0;
        for (const Move& move : candidate.legalMoves()) {
            if (move.cell == first.best.cell) ++numbersAtChoice;
        }
        if (numbersAtChoice < 2) continue;
        Position child = candidate;
        if (!child.play(first.best)) continue;
        const EndgameSolution solved = solveEndgame(child, base.aValue, 1000000, 0);
        if (!solved.solved || solved.nodes >= 25000 || solved.score <= 0.0) continue;
        late = candidate;
        chosen = first.best;
        childSolution = solved;
        found = true;
    }
    CHECK(found);
    if (!found) return;

    EngineOptions options = optionsFor(88);
    options.proofTopMoves = 0;
    options.proofEveryVisits = 0;
    options.mctsFullWidthPlies = 0;
    auto engine = makeEngine(EngineKind::Mcts, options);
    engine->setHoveredMove(chosen);
    SearchRequest one;
    one.visits = 64;
    one.timeLimitMs = 0;
    const Analysis analysis = engine->search(late, one);
    CHECK(analysis.valid);
    bool chosenProven = false;
    int cells = 0;
    for (const CellAnalysis& info : analysis.cells) {
        ++cells;
        if (info.cell != chosen.cell) continue;
        chosenProven = info.proven && info.hasScore &&
                       info.move == chosen &&
                       std::fabs(info.averageScore + childSolution.score) < 1e-9;
    }
    CHECK(chosenProven);
    CHECK(cells > 0);

    int legalAtCell = 0;
    for (const Move& move : late.legalMoves()) {
        if (move.cell == chosen.cell) ++legalAtCell;
    }
    CHECK(static_cast<int>(analysis.hoverMoves.size()) == legalAtCell);
    CHECK(analysis.hoverMove == chosen);
    CHECK(!analysis.hasHoverOwnership);
    bool hoveredChosenProven = false;
    for (const CellAnalysis& detail : analysis.hoverMoves) {
        CHECK(detail.cell == chosen.cell);
        CHECK(late.isLegal(detail.move));
        if (detail.move != chosen) continue;
        hoveredChosenProven = detail.hasData && detail.proven && detail.hasScore &&
                              std::fabs(detail.averageScore + childSolution.score) < 1e-9;
    }
    CHECK(hoveredChosenProven);
    for (const CellAnalysis& info : analysis.cells) {
        if (info.cell != chosen.cell) continue;
        CHECK(info.moveCount == legalAtCell);
        CHECK(info.provenCount >= 1);
        CHECK(info.provenCount <= info.moveCount);
        if (!(analysis.proven && analysis.visits == 0)) {
            CHECK(info.provenCount < info.moveCount);
        }
    }
}

void testHoverMovesWithoutExactSolver() {
    Position position;
    const Move hover(40, 1);
    EngineOptions options = optionsFor(89);
    options.exactEndgamePlies = 0;
    options.proofTopMoves = 0;
    auto engine = makeEngine(EngineKind::Mcts, options);
    engine->setHoveredMove(hover);
    SearchRequest request;
    request.visits = 64;
    request.timeLimitMs = 0;
    const Analysis analysis = engine->search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.hoverMove == hover);

    int legalAtCell = 0;
    for (const Move& move : position.legalMoves()) {
        if (move.cell == hover.cell) ++legalAtCell;
    }
    CHECK(static_cast<int>(analysis.hoverMoves.size()) == legalAtCell);
    int withData = 0;
    for (const CellAnalysis& detail : analysis.hoverMoves) {
        CHECK(detail.cell == hover.cell);
        CHECK(position.isLegal(detail.move));
        if (detail.hasData) {
            ++withData;
            CHECK(detail.visits > 0 || detail.proven);
        } else {
            CHECK(detail.visits == 0);
            CHECK(!detail.proven);
            CHECK(!detail.hasScore);
        }
    }
    CHECK(withData > 0);
    CHECK(withData < legalAtCell);
}

// Every published cell carries the whole list of legal numbers, so the Ctrl-hover
// card is a lookup in the cached snapshot rather than a question to the engine.
void testCellNumberDetails() {
    Position position;
    EngineOptions options = optionsFor(90);
    options.exactEndgamePlies = 0;
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.visits = 512;
    request.timeLimitMs = 0;
    const Analysis analysis = engine->search(position, request);
    CHECK(analysis.valid);
    CHECK(!analysis.cells.empty());
    int multi = 0;
    for (const CellAnalysis& cell : analysis.cells) {
        int legal = 0;
        for (const Move& move : position.legalMoves()) {
            if (move.cell == cell.cell) ++legal;
        }
        CHECK(legal > 0);
        CHECK(static_cast<int>(cell.numbers.size()) == legal);
        bool recommendation = false;
        bool anyData = false;
        for (const CellAnalysis& detail : cell.numbers) {
            CHECK(detail.cell == cell.cell);
            CHECK(position.isLegal(detail.move));
            if (detail.hasData) {
                anyData = true;
                CHECK(detail.visits > 0 || detail.proven);
            } else {
                CHECK(detail.visits == 0);
                CHECK(!detail.proven);
                CHECK(!detail.hasScore);
            }
            if (detail.move == cell.move) recommendation = detail.hasData;
        }
        CHECK(recommendation);
        CHECK(anyData);
        if (legal > 1) ++multi;
    }
    CHECK(multi > 0);

    // The hovered cell's hover_moves is the same list, not a second set of numbers.
    engine->setHoveredMove(analysis.best);
    SearchRequest more = request;
    more.visits = 1024;
    const Analysis extended = engine->search(position, more);
    CHECK(extended.hoverMove == analysis.best);
    CHECK(!extended.hoverMoves.empty());
    const CellAnalysis* hoveredCell = nullptr;
    for (const CellAnalysis& cell : extended.cells) {
        if (cell.cell == analysis.best.cell) hoveredCell = &cell;
    }
    CHECK(hoveredCell != nullptr);
    if (hoveredCell != nullptr) {
        CHECK(hoveredCell->numbers.size() == extended.hoverMoves.size());
        for (std::size_t i = 0; i < extended.hoverMoves.size() && i < hoveredCell->numbers.size();
             ++i) {
            const CellAnalysis& a = extended.hoverMoves[i];
            const CellAnalysis& b = hoveredCell->numbers[i];
            CHECK(a.move == b.move);
            CHECK(a.hasData == b.hasData);
            CHECK(a.proven == b.proven);
            CHECK(a.visits == b.visits);
            CHECK(std::fabs(a.winrate - b.winrate) < 1e-12);
            CHECK(a.hasScore == b.hasScore);
            CHECK(std::fabs(a.averageScore - b.averageScore) < 1e-12);
        }
    }
}

// A proven win/loss whose margin is not final has no solved value to show.  It
// must not publish the network's sampled margin as if it were exact: until the
// minimax margin is solved the score is absent, so the panel shows "--" instead
// of the network's number under a "solved" mark.
void testProvenCellsDoNotPublishNetworkScores() {
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [](const Position&, double) {
        NnOutput out;
        out.policy.fill(1.0f / static_cast<float>(kNnPolicy));
        out.value = 0.5f;
        out.expectedScore = 0.0f;
        return out;
    };
    hook->hasScoreHead = [] { return true; };
    int mismatches = 0;
    int provenCells = 0;
    int provenWithoutScore = 0;
    for (std::uint64_t seed = 1000; seed < 1040; ++seed) {
        Position late = randomLate(4, seed, Ruleset::NoPass);
        if (late.gameOver() || kTotalMoves - late.stones() != 4) continue;
        EngineOptions options = optionsFor(seed);
        options.nnOverride = hook;
        options.exactEndgamePlies = 0;
        options.proofTopMoves = 0;
        options.proofEveryVisits = 0;
        auto engine = makeEngine(EngineKind::MctsNn, options);
        SearchRequest request;
        request.visits = 512;
        const Analysis analysis = engine->search(late, request);
        if (analysis.proven && analysis.hasScore) {
            const EndgameSolution root = solveEndgame(late, options.aValue, 400000);
            if (root.solved) {
                CHECK(std::fabs(analysis.averageScore - root.score) < 1e-6);
            }
        }
        for (const CellAnalysis& cell : analysis.cells) {
            if (!cell.proven) continue;
            ++provenCells;
            if (!cell.hasScore) {
                ++provenWithoutScore;
                continue;
            }
            Position child = late;
            if (!child.play(cell.move)) continue;
            const EndgameSolution exact = solveEndgame(child, options.aValue, 400000);
            if (!exact.solved) continue;
            if (std::fabs(cell.averageScore - (-exact.score)) > 1e-6) ++mismatches;
        }
    }
    CHECK(provenCells > 0);
    CHECK(provenWithoutScore > 0);
    CHECK(mismatches == 0);
}

// The exact answer is cached without the ownership map when the front end had
// ownership off.  Turning it on later must still show the solver's map, not the
// network's guess and not an empty map.
void testSolvedOwnershipFromCache() {
    Position late = randomLate(4, 555u, Ruleset::NoPass);
    if (late.gameOver() || kTotalMoves - late.stones() != 4) return;
    EngineOptions options = optionsFor(123);
    options.nnOverride = fieldOwnershipHook();
    options.reportOwnership = false;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    SearchRequest request;
    request.visits = 128;
    const Analysis solved = engine->search(late, request);
    CHECK(solved.valid);
    CHECK(solved.proven);
    CHECK(solved.hasScore);
    CHECK(!solved.hasOwnership);

    engine->setReportOwnership(true);
    const Analysis reported = engine->report(late);
    CHECK(reported.proven);
    CHECK(reported.hasScore);
    CHECK(reported.hasOwnership);
    const double sign = late.sideToMove() == Player::Red ? 1.0 : -1.0;
    double sum = 0.0;
    for (float value : reported.ownership) sum += value;
    CHECK(std::fabs(sum - (reported.averageScore - sign * options.aValue)) < 1e-3);
}

// The gate is an attempt threshold, not a promise.  An 8-ply position that needs
// more than one slice must return the search result at its visit budget, never
// turn into a zero-visit exact claim after an unrequested post-search solve.
void testExactEndgameFirstSliceIsBounded() {
    Position late = randomLate(8, 777u, Ruleset::NoPass);
    if (late.gameOver() || kTotalMoves - late.stones() != 8) return;
    const EndgameSolution small = solveEndgame(late, 1.0, 25000, 0);
    CHECK(!small.solved);

    EngineOptions options = optionsFor(61);
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.visits = 128;
    request.timeLimitMs = 500;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.visits > 0);
    CHECK(!(analysis.proven && analysis.visits == 0));
}

// The solver must stop on the clock, not on luck.  A 9-ply position needs seconds
// (measured 4-6 s, and some never finish inside 10 M nodes); with a deadline the
// caller gets "not solved" back in the time it asked for and can publish the
// search result instead.
void testSolverRespectsTheClock() {
    Position late;
    late.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 900;
    while (kTotalMoves - late.stones() > 9) {
        const std::vector<Move> moves = late.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    if (kTotalMoves - late.stones() != 9) return;
    const auto start = std::chrono::steady_clock::now();
    const EndgameSolution solved = solveEndgame(late, 0.5, 10000000, 80);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    CHECK(!solved.solved);   // 9 plies is not an answer this budget can buy
    CHECK(ms < 400.0);       // and it must not overrun the 80 ms it was given
    // Without a clock the same call is free to run to its node budget; that is
    // the mode the tests above use for exact answers.
    const EndgameSolution unbounded = solveEndgame(late, 0.5, 4000000, 0);
    CHECK(unbounded.solved || unbounded.nodes >= 4000000);
}

// Adaptive proving: the search spends proof budget on the moves it likes, and a
// solved move is marked in the tree.  At 8 plies the tree alone never proves
// anything (the subtree is 50^8), so this is the only way the position gets an
// exact answer before it becomes 6-7 plies deep.
void testAdaptiveProof() {
    Position late;
    late.setRuleset(Ruleset::NoPass);
    std::uint64_t seed = 1000;   // same walk as tools/research/proof_payoff.cpp
    while (kTotalMoves - late.stones() > 8) {
        const std::vector<Move> moves = late.legalMoves();
        if (moves.empty()) break;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        late.play(moves[seed % moves.size()]);
    }
    if (kTotalMoves - late.stones() != 8) return;

    EngineOptions options = optionsFor(71);
    options.proofStartNodes = 100000;
    options.proofTopMoves = 3;
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.visits = 1024;
    const Analysis analysis = engine->search(late, request);
    CHECK(analysis.valid);
    CHECK(analysis.proven);
    CHECK(analysis.hasScore);
    // Some cell must carry the proof, and its margin must match the solver.
    int provenCells = 0;
    int provenWithContinuation = 0;
    for (const CellAnalysis& info : analysis.cells) {
        if (!info.proven) continue;
        ++provenCells;
        // A proven cell whose subtree was never expanded by MCTS still has to
        // carry the solver's continuation: otherwise hovering that mark has no
        // line after the first move.
        if (info.move.cell >= 0) {
            const std::string head = squareName(info.move.cell) + ":" +
                                     std::to_string(static_cast<int>(info.move.number));
            CHECK(info.pv.rfind(head, 0) == 0);
            if (info.pv.find(',') != std::string::npos) ++provenWithContinuation;
        }
        Position child = late;
        child.play(info.move);
        const EndgameSolution solved = solveEndgame(child, options.aValue, 2000000);
        CHECK(solved.solved);
        // The cell's score is from the root's side to move; the solver's is from
        // the child's, so they differ by a sign.
        CHECK(std::fabs(info.averageScore + solved.score) < 1e-9);
    }
    CHECK(provenCells > 0);
    CHECK(provenWithContinuation > 0);
}

void testTerminalProof() {
    const std::string headless = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";

    auto exactValueForMover = [](const Position& position, Move move) {
        // The move ends the game here, so the result is a hard fact.
        Position after = position;
        const Player mover = after.sideToMove();
        after.play(move);
        const double total = after.finalScore(1.0);
        if (total > 0.0) return mover == Player::Red ? 1.0 : 0.0;
        if (total < 0.0) return mover == Player::Black ? 1.0 : 0.0;
        return 0.5;
    };

    int provenPositions = 0;
    for (int game = 0; game < 6; ++game) {
        // One stone left: every legal move finishes the game, so the search can
        // always solve the position inside a tiny budget.
        Position late;
        std::uint64_t seed = 7 + static_cast<std::uint64_t>(game) * 131;
        while (kTotalMoves - late.stones() > 1) {
            const std::vector<Move> moves = late.legalMoves();
            CHECK(!moves.empty());
            if (moves.empty()) break;
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            late.play(moves[seed % moves.size()]);
        }
        if (late.stones() != kTotalMoves - 1) continue;

        EngineOptions options = optionsFor(900 + static_cast<std::uint64_t>(game));
        options.nnModelPath = headless;
        options.nnValueBlend = 1.0;
        auto engine = makeEngine(EngineKind::MctsNn, options);
        SearchRequest request;
        request.visits = 64;
        const Analysis analysis = engine->search(late, request);
        CHECK(analysis.valid);
        CHECK(analysis.proven);            // solved, not estimated
        CHECK(analysis.visits <= 64);
        CHECK(late.isLegal(analysis.best));
        const double expected = exactValueForMover(late, analysis.best);
        CHECK(std::fabs(analysis.winrate - expected) < 1e-9);
        // The reported score must be the real final score, not a network guess.
        Position after = late;
        after.play(analysis.best);
        CHECK(after.gameOver());
        const double total = after.finalScore(1.0);
        const double expectedScore = late.sideToMove() == Player::Red ? total : -total;
        CHECK(std::fabs(analysis.averageScore - expectedScore) < 1e-6);
        // Every legal move ends the game, so every cell is solved and has to carry
        // its own exact margin: "loses by 2" and "loses by 12" must not both come
        // out as the sampled 0.0 the scoreless network leaves behind.
        int cellsWithScore = 0;
        for (const CellAnalysis& info : analysis.cells) {
            if (!info.hasData) continue;
            CHECK(info.proven);
            CHECK(info.hasScore);
            Position child = late;
            CHECK(late.isLegal(info.move));
            if (!late.isLegal(info.move)) continue;
            child.play(info.move);
            CHECK(child.gameOver());
            const double cellTotal = child.finalScore(1.0);
            const double expectedCell =
                late.sideToMove() == Player::Red ? cellTotal : -cellTotal;
            CHECK(std::fabs(info.averageScore - expectedCell) < 1e-6);
            ++cellsWithScore;
        }
        CHECK(cellsWithScore > 0);
        ++provenPositions;
    }
    CHECK(provenPositions > 0);
}

// Symmetry: equivalent points are one search, and they must be reported with the
// same numbers.  The empty board is a regression case in two ways -- all eight
// symmetries apply, and its Zobrist key is 0, which used to collide with the
// "no tree yet" sentinel and left the root with the identity mask only.
void testSymmetryReport() {
    const std::string headless = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";
    EngineOptions options = optionsFor(31337);
    options.nnModelPath = headless;
    options.nnValueBlend = 1.0;
    auto engine = makeEngine(EngineKind::MctsNn, options);
    Position empty = classicStart();  // see testNoHardValueWithoutProof
    SearchRequest request;
    request.timeLimitMs = 0;
    request.visits = 256;
    const Analysis analysis = engine->search(empty, request);
    CHECK(analysis.valid);

    CellAnalysis corner[4];
    int found = 0;
    for (int side = 0; side < 4; ++side) {
        const int cell = index(side & 1 ? 8 : 0, side & 2 ? 8 : 0);
        for (const CellAnalysis& info : analysis.cells) {
            if (info.cell == cell) {
                corner[found++] = info;
                break;
            }
        }
    }
    CHECK(found == 4);
    if (found == 4) {
        // The four corners are one orbit on an empty board.
        CHECK(corner[0].visits > 0);  // searched at all
        for (int i = 1; i < 4; ++i) {
            CHECK(corner[i].visits == corner[0].visits);
            CHECK(std::fabs(corner[i].winrate - corner[0].winrate) < 1e-12);
        }
    }

    // After a stone on a1 the surviving symmetry is the main-diagonal transpose,
    // which swaps b1 with a2: those two must still agree.
    Position diagonal = classicStart();
    diagonal.play(Move(index(0, 0), 1));
    engine->reset();
    const Analysis after = engine->search(diagonal, request);
    CHECK(after.valid);
    const auto cellOf = [&](int cell) {
        CellAnalysis out;
        out.cell = -1;
        for (const CellAnalysis& info : after.cells) {
            if (info.cell == cell) out = info;
        }
        return out;
    };
    const CellAnalysis b1 = cellOf(index(1, 0));
    const CellAnalysis a2 = cellOf(index(0, 1));
    if (b1.cell >= 0 && a2.cell >= 0) {
        CHECK(b1.visits == a2.visits);
        CHECK(std::fabs(b1.winrate - a2.winrate) < 1e-12);
    }

    // Stepping forward in the window carries the subtree into the new root, and a
    // node the parent's search expanded as an interior node keeps only a subset of
    // its moves -- no orbit mapping at all.  The report then has to read the images
    // out of the position's own symmetry, or the searched point and its mirror
    // disagree (f1 holding hundreds of visits, i4 a one-visit leftover).
    Position parent = classicStart();
    parent.play(Move(index(7, 1), 9));  // h2: on the anti-diagonal
    engine->reset();
    SearchRequest wide = request;
    wide.visits = 400;
    const Analysis before = engine->search(parent, wide);
    CHECK(before.valid);
    std::vector<Move> candidates;
    for (const CellAnalysis& info : before.cells) {
        if (info.visits == 0 || !parent.isLegal(info.move)) continue;
        Position next = parent;
        next.play(info.move);
        if (next.symmetryMask() > 1) candidates.push_back(info.move);
    }
    CHECK(!candidates.empty());
    Position child;
    Analysis carried;
    for (const Move& move : candidates) {
        // Rebuild the parent's tree: a move the search only holds as a mirror image
        // cannot be carried, and `onPlay` drops the tree instead.
        engine->reset();
        engine->search(parent, wide);
        Position next = parent;
        next.play(move);
        // `onPlay` takes the position the move led to, exactly as `play` does.
        engine->onPlay(next, move);
        if (!engine->report(next).valid) continue;
        child = next;
        carried = engine->search(child, request);
        break;
    }
    // The carry is what makes this case a case: the root below was expanded as an
    // interior node by the parent's search.
    CHECK(child.ply() == parent.ply() + 1);
    CHECK(carried.valid);
    if (carried.valid) {
        const std::uint8_t carriedMask = child.symmetryMask();
        int pairs = 0;
        for (const CellAnalysis& a : carried.cells) {
            if (!a.hasData) continue;
            for (int symmetry = 1; symmetry < Position::kSymmetryCount; ++symmetry) {
                if (((carriedMask >> symmetry) & 1u) == 0) continue;
                const int image = Position::transformCell(a.cell, symmetry);
                for (const CellAnalysis& b : carried.cells) {
                    if (b.cell != image || !b.hasData) continue;
                    ++pairs;
                    CHECK(a.move.number == b.move.number);
                    CHECK(a.visits == b.visits);
                    CHECK(std::fabs(a.winrate - b.winrate) < 1e-12);
                }
            }
        }
        CHECK(pairs > 0);

        // The line an image cell publishes is the representative's, mirrored: it has
        // to start with that cell's move and be legal from there, or a hover preview
        // would put stones on the wrong squares.
        for (const CellAnalysis& info : carried.cells) {
            if (!info.hasData) continue;
            CHECK(!info.pv.empty());
            Position walk = child;
            std::size_t start = 0;
            bool first = true;
            while (start < info.pv.size()) {
                const std::size_t comma = info.pv.find(',', start);
                const std::string token = info.pv.substr(
                    start, comma == std::string::npos ? std::string::npos : comma - start);
                const std::size_t colon = token.find(':');
                int cell = 0;
                const bool square = colon != std::string::npos &&
                                    parseSquare(token.substr(0, colon), cell);
                CHECK(square);
                if (!square) break;
                const Move move(cell, std::atoi(token.c_str() + colon + 1));
                if (first) {
                    CHECK(move == info.move);
                    first = false;
                }
                CHECK(walk.isLegal(move));
                walk.play(move);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            CHECK(!first);
        }
    }
}

void testVisitBudget() {
    Position position = classicStart();
    const int budget = 200;
    EngineOptions options = optionsFor(991);
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.timeLimitMs = 0; // no clock at all
    request.visits = budget;
    const Analysis first = engine->search(position, request);
    CHECK(first.valid);
    CHECK(first.visits == budget);
}



void testEngineKinds() {
    Position position = classicStart();
    SearchRequest request;
    request.timeLimitMs = 35;
    for (EngineKind kind : {EngineKind::Random, EngineKind::Mcts, EngineKind::MctsNn}) {
        EngineOptions options = optionsFor(1234 + static_cast<int>(kind));
        options.nnModelPath = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";
        auto engine = makeEngine(kind, options);
        CHECK(engine != nullptr);
        const Analysis analysis = engine->search(position, request);
        CHECK(analysis.valid);
        CHECK(analysis.best.valid());
        CHECK(position.isLegal(analysis.best));
        if (kind == EngineKind::Mcts || kind == EngineKind::MctsNn) {
            CHECK(analysis.visits > 0);
            CHECK(!analysis.cells.empty());
            for (const CellAnalysis& cell : analysis.cells) {
                CHECK(cell.move.valid());
                CHECK(cell.visits >= 0);
            }
        }
        if (kind == EngineKind::MctsNn) {
            CHECK(!engine->modelName().empty());
            CHECK(engine->modelName() != "none");
        }

        Position next = position;
        CHECK(next.play(analysis.best));
        engine->onPlay(next, analysis.best);
        request.timeLimitMs = 20;
        const Analysis reused = engine->search(next, request);
        CHECK(reused.valid);
        CHECK(next.isLegal(reused.best));
    }
}



void testDirichletRoot() {
    Position position = classicStart();
    EngineOptions options = optionsFor(77);
    options.rootDirichletAlpha = 0.5;
    options.rootNoiseWeight = 1.0;
    auto engine = makeEngine(EngineKind::Mcts, options);
    SearchRequest request;
    request.timeLimitMs = 30;
    engine->search(position, request);
    const auto policy = engine->rootPolicy();
    CHECK(!policy.empty());
    bool varies = false;
    for (std::size_t i = 1; i < policy.size(); ++i) {
        if (std::abs(policy[i].prior - policy[0].prior) > 1e-6) varies = true;
    }
    CHECK(varies);
}

void testUnvisitedMovesUseParentValue() {
    const Move preferred(0, 1);
    const Move deferred(index(1, 1), 1);
    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [preferred, deferred](const Position&, double) {
        NnOutput out;
        out.policy.fill(-20.0f);
        out.policy[preferred.cell * kNnPolicy / kCells + preferred.number - 1] = 2.0f;
        out.policy[deferred.cell * kNnPolicy / kCells + deferred.number - 1] = 0.0f;
        out.value = 1.0f;
        return out;
    };
    hook->ruleset = [] { return Ruleset::Classic; };

    EngineOptions options = optionsFor(97531);
    options.nnOverride = hook;
    options.nnPriorBlend = 1.0;
    options.nnValueBlend = 1.0;
    options.searchUtility = EngineOptions::SearchUtility::WinLoss;
    options.dynamicCpuct = false;
    options.mctsRootChildren = 2;
    options.mctsRootWidth = 2;
    options.mctsMaxChildren = 2;
    auto engine = makeEngine(EngineKind::MctsNn, options);

    SearchRequest request;
    request.timeLimitMs = 0;
    request.visits = 2;
    const Analysis analysis = engine->search(classicStart(), request);
    CHECK(analysis.valid);
    CHECK(analysis.visits == 2);
    int preferredVisits = -1;
    int deferredVisits = -1;
    for (const PolicyVisit& visit : engine->rootPolicy()) {
        if (visit.move == preferred) preferredVisits = visit.visits;
        if (visit.move == deferred) deferredVisits = visit.visits;
    }
    // The first move is winning for the child and therefore losing for the root.
    // PUCT revisits it; forced-first would instead give the second move a visit.
    if (preferredVisits != 2 || deferredVisits != 0) {
        std::cerr << "PUCT visits: preferred=" << preferredVisits << " deferred=" << deferredVisits << "\n";
    }
    CHECK(preferredVisits == 2);
    CHECK(deferredVisits == 0);
}

void testNnModel() {
    PolicyValueNet net;
    std::string error;
    const std::string path = std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin";
    CHECK(net.load(path, &error));
    if (!error.empty()) std::cerr << error << "\n";
    Position position = classicStart();
    const NnOutput output = net.evaluate(position, 1.0);
    CHECK(output.value >= 0.0f && output.value <= 1.0f);
    const Move move(index(4, 4), 7);
    CHECK(move.valid());
    CHECK(net.moveFromIndex(net.moveIndex(move)) == move);

    // The binary format is shape-tagged: a wider server model must round-trip
    // through the same C++ loader.
    PolicyValueNet wider = PolicyValueNet::random(42, "shape-test", 8, 1);
    CHECK(wider.channels() == 8);
    CHECK(wider.blocks() == 1);
    // Relative on purpose: ctest runs in the build directory, and a system temp
    // directory is not always writable under the test harness.
    const std::string temp = "shuyi_shape_test.bin";
    CHECK(wider.save(temp, &error));
    PolicyValueNet reloaded;
    CHECK(reloaded.load(temp, &error));
    CHECK(reloaded.channels() == 8);
    CHECK(reloaded.blocks() == 1);
    const NnOutput reloadedOutput = reloaded.evaluate(position, 1.0);
    CHECK(reloadedOutput.value >= 0.0f && reloadedOutput.value <= 1.0f);
    std::filesystem::remove(temp);

    // v3: 18 stone + 18 explicit hand-count planes + side = 37 inputs.
    PolicyValueNet v3 = PolicyValueNet::random(43, "v3-shape-test", 8, 1, kResInputPlanesV3);
    CHECK(v3.modelInputPlanes() == kResInputPlanesV3);
    CHECK(v3.save(temp, &error));
    PolicyValueNet v3reloaded;
    CHECK(v3reloaded.load(temp, &error));
    CHECK(v3reloaded.modelInputPlanes() == kResInputPlanesV3);
    const NnOutput v3out = v3reloaded.evaluate(position, 1.0);
    CHECK(v3out.value >= 0.0f && v3out.value <= 1.0f);
    std::filesystem::remove(temp);

    // v4: A is an input.  A v4 model must answer differently for different A; a
    // v3 model cannot see A and answers identically -- that asymmetry is the
    // whole point, and it is what made "set_a 10" leave a midgame win rate
    // unchanged.  Both directions are asserted, so dropping A from the input or
    // misreading an old file as A-aware fails here.
    PolicyValueNet aAware = PolicyValueNet::random(45, "a-input-test", 8, 1);
    CHECK(aAware.aInput());
    CHECK(aAware.globalFeatures() == kResGlobalFeatures);
    const NnOutput aLow = aAware.evaluate(position, -6.0);
    const NnOutput aHigh = aAware.evaluate(position, 6.0);
    CHECK(std::fabs(aLow.value - aHigh.value) > 1e-6f);
    CHECK(aAware.save(temp, &error));
    PolicyValueNet aReloaded;
    CHECK(aReloaded.load(temp, &error));
    CHECK(aReloaded.aInput());
    CHECK(std::fabs(aReloaded.evaluate(position, 6.0).value - aHigh.value) < 1e-6f);
    std::filesystem::remove(temp);

    PolicyValueNet aBlind;
    CHECK(aBlind.load(std::string(SHUYI_SOURCE_DIR) + "/fixtures/classic-v2.bin", &error));
    CHECK(!aBlind.aInput());
    const float blindLow = aBlind.evaluate(position, -6.0).value;
    const float blindHigh = aBlind.evaluate(position, 6.0).value;
    CHECK(blindLow == blindHigh);

    // Score head flag must survive clear()/allocate() inside load(); it is a
    // separate bit in the v3 header and used to be wiped on the way in.
    PolicyValueNet scorer = PolicyValueNet::random(44, "score-test", 8, 1);
    // The search compares the model's rule set with the position's before it
    // trusts the value head; this fixture is played on a Classic position.
    scorer.setRuleset(Ruleset::Classic);
    scorer.enableScoreHead(1.0f);
    CHECK(scorer.hasScoreHead());
    CHECK(scorer.save(temp, &error));
    PolicyValueNet scoreLoaded;
    CHECK(scoreLoaded.load(temp, &error));
    CHECK(scoreLoaded.hasScoreHead());
    const NnOutput scored = scoreLoaded.evaluate(position, 1.0);
    // Output bias 1.0 through tanh: the head is untrained but not silent.
    CHECK(std::isfinite(scored.expectedScore));
    CHECK(std::fabs(scored.expectedScore - std::tanh(1.0f) * kScoreScale) < 1e-3f);

    // The search must report the score head's prediction as the average score
    // at full network blend, instead of the value-to-score heuristic.
    // The search must back up the score head's prediction instead of the
    // value-to-score heuristic.  Two visits with width 1 keep the tree at
    // root + one child, so the root's average is exactly one sign flip of it.
    EngineOptions nnOptions = optionsFor(77);
    nnOptions.nnModelPath = temp;
    nnOptions.visits = 1;
    nnOptions.mctsRootChildren = 1;
    nnOptions.mctsMaxChildren = 1;
    nnOptions.nnValueBlend = 1.0;
    // At A = 0 the total score *is* the head's raw prediction, so the assertion
    // below is exact instead of "within one A of it".
    nnOptions.aValue = 0.0;
    auto scoreEngine = makeEngine(EngineKind::MctsNn, nnOptions);
    CHECK(scoreEngine != nullptr);
    SearchRequest scoreRequest;
    scoreRequest.timeLimitMs = 500;
    scoreRequest.visits = 1;
    const Analysis scoreAnalysis = scoreEngine->search(position, scoreRequest);
    CHECK(scoreAnalysis.valid);
    if (std::getenv("SHUYI_TEST_TRACE")) {
        std::fprintf(stderr, "[score] avg=%.6f winrate=%.6f visits=%d want=%.3f\n",
                     scoreAnalysis.averageScore, scoreAnalysis.winrate, scoreAnalysis.visits,
                     -std::tanh(1.0f) * kScoreScale);
    }
    CHECK(std::fabs(scoreAnalysis.averageScore + std::tanh(1.0f) * kScoreScale) < 1e-3);

    // Moving A must move the published 目差 by exactly A and nothing else.  The
    // head cannot do it: its target is the raw margin, so a second A answers with
    // the same number, and the A term has to come from the search.  This is the
    // bug a report found on 2026-12-01 -- the win rate followed the A buttons and
    // the score did not, because only the value head is trained against a sampled
    // A.  The model here is A-blind on purpose: the whole shift has to come from
    // the engine, so an A-blind fixture is the sharper test.
    const double aSign = position.sideToMove() == Player::Red ? 1.0 : -1.0;
    const auto scoreAt = [&](double aValue) {
        EngineOptions atA = nnOptions;
        atA.aValue = aValue;
        auto engine = makeEngine(EngineKind::MctsNn, atA);
        CHECK(engine != nullptr);
        return engine->search(position, scoreRequest).averageScore;
    };
    const double delta = scoreAt(2.5) - scoreAt(0.5);
    CHECK(std::fabs(delta - 2.0 * aSign) < 1e-6);
    std::filesystem::remove(temp);
}

// A blocking-trained model must be *used* under NoPass, not quietly dropped.
//
// The search compares the model's rule set with the position's before it trusts
// the value head, and that comparison used to be equality.  The protocol gate
// accepted the model (rulesetCompatible) and the search then ignored it, so the
// engine played NoPass with a uniform prior and rollout values -- which looks
// exactly like "the network got much worse under the new rule".
//
// The rule set is not part of the network input, so the same board must give the
// same root value under both rule sets.  If the model were dropped under NoPass
// the two numbers would differ.
void testNoPassUsesTheModel() {
    const std::string model =
        std::string(SHUYI_SOURCE_DIR) + "/fixtures/blocking-v4.bin";
    if (!std::filesystem::exists(model)) {
        CHECK(false);  // the test fixture is part of the repository
        return;
    }
    auto evaluate = [&](Ruleset ruleset) {
        Position position = classicStart();
        position.reset();
        position.setRuleset(ruleset);
        EngineOptions options = optionsFor(31);
        options.nnModelPath = model;
        options.nnValueBlend = 1.0;
        options.visits = 1;
        options.mctsRootChildren = 1;
        options.mctsMaxChildren = 1;
        auto engine = makeEngine(EngineKind::MctsNn, options);
        SearchRequest request;
        request.visits = 1;
        request.timeLimitMs = 2000;
        return engine->search(position, request);
    };
    const Analysis blocking = evaluate(Ruleset::Blocking);
    const Analysis nopass = evaluate(Ruleset::NoPass);
    CHECK(blocking.valid);
    CHECK(nopass.valid);
    CHECK(std::fabs(blocking.winrate - nopass.winrate) < 1e-6f);
    CHECK(blocking.best.cell == nopass.best.cell);
    CHECK(blocking.best.number == nopass.best.number);
}

// A search with no visit budget -- a clock, or an analysis a front end stops --
// has to open its root the same way a budgeted one does: a handful of moves that
// grows with the visits spent.  Sizing that opening from the configured ceiling
// instead opened every selectable move at once, so the first ~64 visits went one
// each to a different move and every number on the board read "1" -- the shape a
// per-move *time* budget ran into, because a clock search has no requested budget
// to size the opening from.
//
// The two halves are the same search stopped by the same rule; the second pins the
// width to the old ceiling with `search.root_width`, so it reproduces the flat
// profile and proves the assertion would catch it.
void testRootOpeningWithoutVisits() {
    struct Profile {
        int opened = 0;   // cells the search opened (symmetry duplicates included)
        int most = 0;     // the busiest cell: 1 means the first pass ate the visits
    };
    const auto profile = [](int pinnedWidth) {
        EngineOptions options = optionsFor(90210);
        options.mctsRootWidth = pinnedWidth;  // 0 = progressive opening
        auto engine = makeEngine(EngineKind::Mcts, options);
        Position position = classicStart();
        std::atomic<bool> stop{false};
        SearchRequest request;
        request.visits = 0;       // no visit budget: it runs until it is stopped
        request.timeLimitMs = 0;  // and not until a clock either
        request.stop = &stop;
        request.reportIntervalMs = 1;
        request.onUpdate = [&](const Analysis& snapshot) {
            if (snapshot.visits >= 24) stop.store(true, std::memory_order_relaxed);
        };
        const Analysis analysis = engine->search(position, request);
        CHECK(analysis.valid);
        CHECK(analysis.visits >= 8);  // the stop rule was reached at all
        Profile result;
        for (const CellAnalysis& cell : analysis.cells) {
            if (!cell.hasData || cell.visits <= 0) continue;
            ++result.opened;
            result.most = std::max(result.most, cell.visits);
        }
        return result;
    };

    const Profile progressive = profile(0);
    const Profile pinned = profile(64);
    // The pinned search is the old behaviour: every opened move got exactly one
    // visit before the stop, so no cell is ahead of any other.
    CHECK(pinned.most == 1);
    // The progressive one spends its visits: the opening is a fraction of them,
    // and the move PUCT prefers collects the rest.
    CHECK(progressive.most >= 2);
    CHECK(progressive.opened > 0);
    CHECK(progressive.opened < pinned.opened);
}

// `search.root_children` is a ceiling on that growth, not the width itself: a
// small value keeps the root narrow however many visits the search spends, and the
// default only binds once the opening would have grown past it.
void testRootCeiling() {
    const auto cellsSearched = [](int rootChildren) {
        EngineOptions options = optionsFor(777);
        options.mctsRootChildren = rootChildren;
        auto engine = makeEngine(EngineKind::Mcts, options);
        Position position = classicStart();
        SearchRequest request;
        request.visits = 96;
        const Analysis analysis = engine->search(position, request);
        CHECK(analysis.valid);
        int cells = 0;
        for (const CellAnalysis& cell : analysis.cells) {
            if (cell.hasData) ++cells;
        }
        return cells;
    };
    const int narrow = cellsSearched(2);
    const int normal = cellsSearched(64);
    CHECK(narrow > 0);
    CHECK(narrow < normal);
}

} // namespace

int runEngineTests() {    testEngineKinds();
    testDirichletRoot();
    testUnvisitedMovesUseParentValue();
    testNnModel();
    testEndgameExactScore();
    testEndgameBounds();
    testExactEndgameAllRulesets();
    testEndgameSolverSplits();
    testProgressiveExactEndgame();
    testExactSolverStopsAtVisitBudget();
    testProgressiveStartsAtSearchChoice();
    testHoverMovesWithoutExactSolver();
    testCellNumberDetails();
    testProvenCellsDoNotPublishNetworkScores();
    testSolvedOwnershipFromCache();
    testExactEndgameFirstSliceIsBounded();
    testSolverRespectsTheClock();
    testAdaptiveProof();
    testNoPassUsesTheModel();
    testNoHardValueWithoutProof();
    testCellLine();
    testTerminalProof();
    testExactEndgameSolver();
    testEndgameOwnership();
    testSolvedLinePreview();
    testSolvedOwnershipFrame();
    testTreeOwnershipFollowsSearch();
    testTreeOwnershipFrame();
    testTreeOwnershipSingleEdge();
    testHoverOwnershipUsesTheTree();
    testHoverOwnershipOfMirroredMarks();
    testExactEndgamePublished();
    testSymmetryReport();
    testVisitBudget();
    testRootOpeningWithoutVisits();
    testRootCeiling();
    return failures;
}
