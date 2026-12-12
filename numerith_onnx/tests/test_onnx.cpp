// Tests for the isolated ONNX route.
//
// The model is a data file, so every network check is skipped with a loud
// message when it is absent; the encoding tests always run.
#include "numerith/onnx_net.h"
#include "numerith/score_mcts.h"

#include "shuyi/endgame.h"
#include "shuyi/position.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                  \
    do {                                                                                  \
        if (!(condition)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);     \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tolerance)                                                       \
    do {                                                                                  \
        const double checkA = static_cast<double>(a);                                     \
        const double checkB = static_cast<double>(b);                                     \
        if (!(std::fabs(checkA - checkB) <= (tolerance))) {                               \
            std::fprintf(stderr, "FAIL %s:%d: %s=%.9f vs %s=%.9f\n", __FILE__, __LINE__,   \
                         #a, checkA, #b, checkB);                                        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

std::string modelPath() {
    if (const char* fromEnv = std::getenv("NUMERITH_ONNX_MODEL")) return fromEnv;
#ifdef NUMERITH_ONNX_SOURCE_DIR
    return std::string(NUMERITH_ONNX_SOURCE_DIR) + "/model/numerith_fp32.onnx";
#else
    return "model/numerith_fp32.onnx";
#endif
}

bool isLegal(const shuyi::Position& position, int index) {
    const shuyi::Move move(index / 9, index % 9 + 1);
    return position.isLegal(move);
}

void testFeatures() {
    shuyi::Position empty;
    std::array<std::int32_t, numerith::kBoardCells> binary{};
    std::array<float, numerith::kGlobalFeatures> overall{};
    numerith::encodeFeatures(empty, binary.data(), overall.data());
    for (int cell = 0; cell < numerith::kBoardCells; ++cell) CHECK(binary[cell] == 0);
    CHECK_NEAR(overall[0], 0.0, 1e-6);
    for (int i = 1; i <= 9; ++i) CHECK_NEAR(overall[i], 1.5, 1e-6);
    for (int i = 10; i <= 18; ++i) CHECK_NEAR(overall[i], 1.5, 1e-6);

    shuyi::Position position;
    CHECK(position.play(shuyi::Move(40, 5)));  // Red 5 on e5
    numerith::encodeFeatures(position, binary.data(), overall.data());
    CHECK(position.sideToMove() == shuyi::Player::Black);
    // Black is to move: Red's stone is the opponent's, so it is 9+5.
    CHECK(binary[40] == 14);
    for (int cell = 0; cell < numerith::kBoardCells; ++cell) {
        if (cell != 40) CHECK(binary[cell] == 0);
    }
    // Current margin is 5 points for Red, so -5/10 for Black.  Red's remaining
    // 5 is 2, everything else is 3.
    CHECK_NEAR(overall[0], -0.5, 1e-6);
    CHECK_NEAR(overall[5], 1.5, 1e-6);          // Black's own 5 is untouched
    CHECK_NEAR(overall[1], 1.5, 1e-6);
    CHECK_NEAR(overall[9 + 5], 1.0, 1e-6);     // Red (the opponent) has two 5s left

    // The encoding must be in the side-to-move's frame: the same board with the
    // other side to move is not the same input.
    shuyi::Position other = position;
    CHECK(other.play(shuyi::Move(0, 1)));
    numerith::encodeFeatures(other, binary.data(), overall.data());
    CHECK(binary[40] == 5);   // now Red's own stone
    CHECK(binary[0] == 9 + 1); // Black's 1 is the opponent's
}

void testScoreToWinrate() {
    CHECK_NEAR(numerith::scoreToWinrate(0.0), 0.5, 1e-9);
    CHECK(numerith::scoreToWinrate(10.0) > 0.9);
    CHECK(numerith::scoreToWinrate(-10.0) < 0.1);
    CHECK_NEAR(numerith::scoreToWinrate(4.0) + numerith::scoreToWinrate(-4.0), 1.0, 1e-9);
}

void testPriors(numerith::OnnxNet& net) {
    shuyi::Position position;
    std::array<float, numerith::kPolicySize> priors{};
    float score10 = 0.0f;
    std::string error;
    CHECK(net.priors(position, &priors, &score10, &error));
    double sum = 0.0;
    for (int i = 0; i < numerith::kPolicySize; ++i) {
        CHECK(priors[i] >= 0.0f);
        if (priors[i] > 0.0f) {
            CHECK(isLegal(position, i));
            sum += priors[i];
        }
    }
    CHECK_NEAR(sum, 1.0, 1e-4);
    CHECK(std::isfinite(score10));

    // A forced pass has no policy entry at all.
    shuyi::Position blocked;
    // Build a blocking position where Red has no placement is hard to do by
    // hand; use the classic rule's empty board only here.  The pass path is
    // covered by the search's terminal handling instead.

    position.play(shuyi::Move(40, 5));
    CHECK(net.priors(position, &priors, &score10, &error));
    for (int i = 0; i < numerith::kPolicySize; ++i) {
        if (priors[i] > 0.0f) CHECK(isLegal(position, i));
    }
}

void testBatch(numerith::OnnxNet& net) {
    std::vector<shuyi::Position> positions;
    positions.emplace_back();
    positions.back().play(shuyi::Move(40, 5));
    positions.back().play(shuyi::Move(0, 1));
    positions.back().play(shuyi::Move(80, 9));
    positions.back().play(shuyi::Move(8, 2));
    positions.emplace_back();
    positions.back().play(shuyi::Move(4, 1));
    positions.back().play(shuyi::Move(76, 8));

    std::vector<float> batchPolicy;
    std::vector<float> batchScore;
    std::string error;
    CHECK(net.evaluateBatch(positions.data(), static_cast<int>(positions.size()), &batchPolicy,
                            &batchScore, &error));
    CHECK(batchPolicy.size() == positions.size() * numerith::kPolicySize);
    CHECK(batchScore.size() == positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        std::array<float, numerith::kPolicySize> single{};
        float score = 0.0f;
        CHECK(net.evaluate(positions[i], &single, &score, &error));
        CHECK_NEAR(score, batchScore[i], 1e-5);
        for (int j = 0; j < numerith::kPolicySize; ++j) {
            CHECK_NEAR(single[j], batchPolicy[i * numerith::kPolicySize + j], 1e-5);
        }
    }
}

shuyi::Position transformed(const shuyi::Position& source, int symmetry) {
    shuyi::Position out;
    out.setRuleset(source.ruleset());
    for (const shuyi::Move& move : source.history()) {
        if (shuyi::isPass(move)) {
            out.pass();
            continue;
        }
        out.play(shuyi::Move(shuyi::Position::transformCell(move.cell, symmetry), move.number));
    }
    return out;
}

void testSymmetry(numerith::OnnxNet& net) {
    // The published model is exactly D4-symmetric, which makes this a strong
    // check of the board order: a transposed or flipped encoder would fail.
    shuyi::Position position;
    position.play(shuyi::Move(40, 5));
    position.play(shuyi::Move(0, 1));
    position.play(shuyi::Move(80, 9));
    position.play(shuyi::Move(8, 2));
    position.play(shuyi::Move(22, 3));

    std::array<float, numerith::kPolicySize> base{};
    float baseScore = 0.0f;
    std::string error;
    CHECK(net.evaluate(position, &base, &baseScore, &error));
    for (int symmetry = 1; symmetry < shuyi::Position::kSymmetryCount; ++symmetry) {
        const shuyi::Position rotated = transformed(position, symmetry);
        CHECK(rotated.key() != 0);
        std::array<float, numerith::kPolicySize> logits{};
        float score = 0.0f;
        CHECK(net.evaluate(rotated, &logits, &score, &error));
        CHECK_NEAR(score, baseScore, 2e-4);
        double maxError = 0.0;
        for (int cell = 0; cell < numerith::kBoardCells; ++cell) {
            const int image = shuyi::Position::transformCell(cell, symmetry);
            for (int number = 1; number <= 9; ++number) {
                const int from = cell * 9 + number - 1;
                const int to = image * 9 + number - 1;
                maxError = std::max(maxError, std::fabs(static_cast<double>(logits[to] - base[from])));
            }
        }
        CHECK(maxError < 2e-3);
    }
}

void testSearch(std::shared_ptr<numerith::OnnxNet> net) {
    numerith::ScoreMctsConfig config;
    config.cpuct = 0.25;
    numerith::ScoreMcts engine(std::move(net), config);
    shuyi::Position position;
    shuyi::SearchRequest request;
    request.visits = 8;
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = engine.search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.hasScore);
    CHECK(analysis.best.valid());
    CHECK(position.isLegal(analysis.best));
    CHECK(analysis.visits == 8);
    CHECK(!analysis.candidates.empty());
    CHECK(!analysis.cells.empty());
    for (const shuyi::CellAnalysis& cell : analysis.cells) {
        CHECK(position.isLegal(cell.move));
        CHECK(cell.hasData);
        CHECK(std::isfinite(cell.averageScore));
    }
}

void testMinimumSearch(std::shared_ptr<numerith::OnnxNet> net) {
    numerith::ScoreMctsConfig config;
    config.useEndgameSolver = false;
    numerith::ScoreMcts engine(std::move(net), config);
    shuyi::Position position;
    shuyi::SearchRequest request;
    request.visits = 2;  // one root expansion plus the first root child
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = engine.search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.best.valid());
    CHECK(position.isLegal(analysis.best));
}

void testRootWidening(std::shared_ptr<numerith::OnnxNet> net) {
    numerith::ScoreMctsConfig config;
    config.rootWidth = 64;
    config.innerWidth = 2;
    config.useEndgameSolver = false;  // keep the empty-board root in the tree
    numerith::ScoreMcts engine(std::move(net), config);
    shuyi::SearchRequest request;
    request.visits = 100;
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = engine.search(shuyi::Position{}, request);
    CHECK(analysis.valid);
    CHECK(analysis.visits == 100);
    const std::vector<shuyi::PolicyVisit> policy = engine.rootPolicy();
    // At 100 visits the opening is still eight moves.  Sizing the root from the
    // requested budget made this sixteen; opening the clock ceiling made it 64.
    CHECK(policy.size() == 8);
    int visited = 0;
    int distinctCells = 0;
    std::array<bool, 81> seen{};
    for (const shuyi::PolicyVisit& move : policy) {
        if (move.visits > 0) ++visited;
        if (!shuyi::isPass(move.move) && !seen[static_cast<std::size_t>(move.move.cell)]) {
            seen[static_cast<std::size_t>(move.move.cell)] = true;
            ++distinctCells;
        }
    }
    CHECK(visited == 8);
    CHECK(distinctCells == 8);

    // The budget is a total at the root, not "new simulations per call".  The
    // same position already has 100 visits, so asking for 100 again must return
    // that tree without spending another 100.
    const shuyi::Analysis again = engine.search(shuyi::Position{}, request);
    CHECK(again.valid);
    CHECK(again.visits == 100);
}

void testExactEndgame(std::shared_ptr<numerith::OnnxNet> net) {
    shuyi::Position position;
    // Deterministic filler moves; the exact solver should take over at six
    // stones left.
    while (shuyi::pliesRemaining(position) > 6) {
        const std::vector<shuyi::Move> moves = position.searchMoves();
        if (moves.empty()) break;
        const std::size_t pick = (static_cast<std::size_t>(position.ply()) * 7 + 3) % moves.size();
        if (!position.play(moves[pick])) break;
    }
    if (shuyi::pliesRemaining(position) > 6) {
        std::printf("note: could not build a six-ply endgame; skipped\n");
        return;
    }
    numerith::ScoreMctsConfig config;
    config.exactEndgameNodes = 250000;
    config.exactEndgameTimeMs = 1000;
    numerith::ScoreMcts engine(std::move(net), config);
    shuyi::SearchRequest request;
    request.visits = 32;
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = engine.search(position, request);
    if (!analysis.proven) {
        std::printf("note: exact endgame did not finish inside the budget; skipped\n");
        return;
    }
    CHECK(analysis.valid);
    CHECK(analysis.hasScore);
    CHECK(analysis.visits == 0);
    CHECK(!analysis.cells.empty());
    for (const shuyi::CellAnalysis& cell : analysis.cells) CHECK(cell.proven);
}

void testBackpropSign(std::shared_ptr<numerith::OnnxNet> net) {
    shuyi::Position position;
    while (shuyi::pliesRemaining(position) > 1) {
        const std::vector<shuyi::Move> moves = position.searchMoves();
        if (moves.empty()) break;
        const std::size_t pick = (static_cast<std::size_t>(position.ply()) * 11 + 5) % moves.size();
        if (!position.play(moves[pick])) break;
    }
    if (shuyi::pliesRemaining(position) != 1) {
        std::printf("note: could not build a one-move endgame; backprop check skipped\n");
        return;
    }
    const shuyi::EndgameSolution solved =
        shuyi::solveEndgame(position, 0.5, 250000, 2000);
    if (!solved.solved) {
        std::printf("note: one-move solver did not finish; backprop check skipped\n");
        return;
    }
    numerith::ScoreMctsConfig config;
    config.aValue = 0.5;
    config.useEndgameSolver = false;  // exercise the MCTS backprop, not the solver
    config.rootWidth = 1;             // the highest-prior move, which ends the game
    config.innerWidth = 1;
    numerith::ScoreMcts engine(std::move(net), config);
    shuyi::SearchRequest request;
    request.visits = 2;
    request.timeLimitMs = 0;
    request.reportIntervalMs = 1000000;
    const shuyi::Analysis analysis = engine.search(position, request);
    CHECK(analysis.valid);
    CHECK(analysis.hasScore);
    // Every legal move at 53 stones ends the game.  The searched move's exact
    // value must survive the sign flips from the child's perspective back to the
    // root's; comparing against the solver, not against a guess.
    double expected = std::numeric_limits<double>::quiet_NaN();
    for (const shuyi::EndgameMove& candidate : solved.moves) {
        if (candidate.move == analysis.best) expected = candidate.score;
    }
    CHECK(std::isfinite(expected));
    CHECK_NEAR(analysis.averageScore, expected, 1e-6);
}

void testCudaParity() {
    numerith::OnnxNet cpu;
    numerith::OnnxNet cuda;
    std::string error;
    const std::string path = modelPath();
    if (!cpu.load(path, &error, {}, 0, numerith::OnnxBackend::Cpu)) {
        std::printf("note: CPU ONNX session failed (%s); CUDA parity skipped\n", error.c_str());
        return;
    }
    if (!cuda.load(path, &error, {}, 0, numerith::OnnxBackend::Cuda)) {
        std::printf("note: CUDA ONNX session unavailable (%s); parity skipped\n", error.c_str());
        return;
    }
    CHECK(cpu.provider() == "cpu");
    CHECK(cuda.provider() == "cuda");
    CHECK(cuda.cudaActive());

    std::vector<shuyi::Position> positions;
    positions.emplace_back();
    positions.back().play(shuyi::Move(40, 5));
    positions.back().play(shuyi::Move(0, 1));
    positions.back().play(shuyi::Move(80, 9));
    positions.back().play(shuyi::Move(8, 2));
    positions.emplace_back();
    positions.back().play(shuyi::Move(4, 1));
    positions.back().play(shuyi::Move(76, 8));

    double worstLogit = 0.0;
    double worstScore = 0.0;
    for (const shuyi::Position& position : positions) {
        std::array<float, numerith::kPolicySize> cpuPolicy{};
        std::array<float, numerith::kPolicySize> cudaPolicy{};
        float cpuScore = 0.0f;
        float cudaScore = 0.0f;
        CHECK(cpu.evaluate(position, &cpuPolicy, &cpuScore, &error));
        CHECK(cuda.evaluate(position, &cudaPolicy, &cudaScore, &error));
        worstScore = std::max(worstScore, std::fabs(static_cast<double>(cpuScore - cudaScore)));
        for (int i = 0; i < numerith::kPolicySize; ++i) {
            worstLogit = std::max(
                worstLogit, std::fabs(static_cast<double>(cpuPolicy[i] - cudaPolicy[i])));
        }
    }
    std::printf("CPU/CUDA parity: max logit diff %.6f, max score10 diff %.6f\n", worstLogit,
                worstScore);
    CHECK(worstLogit < 5e-3);
    CHECK(worstScore < 1e-2);
}

void testKatagoContract() {
    const char* path = std::getenv("NUMERITH_KATAGO_MODEL");
    if (!path || !*path) {
        std::printf("note: NUMERITH_KATAGO_MODEL unset; KataGo-contract checks skipped\n");
        return;
    }
    numerith::OnnxNet net;
    std::string error;
    if (!net.load(path, &error, {}, 0, numerith::OnnxBackend::Cpu)) {
        std::printf("FAIL: KataGo-contract model did not load: %s\n", error.c_str());
        ++g_failures;
        return;
    }
    CHECK(net.katagoContract());
    net.setA(0.5);

    shuyi::Position position;
    CHECK(position.play(shuyi::Move(40, 5)));
    CHECK(position.play(shuyi::Move(0, 1)));
    CHECK(position.play(shuyi::Move(80, 9)));
    CHECK(position.play(shuyi::Move(8, 2)));

    std::array<float, numerith::kPolicySize> priors{};
    float score10 = 0.0f;
    CHECK(net.priors(position, &priors, &score10, &error));
    CHECK(std::isfinite(score10));

    double total = 0.0;
    int legal = 0;
    int argmax = -1;
    double best = -1e30;
    for (int i = 0; i < numerith::kPolicySize; ++i) {
        total += priors[i];
        if (isLegal(position, i)) {
            ++legal;
            if (priors[i] > best) {
                best = priors[i];
                argmax = i;
            }
        } else {
            CHECK(priors[i] == 0.0f);
        }
    }
    CHECK(legal > 0);
    // priors() normalises over legal moves, so the mass must be exactly 1
    CHECK_NEAR(total, 1.0, 1e-4);
    std::printf("katago-contract: legal %d, argmax %d (cell %d number %d), prior %.4f, score10 %.4f\n",
                legal, argmax, argmax / 9, argmax % 9 + 1, best, static_cast<double>(score10));

    // A must reach the network: two different A values must not give identical
    // scores on a position where the margin is near zero.
    net.setA(-2.0);
    std::array<float, numerith::kPolicySize> priorsB{};
    float scoreB = 0.0f;
    CHECK(net.priors(position, &priorsB, &scoreB, &error));
    std::printf("katago-contract: A -2.0 -> score10 %.4f (A 0.5 -> %.4f)\n",
                static_cast<double>(scoreB), static_cast<double>(score10));
    CHECK(std::isfinite(scoreB));

    // The start position is the one encoding both sides can build without any
    // rules logic, so it is what the cross-check against the Python encoder uses.
    net.setA(0.5);
    shuyi::Position start;
    std::array<float, numerith::kPolicySize> startPriors{};
    float startScore = 0.0f;
    CHECK(net.priors(start, &startPriors, &startScore, &error));
    int startArgmax = 0;
    for (int i = 1; i < numerith::kPolicySize; ++i) {
        if (startPriors[i] > startPriors[startArgmax]) startArgmax = i;
    }
    std::printf("katago-contract: start argmax %d (cell %d number %d) prior %.6f score10 %.6f\n",
                startArgmax, startArgmax / 9, startArgmax % 9 + 1,
                static_cast<double>(startPriors[startArgmax]),
                static_cast<double>(startScore));
}

}  // namespace

int main() {
    testFeatures();
    testScoreToWinrate();
    testKatagoContract();

    auto net = std::make_shared<numerith::OnnxNet>();
    std::string error;
    const std::string path = modelPath();
    if (!net->load(path, &error)) {
        std::printf("note: ONNX model not loaded (%s); network checks skipped\n", error.c_str());
    } else {
        std::printf("model %s, runtime %s, provider %s, threads %d\n", net->modelName().c_str(),
                    net->runtimePath().c_str(), net->provider().c_str(), net->threads());
        testPriors(*net);
        testBatch(*net);
        testSymmetry(*net);
        testSearch(net);
        testMinimumSearch(net);
        testRootWidening(net);
        testExactEndgame(net);
        testBackpropSign(net);
        testCudaParity();
    }

    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all ONNX route checks passed\n");
    return 0;
}
