#pragma once

#include "shuyi/nn.h"
#include "shuyi/position.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace shuyi {

enum class EngineKind : std::uint8_t { Random = 0, Mcts = 1, MctsNn = 2 };

const char* engineName(EngineKind kind);
bool parseEngineName(const std::string& name, EngineKind& kind);

// Optional replacement for the CPU network forward.  The line-protocol engine
// hands in a CUDA evaluator when the build has one, so the UI's MCTS+NN can run
// on the GPU instead of one CPU core.  Left empty -> PolicyValueNet on the CPU.
// A is passed through: a model that cannot see it says so via `aInput`.
struct NnOverride {
    std::function<NnOutput(const Position&, double aValue)> evaluate;
    std::function<bool()> hasScoreHead;
    std::function<bool()> aInput;
    // Per-cell ownership of a position, when the active model has the 3-class
    // head: +1 where the side to move is expected to control the cell at the end,
    // -1 where the opponent is.  A front end that draws it asks the search for it
    // (`Engine::setReportOwnership`); the search never ranks a move by it.
    // `evaluate` already carries the map for the node it expands -- the head is a
    // convolution on the trunk it just computed -- so this entry point is for the
    // positions the search never evaluated: a hover over a move nobody played, or
    // a position with no tree at all.  Those do pay a forward.
    std::function<bool(const Position&, double aValue, std::array<float, kCells>&)> ownership;
    std::function<bool()> hasOwnership;
    // The v5 trunk loads without a PolicyValueNet behind it, so the two facts
    // the search used to read off that object have to come from the hook.
    // Optional: the CUDA backend leaves them empty and keeps using the loaded
    // PolicyValueNet, which is where it got them before.
    std::function<Ruleset()> ruleset;
    std::function<std::string()> modelName;
};

struct EngineOptions {
    // What the search maximises.  KataGo does not use the win probability alone:
    // near-saturated positions read 0.99 for every move, so the win term cannot
    // rank them while the margin still can.  See docs/UTILITY.md and shuyi.cfg.
    enum class SearchUtility {
        WinLoss,   // the pre-KataGo behaviour: rank by win probability only
        Score,     // the numerith_onnx route: rank by the score head's margin
        Mixed,     // weighted sum of both (default)
    };
    SearchUtility searchUtility = SearchUtility::Mixed;
    // Weights of the two terms in Mixed.  The sum is normalised away, so only
    // the ratio matters and the utility stays in [0, 1] -- which is what keeps
    // mctsPuct meaning the same thing in all three modes.
    double winLossUtilityFactor = 1.0;
    double scoreUtilityFactor = 0.35;
    // Points of margin at which the score term has moved most of the way to its
    // bound.  Larger = the margin keeps discriminating longer.
    double scoreUtilityScale = 3.0;

    std::uint64_t seed = 0x5EED5EED1234ULL;
    int timeLimitMs = 800;
    // Visits a search fills the position up to, and the default for a front end
    // that never asks: a clock budget makes the same position mean different
    // things on different machines, and an unbounded analysis drifted into
    // millions of visits.  Set 0 explicitly (protocol: `set_visits 0`) to fall
    // back to the clock.
    int visits = 512;
    int mctsMaxChildren = 48;
    // The widest the root may get.  The root opens `kRootOpeningWidth` moves and
    // grows by about one per 16 visits spent, for every kind of search -- a visit
    // budget, a clock, or an analysis the front end stops -- so this is a ceiling
    // on that growth, not the width itself.  Nothing expands a root move before a
    // visit lands on it.
    int mctsRootChildren = 64;
    // Pins the root width instead of growing it: PUCT chooses among exactly this
    // many moves, whatever the budget.  Unvisited moves use the parent's current
    // value and need not each receive a visit before another move can be revisited.
    // 0 keeps the progressive opening above.
    int mctsRootWidth = 0;
    // With this many plies left the tree stops pruning its width: exact terminal
    // results are worth more than any network estimate, and a pruned tree may
    // never reach them.  0 disables.
    int mctsFullWidthPlies = 6;
    // With this many stones left the last plies are solved exactly instead of
    // searched: every legal move gets its own margin, and the proof does not stop
    // at the first winning line.  The root solve works progressively, one root
    // move at a time: it starts with the current AI choice, publishes that point
    // as soon as its subtree is solved, and continues with the current choice
    // among the remaining points until every legal root move is exact.  A table
    // carries the work between slices, so the gate is an attempt threshold, not a
    // promise.  The analysis visit/clock/stop budget owns the whole request; the
    // solver has no independent total and never extends a finished move search.
    // 0 disables.
    int exactEndgamePlies = 10;
    // Legacy adaptive proving of the moves the search likes.  These passes call
    // solveEndgame synchronously, inside search(), outside the progressive root
    // solver's slices and its time/node budget.  Off by default: the old config's
    // 5 moves / 200k->1M nodes / 3M total / 1 s per attempt froze the info stream
    // for 1.46 s at 8 stones left and 1.31 s at 7.  Kept as an opt-in experiment,
    // not as a normal endgame path; `endgame.*` above does the default solving.
    int proofTopMoves = 0;
    // When explicitly opted in, run a proof pass every this many simulations
    // (0 = only once, when the visit budget is spent).  This is still blocking.
    int proofEveryVisits = 512;
    // Starting budget, per-pass ceiling and total ceiling for proving.  Every
    // attempt also has a wall-clock limit, because one ply of solving costs
    // anything from 15 k to 1.8 M nodes: proving must be a bounded speculation,
    // not a second search that owns the analysis.
    long long proofStartNodes = 60000;
    long long proofMaxNodes = 400000;
    long long proofMaxTotalNodes = 400000;
    int proofTimeMs = 100;
    int proofMaxPlies = 8;
    // There is deliberately no tree-size cap: a cap silently changed how leaves
    // were scored once it was reached (a stale build reported a hard 100% win at
    // ~35k visits that way).  The tree grows until the visit budget is spent, and
    // the only stop conditions are the budget, the clock and `stop`.
    double mctsC = 1.2;
    // Exploration constant for `winloss` and `mixed`.  It used to be 1.7, on the
    // argument that cpuct has to match the scale of Q.  Measurement retired that
    // argument: one model, 128 visits, 400 games, cpuct 0.25 beat 1.5 by
    // 241:159 (0.6025, 4.2σ, ~+72 Elo), and visit-weighted depth was flat
    // (3.03 to 3.07) anywhere from 0.75 to 10.  cpuct here weights value
    // against prior; it does not buy depth, and no unit dictates its value.
    double mctsPuct = 0.25;
    bool uncertaintyWeight = true;
    bool dynamicCpuct = true;
    double uncertaintyReference = 0.15;
    double uncertaintyFloor = 0.05;
    double uncertaintyMinWeight = 0.25;
    double uncertaintyMaxWeight = 3.0;
    double cpuctPriorStd = 0.15;
    double cpuctPriorWeight = 8.0;
    double cpuctMinScale = 0.5;
    double cpuctMaxScale = 3.0;
    // Exploration constant for `searchUtility = Score`.  A separate field so the
    // two routes stay independently tunable; it carries no claim about units.
    double scorePuct = 0.25;
    double scoreScale = 10.0;
    double nnPriorBlend = 0.5; // 1 = pure policy, 0 = uniform
    double nnValueBlend = 1.0; // 1 = pure value head, 0 = rollout
    double rootDirichletAlpha = 0.0; // >0 enables Dirichlet noise at the root
    double rootNoiseWeight = 0.25;
    double aValue = 1.0;
    std::string nnModelPath;
    std::shared_ptr<NnOverride> nnOverride;
    // Publish per-cell ownership with every analysis (protocol: `set_ownership`).
    bool reportOwnership = false;
};

struct AnalysisCandidate {
    Move move{};
    double winrate = 0.5;
    int visits = 0;
    int score = 0;
    double averageScore = 0.0; // side-to-move perspective, terminal points
};

struct CellAnalysis {
    int cell = 0;
    Move move{};         // recommended number at this cell
    double winrate = 0.5;
    int visits = 0;
    double averageScore = 0.0;
    bool hasData = false;
    // All legal numbers at this cell and how many have an exact result.  The
    // recommended move above is still the mixed exact/estimated choice.
    int moveCount = 0;
    int provenCount = 0;
    // The line the search expects after this move, in this cell's own frame and
    // starting with the move itself: "e5:3,d4:1".  A front end hovers a mark to
    // preview it.  Empty when the move was never searched.
    std::string pv;
    // averageScore is a real number: the exact margin of a solved line, or an
    // average over visits that carried a terminal/net score.  A false here means
    // "this cell has no score", which the front end shows as "--".  It is not the
    // same as 0.0: a position lost by 18 points used to report 0.0 because no
    // visit carried a score, and the board then read like an even game.
    bool hasScore = false;
    // This move's subtree is solved: winrate is exact rather than sampled.  When
    // hasScore is set, averageScore is the exact minimax margin; a proven
    // win/loss whose margin is not final yet has hasScore false, never a sampled
    // network value.  The UI trusts proven cells even with a low visit count.
    bool proven = false;
    // Every legal number at this cell -- including the ones the search never
    // visited (hasData=false) -- with whatever the analysis knows about it: exact
    // when proven, otherwise its MCTS estimate.  This is the Ctrl-hover card's
    // source.  Every snapshot carries the list for each cell it publishes, so the
    // window reads the cached analysis and never has to ask about one cell.
    std::vector<CellAnalysis> numbers;
};

struct PolicyVisit {
    Move move{};
    int visits = 0;
    double prior = 0.0;
};

struct Analysis {
    EngineKind kind = EngineKind::Random;
    // True only when averageScore is a real number: an exact terminal score or a
    // trained score head.  There is no "score from win rate" fallback any more,
    // so when this is false the UI shows "--" and no score is transmitted.
    bool hasScore = false;
    bool hasValueUncertainty = false;
    double valueUncertainty = 0.0; // Estimated standard error of the reported win probability.
    bool valid = false;
    // The search solved the position's result: win rate and best move are exact
    // game-theoretic values rather than estimates, and the visit budget was
    // deliberately left partly unspent.  score is exact when hasScore is set;
    // a proven result whose margin is not final yet publishes no score rather
    // than a sampled network value.
    bool proven = false;
    Move best{};
    int depth = 0;
    long long nodes = 0;
    int visits = 0;
    double winrate = 0.5;
    int score = 0; // side-to-move perspective, includes the A value
    double averageScore = 0.0;
    std::string pv;
    std::vector<AnalysisCandidate> candidates;
    std::vector<CellAnalysis> cells;
    // Per-cell expected ownership from the network's 3-class head, side-to-move
    // perspective: +1 where the side to move is expected to control the cell at
    // the end (the cell is worth a point to it), -1 where the opponent is, 0
    // where it is neutral.  The 81 values sum to the expected final score in
    // points, before the A term.  Only filled when the front end asked for it
    // (`Engine::setReportOwnership`) and the model carries the head.
    std::array<float, kCells> ownership{};
    bool hasOwnership = false;
    // The same map for the position after the move the front end last set with
    // `Engine::setHoveredMove`, in *this* position's frame: +1 means the side to
    // move here ends up controlling the cell.  `hoverMove` is the move it answers
    // for, so a front end that has since moved the pointer can tell.  Empty when
    // nothing is hovered or nothing can be said about that move.
    Move hoverMove{};
    // Every legal number at hoverMove.cell, including legal moves the search has
    // not visited (hasData=false).  This is the Ctrl-hover detail view; the cell's
    // single recommendation and its ordinary hover PV are unchanged.
    std::vector<CellAnalysis> hoverMoves;
    std::array<float, kCells> hoverOwnership{};
    bool hasHoverOwnership = false;
};

struct SearchRequest {
    int timeLimitMs = 800;
    // The total the root should hold when the search is over.  The search stops
    // there and answers at once, without a simulation, when the tree already holds
    // that many -- a budget is what the position should read, not what this call
    // may add, so an inherited tree costs only the difference.  The clock is
    // ignored while this is set: a visit budget is machine independent, so a
    // "10 ms" run can no longer silently turn into an 11-simulation run on a
    // slower CPU.  A front end that wants to show what the tree holds without
    // asking for a search at all uses `report` below.
    int visits = 0;
    // How often the search publishes a snapshot, in wall-clock milliseconds.
    // This is a reporting rate, never a stopping condition: the search ends on
    // the visit budget or on `stop`, so a slow machine streams fewer updates
    // instead of searching less.
    int reportIntervalMs = 100;
    const std::atomic<bool>* stop = nullptr;
    std::function<void(const Analysis&)> onUpdate;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual EngineKind kind() const = 0;
    // False with a reason when this engine cannot run as configured (a network
    // engine without a loadable model).  Callers must refuse the command instead
    // of silently searching with an empty prior.
    virtual bool ready(std::string* error) const {
        if (error) error->clear();
        return true;
    }
    virtual void reset() {}
    virtual void onPlay(const Position&, Move) {}
    // Name of the loaded network, empty for an engine without one.
    virtual std::string modelName() const { return {}; }
    virtual std::vector<PolicyVisit> rootPolicy() const { return {}; }
    virtual Analysis search(const Position& position, const SearchRequest& request) = 0;
    // What the tree already holds for this position, without a simulation.  An
    // invalid Analysis means "nothing" (a rebuilt tree, or an engine whose tree
    // cannot be read); it never means "search it".  A front end that wants to look
    // at the tree it just played into uses this instead of `search`: `search`
    // fills the position up to its budget, which is a search the caller did not
    // ask for -- and on a tree below the number it was handed, one it cannot
    // distinguish from "there is nothing here".
    virtual Analysis report(const Position&) { return Analysis{}; }

    // Whether the active network carries the 3-class ownership head, so an
    // analysis can publish `ownership` at all.  A front end greys the control out
    // when it is false instead of offering a switch that does nothing.
    virtual bool canReportOwnership() const { return false; }
    // Turn per-cell ownership on for every analysis this engine publishes.
    // Off by default, because it costs one extra network forward per reported
    // position and most front ends never draw it.
    virtual void setReportOwnership(bool) {}
    // The move a front end has under the pointer.  Every analysis published after
    // this carries that move's map, so the board can paint "who owns what if I
    // play this" without asking a question of its own -- one that a running search
    // would have to be stopped for.  An invalid move means "nothing is hovered".
    // A front end sets it as the pointer moves; nothing is computed here.
    virtual void setHoveredMove(Move) {}

    Move genmove(const Position& position, const SearchRequest& request);
};

std::unique_ptr<Engine> makeEngine(EngineKind kind, const EngineOptions& options);

// The exact answer for a finished game: the result is decided, the margin is final,
// and who owns each cell is the board itself -- no tree, no network, nothing to
// search.  Every game ends here, so this is the last position a front end shows; it
// used to be built by hand in two places, and the map was the part both forgot.
// The map is filled whenever the board can produce it: a caller that publishes
// ownership only sometimes (see `Engine::setReportOwnership`) clears it.
Analysis finishedAnalysis(const Position& position, double aValue);

} // namespace shuyi
