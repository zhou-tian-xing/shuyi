#include "engine_view.h"

#include "json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

namespace shuyi {
namespace {

int intOf(const JsonValue& object, const char* key, int fallback = 0) {
    const JsonValue* value = object.find(key);
    return value ? value->asInt(fallback) : fallback;
}

double doubleOf(const JsonValue& object, const char* key, double fallback = 0.0) {
    const JsonValue* value = object.find(key);
    return value ? value->asNumber(fallback) : fallback;
}

bool boolOf(const JsonValue& object, const char* key, bool fallback = false) {
    const JsonValue* value = object.find(key);
    return value ? value->asBool(fallback) : fallback;
}

std::string stringOf(const JsonValue& object, const char* key) {
    const JsonValue* value = object.find(key);
    return value && value->isString() ? value->asString() : std::string();
}

// Same point of the board, under a symmetry that leaves the position unchanged.
bool symmetricCells(int a, int b, std::uint8_t mask) {
    for (int symmetry = 0; symmetry < Position::kSymmetryCount; ++symmetry) {
        if (((mask >> symmetry) & 1u) != 0u && Position::transformCell(a, symmetry) == b) {
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<int> rankAnalysisCells(const EngineAnalysisView& view, const Position& position) {
    std::vector<int> order;
    for (int index = 0; index < kCells; ++index) {
        const CellAnalysisView& cell = view.cells[index];
        // A solved cell is data even without visits: the solver answers without
        // simulating anything.  Any other cell needs the visits it was sampled with.
        if (view.hasCell[index] && (cell.proven || (cell.hasData && cell.visits > 0)) &&
            position.isLegal(cell.move)) {
            order.push_back(index);
        }
    }
    // The same rule the engine uses (mcts.cpp, rankedRootPoints): solved and
    // estimated points are two sequences, merged rather than compared pairwise.
    //   * solved points: by exact win rate, then exact margin (a solved win is
    //     first, and among wins the larger margin leads);
    //   * estimates: by the visits the search spent, so its favourite is first
    //     among the estimates;
    //   * a solved point is inserted into the estimate order by its win rate.
    // A pairwise "value, except that two estimates compare by visits" has cycles,
    // and a sort given one is undefined; the merge keeps the order a total order.
    std::vector<int> exactCells;
    std::vector<int> estimateCells;
    for (int index : order) {
        (view.cells[index].proven ? exactCells : estimateCells).push_back(index);
    }
    std::stable_sort(exactCells.begin(), exactCells.end(), [&](int a, int b) {
        const CellAnalysisView& lhs = view.cells[a];
        const CellAnalysisView& rhs = view.cells[b];
        if (std::fabs(lhs.winrate - rhs.winrate) > 1e-9) return lhs.winrate > rhs.winrate;
        if (lhs.hasScore != rhs.hasScore) return lhs.hasScore;
        if (lhs.hasScore && std::fabs(lhs.averageScore - rhs.averageScore) > 1e-9) {
            return lhs.averageScore > rhs.averageScore;
        }
        if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
        return lhs.move == view.best && rhs.move != view.best;
    });
    std::stable_sort(estimateCells.begin(), estimateCells.end(), [&](int a, int b) {
        const CellAnalysisView& lhs = view.cells[a];
        const CellAnalysisView& rhs = view.cells[b];
        // Among estimates, the visit count -- that is the engine's own pick (the
        // most visited root child), so the top row is the move the AI would make.
        // Ranked by the confidence bound instead, a move the search had looked at
        // a hundred visits less could sit above the one it spent the budget on:
        // the list reported certainty rather than attention.
        if (lhs.visits != rhs.visits) return lhs.visits > rhs.visits;
        // Equal visits: the engine broke the tie by edge order, and `view.best`
        // is that choice, so the representative goes first and the row and the
        // move the AI plays cannot disagree.
        if ((lhs.move == view.best) != (rhs.move == view.best)) return lhs.move == view.best;
        return lhs.winrate > rhs.winrate;
    });
    std::vector<int> merged;
    merged.reserve(order.size());
    std::size_t solved = 0;
    std::size_t estimated = 0;
    while (solved < exactCells.size() || estimated < estimateCells.size()) {
        if (estimated >= estimateCells.size()) {
            merged.push_back(exactCells[solved++]);
            continue;
        }
        if (solved >= exactCells.size()) {
            merged.push_back(estimateCells[estimated++]);
            continue;
        }
        if (view.cells[exactCells[solved]].winrate + 1e-9 >=
            view.cells[estimateCells[estimated]].winrate) {
            merged.push_back(exactCells[solved++]);
        } else {
            merged.push_back(estimateCells[estimated++]);
        }
    }
    order.swap(merged);
    return order;
}

std::vector<int> visibleAnalysisMarks(const EngineAnalysisView& view,
                                      const std::vector<int>& rankedCells) {
    std::vector<int> visible;
    visible.reserve(rankedCells.size());
    for (const int index : rankedCells) {
        const CellAnalysisView& info = view.cells[index];
        if (info.visits > 0 || info.proven) visible.push_back(index);
    }
    return visible;
}

bool analysisCellFullyProven(const CellAnalysisView& cell) {
    if (!cell.numbers.empty()) {
        for (const CellAnalysisView& number : cell.numbers) {
            if (!number.proven) return false;
        }
        return true;
    }
    return cell.moveCount > 0 && cell.provenCount == cell.moveCount;
}

std::vector<int> distinctSymmetricCells(const std::vector<int>& ranked,
                                        const EngineAnalysisView& view,
                                        const Position& position) {
    // A panel row is a *point*, and the isometries of a symmetric position make
    // several points the same option: a move at one of them has an equally good
    // move at each of the others, so printing all of them filled the panel with one
    // choice and pushed the real second one off it.
    //
    // The two cells fold even when their best *numbers* differ.  The number on a row
    // is what that cell's own search preferred, and in a symmetric position the two
    // searches are two noisy samples of the same set of moves: one may settle on a 2
    // and its mirror on a 3 with a single visit behind it.  Requiring the same number
    // made the fold vanish exactly where the search is noisy -- a position with two
    // stones on the anti-diagonal listed both f1-2 and i4-3.
    const std::uint8_t mask = position.symmetryMask();
    if (mask <= 1u) return ranked;  // identity only: nothing is equivalent
    std::vector<int> unique;
    unique.reserve(ranked.size());
    for (int index : ranked) {
        const int cell = view.cells[index].move.cell;
        bool duplicate = false;
        for (int kept : unique) {
            if (symmetricCells(view.cells[kept].move.cell, cell, mask)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) unique.push_back(index);
    }
    return unique;
}

Move parseMoveToken(const std::string& text) {
    if (text.empty() || text == "none" || text == "pass") return Move{};
    std::string cell;
    std::string number;
    std::size_t split = 0;
    while (split < text.size() && text[split] != ':' && text[split] != ' ') ++split;
    cell = text.substr(0, split);
    if (split < text.size()) {
        std::size_t start = split + 1;
        while (start < text.size() && text[start] == ' ') ++start;
        number = text.substr(start);
    }
    int index = 0;
    if (!parseSquare(cell, index)) return Move{};
    if (number.empty()) return Move{};
    int count = 0;
    try {
        count = std::stoi(number);
    } catch (...) {
        return Move{};
    }
    if (count < 1 || count > 9) return Move{};
    return Move(index, count);
}

namespace {

// 81 numbers in the engine's own cell order, or false when the field is missing
// or does not hold a complete board.  No map is better than half of one.
bool readMap(const JsonValue* node, std::array<float, kCells>& out) {
    if (!node || !node->isArray() || node->items.size() != kCells) return false;
    for (int index = 0; index < kCells; ++index) {
        const JsonValue& value = node->items[static_cast<std::size_t>(index)];
        if (!value.isNumber()) return false;
        out[static_cast<std::size_t>(index)] = static_cast<float>(value.asNumber());
    }
    return true;
}

} // namespace

bool parseAnalysis(const std::string& json, EngineAnalysisView& out, std::string* error) {
    JsonValue root;
    if (!parseJson(json, root, error)) return false;
    if (!root.isObject()) {
        if (error) *error = "analysis is not a JSON object";
        return false;
    }

    EngineAnalysisView view;
    view.kind = stringOf(root, "engine");
    view.turn = stringOf(root, "turn");
    view.backend = stringOf(root, "backend");
    view.nn = stringOf(root, "nn");
    view.mode = stringOf(root, "mode");
    view.visits = intOf(root, "visits");
    // Effort can exceed an int on a long run, and the panel reports it as a rate.
    view.nodes = static_cast<long long>(std::llround(doubleOf(root, "nodes")));
    view.depth = intOf(root, "depth");
    view.proven = boolOf(root, "proven");
    view.hasScore = boolOf(root, "has_score");
    view.winrate = doubleOf(root, "winrate", 0.5);
    view.averageScore = doubleOf(root, "score");
    const JsonValue* uncertainty = root.find("value_uncertainty");
    if (uncertainty && uncertainty->isNumber() && std::isfinite(uncertainty->number) &&
        uncertainty->number >= 0.0 && uncertainty->number <= 1.0) {
        view.hasValueUncertainty = true;
        view.valueUncertainty = uncertainty->number;
    }
    view.score = static_cast<int>(view.averageScore < 0 ? view.averageScore - 0.5
                                                        : view.averageScore + 0.5);
    view.elapsedMs = static_cast<long long>(std::llround(doubleOf(root, "elapsed_ms")));
    view.best = parseMoveToken(stringOf(root, "best"));
    // A finished position has an answer and no move: the result is decided, so the
    // engine publishes `proven` and the margin but no `best`.  That is still an
    // analysis -- the last position of a game is the one a reader steps onto -- and
    // treating it as "nothing" is why the final board showed no numbers and no map.
    view.valid = view.best.valid() || view.kind == "random" || (view.proven && view.hasScore);

    const JsonValue* pv = root.find("pv");
    if (pv && pv->isArray()) {
        for (const JsonValue& step : pv->items) {
            if (!step.isString()) continue;
            if (!view.pv.empty()) view.pv += ",";
            view.pv += step.asString();
            const Move move = parseMoveToken(step.asString());
            if (move.valid()) view.pvLine.push_back(move);
        }
    }

    // Per-cell ownership: 81 numbers in the engine's own cell order.  A partial
    // array is a broken engine, not a board, so it is dropped rather than
    // half-painted.  The hovered move's map is read by exactly the same rule.
    if (readMap(root.find("ownership"), view.ownership)) view.hasOwnership = true;
    view.hoverMove = parseMoveToken(stringOf(root, "hover"));
    if (readMap(root.find("hover_ownership"), view.hoverOwnership)) {
        view.hasHoverOwnership = view.hoverMove.valid();
    }
    const JsonValue* hoverMoves = root.find("hover_moves");
    if (hoverMoves && hoverMoves->isArray() && view.hoverMove.valid()) {
        view.hasHoverMoves = true;
        for (const JsonValue& item : hoverMoves->items) {
            if (!item.isObject()) continue;
            const int number = intOf(item, "number");
            if (number < 1 || number > 9) continue;
            CellAnalysisView detail;
            detail.move = Move(view.hoverMove.cell, number);
            detail.hasData = boolOf(item, "has_data");
            detail.winrate = doubleOf(item, "winrate", 0.5);
            detail.visits = intOf(item, "visits");
            detail.averageScore = doubleOf(item, "score");
            detail.hasScore = boolOf(item, "has_score");
            detail.proven = boolOf(item, "proven");
            view.hoverMoves.push_back(detail);
        }
    }

    const JsonValue* moves = root.find("moves");
    if (moves && moves->isArray()) {
        for (const JsonValue& item : moves->items) {
            if (!item.isObject()) continue;
            AnalysisCandidateView candidate;
            candidate.move = parseMoveToken(stringOf(item, "move"));
            if (!candidate.move.valid()) continue;
            candidate.winrate = doubleOf(item, "winrate", 0.5);
            candidate.visits = intOf(item, "visits");
            candidate.averageScore = doubleOf(item, "score");
            view.candidates.push_back(candidate);
        }
    }

    const JsonValue* cells = root.find("cells");
    if (cells && cells->isArray()) {
        for (const JsonValue& item : cells->items) {
            if (!item.isObject()) continue;
            int index = 0;
            if (!parseSquare(stringOf(item, "cell"), index)) continue;
            const int number = intOf(item, "number");
            if (number < 1 || number > 9) continue;
            CellAnalysisView info;
            info.move = Move(index, number);
            info.winrate = doubleOf(item, "winrate", 0.5);
            info.visits = intOf(item, "visits");
            info.averageScore = doubleOf(item, "score");
            // The engine publishes a cell only when it has something to say about
            // it, so presence is the flag.  Visits are not: the exact endgame
            // solver answers without running a single simulation, and a front end
            // that required visits > 0 threw every solved cell away -- the board
            // went blank exactly in the phase where the numbers are certain.
            info.hasData = true;
            info.moveCount = intOf(item, "move_count");
            info.provenCount = intOf(item, "proven_count");
            info.proven = boolOf(item, "proven");
            // Per cell, not per position: a solved move has an exact margin even
            // when the network has no score head, and an unsolved one may have no
            // score at all.  An older engine does not send the field; there the
            // position-level flag was the same decision for every cell, so it is
            // the honest fallback.
            info.hasScore = boolOf(item, "has_score", view.hasScore);
            const JsonValue* line = item.find("pv");
            if (line && line->isArray()) {
                for (const JsonValue& step : line->items) {
                    if (!step.isString()) continue;
                    const Move move = parseMoveToken(step.asString());
                    if (move.valid()) info.line.push_back(move);
                }
            }
            // Every legal number at the cell, whether the search visited it or
            // not.  The Ctrl-hover card reads this straight from the cached
            // analysis; no per-hover report is involved.
            const JsonValue* numbers = item.find("numbers");
            if (numbers && numbers->isArray()) {
                for (const JsonValue& entry : numbers->items) {
                    if (!entry.isObject()) continue;
                    const int count = intOf(entry, "number");
                    if (count < 1 || count > 9) continue;
                    CellAnalysisView detail;
                    detail.move = Move(index, static_cast<std::uint8_t>(count));
                    detail.hasData = boolOf(entry, "has_data");
                    detail.winrate = doubleOf(entry, "winrate", 0.5);
                    detail.visits = intOf(entry, "visits");
                    detail.averageScore = doubleOf(entry, "score");
                    detail.hasScore = boolOf(entry, "has_score");
                    detail.proven = boolOf(entry, "proven");
                    info.numbers.push_back(detail);
                }
            }
            view.cells[index] = info;
            view.hasCell[index] = true;
        }
    }

    out = std::move(view);
    return true;
}

bool analysisReplaces(const EngineAnalysisView& fresh, int freshRun,
                      const EngineAnalysisView& cached, int cachedRun) {
    if (!fresh.valid) return false;
    if (!cached.valid) return true;
    // A complete answer is final.  It simulated nothing, so its visits count is
    // zero -- the smaller number that would otherwise make it look stale next to
    // a partial proof.  Letting that proof replace it turns solved margins back
    // into "--", so keep the complete answer over every non-complete snapshot,
    // even one carrying a newer analysis run's number.
    if (analysisIsExact(cached)) return analysisIsExact(fresh);
    // Another run: the search tree behind the cached numbers was rebuilt, so the
    // two are not comparable and the newer ones are the truth.
    if (freshRun != cachedRun) return true;
    // Same run: the tree only grows, so a smaller snapshot is an older one -- a
    // proof excepted, which is exact however little it cost.
    if (fresh.proven != cached.proven) return fresh.proven;
    // A partial win/loss proof still carries the visits it was found with.  The
    // complete solver answer has visits == 0 because it simulated nothing; its
    // smaller visit count is not an older snapshot, and it replaces the partial
    // proof and all remaining network estimates in the same run.
    if (analysisIsExact(fresh)) return true;
    return fresh.visits >= cached.visits;
}

bool analysisIsExact(const EngineAnalysisView& view) {
    // A proof without its exact margin (hasScore false) is not a complete exact
    // answer: the UI must keep showing that the margins are unfinished.
    return view.valid && view.proven && view.hasScore && view.visits == 0;
}

} // namespace shuyi
