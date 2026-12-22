#include "shuyi/protocol_json.h"

#include "shuyi/format.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace shuyi {
namespace {

// Fixed precision, and never "nan"/"inf": a JSON document with those is not
// valid JSON, and a front end must never have to special-case them.
std::string number(double value, int decimals) {
    if (!std::isfinite(value)) value = 0.0;
    // -0.0 is a real double (a score that came out exactly even from the losing
    // side) and snprintf prints it as "-0.000".  Every front end would then show
    // a minus sign on a drawn position, so zero is written as zero.
    if (value == 0.0) value = 0.0;
    char buffer[64]{};
    std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
    return buffer;
}

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char escape[8]{};
                std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned char>(c));
                out += escape;
            } else {
                out += c;
            }
        }
    }
    out += '"';
    return out;
}

std::string moveText(Move move) {
    if (!move.valid()) return "none";
    return squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
}

// A line of moves ("e5:3,d4:1") as a JSON array, so a front end never has to
// split a string to draw it.
std::string pvArray(const std::string& pv) {
    std::string out = "[";
    std::size_t start = 0;
    bool first = true;
    while (start <= pv.size()) {
        const std::size_t comma = pv.find(',', start);
        const std::string step =
            pv.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!step.empty()) {
            if (!first) out += ',';
            out += quoted(step);
            first = false;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    out += ']';
    return out;
}

// The per-number detail list shared by a cell's numbers field and by the
// pointer's hover_moves: one entry per legal number, whether or not it has data.
std::string numberDetailsJson(const std::vector<CellAnalysis>& details) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < details.size(); ++i) {
        const CellAnalysis& detail = details[i];
        if (i) out << ',';
        out << "{\"number\":" << static_cast<int>(detail.move.number)
            << ",\"has_data\":" << (detail.hasData ? "true" : "false")
            << ",\"winrate\":" << number(detail.winrate, 4)
            << ",\"visits\":" << detail.visits
            << ",\"score\":" << number(detail.averageScore, 3)
            << ",\"has_score\":" << (detail.hasScore ? "true" : "false")
            << ",\"proven\":" << (detail.proven ? "true" : "false") << '}';
    }
    out << ']';
    return out.str();
}

} // namespace

std::string ownershipJson(const std::array<float, kCells>& cells) {
    std::string out = "[";
    for (int cell = 0; cell < kCells; ++cell) {
        if (cell) out += ',';
        out += number(cells[static_cast<std::size_t>(cell)], 3);
    }
    out += ']';
    return out;
}

std::string analysisJson(const Analysis& analysis, const std::string& backend,
                         const std::string& turn, long long elapsedMs, const std::string& nn,
                         bool aInput) {
    std::ostringstream out;
    out << '{';
    out << "\"engine\":" << quoted(engineName(analysis.kind));
    out << ",\"turn\":" << quoted(turn);
    out << ",\"backend\":" << quoted(backend);
    out << ",\"visits\":" << analysis.visits;
    out << ",\"nodes\":" << analysis.nodes;
    out << ",\"depth\":" << analysis.depth;
    out << ",\"proven\":" << (analysis.proven ? "true" : "false");
    out << ",\"winrate\":" << number(analysis.winrate, 4);
    out << ",\"has_score\":" << (analysis.hasScore ? "true" : "false");
    out << ",\"score\":" << number(analysis.averageScore, 3);
    if (analysis.hasValueUncertainty && !analysis.proven) {
        out << ",\"value_uncertainty\":" << number(analysis.valueUncertainty, 5);
    }
    out << ",\"best\":" << quoted(moveText(analysis.best));
    out << ",\"elapsed_ms\":" << elapsedMs;
    out << ",\"nn\":" << quoted(nn);
    out << ",\"a_input\":" << (aInput ? 1 : 0);

    if (!analysis.pv.empty()) {
        out << ",\"pv\":" << pvArray(analysis.pv);
    }

    // Per-cell ownership, one number per square in the engine's own cell order
    // (index = 9 * rank + file, so entry 0 is a1).  Present only when the front
    // end asked for it and the model has the head.
    if (analysis.hasOwnership) {
        out << ",\"ownership\":" << ownershipJson(analysis.ownership);
    }

    // The same map for the move under the front end's pointer (`set_hover`),
    // published with every analysis so the board can paint "and if I play this"
    // without asking a question that would have to stop the search.  `hover` names
    // the move, so a front end that moved the pointer meanwhile can tell.
    if (analysis.hoverMove.valid() &&
        (analysis.hasHoverOwnership || !analysis.hoverMoves.empty())) {
        out << ",\"hover\":" << quoted(moveText(analysis.hoverMove));
    }
    if (analysis.hasHoverOwnership && analysis.hoverMove.valid()) {
        out << ",\"hover_ownership\":" << ownershipJson(analysis.hoverOwnership);
    }
    if (!analysis.hoverMoves.empty() && analysis.hoverMove.valid()) {
        out << ",\"hover_moves\":" << numberDetailsJson(analysis.hoverMoves);
    }

    out << ",\"moves\":[";
    for (std::size_t i = 0; i < analysis.candidates.size(); ++i) {
        const AnalysisCandidate& candidate = analysis.candidates[i];
        if (i) out << ',';
        out << "{\"move\":" << quoted(moveText(candidate.move))
            << ",\"winrate\":" << number(candidate.winrate, 4)
            << ",\"visits\":" << candidate.visits
            << ",\"score\":" << number(candidate.averageScore, 3) << '}';
    }
    out << ']';

    out << ",\"cells\":[";
    bool firstCell = true;
    for (const CellAnalysis& cell : analysis.cells) {
        if (!cell.hasData) continue;
        if (!firstCell) out << ',';
        firstCell = false;
        out << "{\"cell\":" << quoted(squareName(cell.cell))
            << ",\"number\":" << static_cast<int>(cell.move.number)
            << ",\"winrate\":" << number(cell.winrate, 4)
            << ",\"visits\":" << cell.visits
            << ",\"score\":" << number(cell.averageScore, 3)
            << ",\"has_score\":" << (cell.hasScore ? "true" : "false")
            << ",\"proven\":" << (cell.proven ? "true" : "false")
            << ",\"move_count\":" << cell.moveCount
            << ",\"proven_count\":" << cell.provenCount;
        // Every legal number at this cell, whether the search visited it or not.
        // A front end draws Ctrl-hover from this list, straight out of the cached
        // analysis -- no per-hover report is needed for it.
        if (!cell.numbers.empty()) out << ",\"numbers\":" << numberDetailsJson(cell.numbers);
        if (!cell.pv.empty()) out << ",\"pv\":" << pvArray(cell.pv);
        out << '}';
    }
    out << ']';
    out << '}';
    return out.str();
}

} // namespace shuyi
