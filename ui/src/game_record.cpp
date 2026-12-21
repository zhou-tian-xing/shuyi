#include "game_record.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sstream>

namespace shuyi {
namespace {

std::string trim(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

// A number with a fixed number of decimals.  The text form has to be stable:
// saving a record that was just loaded must not rewrite it.
std::string fixed(double value, int places) {
    if (value == 0.0) value = 0.0;  // no "-0.0000"
    char buffer[64]{};
    std::snprintf(buffer, sizeof(buffer), "%.*f", places, value);
    return buffer;
}

std::vector<std::string> splitWords(const std::string& text) {
    std::vector<std::string> words;
    std::string current;
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!current.empty()) words.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    if (!current.empty()) words.push_back(current);
    return words;
}

bool parseDouble(const std::string& text, double* value) {
    if (text.empty()) return false;
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size()) return false;
    if (value) *value = parsed;
    return true;
}

bool parseInteger(const std::string& text, long long* value) {
    if (text.empty()) return false;
    char* end = nullptr;
    const long long parsed = std::strtoll(text.c_str(), &end, 10);
    if (end != text.c_str() + text.size()) return false;
    if (value) *value = parsed;
    return true;
}

} // namespace

std::wstring moveLabel(Move move) {
    if (isPass(move)) return L"pass";
    if (!move.valid()) return std::wstring();
    const std::string text = squareName(move.cell);
    std::wstring wide(text.begin(), text.end());
    wide += L"-";
    wide += std::to_wstring(static_cast<int>(move.number));
    return wide;
}

std::string moveProtocolText(Move move) {
    if (isPass(move)) return "pass";
    if (!move.valid()) return std::string();
    return squareName(move.cell) + ":" + std::to_string(static_cast<int>(move.number));
}

bool parseMoveLabel(const std::string& text, Move& move) {
    if (text == "pass") {
        move = Move(kPassCell, kPassNumber);
        return true;
    }
    // "a4-2" in the record, "a4:2" in the protocol.
    std::string cell;
    std::string number;
    std::size_t split = 0;
    while (split < text.size() && text[split] != '-' && text[split] != ':') ++split;
    cell = text.substr(0, split);
    if (split < text.size()) number = text.substr(split + 1);
    int index = 0;
    if (!parseSquare(cell, index) || number.empty()) return false;
    int count = 0;
    for (char c : number) {
        if (c < '0' || c > '9') return false;
        count = count * 10 + (c - '0');
    }
    if (count < 1 || count > 9) return false;
    move = Move(index, count);
    return true;
}

GameRecord::GameRecord() {
    nodes_.emplace_back();
}

int GameRecord::depth(int id) const {
    int depth = 0;
    for (int walk = parentOf(id); walk >= 0; walk = parentOf(walk)) ++depth;
    return depth;
}

std::vector<int> GameRecord::line(int id) const {
    std::vector<int> path;
    for (int walk = id; walk > 0 && contains(walk); walk = parentOf(walk)) path.push_back(walk);
    std::reverse(path.begin(), path.end());
    return path;
}

std::vector<int> GameRecord::mainLine(int id) const {
    if (!contains(id)) return std::vector<int>();
    std::vector<int> path = line(id);
    for (int walk = id; !childrenOf(walk).empty();) {
        walk = childrenOf(walk).front();
        path.push_back(walk);
    }
    return path;
}

int GameRecord::addChild(int parent, Move move) {
    if (!contains(parent)) parent = 0;
    for (int child : nodes_[static_cast<std::size_t>(parent)].children) {
        if (nodes_[static_cast<std::size_t>(child)].move == move) return child;
    }
    const int id = count();
    nodes_.emplace_back();
    RecordNode& node = nodes_.back();
    node.parent = parent;
    node.move = move;
    nodes_[static_cast<std::size_t>(parent)].children.push_back(id);
    return id;
}

int GameRecord::play(int parent, Move move) {
    current_ = addChild(parent, move);
    return current_;
}

int GameRecord::select(int id) {
    if (contains(id)) current_ = id;
    return current_;
}

int GameRecord::up() {
    const int parent = parentOf(current_);
    if (parent < 0) return -1;
    current_ = parent;
    return current_;
}

int GameRecord::down() {
    const auto& children = childrenOf(current_);
    if (children.empty()) return -1;
    current_ = children.front();  // the trunk: leftmost column in the tree view
    return current_;
}

bool GameRecord::erase(int id) {
    if (id <= 0 || !contains(id)) return false;
    const int parent = parentOf(id);
    // Rebuild the tree in pre-order, skipping the deleted subtree.  Rebuilding
    // beats splicing indices: every node id that survives keeps its analysis and
    // there is exactly one place where ids are remapped.
    //
    // The root survives every erase -- it is the position the game starts from --
    // so it is carried over whole, analysis included.  A fresh root would have
    // thrown away the empty board's analysis on the first delete.
    std::vector<RecordNode> fresh(1);
    fresh[0] = nodes_[0];
    fresh[0].children.clear();  // rebuilt below, minus the deleted subtree
    std::vector<int> remap(nodes_.size(), -1);
    remap[0] = 0;
    const std::function<int(int, int)> copy = [&](int old, int newParent) -> int {
        const int created = static_cast<int>(fresh.size());
        fresh.emplace_back();
        remap[static_cast<std::size_t>(old)] = created;
        RecordNode& target = fresh.back();
        target.parent = newParent;
        target.move = nodes_[static_cast<std::size_t>(old)].move;
        target.analysis = nodes_[static_cast<std::size_t>(old)].analysis;
        target.run = nodes_[static_cast<std::size_t>(old)].run;
        for (int child : nodes_[static_cast<std::size_t>(old)].children) {
            if (child == id) continue;
            const int copied = copy(child, created);
            fresh[static_cast<std::size_t>(created)].children.push_back(copied);
        }
        return created;
    };
    for (int child : nodes_[0].children) {
        if (child == id) continue;
        // Build the child first: `fresh` reallocates inside copy(), and a
        // reference taken from it before the call would dangle.
        const int copied = copy(child, 0);
        fresh[0].children.push_back(copied);
    }
    nodes_ = std::move(fresh);
    current_ = remap[static_cast<std::size_t>(parent)];
    if (current_ < 0) current_ = 0;
    return true;
}

void GameRecord::setAnalysis(int id, EngineAnalysisView analysis, int run) {
    if (!contains(id)) return;
    RecordNode& node = nodes_[static_cast<std::size_t>(id)];
    node.analysis = std::move(analysis);
    node.run = run;
}

void GameRecord::setPlayers(std::string red, std::string black) {
    redName_ = std::move(red);
    blackName_ = std::move(black);
}

void GameRecord::writeLineText(std::string& out, int node) const {
    const auto& children = childrenOf(node);
    if (children.empty()) return;
    out += moveProtocolText(nodes_[static_cast<std::size_t>(children.front())].move);
    out += ' ';
    for (std::size_t i = 1; i < children.size(); ++i) {
        out += '(';
        out += moveProtocolText(nodes_[static_cast<std::size_t>(children[i])].move);
        out += ' ';
        writeLineText(out, children[i]);
        out += ')';
        out += ' ';
    }
    writeLineText(out, children.front());
}

// The file format, in full:
//
//   # shuyi record v2
//   ruleset blocking
//   #red 你
//   #black tf2-b4c128nbt-s721707-d12131068.bin
//   moves a4:2 b2:5 (c3:1 ) d4:7
//   #node <path> wr <f> winrate_se <f> visits <i> proven <0|1> nodes <i> ms <i> best <move|-> score <f|->
//   #cell <path> <move> <wr> <visits> <proven> <has_score> <score|-> [<line>] [move_count <n> proven_count <n>]
//   #cand <path> <move> <wr> <visits> <score>
//
// `#red` and `#black` are optional: who played each side, as the window knew it
// when the game started.  A record that does not say simply has neither line, and
// every reader so far skips `#`-prefixed lines it does not recognise.
//
// `<line>` (optional, appended) is the line the engine expects after that move,
// comma separated, the move itself first: it is what the board previews when the
// mark is under the cursor.  A reader that predates it stops at the score, which
// is the last field it knows.
//
// `<path>` is the move sequence that reaches the node, in the same spelling the
// `moves` line uses, joined by '/' (`.` is the empty board).  A path rather than a
// node number: numbers are an implementation detail of the tree and change when a
// branch is deleted.
std::string GameRecord::save(Ruleset ruleset) const {
    std::string out = "# shuyi record v2\n";
    out += "ruleset ";
    out += rulesetName(ruleset);
    out += '\n';
    // Optional, and only when known: an empty line would claim the side is called
    // nothing.
    if (!redName_.empty()) {
        out += "#red ";
        out += redName_;
        out += '\n';
    }
    if (!blackName_.empty()) {
        out += "#black ";
        out += blackName_;
        out += '\n';
    }
    out += "moves ";
    writeLineText(out, 0);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\n')) out.pop_back();
    out += '\n';
    writeAnalysis(out, 0, ".");
    return out;
}

void GameRecord::writeAnalysis(std::string& out, int node, const std::string& path) const {
    const EngineAnalysisView& view = nodes_[static_cast<std::size_t>(node)].analysis;
    if (view.valid) {
        out += "#node ";
        out += path;
        // A traditional search never published a win rate, so the file must not
        // write the view's 0.5 default as if it had.  `wr` is optional on read.
        const bool hasWinrate = view.kind != "shuyi_prob";
        if (hasWinrate) {
            out += " wr ";
            out += fixed(view.winrate, 4);
        }
        if (view.hasValueUncertainty && !view.proven) {
            out += " winrate_se ";
            out += fixed(view.valueUncertainty, 5);
        }
        out += " visits ";
        out += std::to_string(view.visits);
        out += " proven ";
        out += view.proven ? "1" : "0";
        out += " nodes ";
        out += std::to_string(view.nodes);
        out += " depth ";
        out += std::to_string(view.depth);
        out += " ms ";
        out += std::to_string(view.elapsedMs);
        out += " best ";
        out += view.best.valid() ? moveProtocolText(view.best) : std::string("-");
        out += " score ";
        out += view.hasScore ? fixed(view.averageScore, 4) : std::string("-");
        if (!view.backend.empty()) {
            out += " backend ";
            out += view.backend;
        }
        // The engine's identity and its own mode, so a record re-opened later is
        // still drawn the way that engine's numbers can be drawn (a traditional
        // search has no win-rate curve to show).  Additive: an older reader
        // ignores keys it does not know.
        if (!view.kind.empty()) {
            out += " engine ";
            out += view.kind;
        }
        if (!view.mode.empty()) {
            out += " mode ";
            out += view.mode;
        }
        if (!view.turn.empty()) {
            out += " turn ";
            out += view.turn;
        }
        if (!view.pv.empty()) {
            out += " pv ";
            out += view.pv;
        }
        out += '\n';
        for (int cell = 0; cell < kCells; ++cell) {
            if (!view.hasCell[cell]) continue;
            const CellAnalysisView& info = view.cells[cell];
            out += "#cell ";
            out += path;
            out += ' ';
            out += moveProtocolText(info.move);
            out += ' ';
            out += fixed(info.winrate, 4);
            out += ' ';
            out += std::to_string(info.visits);
            out += ' ';
            out += info.proven ? "1" : "0";
            out += ' ';
            out += info.hasScore ? "1" : "0";
            out += ' ';
            out += info.hasScore ? fixed(info.averageScore, 4) : std::string("-");
            if (info.line.size() > 1) {
                out += ' ';
                for (std::size_t i = 0; i < info.line.size(); ++i) {
                    if (i) out += ',';
                    out += moveProtocolText(info.line[i]);
                }
            }
            if (info.moveCount > 0) {
                if (info.line.size() <= 1) out += " -";
                out += " move_count ";
                out += std::to_string(info.moveCount);
                out += " proven_count ";
                out += std::to_string(info.provenCount);
            }
            out += '\n';
        }
        for (const AnalysisCandidateView& candidate : view.candidates) {
            if (!candidate.move.valid()) continue;
            out += "#cand ";
            out += path;
            out += ' ';
            out += moveProtocolText(candidate.move);
            out += ' ';
            out += fixed(candidate.winrate, 4);
            out += ' ';
            out += std::to_string(candidate.visits);
            out += ' ';
            out += fixed(candidate.averageScore, 4);
            out += '\n';
        }
    }
    for (int child : nodes_[static_cast<std::size_t>(node)].children) {
        const std::string move = moveProtocolText(nodes_[static_cast<std::size_t>(child)].move);
        writeAnalysis(out, child, path == "." ? move : path + "/" + move);
    }
}

bool GameRecord::load(const std::string& text, Ruleset* ruleset, std::string* error) {
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        return false;
    };
    Ruleset parsedRuleset = ruleset ? *ruleset : kDefaultRuleset;
    std::string moves;
    std::vector<std::string> analysisLines;
    redName_.clear();
    blackName_.clear();
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string trimmed = trim(line);
        if (trimmed.empty()) continue;
        // Who played, when the file says.  Read before the generic `#` skip below,
        // which is what lets every other reader ignore these lines.
        if (trimmed.rfind("#red ", 0) == 0) {
            redName_ = trim(trimmed.substr(5));
            continue;
        }
        if (trimmed.rfind("#black ", 0) == 0) {
            blackName_ = trim(trimmed.substr(7));
            continue;
        }
        // Analysis lines are comments to a reader that does not know them, which is
        // what keeps a record written by this version readable by an older one.
        if (trimmed.rfind("#node ", 0) == 0 || trimmed.rfind("#cell ", 0) == 0 ||
            trimmed.rfind("#cand ", 0) == 0) {
            analysisLines.push_back(trimmed);
            continue;
        }
        if (trimmed[0] == '#') continue;
        if (trimmed.rfind("ruleset ", 0) == 0) {
            if (!parseRuleset(trim(trimmed.substr(8)), parsedRuleset)) {
                return fail("unknown rule set: " + trimmed.substr(8));
            }
            continue;
        }
        if (trimmed.rfind("moves ", 0) == 0) {
            moves += trimmed.substr(6);
            moves += ' ';
            continue;
        }
        // A bare move list (no header) is accepted: it is what a user is likely
        // to paste or write by hand.
        moves += trimmed;
        moves += ' ';
    }
    if (trim(moves).empty()) return fail("the record has no moves");

    // Tokens: parentheses are their own tokens even without spaces around them.
    std::vector<std::string> tokens;
    std::string current;
    for (char c : moves) {
        if (c == '(' || c == ')') {
            if (!current.empty()) tokens.push_back(current);
            current.clear();
            tokens.emplace_back(1, c);
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!current.empty()) tokens.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    if (!current.empty()) tokens.push_back(current);

    nodes_.clear();
    nodes_.emplace_back();
    current_ = 0;
    // PGN variation semantics: `(` starts an alternative to the move just played,
    // so the variation's parent is that move's parent, and `)` returns to the
    // move being replaced.
    struct Saved {
        int parent = 0;
        int last = -1;
    };
    std::vector<Saved> stack;
    int parent = 0;
    int last = -1;
    int mainTail = 0;
    for (const std::string& token : tokens) {
        if (token == "(") {
            stack.push_back({parent, last});
            parent = last >= 0 ? parentOf(last) : parent;
            last = -1;
            continue;
        }
        if (token == ")") {
            if (stack.empty()) return fail("unbalanced ')' in the record");
            parent = stack.back().parent;
            last = stack.back().last;
            stack.pop_back();
            continue;
        }
        Move move;
        if (!parseMoveLabel(token, move)) return fail("not a move: " + token);
        parent = addChild(parent, move);
        last = parent;
        if (stack.empty()) mainTail = parent;
    }
    if (!stack.empty()) return fail("unbalanced '(' in the record");
    current_ = mainTail;
    for (const std::string& analysisLine : analysisLines) {
        if (!loadAnalysisLine(analysisLine, error)) return false;
    }
    if (ruleset) *ruleset = parsedRuleset;
    if (error) error->clear();
    return true;
}

namespace {

// The node a `<path>` names, or -1 when the record has no such line.
int nodeForPath(const std::vector<RecordNode>& nodes, const std::string& path) {
    if (path == ".") return 0;
    int node = 0;
    std::size_t start = 0;
    while (true) {
        const std::size_t slash = path.find('/', start);
        const std::string token =
            path.substr(start, slash == std::string::npos ? std::string::npos : slash - start);
        Move move;
        if (!parseMoveLabel(token, move)) return -1;
        int found = -1;
        for (int child : nodes[static_cast<std::size_t>(node)].children) {
            if (nodes[static_cast<std::size_t>(child)].move == move) {
                found = child;
                break;
            }
        }
        if (found < 0) return -1;
        node = found;
        if (slash == std::string::npos) return node;
        start = slash + 1;
    }
}

} // namespace

bool GameRecord::loadAnalysisLine(const std::string& line, std::string* error) {
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        return false;
    };
    const std::vector<std::string> word = splitWords(line);
    if (word.size() < 2) return fail("truncated analysis line: " + line);
    const int node = nodeForPath(nodes_, word[1]);
    if (node < 0) return fail("analysis for a move that is not in the record: " + word[1]);
    EngineAnalysisView& view = nodes_[static_cast<std::size_t>(node)].analysis;
    if (word[0] == "#cell") {
        // #cell <path> <move> <wr> <visits> <proven> <has_score> <score>
        if (word.size() < 8) return fail("truncated cell line: " + line);
        Move move;
        if (!parseMoveLabel(word[2], move) || isPass(move)) {
            return fail("not a placement: " + word[2]);
        }
        CellAnalysisView info;
        info.move = move;
        info.hasData = true;
        if (!parseDouble(word[3], &info.winrate)) return fail("bad cell win rate: " + word[3]);
        long long visits = 0;
        if (!parseInteger(word[4], &visits)) return fail("bad cell visits: " + word[4]);
        info.visits = static_cast<int>(std::clamp<long long>(visits, 0, 1LL << 30));
        info.proven = word[5] == "1";
        info.hasScore = word[6] == "1";
        if (info.hasScore && !parseDouble(word[7], &info.averageScore)) {
            return fail("bad cell score: " + word[7]);
        }
        // Optional: the line after that move, "e5:3,d4:1".  A file written before
        // this field existed simply has nothing there.
        if (word.size() > 8) {
            std::size_t start = 0;
            while (start <= word[8].size()) {
                const std::size_t comma = word[8].find(',', start);
                const std::string token =
                    word[8].substr(start, comma == std::string::npos ? std::string::npos
                                                                     : comma - start);
                Move step;
                if (parseMoveLabel(token, step)) info.line.push_back(step);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        for (std::size_t i = 9; i + 1 < word.size(); i += 2) {
            long long count = 0;
            if (!parseInteger(word[i + 1], &count) || count < 0 || count > 9) {
                return fail("bad cell proof count: " + word[i + 1]);
            }
            if (word[i] == "move_count") info.moveCount = static_cast<int>(count);
            else if (word[i] == "proven_count") info.provenCount = static_cast<int>(count);
        }
        view.cells[move.cell] = info;
        view.hasCell[move.cell] = true;
        view.valid = true;
        return true;
    }
    if (word[0] == "#cand") {
        // #cand <path> <move> <wr> <visits> <score>
        if (word.size() < 6) return fail("truncated candidate line: " + line);
        Move move;
        if (!parseMoveLabel(word[2], move)) return fail("not a move: " + word[2]);
        AnalysisCandidateView candidate;
        candidate.move = move;
        if (!parseDouble(word[3], &candidate.winrate)) return fail("bad candidate win rate");
        long long visits = 0;
        if (!parseInteger(word[4], &visits)) return fail("bad candidate visits");
        candidate.visits = static_cast<int>(std::clamp<long long>(visits, 0, 1LL << 30));
        if (!parseDouble(word[5], &candidate.averageScore)) return fail("bad candidate score");
        view.candidates.push_back(candidate);
        view.valid = true;
        return true;
    }
    // #node <path> key value ...
    if (word.size() % 2 != 0) return fail("odd field list in a node line: " + line);
    for (std::size_t i = 2; i + 1 < word.size(); i += 2) {
        const std::string& key = word[i];
        const std::string& value = word[i + 1];
        if (key == "wr") {
            if (!parseDouble(value, &view.winrate)) return fail("bad win rate: " + value);
        } else if (key == "winrate_se") {
            if (!parseDouble(value, &view.valueUncertainty) ||
                !(view.valueUncertainty >= 0.0 && view.valueUncertainty <= 1.0))
                return fail("bad value uncertainty: " + value);
            view.hasValueUncertainty = true;
        } else if (key == "visits") {
            long long visits = 0;
            if (!parseInteger(value, &visits)) return fail("bad visits: " + value);
            view.visits = static_cast<int>(std::clamp<long long>(visits, 0, 1LL << 30));
        } else if (key == "proven") {
            view.proven = value == "1";
        } else if (key == "nodes") {
            if (!parseInteger(value, &view.nodes)) return fail("bad node count: " + value);
        } else if (key == "depth") {
            long long depth = 0;
            if (!parseInteger(value, &depth)) return fail("bad depth: " + value);
            view.depth = static_cast<int>(std::clamp<long long>(depth, 0, 1LL << 20));
        } else if (key == "ms") {
            if (!parseInteger(value, &view.elapsedMs)) return fail("bad elapsed time: " + value);
        } else if (key == "best") {
            if (value == "-") {
                view.best = Move{};
            } else {
                Move move;
                if (!parseMoveLabel(value, move)) return fail("bad best move: " + value);
                view.best = move;
            }
        } else if (key == "score") {
            if (value == "-") view.hasScore = false;
            else {
                if (!parseDouble(value, &view.averageScore)) return fail("bad score: " + value);
                view.hasScore = true;
            }
        } else if (key == "backend") {
            view.backend = value;
        } else if (key == "engine") {
            view.kind = value;
        } else if (key == "mode") {
            view.mode = value;
        } else if (key == "turn") {
            view.turn = value;
        } else if (key == "pv") {
            view.pv = value;
            // The board preview needs moves, not the text form.  A record is the
            // only way a search-only analysis survives its engine, so the line
            // has to be rebuilt here as well as in the protocol parser.
            view.pvLine.clear();
            std::size_t start = 0;
            while (start <= value.size()) {
                const std::size_t comma = value.find(',', start);
                const std::string token =
                    value.substr(start, comma == std::string::npos ? std::string::npos
                                                                  : comma - start);
                const Move move = parseMoveToken(token);
                if (move.valid()) view.pvLine.push_back(move);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        // An unknown key is skipped: a newer writer may add fields.
    }
    view.valid = true;
    return true;
}

bool moveVerdict(const RecordNode& parent, const RecordNode& child, MoveVerdict* verdict) {
    if (!parent.analysis.valid || !child.analysis.valid) return false;
    // The parent's numbers are the mover's own; the child's are the opponent's, so
    // the child has to be flipped before the two can be subtracted.  Nothing here
    // looks at what the parent's search predicted for this particular move: the
    // question is what the move did to the position, not whether it matched a
    // forecast -- a move that was never among the engine's candidates still has a
    // colour, and one that was cannot come out neutral by construction.
    const double before = parent.analysis.winrate;
    const double after = 1.0 - child.analysis.winrate;
    if (verdict) {
        verdict->winrate = after - before;
        verdict->hasScore = parent.analysis.hasScore && child.analysis.hasScore;
        verdict->score = verdict->hasScore
                             ? -child.analysis.averageScore - parent.analysis.averageScore
                             : 0.0;
    }
    return true;
}

double verdictCost(const MoveVerdict& verdict) {
    // One red is twenty points of win rate or five points of margin, so the scale
    // runs from "level" through "a move worth marking" to "a blunder": ten points of
    // win rate is half a red, not a red, and a real blunder has somewhere left to go
    // instead of sitting at the end of a ten-point ramp.
    constexpr double kRedWinRate = 0.20;
    constexpr double kRedScore = 5.0;
    double cost = 0.0;
    if (verdict.winrate < 0.0) cost = std::max(cost, -verdict.winrate / kRedWinRate);
    // The two measurements are separate ramps, and the worse one decides: a move
    // that barely moved the win rate can still have given up five points of margin.
    if (verdict.hasScore && verdict.score < 0.0) {
        cost = std::max(cost, -verdict.score / kRedScore);
    }
    return std::min(cost, 2.0);  // purple is the end of the ramp
}

} // namespace shuyi
