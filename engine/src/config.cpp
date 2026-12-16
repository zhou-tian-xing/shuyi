#include "shuyi/config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace shuyi {
namespace {

std::string trim(const std::string& text) {
    const auto notSpace = [](unsigned char c) { return std::isspace(c) == 0; };
    auto begin = std::find_if(text.begin(), text.end(), notSpace);
    auto end = std::find_if(text.rbegin(), text.rend(), notSpace).base();
    if (begin >= end) return {};
    return std::string(begin, end);
}

std::string lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

bool toDouble(const std::string& text, double* out) {
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(value)) return false;
        *out = value;
        return true;
    } catch (...) {
        return false;
    }
}

bool toInt(const std::string& text, int* out) {
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used != text.size() || value < -1000000 || value > 100000000) return false;
        *out = static_cast<int>(value);
        return true;
    } catch (...) {
        return false;
    }
}

bool toBool(const std::string& text, bool* out) {
    const std::string key = lower(text);
    if (key == "1" || key == "true" || key == "yes" || key == "on") { *out = true; return true; }
    if (key == "0" || key == "false" || key == "no" || key == "off") { *out = false; return true; }
    return false;
}

struct Line {
    int number = 0;
    std::string key;
    std::string value;
};

bool parseLine(const std::string& raw, Line* out, std::string* error) {
    std::string text = raw;
    const std::size_t hash = text.find('#');
    if (hash != std::string::npos) text.erase(hash);
    text = trim(text);
    if (text.empty()) return true;                 // blank or comment
    const std::size_t eq = text.find('=');
    if (eq == std::string::npos) {
        *error = "expected `key = value`";
        return false;
    }
    out->key = lower(trim(text.substr(0, eq)));
    out->value = trim(text.substr(eq + 1));
    if (out->key.empty() || out->value.empty()) {
        *error = "empty key or value";
        return false;
    }
    return true;
}

} // namespace

bool loadEngineConfig(const std::string& path, EngineOptions& options, std::string* error) {
    std::ifstream file(path);
    if (!file) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    const auto fail = [&](int line, const std::string& message) {
        if (error) {
            *error = path + ":" + std::to_string(line) + ": " + message;
        }
        return false;
    };

    std::string raw;
    int lineNumber = 0;
    while (std::getline(file, raw)) {
        ++lineNumber;
        Line line;
        line.number = lineNumber;
        std::string message;
        if (!parseLine(raw, &line, &message)) return fail(lineNumber, message);
        if (line.key.empty()) continue;

        double number = 0.0;
        int count = 0;
        bool flag = false;
        const std::string& key = line.key;

        if (key == "search.utility") {
            const std::string mode = lower(line.value);
            if (mode == "winloss" || mode == "winloss-only" || mode == "win") {
                options.searchUtility = EngineOptions::SearchUtility::WinLoss;
            } else if (mode == "score" || mode == "score-only") {
                options.searchUtility = EngineOptions::SearchUtility::Score;
            } else if (mode == "mixed" || mode == "kata") {
                options.searchUtility = EngineOptions::SearchUtility::Mixed;
            } else {
                return fail(lineNumber, "search.utility must be winloss, score or mixed");
            }
        } else if (key == "utility.winloss") {
            if (!toDouble(line.value, &number) || number < 0.0)
                return fail(lineNumber, "utility.winloss needs a number >= 0");
            options.winLossUtilityFactor = number;
        } else if (key == "utility.score") {
            if (!toDouble(line.value, &number) || number < 0.0)
                return fail(lineNumber, "utility.score needs a number >= 0");
            options.scoreUtilityFactor = number;
        } else if (key == "utility.score_scale") {
            if (!toDouble(line.value, &number) || number <= 0.0)
                return fail(lineNumber, "utility.score_scale needs a number > 0 (points)");
            options.scoreUtilityScale = number;
        } else if (key == "search.uncertainty_weight") {
            if (!toBool(line.value, &options.uncertaintyWeight))
                return fail(lineNumber, "search.uncertainty_weight needs a boolean");
        } else if (key == "search.dynamic_cpuct") {
            if (!toBool(line.value, &options.dynamicCpuct))
                return fail(lineNumber, "search.dynamic_cpuct needs a boolean");
        } else if (key == "search.uncertainty_reference") {
            if (!toDouble(line.value, &options.uncertaintyReference) || options.uncertaintyReference <= 0.0)
                return fail(lineNumber, "search.uncertainty_reference needs a number > 0");
        } else if (key == "search.uncertainty_floor") {
            if (!toDouble(line.value, &options.uncertaintyFloor) || options.uncertaintyFloor <= 0.0)
                return fail(lineNumber, "search.uncertainty_floor needs a number > 0");
        } else if (key == "search.uncertainty_min_weight") {
            if (!toDouble(line.value, &options.uncertaintyMinWeight) || options.uncertaintyMinWeight <= 0.0)
                return fail(lineNumber, "search.uncertainty_min_weight needs a number > 0");
        } else if (key == "search.uncertainty_max_weight") {
            if (!toDouble(line.value, &options.uncertaintyMaxWeight) || options.uncertaintyMaxWeight <= 0.0)
                return fail(lineNumber, "search.uncertainty_max_weight needs a number > 0");
        } else if (key == "search.cpuct_prior_std") {
            if (!toDouble(line.value, &options.cpuctPriorStd) || options.cpuctPriorStd <= 0.0)
                return fail(lineNumber, "search.cpuct_prior_std needs a number > 0");
        } else if (key == "search.cpuct_prior_weight") {
            if (!toDouble(line.value, &options.cpuctPriorWeight) || options.cpuctPriorWeight < 0.0)
                return fail(lineNumber, "search.cpuct_prior_weight needs a number >= 0");
        } else if (key == "search.cpuct_min_scale") {
            if (!toDouble(line.value, &options.cpuctMinScale) || options.cpuctMinScale <= 0.0)
                return fail(lineNumber, "search.cpuct_min_scale needs a number > 0");
        } else if (key == "search.cpuct_max_scale") {
            if (!toDouble(line.value, &options.cpuctMaxScale) || options.cpuctMaxScale <= 0.0)
                return fail(lineNumber, "search.cpuct_max_scale needs a number > 0");
        } else if (key == "search.cpuct") {
            if (!toDouble(line.value, &number) || number <= 0.0)
                return fail(lineNumber, "search.cpuct needs a number > 0");
            options.mctsPuct = number;
        } else if (key == "search.score_cpuct") {
            if (!toDouble(line.value, &number) || number <= 0.0)
                return fail(lineNumber, "search.score_cpuct needs a number > 0");
            options.scorePuct = number;
        } else if (key == "search.visits") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.visits needs an integer >= 0");
            options.visits = count;
        } else if (key == "search.root_children") {
            if (!toInt(line.value, &count) || count < 1)
                return fail(lineNumber, "search.root_children needs an integer >= 1");
            options.mctsRootChildren = count;
        } else if (key == "search.root_width") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.root_width needs an integer >= 0");
            options.mctsRootWidth = count;
        } else if (key == "search.max_children") {
            if (!toInt(line.value, &count) || count < 1)
                return fail(lineNumber, "search.max_children needs an integer >= 1");
            options.mctsMaxChildren = count;
        } else if (key == "search.prior_blend") {
            if (!toDouble(line.value, &number) || number < 0.0 || number > 1.0)
                return fail(lineNumber, "search.prior_blend must be in [0, 1]");
            options.nnPriorBlend = number;
        } else if (key == "search.value_blend") {
            if (!toDouble(line.value, &number) || number < 0.0 || number > 1.0)
                return fail(lineNumber, "search.value_blend must be in [0, 1]");
            options.nnValueBlend = number;
        } else if (key == "noise.dirichlet") {
            if (!toDouble(line.value, &number) || number < 0.0)
                return fail(lineNumber, "noise.dirichlet needs a number >= 0");
            options.rootDirichletAlpha = number;
        } else if (key == "noise.weight") {
            if (!toDouble(line.value, &number) || number < 0.0 || number > 1.0)
                return fail(lineNumber, "noise.weight must be in [0, 1]");
            options.rootNoiseWeight = number;
        } else if (key == "score.scale") {
            if (!toDouble(line.value, &number) || number <= 0.0)
                return fail(lineNumber, "score.scale needs a number > 0");
            options.scoreScale = number;
        } else if (key == "endgame.exact_plies") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "endgame.exact_plies needs an integer >= 0");
            options.exactEndgamePlies = count;
        } else if (key == "endgame.after_plies") {
            // Retired: the exact solve is progressive now and no longer has a
            // separate post-search attempt.  Accepted so an old shuyi.cfg still
            // loads; an unknown-key refusal would be worse than a no-op.
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "endgame.after_plies needs an integer >= 0");
        } else if (key == "endgame.time_ms") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "endgame.time_ms needs an integer >= 0");
            options.exactEndgameTimeMs = count;
        } else if (key == "endgame.nodes") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "endgame.nodes needs an integer >= 0");
            options.exactEndgameNodes = count;
        } else if (key == "endgame.full_width_plies") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "endgame.full_width_plies needs an integer >= 0");
            options.mctsFullWidthPlies = count;
        } else if (key == "search.seed") {
            if (!toInt(line.value, &count))
                return fail(lineNumber, "search.seed needs an integer");
            options.seed = static_cast<std::uint64_t>(count);
        } else if (key == "search.proof_top_moves") {
            // The prover's budget used to be compile-time only, so the UI could
            // not be made to solve a wide position: 400k nodes and 100 ms per
            // attempt close a forced line and nothing else.
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_top_moves needs an integer >= 0");
            options.proofTopMoves = count;
        } else if (key == "search.proof_start_nodes") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_start_nodes needs an integer >= 0");
            options.proofStartNodes = count;
        } else if (key == "search.proof_max_nodes") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_max_nodes needs an integer >= 0");
            options.proofMaxNodes = count;
        } else if (key == "search.proof_max_total_nodes") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_max_total_nodes needs an integer >= 0");
            options.proofMaxTotalNodes = count;
        } else if (key == "search.proof_time_ms") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_time_ms needs an integer >= 0");
            options.proofTimeMs = count;
        } else if (key == "search.proof_max_plies") {
            if (!toInt(line.value, &count) || count < 0)
                return fail(lineNumber, "search.proof_max_plies needs an integer >= 0");
            options.proofMaxPlies = count;
        } else if (key == "search.score_only") {
            // Explicit spelling of the numerith_onnx route; `search.utility`
            // covers the same ground and is the one to prefer.
            if (!toBool(line.value, &flag))
                return fail(lineNumber, "search.score_only needs a boolean");
            options.searchUtility = flag ? EngineOptions::SearchUtility::Score
                                         : EngineOptions::SearchUtility::Mixed;
        } else {
            return fail(lineNumber, "unknown key `" + line.key + "`");
        }
    }
    if (options.uncertaintyMaxWeight < options.uncertaintyMinWeight)
        return fail(lineNumber, "search.uncertainty_max_weight needs to be >= min weight");
    if (options.cpuctMaxScale < options.cpuctMinScale)
        return fail(lineNumber, "search.cpuct_max_scale needs to be >= min scale");
    return true;
}

std::string findEngineConfig(const std::string& executablePath) {
    if (executablePath.empty()) return {};
    const std::size_t slash = executablePath.find_last_of("/\\");
    if (slash == std::string::npos) return "shuyi.cfg";
    return executablePath.substr(0, slash + 1) + "shuyi.cfg";
}

std::string describeUtility(const EngineOptions& options) {
    std::ostringstream out;
    switch (options.searchUtility) {
        case EngineOptions::SearchUtility::WinLoss:
            out << "winloss";
            break;
        case EngineOptions::SearchUtility::Score:
            out << "score (scale " << options.scoreScale << ", cpuct " << options.scorePuct << ")";
            break;
        case EngineOptions::SearchUtility::Mixed:
            out << "mixed (winloss " << options.winLossUtilityFactor
                << " + score " << options.scoreUtilityFactor
                << " at " << options.scoreUtilityScale << " points)";
            break;
    }
    return out.str();
}

} // namespace shuyi
