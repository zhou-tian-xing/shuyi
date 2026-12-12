// Score-based PUCT for the ONNX route.
//
// The network predicts a margin, not a win probability, so the search's Q is
// the expected margin in points (normalized by the same 10 the model uses for
// value_score10).  Terminal positions contribute their exact margin.  cpuct is
// therefore in that normalized score unit; the first cut is 0.25.
//
// The tree is intentionally small and self-contained.  It reuses the exact
// endgame solver from the main engine, and it keeps the same Analysis shape so
// the existing protocol serializer and front end can read it.
#pragma once

#include "numerith/onnx_net.h"
#include "shuyi/engine.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace numerith {

struct ScoreMctsConfig {
    // PUCT constant, in score/10 units.
    double cpuct = 0.25;
    // Root and inner width.  The root opens `kRootOpeningWidth` moves and grows
    // with the visits actually spent (about one extra move per 16 visits), capped
    // by `rootWidth`.  `innerWidth` caps every non-root node.
    int rootWidth = 64;
    int innerWidth = 16;
    // The score network is evaluated once per new leaf.  The exact endgame
    // solver replaces the search when the game is nearly over.
    bool useEndgameSolver = true;
    int exactEndgamePlies = 6;
    long long exactEndgameNodes = 250000;
    int exactEndgameTimeMs = 500;
    // Total score offset (komi/A) added to the network's raw margin for display
    // and for terminal comparisons.  The model itself never sees it.
    double aValue = 0.5;
    // The model has no ruleset input.  This is the rule set the search plays
    // under; it is not validated against a model header because there is none.
    shuyi::Ruleset ruleset = shuyi::kDefaultRuleset;
};

class ScoreMcts : public shuyi::Engine {
public:
    ScoreMcts(std::shared_ptr<OnnxNet> net, ScoreMctsConfig config);

    shuyi::EngineKind kind() const override { return shuyi::EngineKind::MctsNn; }
    bool ready(std::string* error) const override;
    std::string modelName() const override;
    void reset() override;
    void onPlay(const shuyi::Position& position, shuyi::Move move) override;
    std::vector<shuyi::PolicyVisit> rootPolicy() const override;
    shuyi::Analysis search(const shuyi::Position& position,
                           const shuyi::SearchRequest& request) override;

    ScoreMctsConfig& config() { return config_; }
    const ScoreMctsConfig& config() const { return config_; }
    std::shared_ptr<OnnxNet> net() const { return net_; }
    const std::string& lastError() const { return lastError_; }

private:
    struct Node {
        shuyi::Move move{};
        std::int32_t parent = -1;
        std::int32_t firstEdge = 0;
        std::uint32_t edgeCount = 0;
        std::uint32_t visits = 0;
        std::uint8_t terminal = 0;
        float netScore10 = 0.0f;
        std::uint8_t hasNetScore = 0;
    };
    struct Edge {
        shuyi::Move move{};
        std::int32_t child = -1;
        std::uint32_t visits = 0;
        double scoreSum = 0.0;
        float prior = 0.0f;
        // A root move outside the current opening is kept for display and for
        // its prior, but PUCT cannot select it until widening opens it.
        bool selectable = true;
    };

    static constexpr int kRootOpeningWidth = 8;
    static constexpr int kRootWidenPerVisits = 16;

    void resetTree();
    void ensureRoot(const shuyi::Position& position);
    int newNode(int parent, shuyi::Move move, bool terminal);
    bool expand(int node, const shuyi::Position& position, std::string* error);
    int chooseUntried(int node) const;
    int chooseChild(int node) const;
    bool simulate(const shuyi::Position& rootPosition, std::string* error);
    double terminalScore(const shuyi::Position& position) const;
    void widenRoot(int spent);

    shuyi::Analysis snapshot() const;
    shuyi::Analysis exactAnalysis(const shuyi::Position& position) const;
    std::string pvFrom(int node) const;
    double edgeMeanScore(const Edge& edge) const;
    double edgeWinrate(const Edge& edge) const;
    int bestRootEdge() const;

    std::shared_ptr<OnnxNet> net_;
    ScoreMctsConfig config_;

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    int root_ = 0;
    std::uint64_t rootKey_ = 0;
    bool rootValid_ = false;
    // Current selectable root width: the opening, then whatever `widenRoot` has
    // opened from the visits spent.  `config_.rootWidth` is the ceiling.
    int rootWidth_ = kRootOpeningWidth;
    std::string lastError_;
};

}  // namespace numerith
