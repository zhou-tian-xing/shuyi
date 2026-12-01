// The shared JSON serializer names the engine from its EngineKind.  This route
// does not link the main engine's engine.cpp (it would drag in the SHUYINN
// network and OpenMP), so the tiny name mapping is provided here instead.
#include "shuyi/engine.h"

namespace shuyi {

const char* engineName(EngineKind kind) {
    switch (kind) {
    case EngineKind::Random: return "random";
    case EngineKind::Mcts: return "mcts";
    case EngineKind::MctsNn: return "mcts_nn";
    }
    return "unknown";
}

}  // namespace shuyi
