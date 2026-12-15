// Finding an engine binary.
//
// The UI does not ship one: the engine is a separate product that the user
// downloads, builds or points at.  This module answers two questions only --
// "where could an engine be" and "does this file speak the protocol" -- so the
// window code can show a precise error instead of guessing.
#pragma once

#include <string>
#include <vector>

struct EngineProbe {
    bool answered = false;
    std::string engine;    // "numerith_onnx" for the ONNX route, "" for the mainline
    std::string backend;   // "cuda" or "cpu"
    std::string proto;     // protocol major version, "" when it did not answer
    bool visitBudget = false;
    // `capabilities` carries `ownership=0|1`: the key means the engine knows
    // `set_ownership`, the value that the model it loaded has the 3-class head.
    bool ownershipCommand = false;
    bool ownershipHead = false;
    // What the engine can display.  `search` means a depth-first search that
    // publishes best move, PV, nodes, depth and score -- not an MCTS tree, so
    // the window must not draw win rates, candidate lists or a trend chart.
    std::string display;
    // Traditional engine modes (`v0,v4,v4e,v5`) and the active one.  Empty for an
    // engine that has no mode switch.
    std::string modes;
    std::string mode;
    std::string raw;       // the whole capabilities line
};

// Directory of the running shuyi.exe.
std::wstring engineClientDirectory();

// Engine binaries that exist right now, in preference order.  Explicit settings
// come first (SHUYI_ENGINE, then the exe directory), then the build directories
// a developer checkout keeps next to it.
std::vector<std::wstring> engineCandidates();

// The traditional engine (`shuyi_prob_engine.exe`), which has its own binary and
// its own mode switch.  It is never the generic default: choosing MCTS must not
// silently start a different search.
std::vector<std::wstring> probEngineCandidates();

// The same for the ONNX front end.  It is a separate product with a separate
// model format, so it is never the automatic default; the UI only asks for it
// when an `.onnx` model is selected (or SHUYI_ONNX_ENGINE names it).
std::vector<std::wstring> onnxEngineCandidates();

// Every path engineCandidates() looked at, whether it existed or not.
const std::vector<std::wstring>& enginePathsTried();

// Spawns the binary, asks `capabilities`, hangs up.  This is how an engine from
// another project is recognised.
EngineProbe probeEngine(const std::wstring& path);
