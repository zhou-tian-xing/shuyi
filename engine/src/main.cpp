// shuyi_engine — the headless 数弈 engine process.
//
// A front end starts this once and then talks to it: commands in, analysis
// lines out.  It has no UI dependency and no notion of a saved game; it only
// knows the position it was last told about and the search tree for it.
//
// Startup also reads the expert settings: `search.utility` and friends decide
// what the search maximises, which is not something a front end gets to change
// mid-game (see shuyi/config.h).  The file is looked for next to the executable,
// or named explicitly with --config.
#include "shuyi/config.h"
#include "shuyi/protocol.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);

    std::string configPath;
    bool configExplicit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            configPath = argv[++i];
            configExplicit = true;
        } else if (arg.rfind("--config=", 0) == 0) {
            configPath = arg.substr(9);
            configExplicit = true;
        } else {
            std::cerr << "usage: shuyi_engine [--config PATH]\n";
            return 2;
        }
    }
    if (configPath.empty()) configPath = shuyi::findEngineConfig(argc > 0 ? argv[0] : "");

    shuyi::EngineOptions options;
    if (!configPath.empty()) {
        std::string error;
        if (shuyi::loadEngineConfig(configPath, options, &error)) {
            std::cerr << "shuyi_engine: config " << configPath << ": utility="
                      << shuyi::describeUtility(options) << "\n";
        } else if (configExplicit) {
            // A file the caller named but that cannot be applied: starting anyway
            // would run a search whose numbers nobody can reproduce.
            std::cerr << "shuyi_engine: " << error << "\n";
            return 1;
        } else {
            // The default location: absent is normal, malformed is not.
            std::cerr << "shuyi_engine: ignoring " << error << "\n";
            options = shuyi::EngineOptions{};
        }
    }

    shuyi::ProtocolSession session(options);
    std::string line;
    while (std::getline(std::cin, line)) {
        session.handle(line);
        if (session.finished()) break;
    }
    return 0;
}
