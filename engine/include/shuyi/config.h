// Expert settings, read from a plain text file when the engine starts.
//
// The protocol carries what a front end needs to drive a game (position, budget,
// A).  It deliberately does NOT carry how the search weighs one thing against
// another: that is a model-and-engine property, it changes what "best move"
// means, and a front end that could flip it mid-game would be able to publish
// numbers nobody can reproduce.
//
// So those knobs live here: one file, loaded once at startup, defaults that
// match what the engine shipped with.  Every key is optional; an unknown key is
// an error, because a typo that silently does nothing is worse than a refusal
// to start.
//
//     # shuyi.cfg
//     search.utility      = mixed     # winloss | score | mixed
//     utility.winloss     = 1.0
//     utility.score       = 0.35
//     utility.score_scale = 3.0
//
// `search.utility = mixed` is the KataGo-shaped default: the utility the search
// maximises is a weighted sum of the win probability and a bounded function of
// the expected margin.  Near-saturated positions are why: when every move reads
// 0.99 the win term cannot separate them, and the margin term still can.  See
// docs/UTILITY.md.
#pragma once

#include <string>

#include "shuyi/engine.h"

namespace shuyi {

// Load `path` into `options`.  Returns false and fills `error` (with the line
// number) when the file cannot be read, a line is malformed, or a key is
// unknown.  A missing file is not silently ignored: the caller decides whether
// that is fine (no --config given) or fatal (--config given).
bool loadEngineConfig(const std::string& path, EngineOptions& options, std::string* error);

// Where the engine looks for its file when nobody passes --config:
// <directory of the executable>/shuyi.cfg, then ./shuyi.cfg.  Empty when the
// executable path says nothing useful.
std::string findEngineConfig(const std::string& executablePath);

// "mixed (winloss 1.0 + score 0.35, scale 3)" — for `capabilities` and logs, so
// a saved run says which utility produced it.
std::string describeUtility(const EngineOptions& options);

} // namespace shuyi
