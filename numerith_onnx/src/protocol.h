// A small, self-contained protocol-v2 front end for the ONNX route.
//
// It speaks the same wire format as the main engine, so protocol/tests can
// drive it and a front end can be pointed at it.  It deliberately does not
// depend on the main engine's protocol session: that one owns the SHUYINN model
// format, and this route must be able to load a bare .onnx file.
#pragma once

#include "numerith/score_mcts.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace numerith {

class ProtocolSession {
public:
    ProtocolSession(std::string modelPath, std::string runtimeDir, ScoreMctsConfig config,
                    int threads = 0, OnnxBackend backend = OnnxBackend::Auto);
    ~ProtocolSession();
    ProtocolSession(const ProtocolSession&) = delete;
    ProtocolSession& operator=(const ProtocolSession&) = delete;

    void handle(const std::string& line);
    bool finished() const { return quit_; }
    void setDefaultVisits(int visits) { defaultVisits_ = visits > 0 ? visits : 0; }

private:
    void writeLine(const std::string& text);
    void respond(const std::string& id, bool ok, const std::string& text);
    void respond(bool ok, const std::string& text) { respond(id_, ok, text); }

    bool reloadModel(const std::string& path, std::string* error);
    void rebuildEngine();
    bool ensureReady(std::string* error) const;
    void stopAndJoin();

    void cmdAnalyze(const std::string& args, bool playMode);
    void cmdBench(const std::string& args);
    void cmdSelfplay(const std::string& args);
    void cmdCapabilities();

    shuyi::Position position_;
    std::shared_ptr<OnnxNet> net_;
    std::unique_ptr<ScoreMcts> engine_;
    ScoreMctsConfig config_;
    std::string modelPath_;
    std::string runtimeDir_;
    int threads_ = 0;
    OnnxBackend backend_ = OnnxBackend::Auto;
    std::string loadError_;
    int defaultVisits_ = 64;
    int timeLimitMs_ = 800;

    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::mutex outputMutex_;
    std::string id_;
    bool quit_ = false;
};

}  // namespace numerith
