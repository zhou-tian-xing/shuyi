// Two v5 classes meet here: `NbtftNet` owns the architecture and the metadata in
// the file, `CudaNbtftNet` owns the same graph on the device.  The search only
// knows `NnOverride`, so this is the one place that has to know both.
//
// Why it lives in a .cpp and not in the .cu: the header peek, the feature
// building and the error strings are plain C++ and belong where the rest of the
// engine's C++ is compiled.  The .cu keeps to kernels and GEMMs.

#include "shuyi/nn_cuda_v5.h"

#include "shuyi/engine.h"
#include "shuyi/io.h"
#include "shuyi/nn.h"
#include "shuyi/nn_v5.h"
#include "shuyi/position.h"

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace shuyi {
namespace {

constexpr char kMagicV5[] = "SHUYINN5";
constexpr int kHeaderSizeV5 = 48;

// The rule set and the model name are in the file, not in the tensors: reading
// them here keeps the engine from having to build a second (CPU) network just
// to answer two questions.
bool readV5Meta(const std::string& path, int* ruleset, std::string* name) {
    // openInUtf8, not std::ifstream: this project lives in directories with
    // Chinese names, and the plain constructor goes through the ANSI code page.
    // Getting that wrong does not fail loudly -- the peek fails, the caller
    // keeps the CPU engine, and a 40x slowdown looks like "the model is slow".
    std::ifstream in = openInUtf8(path);
    if (!in) return false;
    char header[kHeaderSizeV5]{};
    in.read(header, sizeof(header));
    if (!in || std::string(header, 8) != kMagicV5) return false;
    if (ruleset) *ruleset = static_cast<unsigned char>(header[44]);
    if (name) {
        const std::size_t slash = path.find_last_of("/\\");
        // Keep the extension: `NbtftNet` reports the file's own name and the CPU
        // and CUDA paths must not disagree about what the model is called.
        *name = slash == std::string::npos ? path : path.substr(slash + 1);
    }
    return true;
}

}  // namespace

std::shared_ptr<NnOverride> cudaNbtftOverride(const std::string& path, std::string* error) {
    int ruleset = 0;
    std::string name;
    if (!readV5Meta(path, &ruleset, &name)) return nullptr;  // not v5: not an error

    auto net = std::make_shared<CudaNbtftNet>();
    std::string message;
    if (!net->load(path, &message)) {
        if (error) *error = message;
        return nullptr;
    }

    auto planes = std::make_shared<std::vector<float>>(
        static_cast<std::size_t>(net->inputPlanes()) * kCells);
    auto globals = std::make_shared<std::vector<float>>(
        static_cast<std::size_t>(net->globalFeatures()));
    auto logits = std::make_shared<std::vector<float>>(kNbtftPolicy);
    auto board = std::make_shared<std::array<std::int8_t, kCells>>();
    auto ownValues = std::make_shared<std::vector<float>>(kCells);

    auto hook = std::make_shared<NnOverride>();
    hook->evaluate = [net, planes, globals, logits, board, ownValues](const Position& position,
                                                                     double aValue) {
        for (int cell = 0; cell < kCells; ++cell) {
            (*board)[cell] = static_cast<std::int8_t>(position.stoneAt(cell));
        }
        buildFeaturePlanes(*board, position.ply(), net->inputPlanes(), planes->data(), position.ruleset());
        buildGlobals(*board, position.ply(), position.rawScore(), aValue,
                     net->globalFeatures(), globals->data());
        float value = 0.5f;
        float score = 0.0f;
        float searchError = -1.0f;
        std::string error;
        if (!net->evaluate(planes->data(), globals->data(), 1, logits->data(), &value, &score,
                           ownValues->data(), &error, &searchError)) {
            throw std::runtime_error("CUDA evaluation failed: " + error);
        }
        NnOutput out;
        for (int i = 0; i < kNbtftPolicy; ++i) out.policy[i] = (*logits)[static_cast<std::size_t>(i)];
        out.value = value;
        out.expectedScore = score;
        out.searchError = searchError;
        // The head ran on the trunk the forward already had, so the search gets the
        // map for the node it just expanded rather than for a second forward.
        if (net->hasOwnership()) {
            for (int cell = 0; cell < kCells; ++cell) {
                out.ownership[cell] = (*ownValues)[static_cast<std::size_t>(cell)];
            }
            out.hasOwnership = true;
        }
        return out;
    };
    // Positions the search never evaluated -- a hover over a move nobody played --
    // still need a map, and those pay one forward of their own.
    hook->hasOwnership = [net] { return net->hasOwnership(); };
    hook->ownership = [net, planes, globals, board, ownValues](
                          const Position& position, double aValue,
                          std::array<float, kCells>& out) {
        if (!net->hasOwnership()) return false;
        for (int cell = 0; cell < kCells; ++cell) {
            (*board)[cell] = static_cast<std::int8_t>(position.stoneAt(cell));
        }
        buildFeaturePlanes(*board, position.ply(), net->inputPlanes(), planes->data(), position.ruleset());
        buildGlobals(*board, position.ply(), position.rawScore(), aValue,
                     net->globalFeatures(), globals->data());
        std::string error;
        if (!net->ownership(planes->data(), globals->data(), 1, ownValues->data(), &error)) {
            throw std::runtime_error("CUDA ownership evaluation failed: " + error);
        }
        for (int cell = 0; cell < kCells; ++cell) out[cell] = (*ownValues)[cell];
        return true;
    };
    hook->hasScoreHead = [] { return true; };
    hook->aInput = [] { return true; };
    hook->ruleset = [ruleset] { return static_cast<Ruleset>(ruleset); };
    hook->modelName = [name] { return name; };
    return hook;
}

}  // namespace shuyi
