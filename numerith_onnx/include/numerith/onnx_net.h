// ONNX Runtime backend for the Numerith score network.
//
// The model contract is fixed by the training side and is not the same as the
// repository's own SHUYINN models:
//
//   binary  int32 [B, 81]  fixed board order (cell = y*9 + x, a1 = 0)
//                          empty = 0, side to move's n = n, opponent's n = 9+n
//   overall float [B, 19]  current margin/10, own remaining 1..9 /2,
//                          opponent remaining 1..9 /2; no komi
//   policy  float [B, 729] logits, index = cell*9 + number-1; softmax over the
//                          legal moves only
//   value_score10 float [B,1]  *10 = predicted terminal margin from the side to
//                              move, no komi; it is a score, never a win rate
//
// The model expands the integer tokens into the 18-channel multihot itself, so
// the caller must only send integers.
#pragma once

#include "shuyi/position.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace numerith {

constexpr int kBoardCells = 81;
constexpr int kPolicySize = kBoardCells * 9;
constexpr int kGlobalFeatures = 19;

// KataGo-architecture models (training/katago/numerith/features.py) take 22 bit
// planes plus the same 19 globals, and return fifteen heads.  The contract this
// engine consumes is: inputs binaryInputNCHW [B,22,9,9] and globalInputNC [B,19];
// outputs policy [B,6,730], value_winloss [B,3], scoremean [B].  Policy output 0
// is the trained policy and its first 729 entries are cell*9 + number-1.
constexpr int kKatagoPlanes = 22;

// Fills 22*81 plane values and 19 globals.  `spatial` is [plane][cell], plane
// major, exactly the layout the trainer produced for its binaryInputNCHW rows.
void encodeFeaturesKatago(const shuyi::Position& position, double aValue, float* spatial,
                          float* global);

// Fills `binary` with 81 int32 tokens and `overall` with 19 floats.  `binary`
// and `overall` may not alias the position.  The layout is exactly the contract
// above; it is exposed separately so tests can pin it down without a DLL.
void encodeFeatures(const shuyi::Position& position, std::int32_t* binary, float* overall);

// Display-side interpretation of the score head: the model predicts a margin,
// not a win probability.  The protocol still has to publish a number in [0,1],
// so this monotone map is used for that field only.  It never feeds the search.
double scoreToWinrate(double score);

// Which ONNX Runtime execution provider to use.  Auto tries CUDA and falls
// back to CPU when the GPU provider cannot be created (missing CUDA/cuDNN,
// out of memory, unsupported device); Cuda makes that failure an error.
enum class OnnxBackend { Cpu, Cuda, Auto };

class OnnxNet {
public:
    OnnxNet();
    ~OnnxNet();
    OnnxNet(const OnnxNet&) = delete;
    OnnxNet& operator=(const OnnxNet&) = delete;

    // Loads `model_path` through onnxruntime.dll.  `runtime_dir` is where to
    // look for the DLL; when empty a short list of conventional locations
    // (model's neighbour, executable directory, source tree) is tried.
    // `backend` defaults to Auto: CUDA if this ORT build and machine can create
    // the CUDA EP, otherwise CPU.
    bool load(const std::string& model_path, std::string* error = nullptr,
              const std::string& runtime_dir = {}, int threads = 0,
              OnnxBackend backend = OnnxBackend::Auto);
    bool loaded() const;
    const std::string& modelPath() const;
    const std::string& modelName() const;
    int threads() const;
    // The DLL that was actually loaded, for diagnostics.
    const std::string& runtimePath() const;
    // "cuda" or "cpu": the execution provider the session actually uses.
    const std::string& provider() const;
    bool cudaActive() const;
    // Why CUDA was not used when Auto fell back, for logs/diagnostics.
    const std::string& cudaError() const;
    // True when the loaded model uses the KataGo-architecture contract instead of
    // the external binary/overall one.  Both are served by the same class.
    bool katagoContract() const;

    // The A (komi-like offset) fed to KataGo-contract models as a global input.
    // It never changes what the score head means: the head predicts the raw
    // margin and A is applied by the caller, here and in the search.
    void setA(double aValue);
    double aValue() const;

    // One call for a whole batch.  `positions` must point at `batch` entries.
    // Writes batch*729 policy logits and batch score10 values.  The call is
    // serialized internally, so it is safe from multiple threads but does not
    // run two batches at once.
    bool evaluateBatch(const shuyi::Position* positions, int batch,
                       std::vector<float>* policy, std::vector<float>* score10,
                       std::string* error = nullptr);

    // Single-position convenience overload.
    bool evaluate(const shuyi::Position& position, std::array<float, kPolicySize>* policy,
                  float* score10, std::string* error = nullptr);

    // KataGo-contract models can also be fed pre-encoded tensors, which is what a
    // self-play driver with its own node structs wants: it already knows how to
    // build the 22 planes and should not have to construct a Position per leaf.
    //   spatial [batch][kKatagoPlanes][81] plane-major, global [batch][19]
    // Writes batch*729 policy logits and batch score10 values.
    // `winrate`, when given, receives the value head's P(win) from the mover's
    // perspective (win + half of noresult), which is what a search needs as its Q.
    bool evaluateBatchRaw(const float* spatial, const float* global, int batch,
                          std::vector<float>* policy, std::vector<float>* score10,
                          std::vector<float>* winrate, std::string* error = nullptr);

    // Softmax over the *legal* moves of one position, in cell*9+number-1 order.
    // Illegal entries are exactly zero.  A position with no legal placement has
    // no policy at all and leaves every entry zero.
    bool priors(const shuyi::Position& position, std::array<float, kPolicySize>* priors,
                float* score10, std::string* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace numerith
