#pragma once

#include "shuyi/nn.h"       // NnOutput, and the shared feature encoder
#include "shuyi/position.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace shuyi {

struct NnOverride;

// Working buffers for the CPU forward: one evaluation touches ~40 buffers, and
// allocating them per call cost more than some of the layers.
//
// They are owned by the net, not by the calling thread.  As a thread_local this
// set made every search with a v5 model on the CPU build end in 0xC0000374 --
// after the answer had been written -- because the object's destructor runs
// inside the worker thread's exit path and this toolchain handed the heap a
// pointer it had never allocated there.  Nothing in the forward itself wrote
// out of bounds: guarded buffers around every scratch allocation never faulted
// and a canary on every heap block never tripped.  The forward is
// single-threaded, and evalMutex_ is what keeps that true if a caller evaluates
// from two threads.
struct NbtftScratch {
    std::vector<float> a, b, c;      // channel-major [channels * kCells]
    std::vector<float> padded;       // [inChannels * kPadPlane]
    std::vector<float> tokens;       // token-major [kCells * channels]
    std::vector<float> normed;       // [kCells * channels]
    std::vector<float> q, k, v;      // [kCells * channels] each
    std::vector<float> scores;       // [kCells * kCells]
    std::vector<float> attended;     // [kCells * channels]
    std::vector<float> head;         // one block's working set
    std::vector<float> mid;          // bottleneck activation kept by kind 1 [mid * kCells]
    std::vector<float> valueMap;     // [valueChannels * kCells]
    std::vector<float> cellMass;     // [kCells], format 5 heads only
    std::vector<float> ownLogits;    // [kOwnFileRows * kCells], the ownership head
    std::vector<float> trunk;        // trunk output [channels * kCells]
    std::vector<float> planes;       // encoded input planes
    std::vector<float> globals;      // encoded global features
};

// The v5 network: nested bottleneck convolutions interleaved with attention.
//
// It is a separate class from `PolicyValueNet` on purpose.  That class encodes
// one architecture in its member layout (two 3x3 convolutions per block, one
// number per value exit) and the CUDA backend, the MCTS and the tests all reach
// into that layout through weight accessors; growing a second architecture out
// of it would mean rewriting all of them at once.  This class owns its own
// forward pass, and the two will meet behind a small interface when the search
// side is ready to use it.
//
// Layout (see training/arch_nbtft.py, which writes the file):
//
//   stem   1x1 conv planes -> C, BatchNorm, Mish, then + Linear(globals -> C)
//   blocks a sequence of, per block, either
//             nbt : Mish -> 1x1 C->mid -> Mish -> 3x3 -> Mish -> 3x3 -> 1x1 mid->C,
//                   added to the residual, or
//             attn: LayerNorm -> 8-head self attention over the 81 cells with a
//                   learned 17x17 relative bias -> residual -> LayerNorm -> FFN
//                   (2x) -> residual
//   policy  1x1 C->32, Mish, 1x1 32->9 per cell, plus a pooled branch and a
//           per-digit bias built from the globals
//   value   1x1 C->96, then mean / max / policy-weighted pools, the 24 globals,
//           an affine, a 96-wide MLP, and two outputs (win, score)
//
// BatchNorm appears only in the stem and the two heads, and the file stores is
// as (scale, bias) -- the folded affine -- so the forward pass here applies one
// multiply-add and never looks at running statistics.

// The weights, copied out of a loaded NbtftNet in the order they are stored.
// The CUDA backend uploads from this; keeping it as named fields rather than a
// flat array is what lets the file order and the kernel order be checked
// separately.
struct NbtftWeights {
    std::vector<float> stemW, stemScale, stemBias, stemGlobalW, stemGlobalB;
    struct Nbt {
        std::vector<float> downW, downB, conv1W, conv1B, conv2W, conv2B, upW, upB;
        std::vector<float> downNorm, upNorm;
    };
    struct Attn {
        std::vector<float> globW, globB, ln1G, ln1B, ln2G, ln2B;
        std::vector<float> qW, qB, kW, kB, vW, vB, outW, outB, ff1W, ff1B, ff2W, ff2B;
        std::vector<float> relBias, gateW, gateB;
    };
    std::vector<Nbt> nbt;
    std::vector<Attn> attn;
    std::vector<float> polScale, polBias, polCellW, polCellB, polGlobW, polGlobB;
    std::vector<float> polMixScale, polMixBias, polOutW, polOutB, polDigitW, polDigitB;
    std::vector<float> valScale, valBias, valConvW, valConvB;
    // 1 = mean pooling only (format 6), 5 = the mean/max/min/std/policy-weighted
    // head that format 5 wrote.  Both are readable; only 1 is written now.
    int valuePools = 1;
    bool wideHeads = false;
    int policyWidth() const { return wideHeads ? 128 : 64; }
    int poolChannels() const { return wideHeads ? 256 : 128; }
    int hiddenWidth() const { return wideHeads ? 512 : 128; }
    std::vector<float> scoreFc1W, scoreFc1B;
    std::vector<float> searchErrorW, searchErrorB;
    std::vector<float> valZnScale, valZnBias;   // empty unless valuePools == 5
    std::vector<float> valFc1W, valFc1B, valOutW, valOutB, valScoreW, valScoreB;
    // The per-cell ownership head.  Empty when the file has none; `hasOwnership`
    // says whether it is the 3-class one, because the older 19-class head
    // predicted the final board rather than ownership and cannot be read as it.
    bool hasOwnership = false;
    std::vector<float> ownScale, ownBias;   // folded BatchNorm, [channels]
    std::vector<float> ownW, ownB;          // [kOwnFileRows][channels] and [kOwnFileRows]
};

constexpr int kNbtftPolicy = kCells * 9;
// Ownership classes: 0 = the opponent controls the cell at the end, 1 = neutral,
// 2 = the side to move does.  The class minus one is the cell's terminal score
// (core/src/position.cpp, evaluateCell), so p2 - p0 is the cell's expected score.
constexpr int kOwnClasses = 3;
// Rows the file stores per cell.  A 3-class head is padded with zero rows to the
// length the 19-class head had, so the tail of every SHUYINN5 file is the same
// size and an engine that reads it as 19 classes stays in sync.
constexpr int kOwnFileRows = 19;

struct NbtftOutput {
    std::array<float, kNbtftPolicy> policy{};
    // Probability that the side to move wins, in [0, 1].
    float value = 0.5f;
    // Expected terminal raw score from the side to move, in points.  Same
    // convention as NnOutput::expectedScore: the head predicts tanh(s/kScoreScale).
    float expectedScore = 0.0f;
    float searchError = -1.0f;
    // Per-cell ownership when the file has the 3-class head; false otherwise.
    std::array<float, kCells> ownership{};
    bool hasOwnership = false;
};

class CudaNbtftNet;   // nn_cuda_v5.h: uploads these weights once

class NbtftNet {
public:
    friend class CudaNbtftNet;   // reads the weights straight out of the members
    struct NbtBlock {
        std::vector<float> downW, downB;    // 1x1 channels -> mid
        std::vector<float> conv1W, conv1B;  // 3x3 mid -> mid
        std::vector<float> conv2W, conv2B;  // 3x3 mid -> mid
        std::vector<float> upW, upB;        // 1x1 mid -> channels
        std::vector<float> downNorm, upNorm;
    };

    struct AttentionBlock {
        std::vector<float> globProjW, globProjB;   // globals -> channels, re-injected
        std::vector<float> ln1Gamma, ln1Beta, ln2Gamma, ln2Beta;
        std::vector<float> qW, qB, kW, kB, vW, vB, outW, outB;
        std::vector<float> ff1W, ff1B, ff2W, ff2B;
        std::vector<float> relBias, gateW, gateB;         // heads * 17 * 17, indexed (dr+8, dc+8)
    };

    bool load(const std::string& path, std::string* error = nullptr);
    bool loaded() const { return loaded_; }
    const std::string& modelName() const { return modelName_; }
    int inputPlanes() const { return inputPlanes_; }
    int globalFeatures() const { return globals_; }
    int channels() const { return channels_; }
    int middle() const { return mid_; }
    int blockCount() const { return static_cast<int>(kinds_.size()); }
    int attentionCount() const { return attention_; }
    int heads() const { return heads_; }
    int stemKernel() const { return stemKernel_; }
    Ruleset ruleset() const { return ruleset_; }
    const std::vector<std::uint8_t>& blockKinds() const { return kinds_; }
    std::size_t nbtCount() const { return nbt_.size(); }
    std::size_t attnCount() const { return attn_.size(); }
    // A copy of every weight, for the CUDA backend.  The alternative -- a friend
    // reaching into twenty vectors -- is how a backend and a loader drift apart.
    NbtftWeights weights() const;

    // `planes` holds inputPlanes() * kCells floats (channel-major, the same
    // layout PolicyValueNet::buildFeaturePlanes writes), `globals` holds
    // globalFeatures() floats.
    NbtftOutput evaluate(const float* planes, const float* globals) const;

    // Trunk only, for parity debugging against the CUDA backend: `out` holds
    // channels() * kCells floats in channel-major order.  A stage that disagrees
    // here cannot be a head bug, and finding that out by comparing final logits
    // is guesswork.
    void trunkFeatures(const float* planes, const float* globals, float* out) const;

    // Same contract as PolicyValueNet::evaluate: builds the features itself and
    // returns the search's NnOutput.  This is what the MCTS sees.
    NnOutput evaluate(const Position& position, double aValue) const;

    // Per-cell ownership of one position, from the 3-class head: +1 where the
    // side to move is expected to control the cell at the end (the cell is worth
    // a point to it), -1 where the opponent is, 0 where it is neutral.  The 81
    // values sum to the position's expected final score in points, from the side
    // to move and before the A term.
    //
    // `evaluate` already carries this map: the head is a 1x1 convolution on the
    // trunk it had just computed, so a node costs 81 extra numbers and not the
    // 3x3 blocks and attention of a second forward.  These entry points stay for
    // the positions the search never evaluated -- what the board looks like after
    // a move nobody has searched -- and they do pay a whole trunk.
    // Returns false when the file has no 3-class head (an older model, or one
    // trained before ownership became terminal control).
    bool ownership(const float* planes, const float* globals,
                   std::array<float, kCells>& out) const;
    bool ownership(const Position& position, double aValue,
                   std::array<float, kCells>& out) const;
    bool hasOwnership() const { return hasOwnership_; }
    bool hasSearchError() const { return !searchErrorW_.empty(); }

private:
    bool loadHeader(std::string* error);
    void clear();
    NbtftOutput evaluateLocked(const float* planes, const float* globals) const;
    bool ownershipLocked(const float* planes, const float* globals,
                         std::array<float, kCells>& out) const;
    // The head itself, on a trunk the caller already has (`channels() * kCells`
    // floats, channel-major).
    void ownershipHeadLocked(const float* trunk, std::array<float, kCells>& out) const;
    void trunkFeaturesLocked(const float* planes, const float* globals, float* out) const;

    int channels_ = 256;
    int mid_ = 128;
    int inputPlanes_ = 37;
    int globals_ = 24;
    int heads_ = 8;
    int attention_ = 0;
    int stemKernel_ = 5;
    std::vector<std::uint8_t> kinds_;   // 0 = nbt, 1 = nested nbt, 2 = attention
    std::vector<float> stemW_;          // [channels][planes][k][k]
    std::vector<float> stemScale_, stemBias_;
    std::vector<float> stemGlobalW_, stemGlobalB_;
    std::vector<NbtBlock> nbt_;
    std::vector<AttentionBlock> attn_;
    std::vector<int> nbtIndex_, attnIndex_;   // block order -> index in the vectors above
    std::vector<float> policyScale_, policyBias_;
    std::vector<float> policyCellW_, policyCellB_;
    std::vector<float> policyGlobInW_, policyGlobInB_;
    std::vector<float> policyMixScale_, policyMixBias_;
    std::vector<float> policyOutW_, policyOutB_;
    std::vector<float> policyDigitW_, policyDigitB_;
    std::vector<float> valueScale_, valueBias_;
    std::vector<float> valueConvW_, valueConvB_;
    // Which value head this file carries, and the folded affine that only the
    // five-pool one had.  Reading both formats is what keeps the leaderboard's
    // older models playable after the head changed.
    int valuePools_ = 1;
    bool wideHeads_ = false;
    std::vector<float> scoreFc1W_, scoreFc1B_;
    std::vector<float> valueZnScale_, valueZnBias_;
    std::vector<float> valueFc1W_, valueFc1B_;
    std::vector<float> valueOutW_, valueOutB_;
    std::vector<float> searchErrorW_, searchErrorB_;
    std::vector<float> valueScoreW_, valueScoreB_;
    bool hasOwnership_ = false;
    std::vector<float> ownScale_, ownBias_, ownW_, ownB_;
    mutable std::mutex evalMutex_;
    mutable NbtftScratch scratch_;
    bool loaded_ = false;
    std::string modelName_;
    Ruleset ruleset_ = kDefaultRuleset;
};

// If `path` is a SHUYINN5 file, load it and return the hook that puts it behind
// the search's existing `NnOverride` seam; returns nullptr for any other model
// (the caller then keeps using PolicyValueNet).  `error` is only written when
// the file claims to be v5 and fails to load -- a plain "not v5" is not an error.
std::shared_ptr<NnOverride> nbtftOverride(const std::string& path, std::string* error);

} // namespace shuyi
