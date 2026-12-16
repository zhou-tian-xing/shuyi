#pragma once

#include <memory>
#include <string>

namespace shuyi {

struct NnOverride;

// CUDA backend for the v5 trunk (NbtftNet).  Same contract as CudaPolicyValueNet:
// one call evaluates a batch of positions, everything happens on the device
// except the final copy out.
//
// It is a separate class rather than a flag inside CudaPolicyValueNet because the
// two graphs share almost nothing: v5 has a 5x5 stem, bottleneck convolutions at
// half width, relative-bias attention, five value pools and a BatchNorm before
// each head.  Keeping the old path untouched is what lets a b6c96 model keep
// running at its measured speed while the new one is tuned.
class CudaNbtftNet {
public:
    CudaNbtftNet();
    ~CudaNbtftNet();
    CudaNbtftNet(const CudaNbtftNet&) = delete;
    CudaNbtftNet& operator=(const CudaNbtftNet&) = delete;

    // Loads the SHUYINN5 file and uploads the weights.
    bool load(const std::string& path, std::string* error = nullptr);
    bool loaded() const;
    int inputPlanes() const;
    int globalFeatures() const;
    int channels() const;
    const std::string& deviceName() const;

    // x: [batch][planes][81], globals: [batch][globals].
    // logitsOut: [batch][729], valueOut: [batch], scoreOut: [batch] in points.
    // ownershipOut, when given, receives [batch][81] per-cell ownership from the
    // 3-class head, computed on the trunk this forward already produced.  A file
    // without the head leaves it untouched; `hasOwnership()` is the question to
    // ask first.
    // On failure, returns false and leaves the output buffers untouched.
    [[nodiscard]] bool evaluate(const float* x, const float* globals, int batch, float* logitsOut,
                                float* valueOut, float* scoreOut, float* ownershipOut = nullptr,
                                std::string* error = nullptr, float* searchErrorOut = nullptr);

    // Per-cell ownership: ownershipOut holds batch * 81 floats, +1 where the side
    // to move is expected to control the cell at the end and -1 where the
    // opponent is.  Returns false (and writes nothing) when the file has no
    // 3-class head.  This is `evaluate` with the ownership output requested and
    // nothing else -- the search gets the same map from its ordinary evaluation,
    // so only positions it never evaluated pay one of these on their own.
    bool ownership(const float* x, const float* globals, int batch, float* ownershipOut,
                   std::string* error = nullptr);
    bool hasOwnership() const;

    // Trunk only, for parity debugging: `out` holds batch * channels() * 81 floats.
    void trunkOutput(const float* x, const float* globals, int batch, float* out);
    // The pooled value vector z, one row of 5*valueChannels+globals per position.
    void zOutput(const float* x, const float* globals, int batch, float* out);
    // Just the value MLP, from a caller-supplied z.  Splitting it from the pools
    // is how a value mismatch is localised instead of guessed at.
    void mlpOnly(const float* z, int batch, float* valueOut, float* scoreOut);

    static bool available(std::string* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Same seam as `nbtftOverride`, backed by the device: returns nullptr for a file
// that is not SHUYINN5 (the caller then tries the ResNet CUDA path), and writes
// `error` only when the file claims v5 and fails to load.
std::shared_ptr<NnOverride> cudaNbtftOverride(const std::string& path,
                                              std::string* error = nullptr);

} // namespace shuyi
