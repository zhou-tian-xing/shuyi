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
    void evaluate(const float* x, const float* globals, int batch, float* logitsOut,
                  float* valueOut, float* scoreOut);

    // Per-cell ownership: ownershipOut holds batch * 81 floats, +1 where the side
    // to move is expected to control the cell at the end and -1 where the
    // opponent is.  Returns false (and writes nothing) when the file has no
    // 3-class head.  This runs the ordinary forward and then the head on the
    // trunk it leaves behind, so `evaluate` itself keeps the shape and the cost
    // the search was tuned against.
    bool ownership(const float* x, const float* globals, int batch, float* ownershipOut);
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
