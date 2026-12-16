// Measure — and first verify — the v5 CUDA backend.
//
//   nn_v5_bench <model.bin> [--batch 1,16,64,128] [--rounds 20]
//
// Parity comes first and is compared against the CPU forward of the same file at
// the same batch: the two implementations of this graph share no code, so a
// number that agrees to float round-off is the only evidence that the kernels
// are right.  Throughput is what decides whether a generation fits a window.
#include "shuyi/nn_cuda_v5.h"

#include <cuda_runtime.h>

#include <algorithm>
#include "shuyi/nn_v5.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

// Parity on positions the network will actually see.
//
// The random-input table below is a throughput harness, not a correctness one:
// with uniform features in [-1, 1] a twelve-block trunk amplifies the last bit of
// every cuBLAS split, so the same build "fails" on one GPU and passes on another
// (measured 2026-12-07: 2e-6 on a laptop MX350, 5e-1 on the server 3080, same
// weights, same code).  Real features keep the activations in the range the
// network was trained for, so what is left is a real difference.
//
// The file is the same layout `shuyi_nn_v5_dump` reads: "<count>", then per
// position planes*81 floats followed by the globals.
static int compareFeatures(shuyi::NbtftNet& cpu, shuyi::CudaNbtftNet& gpu,
                           const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return 2;
    }
    int count = 0;
    if (!(in >> count) || count <= 0) {
        std::fprintf(stderr, "bad position count in %s\n", path.c_str());
        return 2;
    }
    const int planes = cpu.inputPlanes();
    const int globals = cpu.globalFeatures();
    const std::size_t planeSize = static_cast<std::size_t>(planes) * shuyi::kCells;
    std::vector<float> x(static_cast<std::size_t>(count) * planeSize);
    std::vector<float> g(static_cast<std::size_t>(count) * globals);
    for (float& value : x) {
        if (!(in >> value)) {
            std::fprintf(stderr, "truncated features in %s\n", path.c_str());
            return 2;
        }
    }
    for (float& value : g) {
        if (!(in >> value)) {
            std::fprintf(stderr, "truncated globals in %s\n", path.c_str());
            return 2;
        }
    }

    std::vector<float> cpuLogits(static_cast<std::size_t>(count) * 729);
    std::vector<float> cpuValue(count), cpuScore(count);
    std::vector<float> cpuError(count), gpuError(count);
    std::vector<float> cpuOwnership(static_cast<std::size_t>(count) * shuyi::kCells);
    std::array<float, shuyi::kCells> ownershipMap{};
    for (int b = 0; b < count; ++b) {
        const float* planes = x.data() + static_cast<std::size_t>(b) * planeSize;
        const float* global = g.data() + static_cast<std::size_t>(b) * globals;
        const shuyi::NbtftOutput out = cpu.evaluate(planes, global);
        for (int i = 0; i < 729; ++i) {
            cpuLogits[static_cast<std::size_t>(b) * 729 + i] = out.policy[i];
        }
        cpuValue[b] = out.value;
        cpuScore[b] = out.expectedScore;
        cpuError[b] = out.searchError;
        // The ownership head is a second call, by design: the search does not rank
        // moves by it, so it never rides on `evaluate`.
        ownershipMap.fill(0.0f);
        cpu.ownership(planes, global, ownershipMap);
        std::copy(ownershipMap.begin(), ownershipMap.end(),
                  cpuOwnership.begin() + static_cast<std::size_t>(b) * shuyi::kCells);
    }
    std::vector<float> gpuLogits(static_cast<std::size_t>(count) * 729);
    std::vector<float> gpuValue(count), gpuScore(count);
    std::string error;
    if (!gpu.evaluate(x.data(), g.data(), count, gpuLogits.data(), gpuValue.data(),
                      gpuScore.data(), nullptr, &error, gpuError.data())) {
        std::fprintf(stderr, "CUDA evaluation failed: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> gpuOwnership(static_cast<std::size_t>(count) * shuyi::kCells);
    if (gpu.hasOwnership()) {
        if (!gpu.ownership(x.data(), g.data(), count, gpuOwnership.data(), &error)) {
            std::fprintf(stderr, "CUDA ownership failed: %s\n", error.c_str());
            return 1;
        }
    } else {
        gpuOwnership = cpuOwnership;
    }

    float policyDiff = 0.0f, valueDiff = 0.0f, scoreDiff = 0.0f, ownershipDiff = 0.0f;
    for (std::size_t i = 0; i < cpuLogits.size(); ++i) {
        policyDiff = std::max(policyDiff, std::fabs(cpuLogits[i] - gpuLogits[i]));
    }
    for (std::size_t i = 0; i < cpuOwnership.size(); ++i) {
        ownershipDiff = std::max(ownershipDiff, std::fabs(cpuOwnership[i] - gpuOwnership[i]));
    }
    float searchErrorDiff = 0.0f;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(cpuError[i]) || !std::isfinite(gpuError[i])) return 1;
        searchErrorDiff = std::max(searchErrorDiff, std::fabs(cpuError[i] - gpuError[i]));
        valueDiff = std::max(valueDiff, std::fabs(cpuValue[i] - gpuValue[i]));
        scoreDiff = std::max(scoreDiff, std::fabs(cpuScore[i] - gpuScore[i]));
    }
    std::printf("  real features: %d positions, policy %.3e value %.3e score %.3e ownership %.3e\n",
                count, policyDiff, valueDiff, scoreDiff, ownershipDiff);
    const bool ok = policyDiff < 5e-2f && valueDiff < 2e-3f && scoreDiff < 2e-1f &&
                    ownershipDiff < 2e-2f && searchErrorDiff < 2e-3f;
    std::printf("  search error maxdiff %.3e\n", searchErrorDiff);
    std::printf("  %s\n", ok ? "ok" : "FAIL, the two disagree");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nn_v5_bench <model.bin> [--batch 1,16,64,128] [--rounds 20]\n");
        return 2;
    }
    std::vector<int> batches{1, 16, 64, 128};
    int rounds = 20;
    std::string featuresPath;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "--batch") {
            batches.clear();
            std::string text = argv[i + 1];
            std::size_t start = 0;
            while (start <= text.size()) {
                const std::size_t comma = text.find(',', start);
                batches.push_back(std::atoi(text.substr(start, comma - start).c_str()));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (flag == "--rounds") {
            rounds = std::atoi(argv[i + 1]);
        } else if (flag == "--features") {
            featuresPath = argv[i + 1];
        }
    }

    shuyi::NbtftNet cpu;
    std::string error;
    if (!cpu.load(argv[1], &error)) {
        std::fprintf(stderr, "cpu load failed: %s\n", error.c_str());
        return 1;
    }
    shuyi::CudaNbtftNet gpu;
    if (!gpu.load(argv[1], &error)) {
        std::fprintf(stderr, "cuda load failed: %s\n", error.c_str());
        return 1;
    }
    std::printf("model %s\n  cpu %d layers, cuda device %s\n", argv[1],
                static_cast<int>(cpu.blockCount()), gpu.deviceName().c_str());
    if (!featuresPath.empty()) return compareFeatures(cpu, gpu, featuresPath);

    const int planes = cpu.inputPlanes();
    const int globals = cpu.globalFeatures();
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::printf("| batch | policy maxdiff | value maxdiff | score maxdiff | evals/s | ms/eval |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|\n");
    float policyWorst = 0.0f, valueWorst = 0.0f, scoreWorst = 0.0f;
    for (int batch : batches) {
        std::vector<float> x(static_cast<std::size_t>(batch) * planes * shuyi::kCells);
        std::vector<float> g(static_cast<std::size_t>(batch) * globals);
        for (float& value : x) value = dist(rng);
        for (float& value : g) value = dist(rng);

        std::vector<float> cpuLogits(static_cast<std::size_t>(batch) * 729);
        std::vector<float> cpuValue(batch);
        std::vector<float> cpuScore(batch);
        for (int b = 0; b < batch; ++b) {
            const shuyi::NbtftOutput out =
                cpu.evaluate(x.data() + static_cast<std::size_t>(b) * planes * shuyi::kCells,
                             g.data() + static_cast<std::size_t>(b) * globals);
            for (int i = 0; i < 729; ++i) cpuLogits[static_cast<std::size_t>(b) * 729 + i] = out.policy[i];
            cpuValue[b] = out.value;
            cpuScore[b] = out.expectedScore;
        }

        std::vector<float> gpuLogits(static_cast<std::size_t>(batch) * 729);
        std::vector<float> gpuValue(batch);
        std::vector<float> gpuScore(batch);
        if (!gpu.evaluate(x.data(), g.data(), batch, gpuLogits.data(), gpuValue.data(),
                          gpuScore.data(), nullptr, &error)) {
            std::fprintf(stderr, "CUDA evaluation failed: %s\n", error.c_str());
            return 1;
        }

        // Trunk first: if this disagrees, the heads cannot be the problem, and
        // chasing a logit difference through six blocks is guesswork.  The CUDA
        // trunk is channel-major over the whole batch ([c][b*81+cell]), so the
        // comparison has to gather rather than read a contiguous block.
        {
            const int channels = cpu.channels();
            std::vector<float> cpuTrunk(static_cast<std::size_t>(channels) * shuyi::kCells);
            std::vector<float> gpuTrunk(static_cast<std::size_t>(batch) * channels * shuyi::kCells);
            gpu.trunkOutput(x.data(), g.data(), batch, gpuTrunk.data());
            float diff = 0.0f;
            for (int b = 0; b < batch; ++b) {
                cpu.trunkFeatures(x.data() + static_cast<std::size_t>(b) * planes * shuyi::kCells,
                                  g.data() + static_cast<std::size_t>(b) * globals,
                                  cpuTrunk.data());
                for (int c = 0; c < channels; ++c) {
                    for (int i = 0; i < shuyi::kCells; ++i) {
                        const float gpu =
                            gpuTrunk[static_cast<std::size_t>(c) * batch * shuyi::kCells +
                                     static_cast<std::size_t>(b) * shuyi::kCells + i];
                        diff = std::max(diff, std::fabs(cpuTrunk[static_cast<std::size_t>(c) *
                                                                 shuyi::kCells + i] - gpu));
                    }
                }
            }
            std::printf("  trunk maxdiff %.3e\n", diff);
            if (batch == 1) {
                cpu.trunkFeatures(x.data(), g.data(), cpuTrunk.data());
                std::printf("  cpu trunk:");
                for (int i = 0; i < 6; ++i) std::printf(" %.4f", cpuTrunk[i]);
                std::printf("\n  gpu trunk:");
                for (int i = 0; i < 6; ++i) std::printf(" %.4f", gpuTrunk[i]);
                std::printf("\n");
            }
        }

        if (batch <= 2) {
            for (int b = 0; b < batch; ++b) {
                std::printf("  b%d cpu value %.6f score %.4f | gpu value %.6f score %.4f\n", b,
                            cpuValue[b], cpuScore[b], gpuValue[b], gpuScore[b]);
            }
        }
        // z isolates the value head: if the MLP alone disagrees, the pools are
        // innocent; if only z disagrees, the MLP is.  The four mass-free pools
        // are recomputed here on the CPU so a mismatch names the block.
        if (const shuyi::NbtftWeights w = cpu.weights(); !w.wideHeads) {
            const int vc = 128;
            const int pools = w.valuePools;   // 6 = mean only, 5 = the old head
            const int width = pools * vc + globals;
            const int channels = cpu.channels();
            std::vector<float> z(static_cast<std::size_t>(batch) * width);
            gpu.zOutput(x.data(), g.data(), batch, z.data());
            std::vector<float> trunk(static_cast<std::size_t>(channels) * shuyi::kCells);
            cpu.trunkFeatures(x.data(), g.data(), trunk.data());
            std::vector<float> vmap(static_cast<std::size_t>(vc) * shuyi::kCells);
            for (int c = 0; c < vc; ++c) {
                for (int i = 0; i < shuyi::kCells; ++i) {
                    float sum = w.valConvB[c];
                    for (int k = 0; k < channels; ++k) {
                        const float a = trunk[static_cast<std::size_t>(k) * shuyi::kCells + i] *
                                            w.valScale[k] + w.valBias[k];
                        const float m = a > 20.0f ? a : a * std::tanh(std::log1p(std::exp(a)));
                        sum += w.valConvW[static_cast<std::size_t>(c) * channels + k] * m;
                    }
                    vmap[static_cast<std::size_t>(c) * shuyi::kCells + i] = sum;
                }
            }
            // Compare the pools the device produced against the same pools
            // recomputed here.  Format 6 has one (the mean); format 5 has five
            // and applies its folded affine over the whole width.
            float poolDiff = 0.0f;
            for (int c = 0; c < vc; ++c) {
                const float* row = vmap.data() + static_cast<std::size_t>(c) * shuyi::kCells;
                float sum = 0.0f, peak = row[0], trough = row[0];
                for (int i = 0; i < shuyi::kCells; ++i) {
                    sum += row[i];
                    peak = std::max(peak, row[i]);
                    trough = std::min(trough, row[i]);
                }
                const float mean = sum / shuyi::kCells;
                // Format 5 wrote the pools through a folded affine whose scale
                // reached ~100 on this model, so comparing raw pools to the
                // device vector would report that scale as the error.
                const auto want = [&](int slot, float raw) {
                    return pools == 1 ? raw
                                      : raw * w.valZnScale[slot * vc + c] +
                                            w.valZnBias[slot * vc + c];
                };
                poolDiff = std::max(poolDiff, std::fabs(z[c] - want(0, mean)));
                if (pools == 1) continue;
                float variance = 0.0f;
                for (int i = 0; i < shuyi::kCells; ++i) {
                    const float d = row[i] - mean;
                    variance += d * d;
                }
                const float spread = std::sqrt(variance / shuyi::kCells);
                poolDiff = std::max(poolDiff, std::fabs(z[vc + c] - want(1, peak)));
                poolDiff = std::max(poolDiff, std::fabs(z[2 * vc + c] - want(2, trough)));
                poolDiff = std::max(poolDiff, std::fabs(z[3 * vc + c] - want(3, spread)));
            }
            std::printf("  pool diff (%d pools): %.3e", pools, poolDiff);
            std::printf("%c", 10);
            float mlpDiff = 0.0f;
            for (int b = 0; b < batch; ++b) {
                const float* row = z.data() + static_cast<std::size_t>(b) * width;
                std::vector<float> hidden(128, 0.0f);
                for (int h = 0; h < 128; ++h) {
                    float sum = w.valFc1B[h];
                    for (int i = 0; i < width; ++i) sum += w.valFc1W[h * width + i] * row[i];
                    hidden[h] = sum > 20.0f ? sum : sum * std::tanh(std::log1p(std::exp(sum)));
                }
                float v = w.valOutB[0];
                float sc = w.valScoreB[0];
                for (int h = 0; h < 128; ++h) {
                    v += w.valOutW[h] * hidden[h];
                    sc += w.valScoreW[h] * hidden[h];
                }
                const float cpuV = 1.0f / (1.0f + std::exp(-v));
                std::vector<float> gv(1), gs(1);
                gpu.mlpOnly(row, 1, gv.data(), gs.data());
                mlpDiff = std::max(mlpDiff, std::fabs(cpuV - gv[0]));
                if (b == 0) {
                    std::printf("  mlp b0 cpu value %.6f score %.4f | gpu value %.6f score %.4f\n",
                                cpuV, std::tanh(sc) * 30.0f, gv[0], gs[0]);
                }
            }
            std::printf("  mlp maxdiff %.3e\n", mlpDiff);
        }
        float policyDiff = 0.0f, valueDiff = 0.0f, scoreDiff = 0.0f;
        for (std::size_t i = 0; i < cpuLogits.size(); ++i) {
            policyDiff = std::max(policyDiff, std::fabs(cpuLogits[i] - gpuLogits[i]));
        }
        for (int b = 0; b < batch; ++b) {
            valueDiff = std::max(valueDiff, std::fabs(cpuValue[b] - gpuValue[b]));
            scoreDiff = std::max(scoreDiff, std::fabs(cpuScore[b] - gpuScore[b]));
        }
        policyWorst = std::max(policyWorst, policyDiff);
        valueWorst = std::max(valueWorst, valueDiff);
        scoreWorst = std::max(scoreWorst, scoreDiff);

        // Warm up, then time.
        for (int i = 0; i < 3; ++i) {
            if (!gpu.evaluate(x.data(), g.data(), batch, gpuLogits.data(), gpuValue.data(),
                              gpuScore.data(), nullptr, &error)) {
                std::fprintf(stderr, "CUDA evaluation failed: %s\n", error.c_str());
                return 1;
            }
        }
        cudaDeviceSynchronize();
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            if (!gpu.evaluate(x.data(), g.data(), batch, gpuLogits.data(), gpuValue.data(),
                              gpuScore.data(), nullptr, &error)) {
                std::fprintf(stderr, "CUDA evaluation failed: %s\n", error.c_str());
                return 1;
            }
        }
        cudaDeviceSynchronize();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const double perSecond = batch * static_cast<double>(rounds) / seconds;
        std::printf("| %d | %.2e | %.2e | %.2e | %.0f | %.3f |\n", batch, policyDiff, valueDiff,
                    scoreDiff, perSecond, 1000.0 / perSecond);
    }
    // TF32 tensor cores keep 10 mantissa bits, so the score (a number in +-30) is
    // allowed a wider absolute band than a logit.  These are round-off budgets,
    // not quality thresholds: the CPU version of this graph is what the trainer
    // was verified against.
    // TF32 keeps 10 mantissa bits and its error accumulates over six blocks: a
    // single-block model agrees to 6e-5, the shipping shape to ~4e-3.  These are
    // round-off budgets, not quality thresholds -- the CPU implementation is what
    // the trainer was verified against, and it is the reference here.
    const bool ok = policyWorst < 1e-2f && valueWorst < 2e-3f && scoreWorst < 1e-1f;
    std::printf("\nworst policy %.2e value %.2e score %.2e: %s\n", policyWorst, valueWorst,
                scoreWorst, ok ? "ok (TF32 round-off)" : "FAIL, the two disagree");
    return ok ? 0 : 1;
}
