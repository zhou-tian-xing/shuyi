// Dump what the engine's v5 forward pass produces, so a Python script can
// compare it against PyTorch value by value.
//
//   nn_v5_dump model.bin positions.txt
//
// positions.txt: "<count>", then per position inputPlanes*81 floats followed by
// globals floats, whitespace separated.  Output: one line per position,
// "<value> <expectedScore> <729 policy logits> <81 ownership values>".
//
// The planes come from the file rather than from a Position on purpose: what has
// to agree byte for byte is the network (convolutions, attention, pooling), and
// feeding features in keeps a rules bug from being reported as a network bug.
// Feature construction is covered by the existing CPU/CUDA parity path.
//
// Ownership comes from its own entry point (`NbtftNet::ownership`), which runs the
// trunk again: it is not part of `evaluate` because the search never ranks a move
// by it.  A model without the head prints 81 zeros.
#include "shuyi/nn_v5.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: nn_v5_dump <model.bin> <positions.txt>\n";
        return 2;
    }
    shuyi::NbtftNet net;
    std::string error;
    if (!net.load(argv[1], &error)) {
        std::cerr << "load failed: " << error << "\n";
        return 1;
    }
    std::ifstream in(argv[2]);
    if (!in) {
        std::cerr << "cannot open " << argv[2] << "\n";
        return 1;
    }
    int count = 0;
    if (!(in >> count) || count < 0) {
        std::cerr << "bad position count\n";
        return 1;
    }
    const int planes = net.inputPlanes();
    const int globals = net.globalFeatures();
    std::vector<float> features(static_cast<std::size_t>(planes) * shuyi::kCells);
    std::vector<float> globalsValue(static_cast<std::size_t>(globals));
    std::array<float, shuyi::kCells> ownership{};
    std::cout << std::setprecision(9);
    for (int i = 0; i < count; ++i) {
        for (float& value : features) {
            if (!(in >> value)) {
                std::cerr << "truncated position " << i << "\n";
                return 1;
            }
        }
        for (float& value : globalsValue) {
            if (!(in >> value)) {
                std::cerr << "truncated globals " << i << "\n";
                return 1;
            }
        }
        const shuyi::NbtftOutput out = net.evaluate(features.data(), globalsValue.data());
        std::cout << out.value << ' ' << out.expectedScore;
        for (float value : out.policy) std::cout << ' ' << value;
        ownership.fill(0.0f);
        if (net.hasOwnership() && !net.ownership(features.data(), globalsValue.data(), ownership)) {
            std::cerr << "ownership failed for position " << i << "\n";
            return 1;
        }
        for (float value : ownership) std::cout << ' ' << value;
        std::cout << '\n';
    }
    return 0;
}
