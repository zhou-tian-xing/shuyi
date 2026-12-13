#include "harness.h"

#include <cstring>

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int ran = 0;
    for (const auto& entry : shuyi_nnue_test::registry()) {
        if (filter && std::strstr(entry.name, filter) == nullptr) continue;
        shuyi_nnue_test::gCurrentTest = entry.name;
        const int before = shuyi_nnue_test::gFailures;
        entry.fn();
        ++ran;
        std::printf("%-40s %s\n", entry.name,
                    shuyi_nnue_test::gFailures == before ? "ok" : "FAILED");
    }
    std::printf("\n%d tests, %d checks, %d failures\n", ran, shuyi_nnue_test::gChecks,
                shuyi_nnue_test::gFailures);
    return shuyi_nnue_test::gFailures == 0 ? 0 : 1;
}
