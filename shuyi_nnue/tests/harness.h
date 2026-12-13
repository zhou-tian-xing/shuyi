// Tiny test harness: the repository's C++ tests are plain executables with a
// CHECK macro and a failure counter, and this tree keeps that convention rather
// than pulling in a framework.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

namespace shuyi_nnue_test {

inline int gFailures = 0;
inline int gChecks = 0;
inline const char* gCurrentTest = "";

inline void checkImpl(bool condition, const char* expression, const char* file, int line) {
    ++gChecks;
    if (condition) return;
    ++gFailures;
    std::fprintf(stderr, "FAIL %s:%d [%s] %s\n", file, line, gCurrentTest, expression);
}

using TestFn = void (*)();

struct TestEntry {
    const char* name;
    TestFn fn;
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> entries;
    return entries;
}

struct Registrar {
    Registrar(const char* name, TestFn fn) { registry().push_back({name, fn}); }
};

}  // namespace shuyi_nnue_test

#define CHECK(expr) ::shuyi_nnue_test::checkImpl((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg)                                                         \
    do {                                                                             \
        const bool ok_ = (expr);                                                     \
        ::shuyi_nnue_test::checkImpl(ok_, #expr, __FILE__, __LINE__);                \
        if (!ok_) std::fprintf(stderr, "  ... %s\n", (msg));                         \
    } while (0)
#define REQUIRE(expr)                                                                \
    do {                                                                             \
        const bool ok_ = (expr);                                                     \
        ::shuyi_nnue_test::checkImpl(ok_, #expr, __FILE__, __LINE__);                \
        if (!ok_) return;                                                            \
    } while (0)

#define TEST_CASE(name)                                                              \
    static void name();                                                              \
    static ::shuyi_nnue_test::Registrar name##_registrar(#name, name);               \
    static void name()
