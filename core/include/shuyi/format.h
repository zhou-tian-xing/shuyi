// Small presentation helpers shared by the UI and its tests.
//
// Visit counts inside a board cell must fit in about four characters, so they are
// abbreviated rather than printed in full: 820, 1.2k, 12k, 120k, 1.2M.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>

namespace shuyi {

// Compact visit count: at most four characters, never wider than "999k".
inline std::wstring formatVisits(long long visits) {
    if (visits < 0) visits = 0;
    wchar_t buffer[16]{};
    if (visits < 1000) {
        std::swprintf(buffer, 16, L"%lld", visits);
    } else if (visits < 10000) {
        // 1.2k .. 9.9k
        std::swprintf(buffer, 16, L"%.1fk", static_cast<double>(visits) / 1000.0);
    } else if (visits < 1000000) {
        // 10k .. 999k
        std::swprintf(buffer, 16, L"%.0fk", static_cast<double>(visits) / 1000.0);
    } else {
        std::swprintf(buffer, 16, L"%.1fM", static_cast<double>(visits) / 1000000.0);
    }
    return std::wstring(buffer);
}

// Win rate as a whole percentage, e.g. 62%.
inline std::wstring formatWinRate(double winrate) {
    const double clamped = winrate < 0.0 ? 0.0 : (winrate > 1.0 ? 1.0 : winrate);
    wchar_t buffer[16]{};
    std::swprintf(buffer, 16, L"%.0f%%", clamped * 100.0);
    return std::wstring(buffer);
}

// Expected terminal score from the side to move, one decimal: +3.4 / -0.5 / 0.0.
inline std::wstring formatAverageScore(double score) {
    wchar_t buffer[24]{};
    if (score > 0.0) {
        std::swprintf(buffer, 24, L"+%.1f", score);
    } else if (score < 0.0) {
        std::swprintf(buffer, 24, L"%.1f", score);
    } else {
        std::swprintf(buffer, 24, L"0.0");
    }
    return std::wstring(buffer);
}

// An exact margin inside a board cell: at most four characters.  Whole points are
// the normal case ("+3", "-12"); when the A value makes the margin fractional the
// one decimal is kept ("+3.3"), and an exact zero is "0" rather than "-0".
inline std::wstring formatPoints(double score) {
    wchar_t buffer[24]{};
    const double rounded = std::round(score);
    if (std::fabs(score - rounded) < 0.05) {
        if (rounded > 0.0) std::swprintf(buffer, 24, L"+%.0f", rounded);
        else if (rounded < 0.0) std::swprintf(buffer, 24, L"%.0f", rounded);
        else std::swprintf(buffer, 24, L"0");
    } else {
        std::swprintf(buffer, 24, L"%+.1f", score);
    }
    return std::wstring(buffer);
}

} // namespace shuyi
