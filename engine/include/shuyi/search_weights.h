#pragma once

#include <algorithm>
#include <cmath>

namespace shuyi {

inline double searchErrorWeight(double squaredError) {
    if (!std::isfinite(squaredError) || squaredError < 0.0) return 1.0;
    return std::clamp(0.15 / (0.05 + std::sqrt(squaredError)), 0.25, 3.0);
}

inline double varianceCpuctScale(double weight, double sum, double squared) {
    constexpr double priorStd = 0.15;
    constexpr double priorWeight = 8.0;
    const double centered = weight > 0.0 ? std::max(0.0, squared - sum * sum / weight) : 0.0;
    const double variance = (centered + priorWeight * priorStd * priorStd) / (weight + priorWeight);
    return std::clamp(std::sqrt(variance) / priorStd, 0.5, 3.0);
}

}  // namespace shuyi
