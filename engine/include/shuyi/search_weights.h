#pragma once

#include <algorithm>
#include <cmath>

namespace shuyi {

inline double searchErrorWeight(double squaredError, double reference, double floor,
                                double minimum, double maximum) {
    if (!std::isfinite(squaredError) || squaredError < 0.0) return 1.0;
    if (!(reference > 0.0) || !(floor > 0.0) || minimum <= 0.0 || maximum < minimum) return 1.0;
    return std::clamp(reference / (floor + std::sqrt(squaredError)), minimum, maximum);
}

inline double varianceCpuctScale(double weight, double sum, double squared,
                                 double priorStd, double priorWeight,
                                 double minimum, double maximum) {
    if (!(priorStd > 0.0) || priorWeight < 0.0 || minimum <= 0.0 || maximum < minimum) return 1.0;
    const double centered = weight > 0.0 ? std::max(0.0, squared - sum * sum / weight) : 0.0;
    const double denominator = weight + priorWeight;
    if (!(denominator > 0.0)) return 1.0;
    const double variance = (centered + priorWeight * priorStd * priorStd) / denominator;
    return std::clamp(std::sqrt(variance) / priorStd, minimum, maximum);
}

}  // namespace shuyi
