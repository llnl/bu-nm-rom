#pragma once

#include <algorithm>
#include <cmath>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

inline double vector_min(const double* values, int n) {
#ifdef __APPLE__
    double result;
    vDSP_minvD(values, 1, &result, n);
    return result;
#else
    return *std::min_element(values, values + n);
#endif
}

inline void vector_log(double* out, const double* values, int n) {
#ifdef __APPLE__
    vvlog(out, values, &n);
#else
    std::transform(values, values + n, out, [](double x) { return std::log(x); });
#endif
}
