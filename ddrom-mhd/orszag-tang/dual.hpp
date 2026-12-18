#pragma once

#include <array>
#include <cmath>

namespace ot {

// A single direction for Jv, or the basis of an owned corner's local stencil.
// All decisions use primal values. Derivatives follow the selected branch.
template<int N>
struct Dual {
  double value;
  std::array<double, N> d;

  Dual(double x = 0.0) : value(x), d{} {}

  friend bool operator<(const Dual &a, const Dual &b) { return a.value < b.value; }
  friend bool operator>(const Dual &a, const Dual &b) { return a.value > b.value; }
  friend bool operator<=(const Dual &a, const Dual &b) { return a.value <= b.value; }
  friend bool operator>=(const Dual &a, const Dual &b) { return a.value >= b.value; }

  friend Dual operator+(const Dual &a, const Dual &b) {
    Dual r(a.value + b.value);
    for (int k = 0; k < N; ++k) r.d[k] = a.d[k] + b.d[k];
    return r;
  }
  friend Dual operator-(const Dual &a, const Dual &b) {
    Dual r(a.value - b.value);
    for (int k = 0; k < N; ++k) r.d[k] = a.d[k] - b.d[k];
    return r;
  }
  friend Dual operator*(const Dual &a, const Dual &b) {
    Dual r(a.value * b.value);
    for (int k = 0; k < N; ++k) r.d[k] = a.d[k] * b.value + a.value * b.d[k];
    return r;
  }
  friend Dual operator/(const Dual &a, const Dual &b) {
    Dual r(a.value / b.value);
    for (int k = 0; k < N; ++k) r.d[k] = (a.d[k] - r.value * b.d[k]) / b.value;
    return r;
  }
  friend Dual abs(const Dual &a) {
    return a.value < 0 ? Dual(0) - a : a;
  }
  friend Dual sqrt(const Dual &a) {
    Dual r(std::sqrt(a.value));
    // Choose zero at coincident sound and Alfven speeds (zero discriminant).
    if (r.value > 0)
      for (int k = 0; k < N; ++k) r.d[k] = a.d[k] / (2 * r.value);
    return r;
  }
};

}  // namespace ot
