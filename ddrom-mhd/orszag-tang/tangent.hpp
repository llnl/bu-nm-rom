#pragma once

#include <algorithm>
#include "coordinates/coordinates.hpp"
#include "dual.hpp"

namespace ot {

// Four cells along each reconstructed line, plus the high Bx and By faces.
// Slots agree with the index gather in ot_jacobian.py.
constexpr int stencil = 6 * 4 * 4 + 4 + 4;

template<int N>
struct Tangent {
  using Real = Dual<N>;
  using Cell = std::array<Real, 6>;  // rho, u, v, gas pressure, Bcc1, Bcc2
  struct Face {
    Real flux[4], ez, weight;
  };

  MeshBlock &block;
  const double *direction;
  double gamma, dt;
  int order;
  int i, j;  // owned corner in ghosted indices

  double GetGamma() const { return gamma; }
  Real EgasFromRhoP(Real, Real p) const { return p / (gamma - 1.0); }
#include "wave_speeds.inc"

  Real seed(int n, int y, int x, double value) const {
    Real r(value);
    if (N == 1) {
      const std::size_t pitch = block.ncells1 + 1;
      r.d[0] = direction[(n * (block.ncells2 + 1) + y) * pitch + x];
    } else {
      const int a = y - j + 2, b = x - i + 2;
      const int slot = b == 4 ? 96 + a : a == 4 ? 100 + b : 16 * n + 4 * a + b;
      r.d[slot] = 1.0;
    }
    return r;
  }

  Real magnetic(int n, int y, int x) const {
    const auto &b = block.pfield->b;
    return seed(n, y, x, n == 4 ? b.x1f(0,y,x) : b.x2f(0,y,x));
  }

  Cell primitive(int y, int x) const {
    const auto &h = *block.phydro;
    Real rho = seed(0,y,x,h.u(IDN,0,y,x));
    Real mx = seed(1,y,x,h.u(IM1,0,y,x));
    Real my = seed(2,y,x,h.u(IM2,0,y,x));
    Real energy = seed(3,y,x,h.u(IEN,0,y,x));
    Real bx = 0.5 * (magnetic(4,y,x) + magnetic(4,y,x+1));
    Real by = 0.5 * (magnetic(5,y,x) + magnetic(5,y+1,x));
    Real inv = 1.0 / rho;
    Real p = (gamma-1.0) * (energy - 0.5*inv*(mx*mx + my*my) - 0.5*(bx*bx + by*by));
    Cell w = {{rho, mx*inv, my*inv, p, bx, by}};
    // Match the exact native primal at limiter switches, including roundoff.
    w[1].value = h.w(IVX,0,y,x);
    w[2].value = h.w(IVY,0,y,x);
    w[3].value = h.w(IPR,0,y,x);
    return w;
  }

  Real slope(const Real &a, const Real &b, const Real &c) const {
    Real left = b-a, right = c-b, product = left*right;
    return product > 0.0 ? 2.0*product/(left+right) : Real(0.0);
  }

  Face solve(const Cell &left, const Cell &right, Real bxi, bool along_y, double width) {
    // Rotate into the Riemann solver's normal, transverse, transverse frame.
    auto rotate = [along_y](const Cell &w, Real *v) {
      v[IDN] = w[0];
      v[IPR] = w[3];
      v[IVX] = along_y ? w[2] : w[1];
      v[IVY] = along_y ? Real(0) : w[2];
      v[IVZ] = along_y ? w[1] : Real(0);
      v[IBY] = along_y ? Real(0) : w[5];
      v[IBZ] = along_y ? w[4] : Real(0);
    };
    Real wli[NWAVE], wri[NWAVE], flxi[NWAVE], spd[5];
    rotate(left, wli);
    rotate(right, wri);
    const Real igm1 = 1.0 / (gamma-1.0);
    const double SMALL_NUMBER = 1.0e-4;
#include "hlld.inc"
    Face result;
    result.flux[0] = flxi[IDN];
    result.flux[1] = flxi[along_y ? IVZ : IVX];
    result.flux[2] = flxi[along_y ? IVX : IVY];
    result.flux[3] = flxi[IEN];
    result.ez = along_y ? flxi[IBZ] : 0.0-flxi[IBY];
    result.weight = GetWeightForCT(flxi[IDN], left[0], right[0], width, dt);
#if OT_VORTEX
    // The older solver stores CT weights in [0,1]. The expressions below use
    // signed weights in [-1/2,1/2] with the same derivative.
    result.weight = result.weight - 0.5;
#endif
    return result;
  }

  Face face(bool along_y, int y, int x, Cell left, Cell right) {
    const auto &c = *block.pcoord;
    const int dy = along_y, dx = 1-dy;
    const auto &xf = along_y ? c.x2f : c.x1f;
    const auto &xc = along_y ? c.x2v : c.x1v;
    const auto &width = along_y ? c.dx2f : c.dx1f;
    const int m = along_y ? y : x;
    if (order == 2) {
      Cell prev = primitive(y-2*dy, x-2*dx), next = primitive(y+dy, x+dx);
      const double dl = (xf(m)-xc(m-1))/width(m-1), dr = (xc(m)-xf(m))/width(m);
      for (int n = 0; n < 6; ++n) {
        Real sl = slope(prev[n], left[n], right[n]);
        Real sr = slope(left[n], right[n], next[n]);
        left[n] = left[n] + dl*sl;
        right[n] = right[n] - dr*sr;
      }
    }
    return solve(left, right, magnetic(along_y ? 5 : 4, y, x), along_y, width(m));
  }

  static Real emf(const Cell &w) { return w[2]*w[4] - w[1]*w[5]; }

  void evaluate(double *out) {
    const int nx = block.block_size.nx1, ny = block.block_size.nx2;
    const std::size_t stride = static_cast<std::size_t>(nx)*ny*N;
    for (j = block.js; j <= block.je; ++j) {
      for (i = block.is; i <= block.ie; ++i) {
        Cell sw = primitive(j-1,i-1), se = primitive(j-1,i);
        Cell nw = primitive(j,i-1), ne = primitive(j,i);
        Face south = face(false,j-1,i,sw,se), north = face(false,j,i,nw,ne);
        Face west = face(true,j,i-1,sw,nw), east = face(true,j,i,se,ne);

        // Differentiate the complete 2D CT corner, including the upwind weights.
        Real s = (0.5-south.weight)*(east.ez-emf(se)) + (0.5+south.weight)*(west.ez-emf(sw));
        Real n = (0.5-north.weight)*(east.ez-emf(ne)) + (0.5+north.weight)*(west.ez-emf(nw));
        Real w = (0.5-west.weight)*(north.ez-emf(nw)) + (0.5+west.weight)*(south.ez-emf(sw));
        Real e = (0.5-east.weight)*(north.ez-emf(ne)) + (0.5+east.weight)*(south.ez-emf(se));
        Real corner = 0.25*(((w+e)+(s+n)) + ((west.ez+east.ez)+(south.ez+north.ez)));

        double *row = out + ((j-block.js)*nx + i-block.is)*N;
        for (int k = 0; k < 4; ++k) {
          std::copy_n(north.flux[k].d.begin(), N, row + k*stride);
          std::copy_n(east.flux[k].d.begin(), N, row + (4+k)*stride);
        }
        std::copy_n(corner.d.begin(), N, row + 8*stride);
      }
    }
  }
};
}  // namespace ot
