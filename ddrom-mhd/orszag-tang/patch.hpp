#pragma once
// Serial Athena++ scratch block. The caller supplies all halos, including corners.
#include <memory>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

#include "athena.hpp"
#include "athena_arrays.hpp"
#include "eos/eos.hpp"
#include "field/field.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "tangent.hpp"

static_assert(NGHOST == 2 && sizeof(Real) == sizeof(double) && NHYDRO == 5,
              "Requires double precision adiabatic MHD with two ghost layers");

namespace {
constexpr int vars[] = {IDN, IM1, IM2, IEN};

struct Patch {
  ParameterInput input;
  std::unique_ptr<Mesh> mesh;

  explicit Patch(const char *config) {
    Globals::my_rank = 0;
    Globals::nranks = 1;
    std::istringstream stream(config);
    input.LoadFromStream(stream);
    mesh.reset(new Mesh(&input));
  }

  void load(const double *q, double dt) {
    MeshBlock &block = *mesh->my_blocks(0);
    Hydro &h = *block.phydro;
    Field &f = *block.pfield;
    EquationOfState &eos = *block.peos;
    const int ni = block.ncells1, nj = block.ncells2;
    // The extra high-side index supplies the outer face of the last ghost cell.
    auto state = [=](std::size_t n, int j, int i) {
      return q[(n * (nj + 1) + j) * (ni + 1) + i];
    };
    f.b.x3f.ZeroClear();
    for (int j = 0; j < nj; ++j) {
      for (int i = 0; i < ni; ++i) {
        for (int n = 0; n < 4; ++n) h.u(vars[n], 0, j, i) = state(n, j, i);
        h.u(IM3, 0, j, i) = 0.0;
        f.b.x1f(0, j, i) = state(4, j, i);
        f.b.x2f(0, j, i) = state(5, j, i);
      }
      f.b.x1f(0, j, ni) = state(4, j, ni);
    }
    for (int i = 0; i < ni; ++i) f.b.x2f(0, nj, i) = state(5, nj, i);

    eos.ConservedToPrimitive(h.u, h.w1, f.b, h.w, f.bcc, block.pcoord,
                             0, ni - 1, 0, nj - 1, 0, 0);
    // A floor changes the conservation equations for a trial state. Reject it.
    for (int j = 0; j < nj; ++j) {
      for (int i = 0; i < ni; ++i) {
        if (h.w(IDN, 0, j, i) <= eos.GetDensityFloor() ||
            h.w(IPR, 0, j, i) <= eos.GetPressureFloor()) {
          throw std::domain_error("Density or gas pressure reached an Athena++ floor");
        }
      }
    }
    mesh->dt = dt;  // HLLD uses the full step size for its CT weights.
  }

  void evaluate(const double *q, double dt, int order, bool direct, double *out) {
    load(q, dt);
    MeshBlock &block = *mesh->my_blocks(0);
    Hydro &h = *block.phydro;
    Field &f = *block.pfield;
    h.CalculateFluxes(h.w, f.b, f.bcc, order);
    f.ComputeCornerE(h.w, f.bcc);

    if (direct) {
      // Independent native divergence and curl, with unit weight, for verification.
      h.u1.ZeroClear();
      f.b1.x1f.ZeroClear();
      f.b1.x2f.ZeroClear();
      f.b1.x3f.ZeroClear();
      h.AddFluxDivergence(1.0, h.u1);
      f.CT(1.0, f.b1);
    }
    const std::size_t nx = block.block_size.nx1;
    const std::size_t stride = nx * block.block_size.nx2;
    for (int j = block.js; j <= block.je; ++j) {
      for (int i = block.is; i <= block.ie; ++i) {
        double *cell = out + (j - block.js) * nx + i - block.is;
        if (direct) {
          for (int n = 0; n < 4; ++n) cell[n * stride] = h.u1(vars[n], 0, j, i);
          cell[4 * stride] = f.b1.x1f(0, j, i);
          cell[5 * stride] = f.b1.x2f(0, j, i);
        } else {
          // One owner per left/bottom face and lower-left edge.
          for (int n = 0; n < 4; ++n) {
            cell[n * stride] = h.flux[X1DIR](vars[n], 0, j, i);
            cell[(n + 4) * stride] = h.flux[X2DIR](vars[n], 0, j, i);
          }
          cell[8 * stride] = f.e.x3e(0, j, i);
        }
      }
    }
  }
};
}  // namespace
