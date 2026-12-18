#include "patch.hpp"

namespace { thread_local std::string last_error; }

// Never let an Athena++ exception cross the ctypes boundary.
extern "C" const char *ot_create(const char *config, Patch **patch) {
  try {
    *patch = new Patch(config);
    return nullptr;
  } catch (const std::exception &e) {
    last_error = e.what();
    return last_error.c_str();
  }
}

extern "C" const char *ot_eval(Patch *patch, const double *q, double dt, int order,
                               int direct, double *out) {
  try {
    patch->evaluate(q, dt, order, direct, out);
    return nullptr;
  } catch (const std::exception &e) {
    last_error = e.what();
    return last_error.c_str();
  }
}

extern "C" const char *ot_tangent(Patch *patch, const double *q, double dt, int order,
                                  const double *direction, int lanes, double *out) {
  try {
    patch->load(q, dt);
    MeshBlock &block = *patch->mesh->my_blocks(0);
    const double gamma = block.peos->GetGamma();
    if (lanes == 1 && direction) {
      ot::Tangent<1>{block, direction, gamma, dt, order, 0, 0}.evaluate(out);
    } else if (lanes == ot::stencil && !direction) {
      ot::Tangent<ot::stencil>{block, nullptr, gamma, dt, order, 0, 0}.evaluate(out);
    } else {
      throw std::invalid_argument("Wrong OT tangent width");
    }
    return nullptr;
  } catch (const std::exception &e) {
    last_error = e.what();
    return last_error.c_str();
  }
}

extern "C" void ot_destroy(Patch *patch) { delete patch; }

#include "sampled.hpp"
