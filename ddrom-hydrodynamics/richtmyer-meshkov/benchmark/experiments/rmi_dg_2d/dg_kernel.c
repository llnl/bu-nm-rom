/* Conservative Cartesian DG(0) operator with one HLLC flux per face. */
#include <math.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    double u, v, p, a;
} Gas;

_Static_assert(sizeof(Gas) == 4 * sizeof(double), "Unexpected gas scratch layout");

static int gas(double gamma, const double *q, Gas *w) {
    if (!(q[0] > 0.0) || !isfinite(q[0])) return 1;
    w->u = q[1] / q[0];
    w->v = q[2] / q[0];
    w->p = (gamma - 1.0) * (q[3] - 0.5 * (q[1] * w->u + q[2] * w->v));
    if (!(w->p > 0.0) || !isfinite(w->p) || !isfinite(q[4])) return 1;
    w->a = sqrt(gamma * w->p / q[0]);
    return 0;
}

static void physical_flux(const double *q, Gas w, int axis, double *flux) {
    const double velocity = axis == 0 ? w.u : w.v;
    for (int k = 0; k < 5; ++k) flux[k] = velocity * q[k];
    flux[axis + 1] += w.p;
    flux[3] += velocity * w.p;
}

static void face(const double *l, Gas wl, const double *r, Gas wr, int axis,
                 double *flux) {
    const double ul = axis == 0 ? wl.u : wl.v;
    const double ur = axis == 0 ? wr.u : wr.v;
    const double sl = fmin(ul - wl.a, ur - wr.a);
    const double sr = fmax(ul + wl.a, ur + wr.a);
    if (sl >= 0.0) {
        physical_flux(l, wl, axis, flux);
        return;
    }
    if (sr <= 0.0) {
        physical_flux(r, wr, axis, flux);
        return;
    }

    const double left_mass = l[0] * (sl - ul);
    const double right_mass = r[0] * (sr - ur);
    const double sm = (wr.p - wl.p + left_mass * ul - right_mass * ur) /
                      (left_mass - right_mass);
    if (sl < sm && sm < sr) {
        const double *q = sm >= 0.0 ? l : r;
        const Gas w = sm >= 0.0 ? wl : wr;
        const double s = sm >= 0.0 ? sl : sr;
        const double un = sm >= 0.0 ? ul : ur;
        const double ratio = (s - un) / (s - sm);
        double star[5];
        for (int k = 0; k < 5; ++k) star[k] = ratio * q[k];
        star[axis + 1] = star[0] * sm;
        star[3] += star[0] * (sm - un) * (sm + w.p / (q[0] * (s - un)));
        const double kin = 0.5 * (star[1] * star[1] + star[2] * star[2]) / star[0];
        if (star[0] > 0.0 && star[3] > kin && isfinite(star[3])) {
            physical_flux(q, w, axis, flux);
            for (int k = 0; k < 5; ++k) flux[k] += s * (star[k] - q[k]);
            return;
        }
    }

    double fl[5], fr[5];
    physical_flux(l, wl, axis, fl);
    physical_flux(r, wr, axis, fr);
    for (int k = 0; k < 5; ++k)
        flux[k] = (sr * fl[k] - sl * fr[k] + sl * sr * (r[k] - l[k])) / (sr - sl);
}

/* A caller-owned (ny, nx, 4) scratch avoids allocating per face or per RHS. */
int rmi_rhs(const double *q, int nx, int ny, double dx, double dy, double gamma,
            const double *inflow, double *scratch, double *rate, double *net) {
    const size_t cells = (size_t)nx * ny;
    Gas *w = (Gas *)scratch;
    Gas inlet;
    if (gas(gamma, inflow, &inlet)) return 1;
    for (size_t index = 0; index < cells; ++index)
        if (gas(gamma, q + 5 * index, &w[index])) return 1;
    memset(rate, 0, sizeof(double) * 5 * cells);
    memset(net, 0, sizeof(double) * 5);
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;
    double flux[5];
    for (int j = 0; j < ny; ++j) {
        const size_t first = (size_t)j * nx;
        face(inflow, inlet, q + 5 * first, w[first], 0, flux);
        for (int k = 0; k < 5; ++k) {
            rate[5 * first + k] = flux[k] * inv_dx;
            net[k] += dy * flux[k];
        }
        for (int i = 1; i < nx; ++i) {
            const size_t ri = first + i, li = ri - 1;
            face(q + 5 * li, w[li], q + 5 * ri, w[ri], 0, flux);
            for (int k = 0; k < 5; ++k) {
                const double scaled = flux[k] * inv_dx;
                rate[5 * li + k] -= scaled;
                rate[5 * ri + k] = scaled;
            }
        }
        const size_t last = first + nx - 1;
        physical_flux(q + 5 * last, w[last], 0, flux);
        for (int k = 0; k < 5; ++k) {
            rate[5 * last + k] -= flux[k] * inv_dx;
            net[k] -= dy * flux[k];
        }
    }
    for (int j = 0; j < ny; ++j) {
        const size_t lower = (size_t)(j == 0 ? ny - 1 : j - 1) * nx;
        const size_t upper = (size_t)j * nx;
        for (int i = 0; i < nx; ++i) {
            const size_t low = lower + i, high = upper + i;
            face(q + 5 * low, w[low], q + 5 * high, w[high], 1, flux);
            for (int k = 0; k < 5; ++k) {
                const double scaled = flux[k] * inv_dy;
                rate[5 * low + k] -= scaled;
                rate[5 * high + k] += scaled;
            }
        }
    }
    return 0;
}

double rmi_maximum_rate(const double *state, size_t cells, double dx, double dy,
                        double gamma, const double *inflow) {
    Gas w;
    if (gas(gamma, inflow, &w)) return NAN;
    double ux = fabs(w.u) + w.a, uy = fabs(w.v) + w.a;
    for (size_t i = 0; i < cells; ++i) {
        if (gas(gamma, state + 5 * i, &w)) return NAN;
        ux = fmax(ux, fabs(w.u) + w.a);
        uy = fmax(uy, fabs(w.v) + w.a);
    }
    return ux / dx + uy / dy;
}
