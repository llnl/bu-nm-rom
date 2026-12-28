/* Projection-free SSPRK2 control with the frozen single-precision face kernel. */
#include <stdlib.h>
#include <string.h>
#include "flux_v1.h"

static void stage_f(float *restrict out, const float *restrict state,
                    const float *restrict rate, size_t n, float dt) {
    for (size_t i = 0; i < n; ++i) out[i] = state[i] + dt * rate[i];
}

static void advance_f(float *restrict state, const float *restrict first,
                      const float *restrict second, size_t n, float half_dt) {
    for (size_t i = 0; i < n; ++i) state[i] += half_dt * (first[i] + second[i]);
}

static void sum_f(const float *q, size_t cells, double *sum) {
    for (int k = 0; k < 5; ++k) sum[k] = 0.;
    for (size_t i = 0; i < cells; ++i)
        for (int k = 0; k < 5; ++k) sum[k] += q[5*i+k];
}

int fine_fp32(int nx, int ny, double dx, double dy, double gamma, double cfl,
              const float *initial, const float *inflow, int frames, const double *times,
              float *output, double *budget, double *steps, int maxsteps) {
    const size_t cells = (size_t)nx*ny, dim = 5*cells;
    float *memory = malloc(4*dim*sizeof(*memory));
    RmiGasF *gas = malloc(cells*sizeof(*gas));
    if (memory == NULL || gas == NULL) { free(memory); free(gas); return -1; }
    float *state = memory, *mid = state+dim, *first = mid+dim, *second = first+dim;
    memcpy(state, initial, dim*sizeof(*state));
    RmiGasF inlet;
    float vx, vy;
    int result = -2;
    if (rmi_gas_f((float)gamma, inflow, &inlet) ||
        rmi_prepare_gas_f((float)gamma, state, gas, cells, &vx, &vy)) goto done;
    const float inlet_x = fabsf(inlet.u)+inlet.a, inlet_y = fabsf(inlet.v)+inlet.a;
    double target_t = 0., initial_sum[5], integral[5] = {0.};
    sum_f(initial, cells, initial_sum);
    int step = 0;
    for (int frame = 0; frame < frames; ++frame) {
        while (target_t < times[frame]) {
            const double max_rate = fmaxf(vx, inlet_x)/dx + fmaxf(vy, inlet_y)/dy;
            const double remaining = times[frame]-target_t, dt = fmin(cfl/max_rate, remaining);
            if (step >= maxsteps || !(dt > 0.) || target_t+dt == target_t) goto done;
            double net1[5], net2[5];
            rmi_rhs_f(state, gas, nx, ny, (float)dx, (float)dy, inflow, inlet, first, net1, 0, 0.f, NULL);
            stage_f(mid, state, first, dim, (float)dt);
            if (rmi_prepare_gas_f((float)gamma, mid, gas, cells, NULL, NULL)) goto done;
            rmi_rhs_f(mid, gas, nx, ny, (float)dx, (float)dy, inflow, inlet, second, net2, 0, 0.f, NULL);
            advance_f(state, first, second, dim, (float)(.5*dt));
            if (rmi_prepare_gas_f((float)gamma, state, gas, cells, &vx, &vy)) goto done;
            for (int k = 0; k < 5; ++k) integral[k] += .5*dt*(net1[k]+net2[k]);
            steps[step++] = dt;
            target_t = dt == remaining ? times[frame] : target_t+dt;
        }
        memcpy(output+(size_t)frame*dim, state, dim*sizeof(*output));
        double now[5];
        sum_f(state, cells, now);
        for (int k = 0; k < 5; ++k)
            budget[5*frame+k] = dx*dy*(now[k]-initial_sum[k])-integral[k];
    }
    result = step;
done:
    free(memory);
    free(gas);
    return result;
}
