#include <math.h>

/* Inputs are contiguous complex128 rows read as adjacent doubles. */
int modal_bdf2(int waves, int modes, int load_width, double dt,
               const double *restrict inverse, const double *restrict origin,
               const double *restrict load, const double *restrict previous_load,
               const double *restrict current, const double *restrict previous,
               double *restrict memory, double *restrict drive, double *restrict next)
{
    int valid = 1;
    for (int wave = 0; wave < waves; ++wave) {
        const int stride = 2 * wave * load_width;
        const int base = wave * modes;
        for (int i = 0; i < modes; ++i) {
            const int m = 2 * (base + i);
            const int q = stride + 2 * i;
            const double dr = (origin[q] + 2. * load[q]) - previous_load[q];
            const double di = (origin[q+1] + 2. * load[q+1]) - previous_load[q+1];
            const double hr = 2. * current[m] - .5 * previous[m];
            const double hi = 2. * current[m+1] - .5 * previous[m+1];
            drive[q] = dr;
            drive[q+1] = di;
            memory[m] = hr;
            memory[m+1] = hi;
            const double factor = inverse[base + i];
            const double ur = factor * (hr - dt * dr);
            const double ui = factor * (hi - dt * di);
            next[m] = ur;
            next[m+1] = ui;
            valid &= isfinite(ur) & isfinite(ui);
        }
        for (int i = 2 * modes; i < 2 * load_width; ++i) {
            const int q = stride + i;
            drive[q] = (origin[q] + 2. * load[q]) - previous_load[q];
        }
    }
    return valid;
}
