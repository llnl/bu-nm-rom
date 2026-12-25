#include <stdint.h>
#include <stddef.h>

enum { POINTS = 12, VELOCITY_NODES = 6, SCALAR_NODES = 3 };

void rt_element_loads(size_t elements, int32_t velocity_size,
                      const int32_t *restrict velocity_nodes,
                      const int32_t *restrict scalar_nodes,
                      const double *restrict shapes,
                      const double *restrict weighted_shapes,
                      const double *restrict u, const double *restrict c,
                      double *restrict weak_u, double *restrict weak_c)
{
    const double (*shape)[POINTS] = (const double (*)[POINTS])shapes;
    const double (*weighted)[POINTS] = (const double (*)[POINTS])weighted_shapes;
    const double *v = u + velocity_size;
    double *weak_v = weak_u + velocity_size;
    for (size_t element = 0; element < elements; ++element) {
        const int32_t *vn = velocity_nodes + element * VELOCITY_NODES;
        const int32_t *cn = scalar_nodes + element * SCALAR_NODES;
        double local_u[VELOCITY_NODES], local_v[VELOCITY_NODES];
        for (size_t node = 0; node < VELOCITY_NODES; ++node) {
            const int32_t index = vn[node];
            local_u[node] = index == velocity_size ? 0.0 : u[index];
            local_v[node] = index == velocity_size ? 0.0 : v[index];
        }
        double a[POINTS] = {0}, ax[POINTS] = {0}, ay[POINTS] = {0};
        double b[POINTS] = {0}, bx[POINTS] = {0}, by[POINTS] = {0};
        for (size_t node = 0; node < VELOCITY_NODES; ++node) {
            const double p = local_u[node], q = local_v[node];
            const double *value = shape[node];
            const double *x = shape[VELOCITY_NODES + node];
            const double *y = shape[2 * VELOCITY_NODES + node];
            for (size_t point = 0; point < POINTS; ++point) {
                a[point] += p * value[point];
                ax[point] += p * x[point];
                ay[point] += p * y[point];
                b[point] += q * value[point];
                bx[point] += q * x[point];
                by[point] += q * y[point];
            }
        }
        double adv_u[POINTS], adv_v[POINTS], uu[POINTS], uv[POINTS], vv[POINTS];
        double transport_x[POINTS], transport_y[POINTS];
        const double c0 = c[cn[0]], c1 = c[cn[1]], c2 = c[cn[2]];
        const double (*scalar)[POINTS] = shape + 3 * VELOCITY_NODES;
        for (size_t point = 0; point < POINTS; ++point) {
            const double p = a[point], q = b[point];
            const double fraction = c0 * scalar[0][point] + c1 * scalar[1][point]
                                  + c2 * scalar[2][point];
            adv_u[point] = p * ax[point] + q * ay[point];
            adv_v[point] = p * bx[point] + q * by[point];
            uu[point] = p * p;
            uv[point] = p * q;
            vv[point] = q * q;
            transport_x[point] = p * fraction;
            transport_y[point] = q * fraction;
        }
        for (size_t node = 0; node < VELOCITY_NODES; ++node) {
            const int32_t index = vn[node];
            if (index == velocity_size)
                continue;
            const double *value = weighted[node];
            const double *x = weighted[VELOCITY_NODES + node];
            const double *y = weighted[2 * VELOCITY_NODES + node];
            double load_u = 0.0, load_v = 0.0;
            for (size_t point = 0; point < POINTS; ++point) {
                load_u += adv_u[point] * value[point] - uu[point] * x[point] - uv[point] * y[point];
                load_v += adv_v[point] * value[point] - uv[point] * x[point] - vv[point] * y[point];
            }
            weak_u[index] += 0.5 * load_u;
            weak_v[index] += 0.5 * load_v;
        }
        const double (*gradient)[POINTS] = weighted + 3 * VELOCITY_NODES;
        for (size_t node = 0; node < SCALAR_NODES; ++node) {
            double load = 0.0;
            for (size_t point = 0; point < POINTS; ++point) {
                load -= transport_x[point] * gradient[node][point]
                      + transport_y[point] * gradient[SCALAR_NODES + node][point];
            }
            weak_c[cn[node]] += load;
        }
    }
}
