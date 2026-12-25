#include <stdint.h>
#include <stddef.h>

/* Seven quadrature points and one zero-weight lane. */
enum { POINTS = 8, VELOCITY_NODES = 6, SCALAR_NODES = 3 };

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
    const double (*scalar)[POINTS] = shape + 3 * VELOCITY_NODES;
    const double *scalar_gradient = weighted[3 * VELOCITY_NODES];
    const double *quadrature = weighted[3 * VELOCITY_NODES + 1];
    const double *v = u + velocity_size;
    double *weak_v = weak_u + velocity_size;

    for (size_t element = 0; element < elements; ++element) {
        const int32_t *vn = velocity_nodes + element * VELOCITY_NODES;
        const int32_t *cn = scalar_nodes + element * SCALAR_NODES;
        double a[POINTS] = {0}, b[POINTS] = {0}, divergence[POINTS] = {0};
        for (size_t node = 0; node < VELOCITY_NODES; ++node) {
            const int32_t index = vn[node];
            const double p = index == velocity_size ? 0.0 : u[index];
            const double q = index == velocity_size ? 0.0 : v[index];
            const double *value = shape[node];
            const double *dx = shape[VELOCITY_NODES + node];
            const double *dy = shape[2 * VELOCITY_NODES + node];
            for (size_t point = 0; point < POINTS; ++point) {
                a[point] += p * value[point];
                b[point] += q * value[point];
                divergence[point] += p * dx[point] + q * dy[point];
            }
        }

        double uu[POINTS], uv[POINTS], vv[POINTS], du[POINTS], dv[POINTS];
        double flux_x = 0.0, flux_y = 0.0;
        const double c0 = c[cn[0]], c1 = c[cn[1]], c2 = c[cn[2]];
        for (size_t point = 0; point < POINTS; ++point) {
            const double p = a[point], q = b[point];
            const double fraction = c0 * scalar[0][point] + c1 * scalar[1][point]
                                  + c2 * scalar[2][point];
            const double weighted_fraction = fraction * quadrature[point];
            flux_x += p * weighted_fraction;
            flux_y += q * weighted_fraction;
            uu[point] = p * p;
            uv[point] = p * q;
            vv[point] = q * q;
            const double half_divergence = 0.5 * divergence[point];
            du[point] = half_divergence * p;
            dv[point] = half_divergence * q;
        }

        /* Global integration by parts cancels conforming interior and periodic
           fluxes. Wall velocity is zero. Keep the weak divergence correction. */
        for (size_t node = 0; node < VELOCITY_NODES; ++node) {
            const int32_t index = vn[node];
            if (index == velocity_size)
                continue;
            const double *value = weighted[node];
            const double *dx = weighted[VELOCITY_NODES + node];
            const double *dy = weighted[2 * VELOCITY_NODES + node];
            double load_u = 0.0, load_v = 0.0;
            for (size_t point = 0; point < POINTS; ++point) {
                load_u += uu[point] * dx[point] + uv[point] * dy[point] + du[point] * value[point];
                load_v += uv[point] * dx[point] + vv[point] * dy[point] + dv[point] * value[point];
            }
            weak_u[index] -= load_u;
            weak_v[index] -= load_v;
        }
        for (size_t node = 0; node < SCALAR_NODES; ++node) {
            weak_c[cn[node]] -= flux_x * scalar_gradient[node]
                             + flux_y * scalar_gradient[SCALAR_NODES + node];
        }
    }
}
