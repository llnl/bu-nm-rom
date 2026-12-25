#include <stddef.h>
#include <stdint.h>

enum { VERTICES = 3, P2_NODES = 6 };

typedef struct {
    double weight;
    double barycentric, barycentric_delta;
    double vertex, vertex_delta;
    double edge, edge_delta;
} Orbit;

typedef struct {
    double uu, uv, vv;
} Momentum;

typedef struct {
    double u, v;
} Vector;

/* Opposite edges are numbered relative to the P2 vertex order. */
static const int opposite[] = {1, 2, 0};
static const int edge_a[] = {0, 1, 0};
static const int edge_b[] = {1, 2, 2};

static inline double sum3(const double *value)
{
    return value[0] + value[1] + value[2];
}

static inline void add_orbit(const Orbit *orbit, const double *u, const double *v,
                             const double *concentration, const double *divergence,
                             double sum_u, double sum_v, double sum_c, double sum_div,
                             double edge_u, double edge_v, Vector *transport,
                             Momentum *common_moment, Momentum *moments,
                             Vector *common_vertex, Vector *common_edge, Vector *correction)
{
    const double base_u = orbit->vertex * sum_u + orbit->edge * edge_u;
    const double base_v = orbit->vertex * sum_v + orbit->edge * edge_v;
    const double base_c = orbit->barycentric * sum_c;
    const double base_div = orbit->barycentric * sum_div;
    Momentum total_moment = {0., 0., 0.};
    Vector total_correction = {0., 0.};

    for (int i = 0; i < VERTICES; ++i) {
        const int edge_index = VERTICES + opposite[i];
        const double x = base_u + orbit->vertex_delta * u[i] + orbit->edge_delta * u[edge_index];
        const double y = base_v + orbit->vertex_delta * v[i] + orbit->edge_delta * v[edge_index];
        const double c = base_c + orbit->barycentric_delta * concentration[i];
        const double d = base_div + orbit->barycentric_delta * divergence[i];
        const double wx = orbit->weight * x, wy = orbit->weight * y;
        const Momentum flux = {wx * x, wx * y, wy * y};
        const Vector skew = {wx * d, wy * d};

        transport->u += wx * c;
        transport->v += wy * c;
        total_moment.uu += flux.uu;
        total_moment.uv += flux.uv;
        total_moment.vv += flux.vv;
        moments[i].uu += orbit->barycentric_delta * flux.uu;
        moments[i].uv += orbit->barycentric_delta * flux.uv;
        moments[i].vv += orbit->barycentric_delta * flux.vv;
        total_correction.u += skew.u;
        total_correction.v += skew.v;
        correction[i].u += orbit->vertex_delta * skew.u;
        correction[i].v += orbit->vertex_delta * skew.v;
        correction[edge_index].u += orbit->edge_delta * skew.u;
        correction[edge_index].v += orbit->edge_delta * skew.v;
    }
    common_moment->uu += orbit->barycentric * total_moment.uu;
    common_moment->uv += orbit->barycentric * total_moment.uv;
    common_moment->vv += orbit->barycentric * total_moment.vv;
    common_vertex->u += orbit->vertex * total_correction.u;
    common_vertex->v += orbit->vertex * total_correction.v;
    common_edge->u += orbit->edge * total_correction.u;
    common_edge->v += orbit->edge * total_correction.v;
}

/* The seven points are one centroid and two symmetric three-point orbits.
   At each orbit point only one barycentric coordinate differs. The six P2
   values therefore share a vertex coefficient and an edge coefficient,
   with a correction on the distinguished vertex and its opposite edge. */
void rt_element_loads(size_t elements, int32_t velocity_size,
                      const int32_t *restrict velocity_nodes,
                      const int32_t *restrict scalar_nodes,
                      const double *restrict coefficients, const double *restrict gradients,
                      const double *restrict u, const double *restrict c,
                      double *restrict weak_u, double *restrict weak_c)
{
    Orbit orbits[3];
    for (int i = 0; i < 3; ++i) {
        const double *p = coefficients + 7 * i;
        orbits[i] = (Orbit){p[0], p[1], p[2], p[3], p[4], p[5], p[6]};
    }
    const double *gx = gradients, *gy = gradients + VERTICES;
    const double *v = u + velocity_size;
    double *weak_v = weak_u + velocity_size;

    for (size_t element = 0; element < elements; ++element) {
        const int32_t *vn = velocity_nodes + element * P2_NODES;
        const int32_t *cn = scalar_nodes + element * VERTICES;
        double px[P2_NODES], py[P2_NODES];
        for (int node = 0; node < P2_NODES; ++node) {
            const int32_t index = vn[node];
            px[node] = index == velocity_size ? 0. : u[index];
            py[node] = index == velocity_size ? 0. : v[index];
        }
        double div[VERTICES];
        for (int i = 0; i < VERTICES; ++i)
            div[i] = px[i] * gx[i] + py[i] * gy[i];
        const double vertex_div = sum3(div);
        for (int i = 0; i < VERTICES; ++i)
            div[i] = 4. * div[i] - vertex_div;
        for (int edge = 0; edge < VERTICES; ++edge) {
            const int i = edge_a[edge], j = edge_b[edge];
            div[i] += 4. * (px[edge + VERTICES] * gx[j] + py[edge + VERTICES] * gy[j]);
            div[j] += 4. * (px[edge + VERTICES] * gx[i] + py[edge + VERTICES] * gy[i]);
        }
        for (int i = 0; i < VERTICES; ++i)
            div[i] *= 0.5;

        const double concentrations[VERTICES] = {c[cn[0]], c[cn[1]], c[cn[2]]};
        const double sum_u = sum3(px), sum_v = sum3(py);
        const double sum_c = sum3(concentrations), sum_div = sum3(div);
        const double edge_u = sum3(px + VERTICES), edge_v = sum3(py + VERTICES);
        const Orbit *center = &orbits[0];
        const double x = center->vertex * sum_u + center->edge * edge_u;
        const double y = center->vertex * sum_v + center->edge * edge_v;
        const double wx = center->weight * x, wy = center->weight * y;
        const double cb = center->barycentric * sum_c;
        const double db = center->barycentric * sum_div;
        Vector transport = {wx * cb, wy * cb};
        Momentum common_moment = {center->barycentric * wx * x,
                                  center->barycentric * wx * y,
                                  center->barycentric * wy * y};
        Momentum moments[VERTICES] = {{0.}};
        Vector common_vertex = {center->vertex * wx * db, center->vertex * wy * db};
        Vector common_edge = {center->edge * wx * db, center->edge * wy * db};
        Vector correction[P2_NODES] = {{0.}};

        for (int orbit = 1; orbit < 3; ++orbit)
            add_orbit(&orbits[orbit], px, py, concentrations, div, sum_u, sum_v, sum_c, sum_div,
                      edge_u, edge_v, &transport, &common_moment, moments,
                      &common_vertex, &common_edge, correction);

        Momentum total_moment = {0., 0., 0.};
        for (int i = 0; i < VERTICES; ++i) {
            moments[i].uu += common_moment.uu;
            moments[i].uv += common_moment.uv;
            moments[i].vv += common_moment.vv;
            total_moment.uu += moments[i].uu;
            total_moment.uv += moments[i].uv;
            total_moment.vv += moments[i].vv;
        }

        for (int i = 0; i < VERTICES; ++i) {
            const int32_t index = vn[i];
            if (index != velocity_size) {
                const double mx = 4. * moments[i].uu - total_moment.uu;
                const double my = 4. * moments[i].uv - total_moment.uv;
                const double mz = 4. * moments[i].vv - total_moment.vv;
                weak_u[index] -= mx * gx[i] + my * gy[i] + common_vertex.u + correction[i].u;
                weak_v[index] -= my * gx[i] + mz * gy[i] + common_vertex.v + correction[i].v;
            }
            weak_c[cn[i]] -= transport.u * gx[i] + transport.v * gy[i];
        }
        for (int edge = 0; edge < VERTICES; ++edge) {
            const int node = edge + VERTICES;
            const int32_t index = vn[node];
            if (index != velocity_size) {
                const int i = edge_a[edge], j = edge_b[edge];
                const Momentum a = moments[i], b = moments[j];
                weak_u[index] -= 4. * (a.uu * gx[j] + a.uv * gy[j] + b.uu * gx[i] + b.uv * gy[i])
                                 + common_edge.u + correction[node].u;
                weak_v[index] -= 4. * (a.uv * gx[j] + a.vv * gy[j] + b.uv * gx[i] + b.vv * gy[i])
                                 + common_edge.v + correction[node].v;
            }
        }
    }
}
