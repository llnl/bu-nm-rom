/* Exact periodic P2 skew convection using seven degree-five points. */
enum { DOFS = 6, LANES = 8, TABLE_SIZE = DOFS * LANES };

void assemble_degree5(int groups, int ndof,
                      const int *restrict group_ends,
                      const int *restrict connectivity,
                      const double *restrict values,
                      const double *restrict grad_x,
                      const double *restrict grad_y,
                      const double *restrict weighted_test,
                      const double *restrict state,
                      double *restrict output)
{
    const double *u = state;
    const double *v = state + ndof;
    double *ru = output;
    double *rv = output + ndof;

    int element = 0;
    for (int group = 0; group < groups; ++group) {
        const double *gx = grad_x + group * TABLE_SIZE;
        const double *gy = grad_y + group * TABLE_SIZE;
        const double *test = weighted_test + group * TABLE_SIZE;
        for (; element < group_ends[group]; ++element) {
            const int *nodes = connectivity + element * DOFS;
            double a[LANES] = {0}, b[LANES] = {0};
            double ux[LANES] = {0}, uy[LANES] = {0};
            double vx[LANES] = {0}, vy[LANES] = {0};

            for (int i = 0; i < DOFS; ++i) {
                const double ui = u[nodes[i]], vi = v[nodes[i]];
                const int offset = i * LANES;
                for (int q = 0; q < LANES; ++q) {
                    a[q] += ui * values[offset + q];
                    b[q] += vi * values[offset + q];
                    ux[q] += ui * gx[offset + q];
                    uy[q] += ui * gy[offset + q];
                    vx[q] += vi * gx[offset + q];
                    vy[q] += vi * gy[offset + q];
                }
            }

            double load_u[LANES], load_v[LANES];
            for (int q = 0; q < LANES; ++q) {
                const double half_div = .5 * (ux[q] + vy[q]);
                load_u[q] = a[q] * (ux[q] + half_div) + b[q] * uy[q];
                load_v[q] = b[q] * (vy[q] + half_div) + a[q] * vx[q];
            }

            for (int i = 0; i < DOFS; ++i) {
                const double *test_i = test + i * LANES;
                double integral_u = 0., integral_v = 0.;
                for (int q = 0; q < LANES; ++q) {
                    integral_u += test_i[q] * load_u[q];
                    integral_v += test_i[q] * load_v[q];
                }
                ru[nodes[i]] += integral_u;
                rv[nodes[i]] += integral_v;
            }
        }
    }
}
