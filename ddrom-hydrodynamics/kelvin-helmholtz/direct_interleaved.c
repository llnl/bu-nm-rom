#include <string.h>

/* Exact element tensor contraction, vectorized across practical two-lane pairs. */
enum { NODES = 6, PAIRS = 15, PADDED_PAIRS = 16, COMPONENTS = 2 * NODES };

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
typedef float64x2_t LanePair;
static inline LanePair load_two(const double *x) { return vld1q_f64(x); }
static inline void store_two(double *x, LanePair v) { vst1q_f64(x, v); }
static inline LanePair make_two(double x, double y)
{
    return vsetq_lane_f64(y, vdupq_n_f64(x), 1);
}
static inline LanePair mul(LanePair a, double b) { return vmulq_n_f64(a, b); }
static inline LanePair add(LanePair a, LanePair b) { return vaddq_f64(a, b); }
static inline LanePair madd(LanePair a, LanePair b, double c) { return vfmaq_n_f64(a, b, c); }
#else
typedef struct { double first, second; } LanePair;
static inline LanePair make_two(double x, double y) { return (LanePair){x, y}; }
static inline LanePair load_two(const double *x) { return make_two(x[0], x[1]); }
static inline void store_two(double *x, LanePair v) { x[0] = v.first; x[1] = v.second; }
static inline LanePair mul(LanePair a, double b) { return make_two(a.first * b, a.second * b); }
static inline LanePair add(LanePair a, LanePair b) { return make_two(a.first + b.first, a.second + b.second); }
static inline LanePair madd(LanePair a, LanePair b, double c) { return add(a, mul(b, c)); }
#endif

static inline LanePair advector_pair(const double *coeff, const double *u, const double *v)
{
    /* Lanes are independent skew pairs. Split the dot across four partial sums. */
    LanePair a = mul(load_two(coeff), u[0]);
    LanePair b = mul(load_two(coeff +    PADDED_PAIRS), u[1]);
    LanePair c = mul(load_two(coeff + 2 * PADDED_PAIRS), u[2]);
    LanePair d = mul(load_two(coeff + 3 * PADDED_PAIRS), u[3]);
    a = madd(a, load_two(coeff +  4 * PADDED_PAIRS), u[4]);
    b = madd(b, load_two(coeff +  5 * PADDED_PAIRS), u[5]);
    c = madd(c, load_two(coeff +  6 * PADDED_PAIRS), v[0]);
    d = madd(d, load_two(coeff +  7 * PADDED_PAIRS), v[1]);
    a = madd(a, load_two(coeff +  8 * PADDED_PAIRS), v[2]);
    b = madd(b, load_two(coeff +  9 * PADDED_PAIRS), v[3]);
    c = madd(c, load_two(coeff + 10 * PADDED_PAIRS), v[4]);
    d = madd(d, load_two(coeff + 11 * PADDED_PAIRS), v[5]);
    return add(add(a, b), add(c, d));
}

static inline LanePair gather_velocity(const double *node, double *u, double *v)
{
    const LanePair velocity = load_two(node);
#if defined(__aarch64__) || defined(__arm64__)
    *u = vgetq_lane_f64(velocity, 0);
    *v = vgetq_lane_f64(velocity, 1);
#else
    *u = velocity.first;
    *v = velocity.second;
#endif
    return velocity;
}

static inline void pack_nodes(int count, const double *u, const double *v, double *packed)
{
    int node = 0;
#if defined(__aarch64__) || defined(__arm64__)
    for (; node + 1 < count; node += 2) {
        const float64x2x2_t values = {{vld1q_f64(u + node), vld1q_f64(v + node)}};
        vst2q_f64(packed + 2 * node, values);
    }
#endif
    for (; node < count; ++node)
        store_two(packed + 2 * node, make_two(u[node], v[node]));
}

static inline void unpack_nodes(int count, const double *packed, double *u, double *v)
{
    int node = 0;
#if defined(__aarch64__) || defined(__arm64__)
    for (; node + 1 < count; node += 2) {
        const float64x2x2_t values = vld2q_f64(packed + 2 * node);
        vst1q_f64(u + node, values.val[0]);
        vst1q_f64(v + node, values.val[1]);
    }
#endif
    for (; node < count; ++node) {
        u[node] = packed[2 * node];
        v[node] = packed[2 * node + 1];
    }
}

void interleaved_tile_tensor_convection(int tiles, int interior_size, int trace_size, int groups,
                                       const int *restrict group_ends, const int *restrict node_offsets,
                                       const double *restrict tensor, const double *restrict interior_velocity,
                                       const double *restrict trace_velocity, double *restrict interior_load,
                                       double *restrict trace_load, double *restrict packed_velocity,
                                       double *restrict packed_load)
{
    for (int tile = 0; tile < tiles; ++tile) {
        const double *ui = interior_velocity + 2 * interior_size * tile;
        const double *ub = trace_velocity + 2 * trace_size * tile;
        double *rui = interior_load + 2 * interior_size * tile;
        double *rub = trace_load + 2 * trace_size * tile;
        pack_nodes(interior_size, ui, ui + interior_size, packed_velocity);
        pack_nodes(trace_size, ub, ub + trace_size, packed_velocity + 2 * interior_size);
        memset(packed_load, 0, 2 * (interior_size + trace_size) * sizeof(double));

        int element = 0;
        for (int group = 0; group < groups; ++group) {
            const double *group_tensor = tensor + group * COMPONENTS * PADDED_PAIRS;
            for (; element < group_ends[group]; ++element) {
                const int *nodes = node_offsets + NODES * element;
                LanePair velocity[NODES], load[NODES];
                double u[NODES], v[NODES], advectors[PADDED_PAIRS];
                for (int i = 0; i < NODES; ++i) {
                    velocity[i] = gather_velocity(packed_velocity + nodes[i], &u[i], &v[i]);
                    load[i] = make_two(0., 0.);
                }

                for (int p = 0; p < PAIRS; p += 2)
                    store_two(advectors + p, advector_pair(group_tensor + p, u, v));

                int pair = 0;
                for (int j = 0; j < NODES; ++j) {
                    for (int k = j + 1; k < NODES; ++k) {
                        const double advector = advectors[pair++];
                        load[k] = madd(load[k], velocity[j], advector);
                        load[j] = madd(load[j], velocity[k], -advector);
                    }
                }

                for (int i = 0; i < NODES; ++i) {
                    double *address = packed_load + nodes[i];
                    store_two(address, add(load_two(address), load[i]));
                }
            }
        }
        unpack_nodes(interior_size, packed_load, rui, rui + interior_size);
        unpack_nodes(trace_size, packed_load + 2 * interior_size, rub, rub + trace_size);
    }
}
