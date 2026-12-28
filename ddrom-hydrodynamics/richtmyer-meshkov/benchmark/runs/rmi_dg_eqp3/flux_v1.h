#ifndef RMI_FLUX_FLOAT_H
#define RMI_FLUX_FLOAT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct { float u, v, p, a; } RmiGasF;

static inline int rmi_gas_f(float gamma, const float *q, RmiGasF *gas) {
    if (!(q[0] > 0.) || !isfinite(q[0]) || !isfinite(q[4])) return 1;
    const float inverse = 1.f / q[0];
    gas->u = q[1] * inverse;
    gas->v = q[2] * inverse;
    gas->p = (gamma - 1.f) * (q[3] - .5f * (q[1] * gas->u + q[2] * gas->v));
    gas->a = sqrtf(gamma * gas->p * inverse);
    return !(gas->p > 0.f) || !isfinite(gas->p) || !isfinite(gas->a);
}

static inline void rmi_physical_f(const float *q, RmiGasF gas, int axis, float *out) {
    const float u = axis ? gas.v : gas.u;
    for (int k = 0; k < 5; ++k) out[k] = u * q[k];
    out[axis + 1] += gas.p;
    out[3] += u * gas.p;
}

static inline void rmi_face_f(const float *l, RmiGasF a, const float *r, RmiGasF b,
                              int axis, float *out) {
    const float ul = axis ? a.v : a.u, ur = axis ? b.v : b.u;
    const float sl = fminf(ul - a.a, ur - b.a), sr = fmaxf(ul + a.a, ur + b.a);
    if (sl >= 0.f) { rmi_physical_f(l, a, axis, out); return; }
    if (sr <= 0.f) { rmi_physical_f(r, b, axis, out); return; }
    const float al = l[0] * (sl - ul), ar = r[0] * (sr - ur);
    const float sm = (b.p - a.p + al * ul - ar * ur) / (al - ar);
    if (sl < sm && sm < sr) {
        const int left = sm >= 0.f;
        const float *q = left ? l : r;
        const RmiGasF gas = left ? a : b;
        const float u = left ? ul : ur, s = left ? sl : sr, ac = left ? al : ar;
        const float shift = sm - u, ratio = (s - u) / (s - sm);
        const float pstar = gas.p + ac * shift;
        const float hstar = q[3] + gas.p + q[0] * s * shift;
        const float ut = axis ? gas.u : gas.v;
        const float kinetic = .5f * ratio * q[0] * (sm * sm + ut * ut);
        const float energy = ratio * hstar - pstar;
        if (ratio > 0.f && energy > kinetic && isfinite(energy)) {
            const float adv = sm * ratio;
            out[0] = adv * q[0];
            out[axis + 1] = out[0] * sm + pstar;
            out[2 - axis] = adv * q[2 - axis];
            out[3] = adv * hstar;
            out[4] = adv * q[4];
            return;
        }
    }
    float fl[5], fr[5];
    rmi_physical_f(l, a, axis, fl);
    rmi_physical_f(r, b, axis, fr);
    const float inverse = 1.f / (sr - sl);
    for (int k = 0; k < 5; ++k)
        out[k] = (sr * fl[k] - sl * fr[k] + sl * sr * (r[k] - l[k])) * inverse;
}

#if defined(__aarch64__)

typedef float32x4_t RmiF4;
typedef uint32x4_t RmiI4;
typedef struct { RmiF4 value[5]; } RmiFlux4;

static inline RmiF4 rmi_load_field_f4(const float *q) {
    return (RmiF4){q[0], q[5], q[10], q[15]};
}

static inline int rmi_all_f4(RmiI4 m) { return vminvq_u32(m) != 0; }

static inline RmiF4 rmi_reciprocal_f4(RmiF4 x) {
    RmiF4 y = vrecpeq_f32(x);
    y = vmulq_f32(y, vrecpsq_f32(x, y));
    return vmulq_f32(y, vrecpsq_f32(x, y));
}

static inline RmiF4 rmi_select_field_f4(RmiI4 mask, const float *l, const float *r) {
    return vbslq_f32(mask, rmi_load_field_f4(l), rmi_load_field_f4(r));
}

/* Convert four spatially contiguous signed incidences back to cell-major
   storage. The fifth component is stored separately. */
static inline void rmi_store_f4(float *q, RmiFlux4 f, int add) {
    const RmiF4 rg0 = vzip1q_f32(f.value[0], f.value[1]);
    const RmiF4 rg1 = vzip2q_f32(f.value[0], f.value[1]);
    const RmiF4 ep0 = vzip1q_f32(f.value[2], f.value[3]);
    const RmiF4 ep1 = vzip2q_f32(f.value[2], f.value[3]);
    RmiF4 c0 = vcombine_f32(vget_low_f32(rg0), vget_low_f32(ep0));
    RmiF4 c1 = vcombine_f32(vget_high_f32(rg0), vget_high_f32(ep0));
    RmiF4 c2 = vcombine_f32(vget_low_f32(rg1), vget_low_f32(ep1));
    RmiF4 c3 = vcombine_f32(vget_high_f32(rg1), vget_high_f32(ep1));
    RmiF4 c4 = f.value[4];
    if (add) {
        c0 = vaddq_f32(c0, vld1q_f32(q));
        c1 = vaddq_f32(c1, vld1q_f32(q+5));
        c2 = vaddq_f32(c2, vld1q_f32(q+10));
        c3 = vaddq_f32(c3, vld1q_f32(q+15));
        c4 = vaddq_f32(c4, rmi_load_field_f4(q+4));
    }
    vst1q_f32(q, c0); vst1q_f32(q+5, c1); vst1q_f32(q+10, c2); vst1q_f32(q+15, c3);
    q[4] = vgetq_lane_f32(c4,0); q[9] = vgetq_lane_f32(c4,1);
    q[14] = vgetq_lane_f32(c4,2); q[19] = vgetq_lane_f32(c4,3);
}

static inline RmiFlux4 rmi_face_f4(const float *l, const RmiGasF *al, const float *r,
                                   const RmiGasF *ar, int axis, int acoustic,
                                   float tolerance, size_t *n_acoustic) {
    const float32x4x4_t a = vld4q_f32(&al->u), b = vld4q_f32(&ar->u);
    const RmiF4 ul = a.val[axis], ur = b.val[axis];
    const RmiF4 cl = a.val[3], cr = b.val[3], pl = a.val[2], pr = b.val[2];
    const RmiF4 sl = vminq_f32(vsubq_f32(ul, cl), vsubq_f32(ur, cr));
    const RmiF4 sr = vmaxq_f32(vaddq_f32(ul, cl), vaddq_f32(ur, cr));
    const RmiF4 zero = vdupq_n_f32(0.f);
    RmiFlux4 flux;
    if (rmi_all_f4(vandq_u32(vcltq_f32(sl, zero), vcgtq_f32(sr, zero)))) {
        const RmiF4 rl = rmi_load_field_f4(l), rr = rmi_load_field_f4(r);
        const RmiF4 ml = vmulq_f32(rl, vsubq_f32(sl, ul)), mr = vmulq_f32(rr, vsubq_f32(sr, ur));
        const RmiF4 tl = rmi_load_field_f4(l+4), tr = rmi_load_field_f4(r+4);
        int weak = 0;
        if (acoustic) {
            const RmiF4 velocities = vmaxq_f32(vabsq_f32(vsubq_f32(a.val[0], b.val[0])),
                                                vabsq_f32(vsubq_f32(a.val[1], b.val[1])));
            const RmiF4 tracer_jump = vabsq_f32(vsubq_f32(vmulq_f32(tl, rr), vmulq_f32(tr, rl)));
            const RmiI4 gas_quiet = vandq_u32(
                vcleq_f32(vabsq_f32(vsubq_f32(rl, rr)), vmulq_n_f32(vmaxq_f32(rl, rr), tolerance)),
                vcleq_f32(vabsq_f32(vsubq_f32(pl, pr)), vmulq_n_f32(vmaxq_f32(pl, pr), tolerance)));
            const RmiI4 tracer_quiet = vandq_u32(
                vcleq_f32(tracer_jump, vmulq_n_f32(vmulq_f32(rl, rr), tolerance)),
                vorrq_u32(vandq_u32(vcleq_f32(tl, vmulq_n_f32(rl, .02f)),
                                     vcleq_f32(tr, vmulq_n_f32(rr, .02f))),
                          vandq_u32(vcgeq_f32(tl, vmulq_n_f32(rl, .98f)),
                                     vcgeq_f32(tr, vmulq_n_f32(rr, .98f)))));
            weak = rmi_all_f4(vandq_u32(vandq_u32(gas_quiet, tracer_quiet),
                vcleq_f32(velocities, vmulq_n_f32(vmaxq_f32(cl, cr), tolerance))));
        }
        const RmiF4 za = weak ? vmulq_f32(rl, cl) : vnegq_f32(ml);
        const RmiF4 zb = weak ? vmulq_f32(rr, cr) : mr;
        const RmiF4 inverse = rmi_reciprocal_f4(vaddq_f32(za, zb));
        const RmiF4 sm = vfmaq_f32(ul, inverse,
            vfmaq_f32(vsubq_f32(pl, pr), zb, vsubq_f32(ur, ul)));
        if (rmi_all_f4(vandq_u32(vcltq_f32(sl, sm), vcltq_f32(sm, sr)))) {
            const RmiI4 from_left = vcgeq_f32(sm, zero);
            const RmiF4 u = vbslq_f32(from_left, ul, ur), p = vbslq_f32(from_left, pl, pr);
            const RmiF4 rho = vbslq_f32(from_left, rl, rr);
            const RmiF4 w = weak ? vbslq_f32(from_left, vnegq_f32(cl), cr)
                                 : vsubq_f32(vbslq_f32(from_left, sl, sr), u);
            const RmiF4 jump = vsubq_f32(sm, u);
            const RmiF4 s = vaddq_f32(u, w);
            const RmiF4 ratio = weak
                ? vfmaq_f32(vdupq_n_f32(1.f), jump, vmulq_f32(
                      vbslq_f32(from_left, vnegq_f32(rho), rho), vmulq_n_f32(inverse, 2.f)))
                : vmulq_f32(w, rmi_reciprocal_f4(vsubq_f32(s, sm)));
            const RmiF4 ps = vfmaq_f32(p, vmulq_f32(rho, w), jump);
            const RmiF4 enthalpy = vfmaq_f32(vaddq_f32(rmi_select_field_f4(from_left, l+3, r+3), p),
                                             vmulq_f32(rho, s), jump);
            const RmiF4 energy = vsubq_f32(vmulq_f32(ratio, enthalpy), ps);
            const RmiF4 ut = vbslq_f32(from_left, a.val[1-axis], b.val[1-axis]);
            const RmiF4 kinetic = vmulq_f32(vmulq_n_f32(vmulq_f32(rho, ratio), .5f),
                                            vfmaq_f32(vmulq_f32(ut, ut), sm, sm));
            const RmiI4 positive = vandq_u32(vcgtq_f32(ratio, zero), vcgtq_f32(energy, kinetic));
            if (rmi_all_f4(vandq_u32(positive, vcltq_f32(energy, vdupq_n_f32(INFINITY))))) {
                const RmiF4 adv = vmulq_f32(sm, ratio);
                flux.value[0] = vmulq_f32(adv, rho);
                flux.value[axis+1] = vfmaq_f32(ps, flux.value[0], sm);
                flux.value[2-axis] = vmulq_f32(adv, rmi_select_field_f4(from_left, l+2-axis, r+2-axis));
                flux.value[3] = vmulq_f32(adv, enthalpy);
                flux.value[4] = vmulq_f32(adv, vbslq_f32(from_left, tl, tr));
                if (weak) *n_acoustic += 4;
                return flux;
            }
        }
    }
    float slow[20];
    for (int i = 0; i < 4; ++i) rmi_face_f(l+5*i, al[i], r+5*i, ar[i], axis, slow+5*i);
    for (int k = 0; k < 5; ++k) flux.value[k] = rmi_load_field_f4(slow+k);
    return flux;
}

#endif

/* When provided, each maximum receives the corresponding |velocity|+sound
   speed maximum over the physical cells. Callers may add inlet speed for CFL. */
static inline int rmi_prepare_gas_f(float gamma, const float *q, RmiGasF *gas, size_t cells,
                                    float *max_x, float *max_y) {
    size_t i = 0;
    float vx = 0.f, vy = 0.f;
#if defined(__aarch64__)
    RmiF4 sx = vdupq_n_f32(0.f), sy = sx;
    const RmiF4 zero = sx, infinity = vdupq_n_f32(INFINITY);
    for (; i+3 < cells; i+=4) {
        const float *cell = q+5*i;
        const RmiF4 rho = rmi_load_field_f4(cell), inv = rmi_reciprocal_f4(rho);
        const RmiF4 mx = rmi_load_field_f4(cell+1), my = rmi_load_field_f4(cell+2);
        const RmiF4 u = vmulq_f32(mx, inv), v = vmulq_f32(my, inv);
        const RmiF4 kinetic = vfmaq_f32(vmulq_f32(my, v), mx, u);
        const RmiF4 p = vmulq_n_f32(vfmsq_f32(rmi_load_field_f4(cell+3), kinetic, vdupq_n_f32(.5f)), gamma-1.f);
        const RmiF4 a = vsqrtq_f32(vmulq_f32(vmulq_n_f32(p, gamma), inv));
        const RmiI4 pos = vandq_u32(vcgtq_f32(rho, zero), vcgtq_f32(p, zero));
        const RmiI4 finite_gas = vandq_u32(vcltq_f32(rho, infinity), vcltq_f32(a, infinity));
        const RmiI4 finite_state = vcltq_f32(vabsq_f32(rmi_load_field_f4(cell+4)), infinity);
        if (!rmi_all_f4(vandq_u32(vandq_u32(pos, finite_gas), finite_state))) return 1;
        const float32x4x4_t packet = {{u, v, p, a}};
        vst4q_f32(&gas[i].u, packet);
        if (max_x) sx = vmaxq_f32(sx, vaddq_f32(vabsq_f32(u), a));
        if (max_y) sy = vmaxq_f32(sy, vaddq_f32(vabsq_f32(v), a));
    }
    vx = vmaxvq_f32(sx); vy = vmaxvq_f32(sy);
#endif
    for (; i < cells; ++i) {
        if (rmi_gas_f(gamma, q+5*i, gas+i)) return 1;
        if (max_x) vx = fmaxf(vx, fabsf(gas[i].u)+gas[i].a);
        if (max_y) vy = fmaxf(vy, fabsf(gas[i].v)+gas[i].a);
    }
    if (max_x) *max_x = vx;
    if (max_y) *max_y = vy;
    return 0;
}

/* Signed flux difference on the original cell layout. Mode 1 uses the
   first-order acoustic flux when all four faces pass the smooth-state test.
   The optional counter reports the number of exact interior faces. */
static inline void rmi_rhs_f(const float *q, const RmiGasF *g, int nx, int ny,
                             float dx, float dy, const float *inflow, RmiGasF inlet,
                             float *rate, double *net, int mode, float tolerance, size_t *exact_calls) {
    const float sx = 1.f/dx, sy = 1.f/dy;
    size_t n_acoustic = 0;
    for (int k = 0; k < 5; ++k) net[k] = 0.;
    for (int j = 0; j < ny; ++j) {
        const size_t first = (size_t)j*nx, last = first+nx-1;
        float prior[5], f[5];
        rmi_face_f(inflow, inlet, q+5*first, g[first], 0, prior);
        for (int k = 0; k < 5; ++k) net[k] += (double)dy * prior[k];
        int i = 1;
#if defined(__aarch64__)
        RmiFlux4 previous;
        for (int k = 0; k < 5; ++k) previous.value[k] = vdupq_n_f32(prior[k]);
        for (; i+3 < nx; i+=4) {
            const size_t r = first+i, l = r-1;
            const RmiFlux4 next = rmi_face_f4(q+5*l, g+l, q+5*r, g+r, 0, mode, tolerance, &n_acoustic);
            RmiFlux4 difference;
            for (int k = 0; k < 5; ++k)
                difference.value[k] = vmulq_n_f32(vsubq_f32(vextq_f32(previous.value[k], next.value[k], 3),
                                                           next.value[k]), sx);
            rmi_store_f4(rate+5*l, difference, 0);
            previous = next;
        }
        for (int k = 0; k < 5; ++k) prior[k] = vgetq_lane_f32(previous.value[k], 3);
#endif
        for (; i < nx; ++i) {
            const size_t r = first+i, l = r-1;
            rmi_face_f(q+5*l, g[l], q+5*r, g[r], 0, f);
            for (int k = 0; k < 5; ++k) { rate[5*l+k] = sx * (prior[k]-f[k]); prior[k] = f[k]; }
        }
        rmi_physical_f(q+5*last, g[last], 0, f);
        for (int k = 0; k < 5; ++k) {
            rate[5*last+k] = sx * (prior[k]-f[k]);
            net[k] -= (double)dy * f[k];
        }
    }
    for (int j = 0; j < ny; ++j) {
        const size_t upper = (size_t)j*nx, lower = (size_t)(j ? j-1 : ny-1)*nx;
        int i = 0;
#if defined(__aarch64__)
        for (; i+3 < nx; i+=4) {
            const size_t l = lower+i, r = upper+i;
            const RmiFlux4 f = rmi_face_f4(q+5*l, g+l, q+5*r, g+r, 1, mode, tolerance, &n_acoustic);
            RmiFlux4 down, up;
            for (int k = 0; k < 5; ++k) {
                up.value[k] = vmulq_n_f32(f.value[k], sy);
                down.value[k] = vnegq_f32(up.value[k]);
            }
            rmi_store_f4(rate+5*l, down, 1);
            rmi_store_f4(rate+5*r, up, 1);
        }
#endif
        for (; i < nx; ++i) {
            const size_t l = lower+i, r = upper+i;
            float f[5];
            rmi_face_f(q+5*l, g[l], q+5*r, g[r], 1, f);
            for (int k = 0; k < 5; ++k) {
                const float scaled = sy*f[k];
                rate[5*l+k] -= scaled;
                rate[5*r+k] += scaled;
            }
        }
    }
    if (exact_calls) *exact_calls = (size_t)ny*(2*nx-1) - n_acoustic;
}

#endif
