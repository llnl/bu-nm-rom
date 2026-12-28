/* Stage-local DG face quadrature and low-codimension frozen tile decoding. */
#include "dg_kernel.c"
#include <stdint.h>
#include <stdlib.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define FLOOR 1e-10
#define SLACK (128 * 2.2204460492503131e-16)

typedef struct {
    double hllc, total, guarded, gas_limits, tracer_limits, retries;
    double min_dt, max_dt, steps, peak_conservation;
} Receipt;

static double pressure(double gamma, const double *q) {
    return (gamma - 1.0) * (q[3] - .5 * (q[1]*q[1] + q[2]*q[2])/q[0]);
}

static double rational(double x) {
    return .5 * (x + x/(1.0 + x*x));
}

static double dot(const double *a, const double *b, int len) {
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i+7 < len; i += 8) {
        s0 = vfmaq_f64(s0,vld1q_f64(a+i),vld1q_f64(b+i));
        s1 = vfmaq_f64(s1,vld1q_f64(a+i+2),vld1q_f64(b+i+2));
        s2 = vfmaq_f64(s2,vld1q_f64(a+i+4),vld1q_f64(b+i+4));
        s3 = vfmaq_f64(s3,vld1q_f64(a+i+6),vld1q_f64(b+i+6));
    }
    double result = vaddvq_f64(vaddq_f64(vaddq_f64(s0,s1),vaddq_f64(s2,s3)));
    for (; i < len; ++i) result += a[i]*b[i];
    return result;
#else
    double s0 = 0., s1 = 0., s2 = 0., s3 = 0.;
    int i = 0;
    for (; i+3 < len; i += 4) {
        s0 += a[i]*b[i];
        s1 += a[i+1]*b[i+1];
        s2 += a[i+2]*b[i+2];
        s3 += a[i+3]*b[i+3];
    }
    for (; i < len; ++i) s0 += a[i]*b[i];
    return (s0+s1)+(s2+s3);
#endif
}

static inline __attribute__((always_inline)) int decode_tile_state(
                  double *dest, const double *a, const double *b, const double *f,
                  double dt, double blend, int nx, int ny, int p, double gamma,
                  const double *test, const double *lift, int nc,
                  const double *ae_test, const double *ae_lift, const double *bias, int nh,
                  double *work, Receipt *stats) {
    const int dim = p*p*5;
    const double energy_floor = FLOOR/(gamma-1.);
    double centered[dim];
    for (int y0 = 0; y0 < ny; y0 += p) {
        for (int x0 = 0; x0 < nx; x0 += p) {
            double means[5] = {0};
            int row = 0;
            for (int j = 0; j < p; ++j) {
                size_t offset = ((size_t)(y0+j)*nx+x0)*5;
                for (int x = 0; x < p; ++x) {
                    for (int k = 0; k < 5; ++k, ++row, ++offset) {
                        work[row] = f ? blend*(a[offset] + (b ? b[offset] : 0.) + dt*f[offset]) : a[offset];
                        means[k] += work[row];
                    }
                }
            }
            const double inv = 1.0/(p*p);
            for (int k = 0; k < 5; ++k) means[k] *= inv;
            const double slack = SLACK * fmax(1., means[0]);
            if (means[0] <= FLOOR || pressure(gamma, means) <= FLOOR ||
                means[4] < -slack || means[4] > means[0] + slack) return 1;
            if (work[4] >= -slack && work[4] <= work[0] + slack &&
                memcmp(work,work+5,(dim-5)*sizeof(double)) == 0) {
                for (int j = 0; j < p; ++j)
                    memcpy(dest+((size_t)(y0+j)*nx+x0)*5,work+5*p*j,5*p*sizeof(double));
                continue;
            }

            /* Orthogonality makes all coordinate readings valid before the
               complement is subtracted. This avoids the large primary GEMMs. */
            double coefficient[nc+nh+1];
            for (int k = 0; k < dim; k += 5)
                for (int v = 0; v < 5; ++v) centered[k+v] = work[k+v]-means[v];
            for (int h = 0; h < nc + nh; ++h) {
                const double *weights = h < nc ? test + h*dim : ae_test + (h-nc)*dim;
                const double value = dot(weights, centered, dim);
                coefficient[h] = h < nc ? value : rational(value+bias[h-nc])-bias[h-nc+nh];
            }
            for (int h = 0; h < nh; ++h)
                for (int k = 0; k < nc; ++k) coefficient[k] += coefficient[nc+h]*ae_lift[h*nc+k];
            if (nc == 4) {
                for (int k = 0; k < dim; ++k)
                    work[k] += coefficient[0]*lift[k] + coefficient[1]*lift[dim+k] +
                               coefficient[2]*lift[2*dim+k] + coefficient[3]*lift[3*dim+k];
            } else {
                for (int h = 0; h < nc; ++h)
                    for (int k = 0; k < dim; ++k) work[k] += coefficient[h]*lift[h*dim+k];
            }

            double gas_theta = 1.;
            for (int k = 0; k < dim; k += 5) {
                double *q = work+k;
                if (q[0] < FLOOR) {
                    gas_theta = fmin(gas_theta, (means[0]-FLOOR)/(means[0]-q[0])*(1.-SLACK));
                }
            }
            for (int k = 0; k < dim; k += 5) {
                const double *q = work+k;
                if (gas_theta == 1. && q[0]*(q[3]-energy_floor) >= .5*(q[1]*q[1]+q[2]*q[2])) continue;
                double s[4];
                for (int i = 0; i < 4; ++i) s[i] = means[i] + gas_theta*(q[i]-means[i]);
                if (gas_theta == 1.) {
                    for (int i = 0; i < 4; ++i) s[i] = q[i];
                }
                if (pressure(gamma, s) < FLOOR) {
                    double low = 0., high = gas_theta;
                    for (int it = 0; it < 34; ++it) {
                        const double mid = .5*(low+high);
                        for (int i = 0; i < 4; ++i) s[i] = means[i]+mid*(q[i]-means[i]);
                        if (pressure(gamma, s) >= FLOOR) low = mid;
                        else high = mid;
                    }
                    gas_theta = low;
                }
            }
            if (gas_theta < 1.) {
                ++stats->gas_limits;
                for (int k = 0; k < dim; k += 5)
                    for (int i = 0; i < 4; ++i) work[k+i] = means[i]+gas_theta*(work[k+i]-means[i]);
            }

            int tracer_bad = 0;
            for (int k = 0; k < dim; k += 5) {
                const double rho = work[k], qy = work[k+4];
                tracer_bad |= qy < -slack || qy > rho+slack;
            }
            if (tracer_bad) {
                ++stats->tracer_limits;
                double tracer_theta = 1.;
                const double ymean = means[4]/means[0];
                for (int k = 0; k < dim; k += 5) {
                    const double rho = work[k], qy = work[k+4];
                    if (qy < 0. || qy > rho) {
                        const double base = ymean*rho, delta = qy-base;
                        const double bound = qy < 0. ? -base/delta : (rho-base)/delta;
                        tracer_theta = fmin(tracer_theta, bound);
                    }
                }
                tracer_theta = (1.0-SLACK)*fmin(1., fmax(0., tracer_theta));
                for (int k = 0; k < dim; k += 5) {
                    double base = ymean*work[k];
                    work[k+4] = base + tracer_theta*(work[k+4]-base);
                }
            }
            for (int j = 0; j < p; ++j)
                memcpy(dest+((size_t)(y0+j)*nx+x0)*5, work+5*p*j, 5*p*sizeof(double));
        }
    }
    return 0;
}

static int decode(double *dest, const double *a, const double *b, const double *f,
                  double dt, double blend, int nx, int ny, int p, double gamma,
                  const double *test, const double *lift, int nc,
                  const double *ae_test, const double *ae_lift, const double *bias, int nh,
                  double *work, Receipt *stats) {
    if (p == 4 && nc == 4 && nh == 4)
        return decode_tile_state(dest,a,b,f,dt,blend,nx,ny,4,gamma,test,lift,4,
                                 ae_test,ae_lift,bias,4,work,stats);
    if (p == 4 && nc == 4 && nh == 0)
        return decode_tile_state(dest,a,b,f,dt,blend,nx,ny,4,gamma,test,lift,4,
                                 ae_test,ae_lift,bias,0,work,stats);
    return decode_tile_state(dest,a,b,f,dt,blend,nx,ny,p,gamma,test,lift,nc,
                             ae_test,ae_lift,bias,nh,work,stats);
}

static void llf(const double *l, Gas a, const double *r, Gas b, int axis, double *flux) {
    const double u = axis ? a.v : a.u, v = axis ? b.v : b.u;
    const double speed = fmax(fabs(u)+a.a, fabs(v)+b.a);
    for (int k = 0; k < 5; ++k)
        flux[k] = .5*((u+speed)*l[k] + (v-speed)*r[k]);
    flux[axis+1] += .5*(a.p+b.p);
    flux[3] += .5*(u*a.p+v*b.p);
}

static int use_exact(const double *l, Gas a, const double *r, Gas b, double tolerance) {
    if (fabs(l[0]-r[0]) > tolerance*fmax(l[0],r[0]) ||
        fabs(a.p-b.p) > tolerance*fmax(a.p,b.p) ||
        fmax(fabs(a.u-b.u),fabs(a.v-b.v)) > tolerance*fmax(a.a,b.a) ||
        fabs(l[4]*r[0]-r[4]*l[0]) > tolerance*l[0]*r[0]) return 1;
    /* Resolve the contact and its shear layer independently of the gas jump. */
    return (l[4]>.02*l[0] || r[4]>.02*r[0]) && (l[4]<.98*l[0] || r[4]<.98*r[0]);
}

static void numerical_face(const double *l, Gas a, const double *r, Gas b, int axis,
                           double weight, int mode, double tolerance, double *flux,
                           Receipt *stats) {
    ++stats->total;
    if (mode == 0 || weight == 1.) {
        ++stats->hllc;
        face(l,a,r,b,axis,flux);
        return;
    }
    if (mode == 2 && use_exact(l,a,r,b,tolerance)) {
        ++stats->hllc;
        ++stats->guarded;
        face(l,a,r,b,axis,flux);
        return;
    }
    llf(l,a,r,b,axis,flux);
    if (weight > 0.) {
        double high[5];
        ++stats->hllc;
        face(l,a,r,b,axis,high);
        for (int k = 0; k < 5; ++k) flux[k] += weight*(high[k]-flux[k]);
    }
}

static double gas_state(const double *q, Gas *g, size_t cells, double dx, double dy,
                        double gamma, Gas inlet) {
    double vx = fabs(inlet.u)+inlet.a, vy = fabs(inlet.v)+inlet.a;
    for (size_t i = 0; i < cells; ++i) {
        if (gas(gamma, q+5*i, &g[i])) return NAN;
        vx = fmax(vx, fabs(g[i].u)+g[i].a);
        vy = fmax(vy, fabs(g[i].v)+g[i].a);
    }
    return vx/dx+vy/dy;
}

static int gas_only(const double *q, Gas *g, size_t cells, double gamma) {
    for (size_t i = 0; i < cells; ++i)
        if (gas(gamma,q+5*i,&g[i])) return 1;
    return 0;
}

/* w_x[j*nx+i] samples from (j,i-1) to (j,i), w_y from row j-1 to j. */
static void rhs_eqp(const double *q, const Gas *g, int nx, int ny, double dx, double dy,
                    const double *inflow, Gas inlet, double *rate, double *net,
                    const double *w_x, const double *w_y, int mode, double tol, Receipt *stats) {
    const double sx = 1./dx, sy = 1./dy;
    memset(net, 0, 5*sizeof(double));
    for (int j = 0; j < ny; ++j) {
        const size_t first = (size_t)j*nx;
        double f[5];
        face(inflow,inlet,q+5*first,g[first],0,f);
        for (int k = 0; k < 5; ++k) {
            rate[5*first+k] = sx*f[k];
            net[k] += dy*f[k];
        }
        for (int i = 1; i < nx; ++i) {
            size_t r = first+i, l = r-1;
            numerical_face(q+5*l,g[l],q+5*r,g[r],0,w_x[r],mode,tol,f,stats);
            for (int k = 0; k < 5; ++k) {
                const double v = sx*f[k];
                rate[5*l+k] -= v;
                rate[5*r+k] = v;
            }
        }
        const size_t last = first+nx-1;
        physical_flux(q+5*last,g[last],0,f);
        for (int k = 0; k < 5; ++k) {
            rate[5*last+k] -= sx*f[k];
            net[k] -= dy*f[k];
        }
    }
    for (int j = 0; j < ny; ++j) {
        const size_t upper = (size_t)j*nx, lower = (size_t)(j ? j-1 : ny-1)*nx;
        for (int i = 0; i < nx; ++i) {
            const size_t l = lower+i, r = upper+i;
            double f[5];
            numerical_face(q+5*l,g[l],q+5*r,g[r],1,w_y[r],mode,tol,f,stats);
            for (int k = 0; k < 5; ++k) {
                const double v = sy*f[k];
                rate[5*l+k] -= v;
                rate[5*r+k] += v;
            }
        }
    }
}

int eqp_solve(int nx, int ny, int p, double dx, double dy, double gamma, double cfl,
              const double *initial, const double *inflow, int frames, const double *times,
              const double *test, const double *lift, int nc,
              const double *ae_test, const double *ae_lift, const double *bias, int nh,
              const double *w_x, const double *w_y, int mode, double tol,
              float *output, double *budgets, double *steps, int maxsteps, Receipt *stats) {
    size_t cells = (size_t)nx*ny, dim = 5*cells;
    double *memory = malloc((4*dim + 4*cells + 5*p*p)*sizeof(double));
    if (!memory) return 1;
    double *state = memory, *mid = state+dim, *next = mid+dim, *rate = next+dim;
    Gas *g = (Gas *)(rate+dim);
    double *work = rate+dim+4*cells;
    Gas inlet;
    memset(stats,0,sizeof(*stats));
    stats->min_dt = INFINITY;
    int error = 0, it = 0;
    if (gas(gamma,inflow,&inlet) ||
        decode(state,initial,NULL,NULL,0.,1.,nx,ny,p,gamma,
               test,lift,nc,ae_test,ae_lift,bias,nh,work,stats)) {
        error = 2;
        goto done;
    }
    double t = 0.;
    double integral[5] = {0}, init[5] = {0};
    const double area = dx*dy;
    for (size_t i = 0; i < dim; ++i) init[i%5] += initial[i];
    double max_rate = gas_state(state,g,cells,dx,dy,gamma,inlet);
    for (int frame = 0; frame < frames; ++frame) {
        double target = times[frame];
        while (target-t > SLACK*fmax(1.,times[frames-1])) {
            if (it >= maxsteps || !isfinite(max_rate) || max_rate <= 0.) {
                error = 3;
                goto done;
            }
            double dt = fmin(cfl/max_rate,target-t);
            double first[5], second[5];
            int attempt;
            for (attempt = 0; attempt < 13; ++attempt) {
                if (attempt) {
                    max_rate = gas_state(state,g,cells,dx,dy,gamma,inlet);
                    if (!isfinite(max_rate)) break;
                }
                rhs_eqp(state,g,nx,ny,dx,dy,inflow,inlet,rate,first,w_x,w_y,mode,tol,stats);
                if (!decode(mid,state,NULL,rate,dt,1.,nx,ny,p,gamma,
                            test,lift,nc,ae_test,ae_lift,bias,nh,work,stats) &&
                    !gas_only(mid,g,cells,gamma)) {
                    rhs_eqp(mid,g,nx,ny,dx,dy,inflow,inlet,rate,second,w_x,w_y,mode,tol,stats);
                    if (!decode(next,state,mid,rate,dt,.5,nx,ny,p,gamma,
                                test,lift,nc,ae_test,ae_lift,bias,nh,work,stats)) {
                        max_rate = gas_state(next,g,cells,dx,dy,gamma,inlet);
                        if (isfinite(max_rate)) break;
                    }
                }
                ++stats->retries;
                dt *= .5;
            }
            if (attempt == 13 || !isfinite(max_rate) || !(dt > 0.) || t+dt == t) {
                error = 4;
                goto done;
            }
            double *old = state;
            state = next;
            next = old;
            for (int k = 0; k < 5; ++k) integral[k] += .5*dt*(first[k]+second[k]);
            t += dt;
            steps[it++] = dt;
            stats->steps = it;
            stats->min_dt = fmin(stats->min_dt,dt);
            stats->max_dt = fmax(stats->max_dt,dt);
        }
        t = target;
        double now[5] = {0};
        for (size_t i = 0; i < dim; ++i) {
            now[i%5] += state[i];
            output[(size_t)frame*dim+i] = state[i];
        }
        for (int k = 0; k < 5; ++k) {
            double residual = area*(now[k]-init[k])-integral[k];
            budgets[5*frame+k] = residual;
            stats->peak_conservation = fmax(stats->peak_conservation,fabs(residual));
        }
    }
done:
    free(memory);
    return error;
}
