// Serial MHD kernels. State layout [tile][field][j][i], x-fastest tiles.
#pragma once

namespace {
struct DDGrid {
  const double *q;
  int n, p;
  int offset(int j, int i) const {
    j = (j+n)%n;
    i = (i+n)%n;
    return (j/p*(n/p)+i/p)*6*p*p + (j%p)*p+i%p;
  }
};
}  // namespace

// Gather only the domain of dependence of selected VL2 output windows.
// A 4x4 update uses 9x9 predictor values (two layers plus staggered high
// faces). The predictor itself receives a 14x14 periodic gather. Both
// evaluations call Athena++ directly with the original mesh spacing.
extern "C" const char *ot_windows(Patch *pred, Patch *corr, const double *q,
                                 int n, int p, const int *origin, int count,
                                 double dt, double *rhs) {
  try {
    auto square = [](Patch *a, int size) {
      auto &b = a->mesh->my_blocks(0)->block_size;
      return b.nx1 == size && b.nx2 == size;
    };
    if (!square(pred,9) || !square(corr,4) || p < 4 || n%p || n < p ||
        count < 1 || !(dt > 0) || !std::isfinite(dt))
      throw std::invalid_argument("Invalid sampled VL2 inputs");
    DDGrid g{q,n,p};
    double initial[6*196], half[6*81];
    for (int a=0; a<count; ++a) {
      int y=origin[2*a], x=origin[2*a+1];
      if (y < 0 || y >= n || x < 0 || x >= n)
        throw std::invalid_argument("Window outside periodic mesh");
      for (int j=0; j<14; ++j)
        for (int i=0; i<14; ++i) {
          int src = g.offset(y+j-4,x+i-4);
          for (int c=0; c<6; ++c)
            initial[c*196+j*14+i] = q[src+c*p*p];
        }
      pred->evaluate(initial,dt,1,true,half);
      for (int c=0; c<6; ++c)
        for (int j=0; j<9; ++j)
          for (int i=0; i<9; ++i) {
            int k = c*81+j*9+i;
            half[k] = initial[c*196+(j+2)*14+i+2] + (0.5*dt)*half[k];
          }
      corr->evaluate(half,dt,2,true,rhs+a*96);
    }
    return nullptr;
  } catch (const std::exception &e) {
    last_error = e.what();
    return last_error.c_str();
  }
}

// Minimum density and unmodified pressure over ALL cells, including seams.
// The admissibility predicate rejects NaNs and infinities before comparisons.
extern "C" int ot_minimum(const double *q, int n, int p, double gamma, double *out) {
  if (n < p || p < 4 || n%p || !(gamma > 1)) return 0;
  int s=p*p, k=n/p;
  double rho=INFINITY, pressure=INFINITY;
  for (int t=0; t<k*k; ++t) {
    const double *base=q+t*6*s;
    const double *right=q+(t/k*k+(t%k+1)%k)*6*s;
    const double *top=q+((t+k)%(k*k))*6*s;
    for (int j=0; j<p; ++j)
      for (int i=0; i<p; ++i) {
        int l=j*p+i;
        double d=base[l], mx=base[s+l], my=base[2*s+l], e=base[3*s+l];
        if (!(d>0) || !std::isfinite(d)) return 0;
        double bx=.5*(base[4*s+l]+(i+1<p ? base[4*s+l+1] : right[4*s+j*p]));
        double by=.5*(base[5*s+l]+(j+1<p ? base[5*s+l+p] : top[5*s+i]));
        double gas=(gamma-1)*(e-.5*((mx*mx+my*my)/d+bx*bx+by*by));
        if (!std::isfinite(gas)) return 0;
        rho=std::min(rho,d);
        pressure=std::min(pressure,gas);
      }
  }
  out[0]=rho;
  out[1]=pressure;
  return 1;
}
