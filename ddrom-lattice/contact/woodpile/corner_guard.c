// Relative deformation Jacobian at each Q1 corner, via its three edges.
#include <stdint.h>
#include <math.h>

static inline double det_edges(const double *p,const double *a,const double *b,const double *c) {
    double u[3],v[3],w[3];
    for(int i=0;i<3;i++){
        u[i]=a[i]-p[i]; v[i]=b[i]-p[i]; w[i]=c[i]-p[i];
    }
    return u[0]*(v[1]*w[2]-v[2]*w[1])+u[1]*(v[2]*w[0]-v[0]*w[2])
         + u[2]*(v[0]*w[1]-v[1]*w[0]);
}

double corners(int n,const int32_t *cells,const double *y,const double *ref,double *out){
    double minimum=INFINITY;
    for(int i=0;i<n;i++) {
        const int32_t *c=cells+8*i;
        for(int a=0;a<8;a++){
            double d=det_edges(y+3*c[a],y+3*c[a^4],y+3*c[a^2],y+3*c[a^1]);
            int h=8*i+a;
            if(ref) d/=ref[h];
            out[h]=d;
            minimum=fmin(minimum,d);
        }
    }
    return minimum;
}
