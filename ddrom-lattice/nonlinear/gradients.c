// H and the weighted correction stress share storage. Consecutive cells
// for the same point/component are contiguous for vectorization.
#include <math.h>
#include <stddef.h>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
void multiply(int m, int n, int k, const double *a, const double *b, double *c) {
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,a,k,b,n,0.,c,n);
}
#endif

double stress(int nc, int ns, double *data, const double *weights, double mu,
              double lambda, double *minimum) {
    double energy=0., jmin=INFINITY;
    for (int s=0;s<ns;++s) {
        double *base=data+(size_t)s*9*nc;
        const double w=weights[s];
        for (int k=0;k<nc;++k) {
            double *x=base+k;
            const double a=x[0]+1,b=x[nc],c=x[2*nc],d=x[3*nc],e=x[4*nc]+1,
                         f=x[5*nc],g=x[6*nc],h=x[7*nc],i=x[8*nc]+1;
            const double A=e*i-f*h,B=f*g-d*i,C=d*h-e*g;
            const double det=a*A+b*B+c*C;
            if (!(det>0.)) { *minimum=det; return INFINITY; }
            if(det<jmin) jmin=det;
            const double tr=x[0]+x[4*nc]+x[8*nc];
            const double hh=x[0]*x[0]+x[4*nc]*x[4*nc]+x[8*nc]*x[8*nc]+2*(b*d+c*g+f*h);
            const double L=log(det), alpha=w*(lambda*L-mu)/det;
            const double beta=w*(mu-lambda*tr), wm=w*mu;
            energy+=w*(mu*(tr-L-.5*hh)+.5*lambda*(L*L-tr*tr));
            x[0]=alpha*A+beta-wm*x[0];
            x[nc]=alpha*B-wm*d;
            x[2*nc]=alpha*C-wm*g;
            x[3*nc]=alpha*(c*h-b*i)-wm*b;
            x[4*nc]=alpha*(a*i-c*g)+beta-wm*x[4*nc];
            x[5*nc]=alpha*(b*g-a*h)-wm*h;
            x[6*nc]=alpha*(b*f-c*e)-wm*c;
            x[7*nc]=alpha*(c*d-a*f)-wm*f;
            x[8*nc]=alpha*(a*e-b*d)+beta-wm*x[8*nc];
        }
    }
    *minimum=jmin;
    return energy;
}
