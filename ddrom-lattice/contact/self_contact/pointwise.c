// F and weighted stress use (point, component, strut) layout.
// The derivative is applied to each column of the sampled gradient map.
#include <math.h>
#include <stddef.h>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
void product(int m, int n, int k, const double *x, const double *y, double *z) {
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,x,k,y,n,0.,z,n);
}
#endif

double response(int points, int count, double *values, const double *weights,
                double mu, double lambda, double *minimum, double *inverse) {
    double energy=0.;
    *minimum=INFINITY;
    for (int q=0;q<points;q++) {
        for (int s=0;s<count;s++) {
            double *h=values+9*q*count+s;
            double F[9],B[9], norm=0.;
            for(int a=0;a<9;a++) {
                F[a]=h[a*count]+(a%4==0);
                norm+=F[a]*F[a];
            }
            for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
                int k=(i+1)%3,l=(i+2)%3,m=(j+1)%3,n=(j+2)%3;
                B[3*i+j]=F[3*k+m]*F[3*l+n]-F[3*k+n]*F[3*l+m];
            }
            double det=F[0]*B[0]+F[1]*B[1]+F[2]*B[2];
            if(!(det>0)) return INFINITY;
            *minimum=fmin(*minimum,det);
            double logJ=log(det), a=lambda*logJ-mu;
            energy+=weights[q]*(.5*mu*(norm-3)-mu*logJ+.5*lambda*logJ*logJ);
            for(int i=0;i<9;i++) {
                B[i]/=det;
                h[i*count]=weights[q]*(mu*F[i]+a*B[i]);
            }
            if(inverse) {
                double *out=inverse+(s*points+q)*10;
                for(int i=0;i<9;i++) out[i]=B[i];
                out[9]=a;
            }
        }
    }
    return energy;
}

void action(int points, int rank, const double *restrict D, const double *restrict inv,
            const double *restrict w, double mu, double lambda, double *restrict Y) {
    for(int q=0;q<points;q++) {
        const double *B=inv+10*q;
        const double *G=D+9*q*rank;
        double *out=Y+9*q*rank;
        // dP = mu*dF + lambda*(B:dF)*B - a*B*dF^T*B, B=F^{-T}.
        for(int r=0;r<rank;r++) {
            double M[9];
            for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
                const double *v=G+3*j*rank+r;
                M[3*i+j]=B[3*i]*v[0]+B[3*i+1]*v[rank]+B[3*i+2]*v[2*rank];
            }
            double trace=M[0]+M[4]+M[8];
            for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
                int k=3*i+j;
                double t=M[3*i]*B[j]+M[3*i+1]*B[3+j]+M[3*i+2]*B[6+j];
                out[k*rank+r]=w[q]*(mu*G[k*rank+r]+lambda*trace*B[k]-B[9]*t);
            }
        }
    }
}
