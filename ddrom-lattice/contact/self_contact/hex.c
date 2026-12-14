// Compressible neo-Hookean Q1 bricks. Units are N and mm.
#include <math.h>
#include <stdint.h>
#include <string.h>
double integrate(int ne, const int32_t *conn, const double *grad, const double *wt,
                 const double *u, double mu, double lam, double *f, double *K,
                 double *energy, double *minJ) {
    double W=0;
    *minJ=INFINITY;
    for(int e=0;e<ne;e++) {
        const int32_t *nodes=conn+8*e;
        double We=0;
        for(int q=0;q<8;q++) {
            const double *G=grad+24*(8*e+q);
            double w=wt[8*e+q], F[9]={1,0,0,0,1,0,0,0,1}, B[9], I=0;
            if (w == 0.) continue;
            for(int a=0;a<8;a++) for(int i=0;i<3;i++) for(int j=0;j<3;j++)
                F[3*i+j]+=u[3*nodes[a]+i]*G[3*a+j];
            for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
                int k=(i+1)%3,l=(i+2)%3,m=(j+1)%3,n=(j+2)%3;
                B[3*i+j]=F[3*k+m]*F[3*l+n]-F[3*k+n]*F[3*l+m];
                I+=F[3*i+j]*F[3*i+j];
            }
            double J=F[0]*B[0]+F[1]*B[1]+F[2]*B[2];
            if(!(J>0)) return INFINITY;
            *minJ=fmin(J,*minJ);
            double L=log(J), alpha=lam*L-mu, V[24];
            We+=w*(0.5*mu*(I-3)-mu*L+0.5*lam*L*L);
            if (!f && !K) continue;  // Energy-only line search.
            for(int a=0;a<8;a++) for(int i=0;i<3;i++) {
                double v=0,h=0;
                for(int j=0;j<3;j++) {
                    v+=B[3*i+j]*G[3*a+j];
                    h+=F[3*i+j]*G[3*a+j];
                }
                V[3*a+i]=v/J;
                f[3*nodes[a]+i]+=w*(mu*h+alpha*V[3*a+i]);
            }
            if(!K) continue;
            for(int a=0;a<8;a++) for(int b=0;b<8;b++) {
                double t=0;
                for(int j=0;j<3;j++) t+=G[3*a+j]*G[3*b+j];
                for(int i=0;i<3;i++) for(int j=0;j<3;j++)
                    K[576*e+(3*a+i)*24+3*b+j]+=w*((i==j?mu*t:0)
                        +lam*V[3*a+i]*V[3*b+j]-alpha*V[3*a+j]*V[3*b+i]);
            }
        }
        energy[e]=We; W+=We;
    }
    return W;
}
