// Fully integrated compressible neo-Hookean hexes in the reference configuration.
// u and force use cell-local nodal numbering. Optional du requests a tangent action.
#include <math.h>
#include <stdint.h>

double evaluate(int cells, int nd, int ne, const int32_t *conn, const double *grad,
                double weight, double mu, double lambda, const double *u,
                const double *du, double *force, double *minimum) {
    double energy = 0., jmin = INFINITY;
    for (int c=0; c<cells; ++c) {
        for (int e=0; e<ne; ++e) {
            const int32_t *nodes = conn + e*8;
            for (int q=0; q<8; ++q) {
                const double *g = grad + 24*q;
                double F[3][3]={{1,0,0},{0,1,0},{0,0,1}}, D[3][3]={{0}};
                for (int a=0;a<8;++a) {
                    int k=c*nd+3*nodes[a];
                    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                        F[i][j]+=u[k+i]*g[3*a+j];
                        if (du) D[i][j]+=du[k+i]*g[3*a+j];
                    }
                }
                double B[3][3], I1=0.;
                for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                    int a=(i+1)%3,b=(i+2)%3,k=(j+1)%3,l=(j+2)%3;
                    B[i][j]=F[a][k]*F[b][l]-F[a][l]*F[b][k];
                    I1+=F[i][j]*F[i][j];
                }
                double J=F[0][0]*B[0][0]+F[0][1]*B[0][1]+F[0][2]*B[0][2];
                if (!(J>0.)) { *minimum=J; return INFINITY; }
                jmin=fmin(jmin,J);
                double L=log(J), alpha=lambda*L-mu, tr=0.;
                energy+=weight*(0.5*mu*(I1-3.)-mu*L+0.5*lambda*L*L);
                for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                    B[i][j]/=J;
                    tr+=B[i][j]*D[i][j];
                }
                double P[3][3];
                for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                    if (!du) P[i][j]=mu*F[i][j]+alpha*B[i][j];
                    else {
                        double w=0.;
                        for (int k=0;k<3;++k) for (int l=0;l<3;++l)
                            w+=B[i][k]*D[l][k]*B[l][j];
                        P[i][j]=mu*D[i][j]+lambda*tr*B[i][j]-alpha*w;
                    }
                }
                for (int a=0;a<8;++a) for (int i=0;i<3;++i)
                    force[c*nd+3*nodes[a]+i]+=weight*(P[i][0]*g[3*a]+P[i][1]*g[3*a+1]+P[i][2]*g[3*a+2]);
            }
        }
    }
    *minimum=jmin;
    return energy;
}
