// Integrate W(F) - W_linear(grad u) and its exact first variation.
// Arrays of nodes, gradients and weights are packed in sample order.
#include <math.h>
#include <stdint.h>
double correction(int cells, int nd, int ns, const int32_t *conn, const double *grad,
                  const double *weights, double mu, double lambda,
                  const double *u, double *force, double *minimum) {
    double energy = 0., jmin = INFINITY;
    for (int c=0; c<cells; ++c, u+=nd, force+=nd) {
        for (int q=0;q<ns;++q) {
            const int32_t *nodes=conn+8*q;
            const double *g=grad+24*q;
            double H[3][3]={{0}}, F[3][3], B[3][3];
            for (int a=0;a<8;++a)
                for (int i=0;i<3;++i)
                    for (int j=0;j<3;++j)
                        H[i][j]+=u[3*nodes[a]+i]*g[3*a+j];
            double tr=H[0][0]+H[1][1]+H[2][2], hh=0.;
            for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                F[i][j]=H[i][j]+(i==j);
                hh+=H[i][j]*H[j][i];
            }
            for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                int a=(i+1)%3,b=(i+2)%3,k=(j+1)%3,l=(j+2)%3;
                B[i][j]=F[a][k]*F[b][l]-F[a][l]*F[b][k];
            }
            double J=F[0][0]*B[0][0]+F[0][1]*B[0][1]+F[0][2]*B[0][2];
            if (!(J>0.)) { *minimum=J; return INFINITY; }
            jmin=fmin(jmin,J);
            double L=log(J), alpha=(lambda*L-mu)/J, w=weights[q];
            energy+=w*(mu*(tr-L-0.5*hh)+0.5*lambda*(L*L-tr*tr));
            for (int i=0;i<3;++i) for (int j=0;j<3;++j)
                B[i][j]=w*(alpha*B[i][j]+(i==j)*(mu-lambda*tr)-mu*H[j][i]);
            for (int a=0;a<8;++a) for (int i=0;i<3;++i)
                force[3*nodes[a]+i]+=B[i][0]*g[3*a]+B[i][1]*g[3*a+1]+B[i][2]*g[3*a+2];
        }
    }
    *minimum=jmin;
    return energy;
}
