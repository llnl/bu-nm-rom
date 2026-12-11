// F has four component planes per cell. Compute P, J and the cofactor multiplier.
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <algorithm>
extern "C" double material(int cells, int points, double lambda, double *F,
                            double *P, double *J, double *a) {
    double minimum=1e100;
    for (int c=0;c<cells;++c) {
        double *f=F+4*c*points;
        double *det=J+c*points;
        for(int i=0;i<points;i++){
            f[i]+=1;
            f[3*points+i]+=1;
            det[i]=f[i]*f[3*points+i]-f[points+i]*f[2*points+i];
        }
    }
    int n=cells*points;
    vDSP_minvD(J,1,&minimum,n);
    if (!(minimum>0)) return minimum;
    vvlog(a,J,&n);
    for (int c=0;c<cells;++c){
        const double *f=F+4*c*points;
        double *p=P+4*c*points;
        for(int i=0;i<points;i++){
            int k=c*points+i;
            double z=(lambda*a[k]-1.)/J[k];
            a[k]=z;
            p[i]=f[i]+z*f[3*points+i];
            p[points+i]=f[points+i]-z*f[2*points+i];
            p[2*points+i]=f[2*points+i]-z*f[points+i];
            p[3*points+i]=f[3*points+i]+z*f[i];
        }
    }
    return minimum;
}

// Apply grouped cell operators without making 900 copies of each dense block.
extern "C" void apply_local(int nc,int m,int n,const long long* group,const double* A,
                            const double* x,double* y){
    for(int i=0;i<nc;i++){
        const double *a=A+group[i]*m*n;
        const double *v=x+i*n;
        for(int j=0;j<m;j++){
            double s=0;
            for(int k=0;k<n;k++)s+=a[j*n+k]*v[k];
            y[i*m+j]=s;
        }
    }
}
