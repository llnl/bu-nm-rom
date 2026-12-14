// Each job owns one block of the upper triangular material graph.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <stdint.h>
#include <string.h>
void contract(int begin, int end, const int32_t *jobs, const int32_t *terms,
              const double *basis, const double *values, double *output, double *tmp) {
    for(int i=begin;i<end;i++) {
        const int32_t *j=jobs+8*i;
        const int lo=j[0],hi=j[1],n=j[2],a=j[3],b=j[4];
        const double *left=basis+j[5], *right=basis+j[6];
        memset(tmp,0,n*b*sizeof(double));
        for(int k=lo;k<hi;k++){
            const int32_t *ptr=terms+3*k;
            const double weight=values[ptr[0]], *x=right+ptr[2]*b;
            double *y=tmp+ptr[1]*b;
            for(int t=0;t<b;t++) y[t]+=weight*x[t];
        }
        cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,a,b,n,1.0,left,a,
                    tmp,b,0.0,output+j[7],b);
    }
}
