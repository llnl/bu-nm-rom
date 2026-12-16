// Group cells by equal quadrature support. Each tile projects only its active rows.
#include "../vector_math.hpp"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <cblas.h>
#endif
#include <vector>
#include <atomic>
#include <algorithm>
#include <cmath>
extern "C" int sampled(int tiles,int n,int t,double lam,const int *tile,const int *perm,
 const int *ids,const double *L,const double *wt,const double *q,const double *p,
 const double *H,const double *g,double *F,double *J,double *a,double *f){
    std::atomic<int> bad{0};auto err=&bad;
    auto process_tile = [&](size_t z){
        const int *r=tile+4*z;
        int start=r[0],c=r[1],off=r[2],k=r[3],u=c*k;
        const double *op=L+size_t(off)*4*n;
        std::vector<double> Q(c*n),D(4*u),det(u),logj(u),R(c*n);
        for(int i=0;i<c;i++)std::copy_n(q+perm[start+i]*n,n,Q.data()+i*n);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,c,4*k,n,1.,Q.data(),n,op,n,0.,D.data(),4*k);
        for(int i=0;i<c;i++){
            double *v=D.data()+i*4*k;
            for(int j=0;j<k;j++){
                v[j]+=1.;v[3*k+j]+=1.;
                det[i*k+j]=v[j]*v[3*k+j]-v[k+j]*v[2*k+j];
            }
        }
        double minimum=vector_min(det.data(),u);
        if(!(minimum>0)){err->store(1);return;}
        vector_log(logj.data(),det.data(),u);
        for(int i=0;i<c;i++){
            int row=perm[start+i];
            double *v=D.data()+i*4*k;
            double *d=F+row*4*t;
            for(int j=0;j<k;j++){
                int s=ids[off+j],b=row*t+s;
                double x=v[j],y=v[k+j],z0=v[2*k+j],w=v[3*k+j];
                double h=(lam*logj[i*k+j]-1.)/det[i*k+j];
                double scale=wt[b];
                if(d){d[s]=x;d[t+s]=y;d[2*t+s]=z0;d[3*t+s]=w;}
                J[b]=det[i*k+j];a[b]=h;
                v[j]=scale*(x+h*w);v[k+j]=scale*(y-h*z0);
                v[2*k+j]=scale*(z0-h*y);v[3*k+j]=scale*(w+h*x);
            }
        }
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,c,n,n,1.,Q.data(),n,H,n,0.,R.data(),n);
        for(int i=0;i<c;i++)for(int j=0;j<n;j++)R[i*n+j]=-p[perm[start+i]]*(g[j]+R[i*n+j]);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,c,n,4*k,1.,D.data(),4*k,op,n,1.,R.data(),n);
        for(int i=0;i<c;i++)std::copy_n(R.data()+i*n,n,f+perm[start+i]*n);
    };
#ifdef __APPLE__
    dispatch_apply(tiles, DISPATCH_APPLY_AUTO, ^(size_t z){ process_tile(z); });
#else
    for (int z=0; z<tiles; ++z) process_tile(z);
#endif
    return bad.load();
}
