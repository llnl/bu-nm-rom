// A complete adaptive Newton solve. Caller owns the scratch buffers and can
// retry with the portable implementation on unsupported or singular states.
#if defined(__APPLE__) || defined(USE_OPENBLAS)
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#include <lapacke.h>
#endif
namespace {
constexpr int cap=900;
constexpr int work_size=nd*(width+3*cap+2)+cap*(cap+1)+3*(segments+1)+4*segments;
}

// Same predictor, mirror convention and stopping criterion as symmetric.advance.
// The caller passes a private copy of q so a failed attempt is reversible.
extern "C" int newton(double* q,int* state,double* scalars,double* x,int* pairs,
                      double* f,const double* A,const double* basis,const double* B,
                      const double* weights,const int* ids,double* work,int length,
                      double force,int step,double radius,double stiff) {
    int low=state[0],rank=state[1];
    if(length<work_size || low<0 || low>=patches || (rank!=6 && rank!=12)
       || step<1 || cells%step || !(radius>0 && radius<1)) return -1;
    double *band=work,*z=band+width*nd,*G=z+nd,*U=G+cap*nd;
    double *rhs=U+cap*nd,*P=rhs+(cap+1)*nd,*y=P+cap*(cap+1);
    double* trig=y+3*(segments+1);
    for(int it=0;it<40;++it) {
        // Reconstruct only the independent half. Adjacent patches overlap
        // by three endpoint angles. Pack those rows before the BLAS call.
        for(int p=0;p<patches;++p) std::copy_n(q+p*stride,width,G+p*width);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,patches,3*cells,width,
                    1.,G,width,A,width,0.,y,3*cells);
        std::copy_n(q+nd-3,3,y+3*segments);
        for(int k=0;k<=segments;++k)
            if(!(std::abs(y[3*k+1])<=1.565) || !std::isfinite(y[3*k])) return -2;
        int count=trace_rod(y,x,step,radius,pairs,trig);
        if(count<0) return -12;
        if(count==0) return -3;
        low=std::min(low,std::max(0,pairs[0]/cells-1));
        std::fill_n(band,nd*width,0.);
        std::fill_n(z,nd,0.);
        int offset=0;
        int rows=build_contact(1,q,y,x,pairs,count,step,radius,stiff,force,
                basis,B,weights,ids,z,band,f,G,U,cap,&offset,rank==6?low:0,low,trig);
        if(rows<1 || rows>cap) return -4;
        double torque=z[nd-1],err=0;
        for(int i : {0,1,2,nd-2,nd-1}) z[i]=0;
        for(int i=0;i<nd;++i) {
            if(!std::isfinite(z[i])) return -5;
            err=std::max(err,std::abs(z[i]));
            z[i]=-z[i];
        }
        if(err<3e-10) {
            state[0]=low; state[2]=it; state[3]=count;
            scalars[0]=torque; scalars[1]=err;
            return 0;
        }
        const int cut=low*stride,nr=rows+1;
        if(prefix(band,z,low,rank,0)) return -6;
        for(int i=cut;i<nd;++i) rhs[i*nr]=z[i];
        for(int j=0;j<rows;++j)
            for(int i=cut;i<nd;++i) rhs[i*nr+j+1]=G[j*nd+i];
        if(suffix_solve(band,rhs,nr,low)) return -7;
        // Store (U Z)^T in row-major order. LAPACK sees the contact matrix
        // in column-major order, immediately after its right-hand side.
        cblas_dgemm(CblasRowMajor,CblasTrans,CblasTrans,nr,rows,nd-offset,
                    1.,rhs+offset*nr,nr,U+offset,nd,0.,P,rows);
        for(int j=0;j<rows;++j) P[rows+j*(rows+1)]+=1.;
#ifdef __APPLE__
        __LAPACK_int n=rows,one=1,info=0,piv[cap];
        dgesv_(&n,&one,P+rows,&n,piv,P,&n,&info);
#else
        lapack_int piv[cap];
        int info=LAPACKE_dgesv(LAPACK_COL_MAJOR,rows,1,P+rows,rows,piv,P,rows);
#endif
        if(info!=0) return -8;
        for(int i=cut;i<nd;++i) z[i]=rhs[i*nr];
        cblas_dgemv(CblasRowMajor,CblasNoTrans,nd-cut,rows,-1.,rhs+cut*nr+1,nr,
                    P,1,1.,z+cut,1);
        if(low && prefix(band,z,low,rank,1)) return -9;
        for(int i=0;i<nd;++i) {
            if(!(std::abs(z[i])<=1.)) return -10;
            q[i]+=z[i];
        }
    }
    return -11;
}
#endif
