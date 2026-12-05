#include <Accelerate/Accelerate.h>
#include <new>
struct LeafFactor { int n,block; SparseOpaqueFactorization_Double factor; };
extern "C" LeafFactor* create_ordered(int method,int n, long *ptr, int *row, double *values) {
    SparseAttributes_t attr{};
    attr.kind=SparseSymmetric;
    attr.triangle=SparseLowerTriangle;
    int block=method>=10 ? 2 : 1;
    if(n%block)return nullptr;
    method%=10;
    SparseMatrix_Double A={{n/block,n/block,ptr,row,attr,(uint8_t)block},values};
    auto h=new(std::nothrow) LeafFactor;
    if(!h)return nullptr;
    h->n=n;h->block=block;
    SparseSymbolicFactorOptions sym={SparseDefaultControl,SparseOrderDefault,nullptr,nullptr,malloc,free,nullptr};
    if(method==1)sym.orderMethod=SparseOrderUser;
    if(method==2)sym.orderMethod=SparseOrderAMD;
    if(method==3)sym.orderMethod=SparseOrderMetis;
    SparseNumericFactorOptions num={SparseDefaultControl,SparseScalingDefault,nullptr,0.01,1.e-4*__DBL_EPSILON__};
    h->factor=SparseFactor(SparseFactorizationCholesky,A,sym,num);
    if(h->factor.status!=SparseStatusOK){
        SparseCleanup(h->factor);delete h;return nullptr;
    }
    return h;
}
extern "C" LeafFactor* create(int n,long *ptr,int *row,double *values){
    return create_ordered(0,n,ptr,row,values);
}
extern "C" void solve(LeafFactor *h,double *x){
    DenseVector_Double xb={h->n,x};
    SparseSolve(h->factor,xb);
}
extern "C" void release(LeafFactor *h){ SparseCleanup(h->factor);delete h; }
extern "C" int refresh(LeafFactor *h,long *ptr,int*row,double *values){
    SparseAttributes_t attr{};
    attr.kind=SparseSymmetric;attr.triangle=SparseLowerTriangle;
    int n=h->n/h->block;
    SparseMatrix_Double A={{n,n,ptr,row,attr,(uint8_t)h->block},values};
    SparseRefactor(A,&h->factor);
    return h->factor.status;
}
#include <dispatch/dispatch.h>
#include <vector>
#include <atomic>
#include <cmath>
// Each worker builds a tile of element tangents, condenses private modes,
// and stores only the Schur complement and the operators for back substitution.
extern "C" int leaf_condense(int varying,int nc,int n,int b,int t,double *D,double *h,double *a,
    double*G,double*K0,double*Kd,double*p,double*H,double*S,double*ET,double*back){
    int r=n-b;
    if(nc<1 || t<1 || r<1 || b<1 || n>512 || t>2048) return -1;
    std::atomic<int> bad{0}; auto error=&bad;
    const int tile=32;
    dispatch_apply((nc+tile-1)/tile,DISPATCH_APPLY_AUTO,^(size_t block){
        int start=block*tile,len=std::min(tile,nc-start);
        std::vector<double> matrices(len*n*n),v(t*n),tmp(r*r),rhs(r*n);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,len,n*n,t,1.,a+start*t,t,Kd,n*n,0.,matrices.data(),n*n);
        for(int c=start;c<start+len;c++){
            double *K=matrices.data()+(c-start)*n*n;
            for(int j=0;j<n*n;j++) K[j]+=K0[(varying ? size_t(c)*n*n : 0)+j]-p[c]*H[j];
            int active=0;
            for(int j=0;j<t;j++){
                if(varying==2 && h[c*t+j]==0.)continue;
                const double *d=D+4*(c*t+j),*g=G+4*n*j;
                double scale=std::sqrt(h[c*t+j]);
                for(int i=0;i<n;i++)v[active*n+i]=scale*(d[0]*g[i]+d[1]*g[n+i]+d[2]*g[2*n+i]+d[3]*g[3*n+i]);
                ++active;
            }
            cblas_dsyrk(CblasRowMajor,CblasLower,CblasTrans,n,active,1.,v.data(),n,1.,K,n);
            // Row-major lower triangle is column-major upper for LAPACK.
            char upper='U'; int info=0,dim=r,ld=n,cols=n;
            dpotrf_(&upper,&dim,K+b*n+b,&ld,&info);
            if(info){error->store(1);continue;}
            for(int j=0;j<n;j++) for(int i=0;i<r;i++)
                rhs[j*r+i]=j<r ? double(i==j) : -K[(i+b)*n+(j-r)];
            dpotrs_(&upper,&dim,&cols,K+b*n+b,&ld,rhs.data(),&dim,&info);
            if(info){error->store(1);continue;}
            for(int j=0;j<n;j++)for(int i=0;i<r;i++)back[(c*r+i)*n+j]=rhs[j*r+i];
            for(int j=0;j<b*r;j++)ET[c*b*r+j]=-rhs[r*r+j];
            double *s=S+c*b*b;
            for(int i=0;i<b;i++)for(int j=0;j<b;j++)s[i*b+j]=K[std::max(i,j)*n+std::min(i,j)];
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasTrans,b,b,r,1.,K+b*n,n,rhs.data()+r*r,r,1.,s,b);
        }
    });
    return bad.load();
}
// Evaluate cells in tiles to keep the deformation gradients and stresses hot.
extern "C" int forces(int c,int t,int n,double lam,const double*q,const double*L,
    const double*W,const double*p,const double*H,const double*g,double*F,double*J,double*a,double*f,const double*weights){
    std::atomic<int> bad{0};auto err=&bad;
    const int step=64;
    dispatch_apply((c+step-1)/step,DISPATCH_APPLY_AUTO,^(size_t k){
        int i=k*step, nc=std::min(c-i,step), nt=nc*t;
        double* d=F+i*4*t,*det=J+i*t,*alpha=a+i*t,*force=f+i*n;
        std::vector<double> P(nt*4);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nc,t*4,n,1.,q+i*n,n,L,n,0.,d,t*4);
        std::vector<double> active;
        if(weights) active.reserve(nt);
        for(int l=0;l<nc;l++){
            double *v=d+l*4*t;
            for(int j=0;j<t;j++){
                if(weights && !weights[(i+l)*t+j]){det[l*t+j]=1.;continue;}
                v[j]+=1.;v[j+3*t]+=1.;
                det[l*t+j]=v[j]*v[3*t+j]-v[t+j]*v[2*t+j];
                if(weights) active.push_back(det[l*t+j]);
            }
        }
        double minimum;
        vDSP_minvD(det,1,&minimum,nt);
        if(!(minimum>0)){err->store(1);return;}
        int count=weights ? int(active.size()) : nt;
        std::vector<double> logs(weights ? count : 0);
        if(count) vvlog(weights ? logs.data() : alpha,weights ? active.data() : det,&count);
        int index=0;
        for(int l=0;l<nc;l++){
            double *v=d+l*4*t,*y=P.data()+l*4*t;
            for(int j=0;j<t;j++){
                double w=weights ? weights[(i+l)*t+j] : 1.;
                if(!w){alpha[l*t+j]=0.;continue;}
                double h=(lam*(weights ? logs[index++] : alpha[l*t+j])-1.)/det[l*t+j];
                alpha[l*t+j]=h;
                y[j]=v[j]+h*v[3*t+j];y[t+j]=v[t+j]-h*v[2*t+j];
                y[2*t+j]=v[2*t+j]-h*v[t+j];y[3*t+j]=v[3*t+j]+h*v[j];
                if(weights)for(int k=0;k<4;k++) y[k*t+j]*=w;
            }
        }
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,nc,n,n,1.,q+i*n,n,H,n,0.,force,n);
        for(int l=0;l<nc;l++)for(int j=0;j<n;j++)force[l*n+j]=-p[i+l]*(g[j]+force[l*n+j]);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,nc,n,4*t,1.,P.data(),4*t,W,n,1.,force,n);
    });
    return bad.load();
}

extern "C" int leaf_api_version(){return 2;}
