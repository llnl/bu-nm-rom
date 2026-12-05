// Instantiate the same reference flux kernel with patch screening enabled.
#include "sample.cpp"

// Only active patches can change after initialization. A one-patch guard
// covers the stencil during a step. Keep the union to avoid stale buffers.
extern "C" int expand_mask(int n,const double* q,int* mask,int* core,
                           double ux,double uy,double cutoff) {
    int b=n/8, N=n*n;
    double bg[]={1.,ux,uy};
    ROWS(([&](int x) {
        for(int y=0;y<b;y++) {
            int j=x*b+y;
            if(core[j] || mask[j]==0) continue;
            double norm2=0;
            for(int a=0;a<3;a++) for(int r=0;r<8;r++) for(int c=0;c<8;c++) {
                double v=q[a*N+(8*x+r)*n+8*y+c]-bg[a];
                norm2+=v*v;
            }
            core[j]=norm2>=cutoff*cutoff;
        }
    }));
    ROWS(([&](int x) {
        for(int y=0;y<b;y++) {
            int j=x*b+y;
            if(mask[j]==1) continue;
            mask[j]=0;
            for(int i=-1;i<=1;i++) for(int k=-1;k<=1;k++)
                mask[j]|=core[((x+i+b)%b)*b+(y+k+b)%b];
        }
    }));
    return std::count(mask,mask+b*b,1);
}

extern "C" int active_step(int n,const double* q,double* work,double* out,
                          double ux,double uy,double gamma,double scale,
                          const double* base,double alpha,const int* mask,
                          double tol) {
    int ids[64];
    for(int i=0;i<64;i++) ids[i]=i;
    #define ACTIVE(N) if(n==N) return compute<N,true>(64,ids,nullptr,q,work,out,ux,uy, \
        gamma,scale,tol,base,alpha,nullptr,nullptr,nullptr,mask)
    ACTIVE(256);
    ACTIVE(512);
    ACTIVE(1024);
    ACTIVE(2048);
    #undef ACTIVE
    return -1;
}
