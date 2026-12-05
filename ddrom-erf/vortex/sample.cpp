// Optional parallelism for the periodic staggered-grid kernel. All fields use x-major storage.
#include <cmath>
#include "../parallel.hpp"

#ifdef PARALLEL
#define ROWS(fn) parallel_for(n/8,[&](int row){ fn(row); })
#else
#define ROWS(fn) for(int row=0;row<n/8;row++) fn(row)
#endif
#include <algorithm>
template<int n, bool screened=false> int compute(int regular_k, const int* regular_ids, const double* regular_W,
    const double* q, double* work, double* delta, double ux, double uy,
    double gamma, double scale, double regular_tol, const double* base=nullptr, double alpha=1.,
    const int* sharp_mask=nullptr, const int* sharp_ids=nullptr,const double* sharp_W=nullptr,
    const int* mask=nullptr) {
    const int N=n*n;
    const double wind[]={ux,uy};
    auto shift=[=](int i,int axis,int t) {
        int j=axis==0?i/n:i%n;
        return i+(t+(j+t<0?n:(j+t>=n?-n:0)))*(axis==0?n:1);
    };
    // A growing mask leaves untouched cells at their initial values in all
    // stage buffers. Inactive velocity work entries stay zero.
    constexpr int b=n/8;
    auto enabled=[&](int x,int y) {
        return !screened || mask[((x+b)%b)*b+(y+b)%b];
    };
    // Linearized face velocities. Keep all linear acoustic terms exact.
    auto linear=[&](int row) {
    if constexpr(!screened) {
        for(int a=0;a<2;a++) for(int i=row*8*n;i<(row+1)*8*n;i++)
            work[a*N+i]=q[(a+1)*N+i]-wind[a]*.5*(q[i]+q[shift(i,a,-1)]);
    } else for(int a=0;a<2;a++) for(int col=0;col<b;col++) {
        if(!enabled(row,col)) continue;
        for(int r=0;r<8;r++) for(int c=0;c<8;c++) {
            int i=(8*row+r)*n+8*col+c;
            work[a*N+i]=q[(a+1)*N+i]-wind[a]*.5*(q[i]+q[shift(i,a,-1)]);
        }
    }
    };
    ROWS(linear);
    int counts[n/8]={};
    auto fluxes=[&](int row) {
    const int x=8*row;
    int active=0;
    for(int y=0;y<n;y+=8) {
        if(!enabled(row,y/8)) continue;
        const bool sharp=sharp_mask && sharp_mask[row*(n/8)+y/8];
        const int k=sharp?60:regular_k;
        const int* ids=sharp?sharp_ids:regular_ids;
        const double* W=sharp?sharp_W:regular_W;
        const double tol=sharp?.0001:regular_tol;
        double residual[4][64]={};
        // An optional small-amplitude cutoff only affects quadratic corrections.
        double amplitude=0;
        if(tol>0) for(int s=0;s<64;s++) {
            int i=(x+s/8)*n+y+s%8;
            amplitude=std::max({amplitude,std::abs(q[i]-1),std::abs(work[i]),std::abs(work[N+i])});
        }
        if(tol==0 || amplitude>=tol) {
            ++active;
            double missing[4][64]={};
            for(int t=0;t<k;t++) {
                int s=ids[t],i=(x+s/8)*n+y+s%8;
                for(int a=0;a<2;a++) {
                    int l=shift(i,a,-1);
                    double p=(std::pow(q[l],gamma)-1)/gamma-(q[l]-1);
                    auto u=[&](int j){return 2*work[a*N+j]/(q[j]+q[shift(j,a,-1)]);};
                    for(int b=0;b<2;b++) {
                        const double* m=q+(b+1)*N;
                        const double* v=work+a*N;
                        double mass=.5*(m[i]+m[l]);
                        int j=shift(i,b,-1),h=shift(i,b,-2);
                        double adv=mass>=0?(5*u(j)+2*u(i)-u(h)):(5*u(i)+2*u(j)-u(shift(i,b,1)));
                        double f=(mass*adv-wind[b]*(5*v[j]+2*v[i]-v[h]))/6+(a==b?p:0);
                        double* r=residual[2*a+b];
                        r[s]=f;
                        // The interpolation matrix is identity on sampled rows.
                        double* out=missing[2*a+b];
                        for(int z=0;z<64-k;z++) out[z]+=f*W[t*(64-k)+z];
                    }
                }
            }
            for(int c=0;c<4;c++) for(int j=k;j<64;j++)
                residual[c][ids[j]]=missing[c][j-k];
        }
        for(int a=0;a<2;a++) for(int b=0;b<2;b++) {
            const double* m=q+(b+1)*N;
            const double* v=work+a*N;
            double* face=work+(2+2*a+b)*N;
            for(int s=0;s<64;s++) {
                int i=(x+s/8)*n+y+s%8,l=shift(i,a,-1);
                face[i]=wind[a]*(.5*(m[i]+m[l])-wind[b])
                    +wind[b]*(5*v[shift(i,b,-1)]+2*v[i]-v[shift(i,b,-2)])/6
                    +(a==b?q[l]-1:0)+residual[2*a+b][s];
            }
        }
    }
    counts[row]=active;
    };
    ROWS(fluxes);
    auto divergence=[&](int row) {
    // One face value enters both adjacent cells, including across patch seams.
    for(int a=0;a<3;a++) {
        const double* f=a==0?q+N:work+2*a*N;
        if constexpr(screened) {
            for(int col=0;col<b;col++) {
                if(!enabled(row,col)) continue;
                // On the moving outer boundary use the uniform wind flux.
                // The perturbation flux then vanishes on both sides.
                bool left=enabled(row-1,col), right=enabled(row+1,col);
                bool down=enabled(row,col-1), up=enabled(row,col+1);
                double fx=a==0?ux:0., fy=a==0?uy:0.;
                for(int r=0;r<8;r++) for(int c=0;c<8;c++) {
                    int i=(8*row+r)*n+8*col+c, j=a*N+i;
                    double dx=(r==7 && !right?fx:f[shift(i,0,1)])-(r==0 && !left?fx:f[i]);
                    double dy=(c==7 && !up?fy:f[N+shift(i,1,1)])-(c==0 && !down?fy:f[N+i]);
                    delta[j]=base[j]+alpha*(scale*(dx+dy));
                }
            }
        } else for(int i=row*8*n;i<(row+1)*8*n;i++) {
            double inc=scale*((f[shift(i,0,1)]-f[i])+(f[N+shift(i,1,1)]-f[N+i]));
            delta[a*N+i]=base ? base[a*N+i]+alpha*inc : inc;
        }
    }
    };
    ROWS(divergence);
    int active=0;
    for(int v:counts) active+=v;
    return active;
}

extern "C" int evaluate(int n, int k, const int* ids, const double* W,
    const double* q, double* work, double* delta, double ux, double uy,
    double gamma, double scale, double tol) {
    if(n==256) return compute<256>(k,ids,W,q,work,delta,ux,uy,gamma,scale,tol);
    if(n==48) return compute<48>(k,ids,W,q,work,delta,ux,uy,gamma,scale,tol);
    if(n==512) return compute<512>(k,ids,W,q,work,delta,ux,uy,gamma,scale,tol);
    if(n==1024) return compute<1024>(k,ids,W,q,work,delta,ux,uy,gamma,scale,tol);
    if(n==2048) return compute<2048>(k,ids,W,q,work,delta,ux,uy,gamma,scale,tol);
    return -1;
}

// Fused RK reference. Same exact 64-site flux path and preallocated stage buffers.
extern "C" void full_step(int n,const double* q,double* work,double* out,
                          double ux,double uy,double gamma,double scale,
                          const double* base,double alpha) {
    int ids[64];
    for(int i=0;i<64;i++) ids[i]=i;
    #define STEP(N) if(n==N) compute<N>(64,ids,nullptr,q,work,out,ux,uy,gamma,scale,0.,base,alpha)
    STEP(48);
    STEP(256);
    STEP(512);
    STEP(1024);
    STEP(2048);
    #undef STEP
}

// Single shared divergence for an interface between unlike trial spaces.
extern "C" void mixed(int n,const int* mask,const int* ids,const double* W,
                       const int* sharp_ids,const double* sharp_W,const double* q,
                       double* work,double* delta,double ux,double uy,double gamma,double scale) {
    #define MIX(N) if(n==N) compute<N>(28,ids,W,q,work,delta,ux,uy,gamma,scale,.012,nullptr,1.,mask,sharp_ids,sharp_W)
    MIX(48);
    MIX(256);
    #undef MIX
}
