// Adaptive 8x8 patches. K is the number of QDEIM sites at compile time.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstring>
constexpr int K=NUM_SAMPLES;
#ifdef BLOCKED
// Each job owns disjoint rows. Keep packed products in a small cache working set.
template<class F> static inline void chunks(int n,int width,const F& fn) {
    if(n<=width) { fn(0,n); return; }
    dispatch_apply((n+width-1)/width,DISPATCH_APPLY_AUTO,^(size_t j) {
        int start=int(j)*width;
        fn(start,std::min(n,start+width));
    });
}
#endif

static void product(int m,int k,int n,const double* A,const double* B,double* C,
                    double beta=0,int stride=0) {
    if(m) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,A,k,B,n,
                      beta,C,stride?stride:n);
}

extern "C" int stage(int b,const double* z,const double* decoder,const double* blocks,
                     const double* lift,const double* edges,double* scratch,double* out,
                     const int* ids,double ux,double uy,double gamma,double tol,
                     const double* base,double alpha,const int* ranks,const int* neighbors,
                     const double* means,int* metadata) {
    const int p=b*b;
    auto patch=[=](int x,int y){return ((x+b)%b)*b+(y+b)%b;};
    // Group rows by destination rank. Only the high-rank destinations
    // require dense products. Quiet rows update their three means directly.
    auto apply_linear=[&]() {
        double* packed=scratch+(256+4*K+96)*p;
        double* tmp=packed+64*p;
        int nh=0;
        int* high=metadata+4*p;
        for(int i=0;i<p;i++) if(ranks[i]==64) high[nh++]=i;
        auto quiet=[&](int start,int end) {
            for(int i=start;i<end;i++) if(ranks[i]==3) {
                double sum[3]={};
                for(int h=0;h<9;h++) {
                    const int src=neighbors[h*p+i];
                    const double* v=z+64*src;
                    const double* a=means+192*h;
                    for(int j=0;j<ranks[src];j++)
                        for(int c=0;c<3;c++) sum[c]+=v[j]*a[j*3+c];
                }
                for(int c=0;c<3;c++) out[i*64+c]=base[i*64+c]+alpha*sum[c];
                std::fill(out+i*64+3,out+(i+1)*64,0.);
            }
        };
        if(p>=4096) dispatch_apply(p/128,DISPATCH_APPLY_AUTO,^(size_t t){quiet(128*t,128*t+128);});
        else quiet(0,p);
#ifdef BLOCKED
        chunks(nh,192,[&](int start,int end) {
            for(int h=0;h<9;h++) {
                if(h==0) continue; // zero block, checked by the assembler
                for(int j=start;j<end;j++)
                    std::memcpy(packed+64*j,z+64*neighbors[h*p+high[j]],512);
                product(end-start,64,64,packed+64*start,blocks+4096*h,tmp+64*start,h==1?0.:1.);
            }
            for(int j=start;j<end;j++) {
                int i=high[j];
                for(int c=0;c<64;c++) out[i*64+c]=base[i*64+c]+alpha*tmp[j*64+c];
            }
        });
#else
        for(int h=0;h<9;h++) {
            for(int j=0;j<nh;j++)
                std::memcpy(packed+64*j,z+64*neighbors[h*p+high[j]],512);
            product(nh,64,64,packed,blocks+4096*h,tmp,h==0?0.:1.);
        }
        for(int j=0;j<nh;j++) {
            int i=high[j];
            for(int c=0;c<64;c++) out[i*64+c]=base[i*64+c]+alpha*tmp[j*64+c];
        }
#endif
    };
    int *candidates=metadata,nd=0,na=0;
    double* lifted=scratch+(256+4*K)*p;
    auto apply_nonlinear=[&]() {

    // Orthonormal modes bound each local perturbation by ||z||. Include
    // incoming density from left/bottom neighbors in the velocity bound.
    double* norms=scratch+(256+4*K+96+128)*p;
    int* map=metadata+p; int nc=0;
    std::fill(map,map+p,-1);
#ifdef BLOCKED
    chunks(p,512,[&](int start,int end) {
        for(int i=start;i<end;i++) {
            double s=0;
            for(int j=0;j<ranks[i];j++) s+=z[i*64+j]*z[i*64+j];
            norms[i]=std::sqrt(s);
        }
    });
#else
    for(int i=0;i<p;i++) {
        double s=0;
        for(int j=0;j<ranks[i];j++) s+=z[i*64+j]*z[i*64+j];
        norms[i]=std::sqrt(s);
    }
#endif
    double* packed=scratch;
    double* decoded=packed+64*p;
    double* samples=decoded+192*p;

    const double wind[2]={ux,uy};
    for(int i=0;i<p;i++) {
        int x=i/b,y=i%b;
        if(norms[i]*(1+std::max(ux,uy)*.5)+.5*std::max(ux*norms[patch(x-1,y)],uy*norms[patch(x,y-1)]) < tol*(1-1e-10)) continue;
        candidates[nc++]=i;
        for(int a=-1;a<=1;a++) for(int c=-1;c<=1;c++) {
            if(a==1 && c==1) continue;
            int j=patch(x+a,y+c);
            if(map[j]<0) {
                map[j]=nd;
#ifdef BLOCKED
                metadata[5*p+nd++]=j;
#else
                std::memcpy(packed+64*nd++,z+64*j,512);
#endif
            }
        }
    }
    if(!nc) return;
#ifdef BLOCKED
    chunks(nd,192,[&](int start,int end) {
        for(int j=start;j<end;j++) std::memcpy(packed+64*j,z+64*metadata[5*p+j],512);
        product(end-start,64,192,packed+64*start,decoder,decoded+192*start);
    });
#else
    product(nd,64,192,packed,decoder,decoded);
#endif
    int* active=metadata+2*p;
    auto evaluate=[&](int t) {
        int i=candidates[t],x=i/b,y=i%b;
        // Local padded perturbations, including upwind and reverse-flow halos.
        double q[3][144]={};
        for(int a=-1;a<=1;a++) for(int c=-1;c<=1;c++) {
            if(a==1 && c==1) continue;
            const double* src=decoded+192*map[patch(x+a,y+c)];
            int w=c==0?8:(c<0?3:1);
            for(int r=std::max(-3,8*a);r<std::min(9,8*a+8);r++)
                for(int f=0;f<3;f++)
                    std::memcpy(q[f]+12*(r+3)+3+std::max(-3,8*c),
                                src+64*f+8*(r-8*a)+(c<0?5:0),w*sizeof(double));
        }
        const int step[2]={12,1};
        auto v=[&](int a,int j){return q[1+a][j]-wind[a]*.5*(q[0][j]+q[0][j-step[a]]);};
        double peak=0;
        for(int r=0;r<8;r++) for(int c=0;c<8;c++) {
            int j=39+r*12+c;
            peak=std::max({peak,std::abs(q[0][j]),std::abs(v(0,j)),std::abs(v(1,j))});
        }
        active[t]=peak>=tol;
        if(!active[t]) return;
        for(int h=0;h<K;h++) {
            int j=39+12*(ids[h]/8)+ids[h]%8;
            for(int a=0;a<2;a++) {
                int l=j-step[a];
                double d=q[0][l],pressure=(std::pow(1+d,gamma)-1)/gamma-d;
                auto u=[&](int r){return v(a,r)/(1+.5*(q[0][r]+q[0][r-step[a]]));};
                for(int axis=0;axis<2;axis++) {
                    int s=step[axis];
                    double m=wind[axis]+.5*(q[1+axis][j]+q[1+axis][l]);
                    double adv=m>=0?5*u(j-s)+2*u(j)-u(j-2*s):5*u(j)+2*u(j-s)-u(j+s);
                    double lin=5*v(a,j-s)+2*v(a,j)-v(a,j-2*s);
                    samples[4*K*t+K*(2*a+axis)+h]=(m*adv-wind[axis]*lin)/6+(a==axis?pressure:0);
                }
            }
        }
    };
    dispatch_apply(nc,DISPATCH_APPLY_AUTO,^(size_t t){evaluate(t);});

#ifdef BLOCKED
    for(int t=0;t<nc;t++) if(active[t]) {
        metadata[5*p+na]=t;
        candidates[na++]=candidates[t];
    }
    chunks(na,192,[&](int start,int end) {
        for(int j=start;j<end;j++)
            std::memcpy(packed+4*K*j,samples+4*K*metadata[5*p+j],4*K*sizeof(double));
        product(end-start,4*K,96,packed+4*K*start,lift,lifted+96*start);
    });
#else
    for(int t=0;t<nc;t++) if(active[t]) {
        if(t!=na) std::memcpy(samples+na*4*K,samples+t*4*K,4*K*sizeof(double));
        candidates[na++]=candidates[t];
    }
    product(na,4*K,96,samples,lift,lifted);
#endif
    };
    dispatch_apply(2,DISPATCH_APPLY_AUTO,^(size_t j) {
        if(j) apply_linear(); else apply_nonlinear();
    });
    double weight=alpha==0?1.:alpha;
#ifdef BLOCKED
    // Unique owner for each destination. Read contributions from its two
    // positive neighbors instead of scattering to shared output rows.
    int* source=metadata+p;
    std::fill(source,source+p,-1);
    for(int t=0;t<na;t++) source[candidates[t]]=t;
    chunks(p,256,[&](int start,int end) {
        for(int i=start;i<end;i++) {
            double* dst=out+i*64;
            if(source[i]>=0) {
                const double* r=lifted+96*source[i];
                for(int j=0;j<ranks[i];j++) dst[j]+=weight*r[j];
            }
            for(int a=0;a<2;a++) {
                int t=source[neighbors[(a==0?1:3)*p+i]];
                if(t<0) continue;
                const double* r=lifted+t*96+64+16*a;
                for(int s=0;s<16;s++) {
                    double f=weight*r[s];
                    const double* e=edges+64*(16*a+s);
                    for(int j=0;j<ranks[i];j++) dst[j]+=f*e[j];
                }
            }
        }
    });
#else
    for(int t=0;t<na;t++) {
        int i=candidates[t];
        const double* r=lifted+t*96;
        for(int j=0;j<ranks[i];j++) out[64*i+j]+=weight*r[j];
        for(int a=0;a<2;a++) {
            int dest=patch(i/b-(a==0),i%b-(a==1));
            for(int s=0;s<16;s++) {
                double f=weight*r[64+16*a+s];
                const double* e=edges+64*(16*a+s);
                for(int j=0;j<ranks[dest];j++) out[64*dest+j]+=f*e[j];
            }
        }
    }
#endif
    metadata[3*p]=nd;
    return na;
}

extern "C" void choose(int p,double* z,int* ranks,double cutoff) {
    auto select=[&](int start,int end) {
    for(int i=start;i<end;i++) {
        double sum=0;
        for(int j=0;j<64;j++) sum+=z[i*64+j]*z[i*64+j];
        ranks[i]=sum<cutoff*cutoff?3:64;
        if(ranks[i]==3) std::fill(z+64*i+3,z+64*(i+1),0.);
    }
    };
    if(p>=4096) dispatch_apply(p/128,DISPATCH_APPLY_AUTO,^(size_t t){select(128*t,128*t+128);});
    else select(0,p);
}
