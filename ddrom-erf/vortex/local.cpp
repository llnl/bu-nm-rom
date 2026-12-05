// Adaptive 8x8 patches. K is the number of QDEIM sites at compile time.
#include "../blas.hpp"
#include "../parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
constexpr int K=NUM_SAMPLES;
static_assert(K<=32);

// Each job owns disjoint rows. Keep packed products in a small cache working set.
template<class F> static inline void chunks(int n,int width,const F& fn) {
    if(n<=width) { fn(0,n); return; }
    parallel_for((n+width-1)/width,[&](int j) {
        int start=int(j)*width;
        fn(start,std::min(n,start+width));
    });
}


static void product(int m,int k,int n,const double* A,const double* B,double* C,
                    double beta=0,int stride=0) {
    if(m) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,A,k,B,n,
                      beta,C,stride?stride:n);
}

// [5/5] Pade of ((1+d)^1.4 - 1 - 1.4 d)/(1.4 d^2).
// Fall back to the exact expression outside the approximation interval.
static inline double pressure_residual(double d,double gamma) {
    if(gamma!=1.4 || std::abs(d)>.6) return (std::pow(1+d,gamma)-1)/gamma-d;
    double a=(((((.00012434285714123423*d+.008996848484775354)*d+.09146181818136019)*d+.31296969696880844)*d+.42666666666613884)*d+.2);
    double b=(((((.004059151515109791*d+.10147878787809539)*d+.7025454545423817)*d+1.9515151515101814)*d+2.3333333333306947)*d+1.);
    return d*d*a/b;
}

extern "C" int stage(int b,const double* z,const double* decoder,const double* blocks,
                     const double* lift,const double* edges,double* scratch,double* out,
                     const int* ids,double ux,double uy,double gamma,double tol,
                     const double* base,double alpha,const int* ranks,const int* neighbors,
                     const double* means,int* metadata,
                     const double* last,const int* previous,double* anchor) {
    const int p=b*b;
    auto patch=[=](int x,int y){return ((x+b)%b)*b+(y+b)%b;};
    // The first 3*p doubles store the mean-only patches. A high-rank
    // patch uses its own 64-wide slot. No writes to dormant coefficients.
    auto offset=[&](int i){return ranks[i]==3?3*i:3*p+64*i;};
    auto load=[&](double* dst,int i) {
        if(ranks[i]==64) std::memcpy(dst,z+offset(i),512);
        else {
            std::memcpy(dst,z+3*i,24);
            std::fill(dst+3,dst+64,0.);
        }
    };
    // Each chunk owns its own workspace, so no global packing pass is needed.
    int* candidate=metadata;
    int* map=metadata+p;
    int* source=metadata+2*p;
    int* count=metadata+3*p;
    double* decoded=scratch;
    double* lifted=decoded+192*p;
    double* work=lifted+96*p;
    double* norms=work+128*p;
    const double wind[2]={ux,uy};
    constexpr int tile=192;
    // Preclassify once per step. Allow margin for intermediate-stage motion.
    if(alpha<.4) {
        chunks(p,512,[&](int start,int end) {
            for(int i=start;i<end;i++) {
                const double* v=z+offset(i);
                double sum=0;
                for(int j=0;j<ranks[i];j++) sum+=v[j]*v[j];
                norms[i]=std::sqrt(sum);
            }
        });
        chunks(p,512,[&](int start,int end) {
            for(int i=start;i<end;i++) {
                candidate[i]=(norms[i]*(1+.5*std::max(ux,uy))+.5*std::max(
                    ux*norms[neighbors[7*p+i]],uy*norms[neighbors[5*p+i]])>=.8*tol);
            }
        });
    }
    auto decode=[&]() {
        chunks(p,tile,[&](int start,int end) {
            int nd=0;
            double* pack=work+64*start;
            for(int i=start;i<end;i++) {
                bool need=candidate[i];
                // A candidate at i-(a,c) uses the patch at i. Exclude (+1,+1).
                for(int h=0;h<8 && !need;h++) need=candidate[neighbors[h*p+i]];
                if(!need) continue;
                map[i]=start+nd;
                load(pack+64*nd++,i);
            }
            product(nd,64,192,pack,decoder,decoded+192*start);
        });
    };
    auto evaluate=[&](int i,double* sample) {
        int x=i/b,y=i%b;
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
        if(peak<tol) return false;
        for(int h=0;h<K;h++) {
            int j=39+12*(ids[h]/8)+ids[h]%8;
            for(int a=0;a<2;a++) {
                int l=j-step[a];
                double d=q[0][l],pressure=pressure_residual(d,gamma);
                auto u=[&](int r){return v(a,r)/(1+.5*(q[0][r]+q[0][r-step[a]]));};
                for(int axis=0;axis<2;axis++) {
                    int s=step[axis];
                    double m=wind[axis]+.5*(q[1+axis][j]+q[1+axis][l]);
                    double adv=m>=0?5*u(j-s)+2*u(j)-u(j-2*s):5*u(j)+2*u(j-s)-u(j+s);
                    double lin=5*v(a,j-s)+2*v(a,j)-v(a,j-2*s);
                    sample[K*(2*a+axis)+h]=(m*adv-wind[axis]*lin)/6+(a==axis?pressure:0);
                }
            }
        }
        return true;
    };
    auto nonlinear=[&]() {
        decode();
        chunks(p,tile,[&](int start,int end) {
            double* samples=work+4*K*start;
            int na=0;
            for(int i=start;i<end;i++) {
                source[i]=-1;
                if(candidate[i] && evaluate(i,samples+4*K*na)) source[i]=start+na++;
            }
            count[start/tile]=na;
            product(na,4*K,96,samples,lift,lifted+96*start);
        });
    };
    auto linear=[&]() {
        chunks(p,tile,[&](int start,int end) {
            double* packed=norms+p+128*start;
            double* tmp=packed+64*(end-start);
            int high[tile],nh=0;
            for(int i=start;i<end;i++) {
                if(ranks[i]==64) { high[nh++]=i; continue; }
                double sum[3]={};
                for(int h=1;h<9;h++) {
                    const int src=neighbors[h*p+i];
                    const double* v=z+offset(src);
                    const double* a=means+192*h;
                    for(int j=0;j<ranks[src];j++)
                        for(int c=0;c<3;c++) sum[c]+=v[j]*a[j*3+c];
                }
                for(int c=0;c<3;c++) out[i*3+c]=base[i*3+c]+alpha*sum[c];

            }
            if(!nh) return;
            for(int h=1;h<9;h++) {
                for(int j=0;j<nh;j++)
                    load(packed+64*j,neighbors[h*p+high[j]]);
                product(nh,64,64,packed,blocks+4096*h,tmp,h==1?0.:1.);
            }
            for(int j=0;j<nh;j++) {
                int i=high[j];
                for(int c=0;c<64;c++) out[offset(i)+c]=base[offset(i)+c]+alpha*tmp[j*64+c];
            }
        });
    };
    // Keep the inner OpenMP work-sharing loops outside a parallel region.
#ifdef ERF_APPLE
    parallel_for(2,[&](int j) {
        if(j) linear(); else nonlinear();
    });
#else
    nonlinear();
    linear();
#endif
    const double weight=alpha;
    chunks(p,256,[&](int start,int end) {
        for(int i=start;i<end;i++) {
            double* dst=out+offset(i);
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
            if(last) {
                // f includes dt. Use the step history to predict y(t+2dt/3).
                // The two-stage update is y + f/4 + 3 f(predictor)/4.
                const int off=offset(i);
                const int old=previous[i]==3?3*i:3*p+64*i;
                for(int j=0;j<ranks[i];j++) {
                    const double v=base[off+j];
                    const double third=dst[j]-v;
                    const double before=j<previous[i]?last[old+j]:0.;
                    anchor[off+j]=v+.75*third;
                    dst[j]=v+(10./3.)*third+(4./9.)*(before-v);
                }
            }
        }
    });
    int total=0;
    for(int t=0;t<(p+tile-1)/tile;t++) total+=count[t];
    return total;
}

extern "C" void choose(int p,double* z,int* ranks,double cutoff) {
    chunks(p,512,[&](int start,int end) {
        for(int i=start;i<end;i++) {
            double* rich=z+3*p+64*i;
            double* mean=z+3*i;
            double* v=ranks[i]==64?rich:mean;
            double sum=0;
            for(int j=0;j<ranks[i];j++) sum+=v[j]*v[j];
            int next=sum<cutoff*cutoff?3:64;
            if(next!=ranks[i]) {
                if(next==3) std::memcpy(mean,rich,24);
                else { std::memcpy(rich,mean,24); std::fill(rich+3,rich+64,0.); }
            }
            ranks[i]=next;
        }
    });
}

extern "C" void unpack(int p,const double* z,const int* ranks,double* dense) {
    chunks(p,512,[&](int start,int end) {
        for(int i=start;i<end;i++) {
            if(ranks[i]==64) std::memcpy(dense+64*i,z+3*p+64*i,512);
            else {
                std::memcpy(dense+64*i,z+3*i,24);
                std::fill(dense+64*i+3,dense+64*i+64,0.);
            }
        }
    });
}
