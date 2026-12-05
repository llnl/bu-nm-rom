// Fixed 8x8, rank 80, 48 QDEIM sites. Inputs and outputs are patch-major.
#include "../blas.hpp"
#include "../parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

static void product(int m,int k,int n,const double* A,const double* B,double* C,
                    double beta=0,int stride=0) {
    if(m) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,A,k,B,n,
                      beta,C,stride?stride:n);
}

extern "C" int stage(int b,const double* z,const double* decoder,const double* blocks,
                     const double* lift,const double* edges,double* scratch,double* out,
                     const int* ids,double ux,double uy,double gamma,double tol,
                     const double* base,double alpha) {
    constexpr int max_side = 32;
    constexpr int max_patches = max_side * max_side;
    if (b != 6 && b != max_side) return -1;  // 48 or 256 cells per side
    const int p=b*b, pitch=b+2;
    auto patch=[=](int x,int y){return ((x+b)%b)*b+(y+b)%b;};
    // Extend only the coefficient lattice. Contiguous shifted products
    // include two unused halo columns per row for periodic wraparound.
    auto apply_linear=[&]() {
    double* halo=scratch+576*p;
    double* linear=halo+80*pitch*pitch;
    for(int x=0;x<pitch;x++) {
        double* row=halo+80*pitch*x;
        std::memcpy(row+80,z+80*patch(x-1,0),640*b);
        std::memcpy(row,row+80*b,640);
        std::memcpy(row+80*(b+1),row+80,640);
    }
    bool first=true;
    for(int h=0;h<9;h++) {
        const double* A=blocks+h*6400;
        if(std::all_of(A,A+6400,[](double v){return v==0.;})) continue;
        product((b-1)*pitch+b,80,80,halo+80*((2-h/3)*pitch+2-h%3),A,linear,first?0.:1.);
        first=false;
    }
    for(int x=0;x<b;x++) {
        const double* l=linear+80*x*pitch;
        int off=80*x*b;
        if(alpha==0) std::memcpy(out+off,l,640*b);
        else for(int j=0;j<80*b;j++) out[off+j]=base[off+j]+alpha*l[j];
    }
    };
    int candidates[max_patches],nd=0,na=0;
    double* lifted=scratch+464*p;
    auto apply_nonlinear=[&]() {

    // Orthonormal modes bound each local perturbation by ||z||. Include
    // incoming density from left/bottom neighbors in the velocity bound.
    double norms[max_patches];
    int map[max_patches],nc=0;
    std::fill(map,map+p,-1);
    for(int i=0;i<p;i++) {
        double s=0;
        for(int j=0;j<80;j++) s+=z[i*80+j]*z[i*80+j];
        norms[i]=std::sqrt(s);
    }
    double* packed=scratch;
    double* decoded=packed+80*p;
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
                std::memcpy(packed+80*nd++,z+80*j,640);
            }
        }
    }
    if(!nc) return;
    product(nd,80,192,packed,decoder,decoded);
    int active[max_patches];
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
        for(int h=0;h<48;h++) {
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
                    samples[192*t+48*(2*a+axis)+h]=(m*adv-wind[axis]*lin)/6+(a==axis?pressure:0);
                }
            }
        }
    };
    parallel_for(nc,[&](int t){evaluate(t);});

    for(int t=0;t<nc;t++) if(active[t]) {
        if(t!=na) std::memcpy(samples+na*192,samples+t*192,192*sizeof(double));
        candidates[na++]=candidates[t];
    }
    product(na,192,112,samples,lift,lifted);
    };
    // Keep the inner OpenMP work-sharing loops outside a parallel region.
#ifdef ERF_APPLE
    parallel_for(2,[&](int j) {
        if(j) apply_linear(); else apply_nonlinear();
    });
#else
    apply_nonlinear();
    apply_linear();
#endif
    double weight=alpha==0?1.:alpha;
    for(int t=0;t<na;t++) {
        int i=candidates[t];
        const double* r=lifted+t*112;
        for(int j=0;j<80;j++) out[80*i+j]+=weight*r[j];
        for(int a=0;a<2;a++) {
            int dest=patch(i/b-(a==0),i%b-(a==1));
            for(int s=0;s<16;s++) {
                double f=weight*r[80+16*a+s];
                const double* e=edges+80*(16*a+s);
                for(int j=0;j<80;j++) out[80*dest+j]+=f*e[j];
            }
        }
    }
    return nd*2048+na;
}
