// Fixed discretization of the symmetric rod. All pair and RHS buffers are dynamic.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int patches=32, cells=64, segments=patches*cells;
constexpr int modes=12, stride=modes+3, width=stride+3, nd=patches*stride+3;
constexpr double half_ds=1.0/1024;

inline void subtract(double* __restrict dst, const double* __restrict src,
                     double scale, int nr) {
    for (int k=0;k<nr;++k) dst[k]-=scale*src[k];
}

// A symmetric elimination step. Entries below each pivot store its multipliers.
struct Factor {
    double *a, *b;
    int nr;
    double& entry(int i,int j) {
        return a[std::abs(i-j)*nd+std::min(i,j)];
    }
    bool eliminate(int pivot, const int* neighbors, int n) {
        const double d=entry(pivot,pivot);
        if (!std::isfinite(d) || std::abs(d)<1e-9) return false;
        for (int u=0;u<n;++u) {
            const int i=neighbors[u];
            const double l=entry(i,pivot)/d;
            for (int v=u;v<n;++v)
                entry(i,neighbors[v])-=l*entry(pivot,neighbors[v]);
            subtract(b+i*nr,b+pivot*nr,l,nr);
            entry(i,pivot)=l;
        }
        return true;
    }
    void recover(int pivot,const int* neighbors,int n) {
        double* row=b+pivot*nr;
        const double scale=1./entry(pivot,pivot);
        for (int k=0;k<nr;++k) row[k]*=scale;
        for (int u=0;u<n;++u)
            subtract(row,b+neighbors[u]*nr,entry(pivot,neighbors[u]),nr);
    }
};

int neighbors(int base,int local,int* ids) {
    int n=0;
    for (int i=0;i<3;++i) ids[n++]=base+i;
    for (int i=local+1;i<width;++i) ids[n++]=base+i;
    return n;
}
int endpoint(int i) {return (i/3)*stride+i%3;}
}

extern "C" int suffix_solve(double* a,double* rhs,int nr,int start) {
    if(start<0 || start>=patches || nr<1 || nr>1351) return 1;
    Factor mat{a,rhs,nr};
    for (int i : {0,1,2,nd-2,nd-1}) {
        if(i<start*stride) continue;
        for(int j=std::max(0,i-width+1);j<std::min(nd,i+width);++j)
            mat.entry(i,j)=i==j?1.:0.;
        std::fill_n(rhs+i*nr,nr,0.);
    }
    int ids[width];
    // Each private block communicates only through the six adjacent frame angles.
    for(int base=start*stride;base<nd-3;base+=stride)
        for(int i=3;i<stride;++i)
            if(!mat.eliminate(base+i,ids,neighbors(base,i,ids))) return 2;
    constexpr int size=3*(patches+1);
    for(int k=start*3;k<size;++k) {
        int n=0;
        for(int j=k+1;j<std::min(size,(k/3+2)*3);++j) ids[n++]=endpoint(j);
        if(!mat.eliminate(endpoint(k),ids,n)) return 3;
    }
    for(int k=size-1;k>=start*3;--k) {
        int n=0;
        for(int j=k+1;j<std::min(size,(k/3+2)*3);++j) ids[n++]=endpoint(j);
        mat.recover(endpoint(k),ids,n);
    }
    for(int base=start*stride;base<nd-3;base+=stride)
        for(int i=stride-1;i>=3;--i)
            mat.recover(base+i,ids,neighbors(base,i,ids));
    return 0;
}


extern "C" int rod_condense(double* a,double* rhs,int nr) {
    return suffix_solve(a,rhs,nr,0);
}

static int chord_range(const double* y,const double* basis,const int* pairs,
                      int count,int step,int red,double* out,int begin,const double* trig=nullptr) {
    if(step<1 || cells%step || count<1 || count>450) return 1;
    const int dim=red?nd:3*(segments+1), bins=cells/step;
    const int block=3*width;
    std::vector<double> cache(red?patches*(bins+1)*block:segments*6,0.);
    for(int s=segments-1;s>=begin;--s) {
        double a=.5*(y[3*s]+y[3*s+3]), b=.5*(y[3*s+1]+y[3*s+4]);
        double ca=trig?trig[4*s]:std::cos(a),sa=trig?trig[4*s+1]:std::sin(a);
        double cb=trig?trig[4*s+2]:std::cos(b),sb=trig?trig[4*s+3]:std::sin(b);
        double dv[]={-sa*cb,-ca*sb,ca*cb,-sa*sb,0.,cb};
        if(red) {
            int l=s%cells;
            double* v=cache.data()+((s/cells)*(bins+1)+l/step)*block;
            if(l%step==step-1) std::copy_n(v+block,block,v);
            const double* w=basis+2*l*width;
            for(int k=0;k<3;++k)
                for(int c=0;c<width;++c)
                    v[k*width+c]+=dv[2*k]*w[c]+dv[2*k+1]*w[c+width];
        } else {
            for(int k=0;k<6;++k) cache[6*s+k]=half_ds*dv[k];
        }
    }
    for(int p=0;p<count;++p) {
        int i=pairs[2*p],j=pairs[2*p+1];
        if(i<0 || j<0 || i>segments || j>segments || i%step || j%step) return 2;
        double* J=out+3*p*dim;
        if(red) {
            for(int patch=std::min(i,j)/cells;patch<patches;++patch) {
                const double* row=cache.data()+patch*(bins+1)*block;
                auto suffix=[&](int v){return row+block*std::clamp((v-patch*cells)/step,0,bins);};
                const double *a=suffix(i),*b=suffix(j);
                for(int k=0;k<3;++k) {
                    double* dst=J+k*dim+patch*stride;
                    for(int c=0;c<width;++c)
                        dst[c]+=a[k*width+c]+(k==2?-1.:1.)*b[k*width+c];
                }
            }
        } else {
            for(int k=0;k<3;++k) {
                double* dst=J+k*dim;
                for(int s=std::min(i,j);s<segments;++s) {
                    double w=(s>=i)+(s>=j?(k==2?-1:1):0);
                    for(int c=0;c<2;++c) {
                        double v=w*cache[s*6+2*k+c];
                        dst[3*s+c]+=v;
                        dst[3*s+c+3]+=v;
                    }
                }
            }
        }
        for(int k=0;k<3;++k)
            for(int c:{0,1,2,dim-2,dim-1}) J[k*dim+c]=0.;
    }
    return 0;
}
extern "C" int chords(const double* y,const double* basis,const int* pairs,
                      int count,int step,int red,double* out) {
    return chord_range(y,basis,pairs,count,step,red,out,0);
}
#include "fused.hpp"
#include "packed.hpp"
#include "adaptive.hpp"
#include "fast.hpp"
