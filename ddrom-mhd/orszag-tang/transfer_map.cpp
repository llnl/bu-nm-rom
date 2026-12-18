// Conservative reporting on a common periodic grid. Generalizes
// ot_baselines.prolong to non-nested meshes by integrating the same slopes.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct Overlap {
  int i[2];
  double weight[2], offset[2];
};

void refine(const double *a, int n, int count, int step, double *out, int stride) {
  for(int i=0;i<count;++i) {
    double x=double(i)*n/count;
    int j=int(x);
    double t=x-j;
    double m=a[((j+n-1)%n)*step], c=a[j*step],
           p=a[((j+1)%n)*step], pp=a[((j+2)%n)*step];
    out[i*stride]=c+.5*t*((p-m)+t*((2*m-5*c+4*p-pp)+t*(3*(c-p)+pp-m)));
  }
}
}

extern "C" int transfer_map(const double *q, int n, double *out, int count) {
  if(n<4 || count<n || count>16384) return 1;
  if(count==n) {
    std::copy_n(q,6*n*n,out);
    return 0;
  }
  std::vector<Overlap> axis(count);
  double h=double(n)/count;
  for(int i=0;i<count;++i) {
    auto &a=axis[i];
    double lo=double(i)*n/count, hi=double(i+1)*n/count;
    int j=int(lo);
    double mid=std::min(hi,j+1.);
    a.i[0]=j; a.i[1]=(j+1)%n;
    a.weight[0]=(mid-lo)/h; a.weight[1]=(hi-mid)/h;
    a.offset[0]=.5*(mid+lo)-j-.5; a.offset[1]=.5*(mid+hi)-j-1.5;
  }
  std::vector<double> dx(n*n),dy(n*n);
  for(int v=0;v<4;++v) {
    auto f=q+v*n*n;
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
      dx[j*n+i]=.5*(f[j*n+(i+1)%n]-f[j*n+(i+n-1)%n]);
      dy[j*n+i]=.5*(f[((j+1)%n)*n+i]-f[((j+n-1)%n)*n+i]);
    }
    for(int j=0;j<count;++j) for(int i=0;i<count;++i) {
      const auto &x=axis[i], &y=axis[j];
      double val=0;
      for(int b=0;b<2;++b) for(int a=0;a<2;++a) {
        if(!x.weight[a] || !y.weight[b]) continue;
        int l=y.i[b]*n+x.i[a];
        val+=y.weight[b]*x.weight[a]*(f[l]+x.offset[a]*dx[l]+y.offset[b]*dy[l]);
      }
      out[(v*count+j)*count+i]=val;
    }
  }
  auto bx=q+4*n*n, by=q+5*n*n;
  double mx=0,my=0;
  for(int i=0;i<n*n;++i) { mx+=bx[i]; my+=by[i]; }
  mx/=n*n; my/=n*n;
  std::vector<double> a(n*n), tmp(n*count), corner(count*count);
  for(int i=1;i<n;++i) a[i]=a[i-1]-by[i-1]+my;
  for(int i=n;i<n*n;++i) a[i]=a[i-n]+bx[i-n]-mx;
  for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
    int l=j*n+i;
    if(std::abs(a[((j+1)%n)*n+i]-a[l]+mx-bx[l])>1.e-9 ||
       std::abs(a[l]-a[j*n+(i+1)%n]+my-by[l])>1.e-9) return 2;
  }
  for(int j=0;j<n;++j) refine(&a[j*n],n,count,1,&tmp[j*count],1);
  for(int i=0;i<count;++i) refine(&tmp[i],n,count,count,&corner[i],count);
  for(int j=0;j<count;++j) for(int i=0;i<count;++i) {
    int l=j*count+i;
    out[4*count*count+l]=(corner[((j+1)%count)*count+i]-corner[l])/h+mx;
    out[5*count*count+l]=(corner[l]-corner[j*count+(i+1)%count])/h+my;
  }
  return 0;
}
