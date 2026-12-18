#pragma once
// Shared binary loader and batched Youngkyu POD graph for C++ forecasts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

namespace dd {
using Vec = std::vector<double>;
inline void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

struct Reader {
  std::ifstream f;
  explicit Reader(const char *path,const char *magic="OTDD0001") : f(path, std::ios::binary) {
    char tag[8];
    require(bool(f.read(tag,8)) && std::string(tag,8)==magic,"Bad model header");
  }
  template<class T> T get() {
    T a;
    require(bool(f.read(reinterpret_cast<char*>(&a),sizeof(T))),"Truncated header");
    return a;
  }
  int integer(int lo, int hi) {
    int i=get<int32_t>();
    require(lo<=i && i<=hi,"Invalid model dimension");
    return i;
  }
  Vec read(size_t count) {
    require(count<=64000000,"Model array size exceeds limit");
    Vec a(count);
    require(bool(f.read(reinterpret_cast<char*>(a.data()),count*8)),"Truncated model");
    for (double x:a) require(std::isfinite(x),"Nonfinite weights");
    return a;
  }
};

struct Layer { int in, out; Vec weights, bias; };

// Inputs are batch-major and outputs include the identity branch.
struct Graph {
  int rank, width, activation;
  Vec scale, offset;
  std::vector<Layer> layers;
  void load(Reader &in, int r, int k, int depth, int act) {
    rank=r; width=k; activation=act;
    require((depth==0 && r==k && !act) || (depth>=2 && r<k && act),"Bad graph header");
    if (!depth) return;
    scale=in.read(r);
    for (double x:scale) require(x>0,"Invalid RMS");
    int a=r;
    for(int i=0;i<depth;++i) {
      int b=in.integer(1,1024);
      layers.push_back({a,b,in.read(a*b),in.read(b)});
      a=b;
    }
    require(a==k-r,"Wrong output width");
    offset.assign(a,0.);
    Vec zero=lift(Vec(r),1,nullptr);
    std::copy(zero.begin()+r,zero.end(),offset.begin());
  }

  Vec lift(const Vec &input, int count, Vec *tangent) const {
    if(layers.empty()) return input;
    Vec a=input, b;
    std::vector<Vec> slopes;
    for(int t=0;t<count;++t) for(int l=0;l<rank;++l) a[t*rank+l]/=scale[l];
    for(const auto &layer:layers) {
      int m=layer.in, h=layer.out;
      b.resize(count*h);
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,h,m,1.,
                  a.data(),m,layer.weights.data(),m,0.,b.data(),h);
      bool hidden=&layer!=&layers.back();
      if (hidden && tangent) slopes.emplace_back(count*h);
#if defined(SAMPLED_OT) && defined(__APPLE__)
      // Batch the frozen decoder's tanh on the same Accelerate backend as GEMM.
      if (hidden && !tangent && activation==3) {
        for(int t=0;t<count;++t) for(int l=0;l<h;++l) b[t*h+l]+=layer.bias[l];
        const int points=count*h;
        a.resize(points);
        vvtanh(a.data(),b.data(),&points);
        continue;
      }
#endif
      for(int t=0;t<count;++t) for(int l=0;l<h;++l) {
        int i=t*h+l;
        double x=b[i]+layer.bias[l];
        if (!hidden) { b[i]=x-offset[l]; continue; }
        double s=activation==3 ? std::tanh(x) : 1./(1.+std::exp(-x));
        b[i]=activation==1 ? x*s : s;
        if (tangent) slopes.back()[i]=activation==3 ? 1-s*s :
            (activation==1 ? s+b[i]*(1-s) : s*(1-s));
      }
      a.swap(b);
    }
    const int extra=width-rank;
    Vec result(count*width);
    if(tangent) tangent->resize(count*extra*rank);
    for(int t=0;t<count;++t) {
      std::copy_n(input.data()+t*rank,rank,result.data()+t*width);
      std::copy_n(a.data()+t*extra,extra,result.data()+t*width+rank);
      if(!tangent) continue;
      Vec g=layers.back().weights, tmp;
      for(int j=int(layers.size())-2;j>=0;--j) {
        const auto &layer=layers[j];
        int m=layer.in,h=layer.out;
        for(int i=0;i<extra*h;++i) g[i]*=slopes[j][t*h+i%h];
        tmp.resize(extra*m);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,extra,m,h,1.,
                    g.data(),h,layer.weights.data(),m,0.,tmp.data(),m);
        g.swap(tmp);
      }
      for(int i=0;i<extra*rank;++i) (*tangent)[t*extra*rank+i]=g[i]/scale[i%rank];
    }
    return result;
  }
};

}  // namespace dd
