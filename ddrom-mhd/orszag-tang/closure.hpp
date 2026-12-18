#pragma once
// Shared local prior for the hydro part of a moving reference. Magnetic faces
// stay with the CT predictor and the globally coupled curl correction.
namespace dd {
struct Closure {
  static constexpr int features=384;
  Vec mean, scale;
  double gain;
  std::vector<Layer> layers;

  Closure(const char *path, const Solver &s, int id, int mesh) {
    Reader in(path,"OTCL0001");
    require(s.n==512 && s.p==16 && s.r==20 && in.integer(16,512)==mesh &&
            in.integer(16,16)==s.p && in.integer(20,20)==s.r,"Wrong local model");
    int count=in.integer(1,121),depth=in.integer(3,3);
    gain=in.get<double>();
    require(gain>0 && gain<=1,"Invalid local gain");
    for(int i=0;i<count;++i) require(id!=in.integer(0,120),"Case belongs to closure training set");
    mean=in.read(features); scale=in.read(features);
    for(double x:scale) require(x>0,"Invalid local scale");
    int a=features;
    for(int i=0;i<depth;++i) {
      int b=in.integer(1,512);
      layers.push_back({a,b,in.read(a*b),in.read(b)});
      a=b;
    }
    require(a==s.r && in.f.peek()==EOF,"Invalid local model dimensions");
  }

  Vec predict(const Solver &s, const Vec &b) const {
    int p=s.p, n=s.n, nt=s.tiles;
    DDGrid grid{b.data(),n,p};
    Vec x(nt*features), y;
    for(int t=0;t<nt;++t) {
      int j=t/(n/p)*p, i=t%(n/p)*p;
      for(int l=0;l<64;++l) {
        int k=grid.offset(j+4*(l/8)-6,i+4*(l%8)-6);
        for(int c=0;c<6;++c) {
          int a=c*64+l;
          x[t*features+a]=(b[k+c*p*p]-mean[a])/scale[a];
        }
      }
    }
    for(const auto &layer:layers) {
      int m=layer.in, h=layer.out;
      y.resize(nt*h);
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nt,h,m,1.,
                  x.data(),m,layer.weights.data(),m,0.,y.data(),h);
      for(int t=0;t<nt;++t) for(int l=0;l<h;++l) {
        double v=y[t*h+l]+layer.bias[l];
        y[t*h+l]=(&layer==&layers.back()) ? v : v/(1.+std::exp(-v));
      }
      x.swap(y);
    }
    Vec a=s.graph.lift(x,nt,nullptr);
    y.resize(4*n*n);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nt,4*p*p,s.k,gain,
                a.data(),s.k,s.local.data(),s.k,0.,y.data(),4*p*p);
    return y;
  }

  void apply(Solver &s,Vec &b) const {
    Vec delta=predict(s,b);
    const int size=s.n*s.n, w=s.p*s.p;
    DDGrid grid{b.data(),s.n,s.p};
    std::array<double,4> shift{};
    // Preserve a tenth of the original density and internal energy in
    // every cell. Never clip a face or change the predictor's magnetic curl.
    Vec threshold(size);
    auto valid=[&](int k, int l, double g) {
      double rho=b[k]+g*delta[l], mx=b[k+w]+g*delta[l+w], my=b[k+2*w]+g*delta[l+2*w];
      return rho>.1*b[k] && (b[k+3*w]+g*delta[l+3*w]-threshold[l/ (4*w)*w+l%w])*rho>
                             .5*(mx*mx+my*my);
    };
    for(int j=0;j<s.n;++j) for(int i=0;i<s.n;++i) {
      int k=grid.offset(j,i), l=k/(6*w)*(4*w)+k%w;
      double bx=.5*(b[k+4*w]+b[grid.offset(j,i+1)+4*w]);
      double by=.5*(b[k+5*w]+b[grid.offset(j+1,i)+5*w]);
      double mag=.5*(bx*bx+by*by);
      double gas=b[k+3*w]-mag-.5*(b[k+w]*b[k+w]+b[k+2*w]*b[k+2*w])/b[k];
      require(gas>0,"Invalid predictor pressure");
      threshold[l/(4*w)*w+l%w]=mag+.1*gas;
      double factor=1.;
      if(!valid(k,l,1.)) {
        ++s.stats.local_limited;
        for(int a=0;a<20 && !valid(k,l,factor);++a) factor*=.5;
        if(!valid(k,l,factor)) factor=0.;
      }
      for(int c=0;c<4;++c) {
        delta[l+c*w]*=factor;
        shift[c]+=delta[l+c*w];
      }
    }
    // Remove net injection. If this breaks admissibility, shrink the
    // mean-free increment uniformly so all four sums stay unchanged.
    for(int t=0;t<s.tiles;++t) for(int c=0;c<4;++c) {
      double mean=shift[c]/size;
      double *d=delta.data()+(4*t+c)*w;
      for(int j=0;j<w;++j) d[j]-=mean;
    }
    double factor=1.;
    for(int t=0;t<s.tiles;++t) for(int j=0;j<w;++j)
      while(!valid(6*t*w+j,4*t*w+j,factor)) {
        require(factor>1.e-6,"Invalid reference correction");
        factor*=.5;
      }
    s.stats.local_fraction=std::min(s.stats.local_fraction,factor);
    for(int t=0;t<s.tiles;++t) for(int j=0;j<4*w;++j)
      b[6*t*w+j]+=factor*delta[4*t*w+j];
  }
};
} // namespace dd
