#pragma once
#include <complex>

// Projection of face discrepancies. C A = (D_y^+ A,-D_x^+ A), with A in
// units of magnetic field times one grid spacing. The periodic difference
// operators commute, including at patch seams. The two mean fluxes are fixed.
namespace dd {
struct FaceProjection {
  static constexpr int n=512, size=n*n;
  using Complex=std::complex<double>;
  std::array<int,n> rev{};
  std::array<double,n> symbol;
  std::array<Complex,n/2> twiddle;

  FaceProjection() {
    for(int i=0;i<n;++i) {
      for(int j=i,k=n/2;k;k/=2,j/=2) rev[i]+=(j%2)*k;
      double a=std::acos(-1.)*i/n;
      symbol[i]=4*std::sin(a)*std::sin(a);
      if(i<n/2) twiddle[i]={std::cos(2*a),-std::sin(2*a)};
    }
  }
  // Radix two row transforms. Transpose between directions to keep
  // butterflies contiguous. Two forward transforms plus conjugation invert.
  void fft2(std::vector<Complex> &a) const {
    for(int dir=0;dir<2;++dir) {
      for(int j=0;j<n;++j) {
        Complex *v=a.data()+j*n;
        for(int i=0;i<n;++i) if(i<rev[i]) std::swap(v[i],v[rev[i]]);
        for(int width=1;width<n;width*=2) {
          int stride=n/(2*width);
          for(int k=0;k<n;k+=2*width) for(int i=0;i<width;++i) {
            Complex u=v[k+i], b=twiddle[i*stride]*v[k+i+width];
            v[k+i]=u+b; v[k+i+width]=u-b;
          }
        }
      }
      for(int j=0;j<n;++j) for(int i=0;i<j;++i) std::swap(a[j*n+i],a[i*n+j]);
    }
  }

  void project(double *bx,double *by,int it) const {
    Vec rhs(size), az(size);
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
      int k=j*n+i;
      rhs[k]=bx[(k+size-n)%size]-bx[k]+by[k]-by[j*n+(i+n-1)%n];
    }
    if(it<0) {
      std::vector<Complex> u(rhs.begin(),rhs.end());
      fft2(u);
      u[0]=0;
      for(int k=1;k<size;++k) u[k]=std::conj(u[k])/(symbol[k/n]+symbol[k%n]);
      fft2(u);
      for(int k=0;k<size;++k) az[k]=u[k].real()/size;
    } else {
      Vec next(size);
      for(int a=0;a<it;++a) {
        for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
          int k=j*n+i;
          next[k]=.2*(rhs[k]+az[k]+az[(k+size-n)%size]+az[(k+n)%size]+
                      az[j*n+(i+n-1)%n]+az[j*n+(i+1)%n]);
        }
        az.swap(next);
      }
    }
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
      int k=j*n+i;
      bx[k]=az[(k+n)%size]-az[k];
      by[k]=az[k]-az[j*n+(i+1)%n];
    }
  }
};

struct Magnetic {
  static constexpr int n=512, size=n*n, nf=386;
  int mesh,p,r,k,activation,it;
  double gh,gb;
  Vec mean,scale,basis;
  Graph graph;
  std::vector<Layer> layers;
  FaceProjection projector;

  Magnetic(const char *file,int id,int mesh,int it,double gh,double gb,bool adaptive=false)
    :mesh(mesh),it(it),gh(gh),gb(gb) {
    require(it>=-1 && it<=128 && gh>=0 && gh<=2 && gb>=0 && gb<=2,"Invalid projection");
    Reader in(file,"OTMG0001");
    p=in.integer(adaptive?4:8,adaptive?64:32); r=in.integer(1,adaptive?48:128); k=in.integer(r,256);
    require((adaptive ? p%4==0 : n%p==0) && (k==r || k==2*r),"Invalid magnetic tiling or rank");
    int depth=in.integer(2,6);
    activation=in.integer(1,3);
    int gd=in.integer(0,6),ga=in.integer(0,3),count=in.integer(1,121);
    for(int i=0;i<count;++i) require(id!=in.integer(0,120),"Case belongs to magnetic training set");
    mean=in.read(nf); scale=in.read(nf); basis=in.read(6*p*p*k);
    for(double x:scale) require(x>0,"Invalid input scale");
    int width=nf;
    for(int j=0;j<depth;++j) {
      int out=in.integer(1,512);
      layers.push_back({width,out,in.read(width*out),in.read(out)});
      width=out;
    }
    require(width==(adaptive?48:r),"Wrong code size");
    graph.load(in,r,k,gd,ga);
    require(in.f.peek()==EOF,"Unexpected magnetic model data");
  }

  Vec features(const Vec &b,double time) const {
    int side=(n+p-1)/p,count=side*side,h=p/4;
    Vec x(count*nf);
    for(int t=0;t<count;++t) {
      int j=t/side*n/side,i=t%side*n/side;
      double *row=x.data()+t*nf;
      for(int a=0;a<64;++a) {
        int l=((j+n-p/2+h/2+a/8*h)%n)*n+(i+n-p/2+h/2+a%8*h)%n;
        for(int c=0;c<6;++c) row[64*c+a]=b[l+c*size];
      }
      row[384]=std::log(mesh/128.); row[385]=time;
      for(int a=0;a<nf;++a) row[a]=(row[a]-mean[a])/scale[a];
    }
    return x;
  }

  static Vec network(Vec x,int count,const std::vector<Layer> &layers,int activation) {
    Vec y;
    for(const auto &layer:layers) {
      int m=layer.in,o=layer.out;
      y.resize(count*o);
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,o,m,1.,x.data(),m,
                  layer.weights.data(),m,0.,y.data(),o);
      bool hidden=&layer!=&layers.back();
      for(int t=0;t<count;++t) for(int a=0;a<o;++a) {
        double v=y[t*o+a]+layer.bias[a];
        y[t*o+a]=!hidden ? v : activation==3 ? std::tanh(v) :
                 (activation==1 ? v : 1.)/(1.+std::exp(-v));
      }
      x.swap(y);
    }
    return x;
  }

  Vec reconstruct(const Vec &x,int count) const {
    Vec lifted=graph.lift(x,count,nullptr);
    int block=6*p*p;
    Vec y(count*block);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,block,k,1.,
                lifted.data(),k,basis.data(),k,0.,y.data(),block);
    Vec raw(6*size);
    if(n%p==0) rearrange(y,raw,p,true);
    else {
      int side=(n+p-1)/p;
      std::vector<int> hits(size);
      for(int t=0;t<count;++t) {
        int a=t/side*n/side,b=t%side*n/side;
        for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
          int l=(a+j)%n*n+(b+i)%n;
          ++hits[l];
          for(int c=0;c<6;++c) raw[c*size+l]+=y[(t*6+c)*p*p+j*p+i];
        }
      }
      for(int c=0;c<6;++c) for(int l=0;l<size;++l) raw[c*size+l]/=hits[l];
    }
    return raw;
  }

  Vec predict(const Vec &b,double time) const {
    int count=size/(p*p);
    return reconstruct(network(features(b,time),count,layers,activation),count);
  }

  static void rearrange(Vec &dd,Vec &field,int tile,bool to_field) {
    for(int j=0;j<n;++j) for(int i=0;i<n;i+=tile) {
      int t=(j/tile)*(n/tile)+i/tile;
      for(int c=0;c<6;++c) {
        auto a=dd.data()+(6*t+c)*tile*tile+(j%tile)*tile;
        auto b=field.data()+c*size+j*n+i;
        if(to_field) std::copy_n(a,tile,b); else std::copy_n(b,tile,a);
      }
    }
  }
  static double kinetic_magnetic(const Vec &q,int a) {
    double bx=.5*(q[4*size+a]+q[4*size+a/n*n+(a+1)%n]);
    double by=.5*(q[5*size+a]+q[5*size+(a+n)%size]);
    double x=q[size+a],y=q[2*size+a];
    return .5*((x*x+y*y)/q[a]+bx*bx+by*by);
  }
  void apply(Solver &s, Vec &q,double time) const {
    require(s.n==n,"Expected 512 squared");
    Vec b(q.size());
    rearrange(q,b,s.p,true);
    auto field=correct(b,predict(b,time),s.stats);
    rearrange(q,field,s.p,false);
  }
  Vec correct(const Vec &b,Vec d,Stats &stats) const {
    if(gb>0) projector.project(d.data()+4*size,d.data()+5*size,it);
    for(int c=0;c<4;++c) {
      auto line=d.data()+c*size;
      double avg=std::accumulate(line,line+size,0.)/size;
      for(int i=0;i<size;++i) line[i]=gh*(line[i]-avg);
    }
    for(int i=4*size;i<6*size;++i) d[i]*=gb;
    // Hold the incoming global hydro integrals fixed. Borrow any internal
    // energy deficit from cells with excess above the local pressure floor.
    Vec trial(b.size()),bound(size);
    for(int j=0;j<12;++j) {
      double factor=std::ldexp(1.,-j);
      for(int a=0;a<6*size;++a) trial[a]=b[a]+factor*d[a];
      double deficit=0.,free=0.;
      int bad=0;
      bool valid=true;
      for(int a=0;a<size;++a) {
        if(!(trial[a]>.1*b[a])) {valid=false; break;}
        double gas=b[3*size+a]-kinetic_magnetic(b,a);
        require(gas>0,"Invalid incoming gas energy");
        bound[a]=.1*gas+kinetic_magnetic(trial,a);
        double excess=trial[3*size+a]-bound[a];
        if(excess<0) {deficit-=excess;++bad;} else free+=excess;
      }
      if(!valid || !(free>deficit)) continue;
      double keep=1.-deficit/free;
      for(int a=0;a<size;++a)
        trial[3*size+a]=bound[a]+keep*std::max(0.,trial[3*size+a]-bound[a]);
      stats.local_limited+=bad;
      stats.local_fraction=std::min(stats.local_fraction,factor);
      return trial;
    }
    throw std::runtime_error("Infeasible magnetic correction");
  }
};
} // namespace dd
