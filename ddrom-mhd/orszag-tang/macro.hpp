#pragma once
// Moving reference for the single-vortex MHD cases, with a 180-degree
// rotational symmetry reduction. This is invalid for general tiled flows.
namespace dd {
struct Macro {
  int n,h,pitch,span,cycles=0;
  Patch solver;
  Vec state, half, rhs, candidate;
  double time=0., cfl, next_dt=0.;
  int recovered=0;
  Macro(int n, int id, double cfl) : n(n),h(n/2),pitch(n+5),span((h+5)*pitch),
      solver(config(n,h,n).c_str()),state(6*span),half(6*span),rhs(6*h*n),
      candidate(6*span),cfl(cfl) {
    require(n>=16 && n<=512 && n%2==0 && cfl>0 && cfl<=.5,"Invalid macro mesh or CFL");
    Vec q=initial(n,n,id);
    for(int c=0;c<6;++c) for(int j=0;j<h+(c==5);++j)
      std::copy_n(q.data()+c*n*n+j*n,n,&at(state,c,j,0));
  }
  double &at(Vec &u,int c,int y,int x) const {
    return u[c*span+(y+2)*pitch+x+2];
  }
  // Scalars are even, both components of momentum and magnetic flux
  // are odd. A face maps to a face, not to the center of the opposite cell.
  void halos(Vec &u) const {
    for(int c=0;c<6;++c) {
      const double sign=(c==0 || c==3) ? 1. : -1.;
      for(int j=-2;j<h+3;++j) {
        auto line=&at(u,c,j,0);
        if(j<0 || j>=h+(c==5)) {
          int source=(n-1-j+(c==5))%n;
          auto src=&at(u,c,source,0);
          for(int i=0;i<n;++i) line[i]=sign*src[(n-1-i+(c==4))%n];
        }
        line[-2]=line[n-2]; line[-1]=line[n-1];
        std::copy_n(line,3,line+n);
      }
    }
  }
  double limit(const Vec &u) const {
    double fastest=0.;
    for(int j=0;j<h;++j) {
      const double *a=u.data()+(j+2)*pitch+2;
      for(int i=0;i<n;++i) {
        const double *q=a+i;
        double rho=q[0], mx=q[span], my=q[2*span], e=q[3*span];
        double bx=.5*(q[4*span]+q[4*span+1]), by=.5*(q[5*span]+q[5*span+pitch]);
        double b2=bx*bx+by*by;
        double pressure=(gas_gamma-1)*(e-.5*((mx*mx+my*my)/rho+b2));
        if(!(rho>0 && pressure>0 && std::isfinite(rho) && std::isfinite(pressure))) return 0.;
        // Upper bound on the cell-centered fast magnetosonic speed.
        double speed=std::max(std::abs(mx),std::abs(my))/rho+
                     std::sqrt((gas_gamma*pressure+b2)/rho);
        fastest=std::max(fastest,speed);
      }
    }
    return cfl/(n*fastest);
  }
  void stage(Vec &from, Vec &to, double dt, int order, double weight) {
    solver.evaluate(from.data(),dt,order,true,rhs.data());
    for(int c=0;c<6;++c) for(int j=0;j<h;++j) {
      auto a=&at(state,c,j,0);
      auto out=&at(to,c,j,0);
      auto delta=rhs.data()+(c*h+j)*n;
      for(int i=0;i<n;++i) out[i]=a[i]+weight*delta[i];
    }
    auto &block=*solver.mesh->my_blocks(0);
    auto &ct=block.pfield->b1.x2f;
    for(int i=0;i<n;++i)
      at(to,5,h,i)=at(state,5,h,i)+weight*ct(0,block.je+1,block.is+i);
  }
  void advance(double end, bool rescue=true) {
    while(end-time>1.e-14) {
      if(!cycles) {
        halos(state);
        next_dt=limit(state);
      }
      double dt=std::min(end-time,next_dt);
      // Commit only a verified state. A failed predictor or corrector
      // retries from the old state with a first-order Godunov step.
      for(int retry=0;;++retry) {
        require(std::isfinite(dt) && dt>1.e-12,"Macro step too small");
        try {
          if(!retry) {
            stage(state,half,dt,1,.5*dt);
            halos(half);
            stage(half,candidate,dt,2,dt);
          } else {
            stage(state,candidate,dt,1,dt);
          }
          halos(candidate);
          next_dt=limit(candidate);
          if(next_dt>0 && std::isfinite(next_dt)) {
            state.swap(candidate);
            if(retry) ++recovered;
            break;
          }
        } catch(const std::domain_error &) {
          if(!rescue) throw;
        }
        require(rescue && retry<6,"Invalid macro state");
        dt*=.5;
      }
      time+=dt;
      ++cycles;
    }
    time=end;
  }
  // Reconstitute the other half without evolving duplicate cells.
  Vec full() {
    Vec q(6*n*n);
    for(int c=0;c<6;++c) for(int j=0;j<n;++j) {
      double *line=q.data()+(c*n+j)*n;
      if(j<h+(c==5)) std::copy_n(&at(state,c,j,0),n,line);
      else {
        double sign=(c==0 || c==3) ? 1. : -1.;
        auto src=&at(state,c,n-1-j+(c==5),0);
        for(int i=0;i<n;++i) line[i]=sign*src[(n-1-i+(c==4))%n];
      }
    }
    return q;
  }
};

struct Weights {
  int index[4];
  double w[4];
  Weights(double x,int n) {
    int i=std::floor(x);
    double t=x-i;
    for(int l=0;l<4;++l) index[l]=(i+l-1+n)%n;
    w[0]=-.5*t*(1-t)*(1-t); w[1]=1-2.5*t*t+1.5*t*t*t;
    w[2]=.5*t+2*t*t-1.5*t*t*t; w[3]=-.5*t*t*(1-t);
  }
  double interp(const double *a,bool bounded) const {
    double v=a[index[0]]*w[0]+a[index[1]]*w[1]+a[index[2]]*w[2]+a[index[3]]*w[3];
    if(!bounded) return v;
    double l=a[index[1]],r=a[index[2]];
    return std::clamp(v,std::min(l,r),std::max(l,r));
  }
};

// Bounded tensor-product cubic for hydro primitives. Interpolate magnetic
// corner potential separately and take its periodic discrete curl on the fine grid.
struct Transfer {
  int m,n,p;
  std::vector<Weights> cell,corner;
  Vec tmp, fine;
  Transfer(int m,int n,int p) : m(m),n(n),p(p),tmp(m*n),fine(5*n*n) {
    for(int i=0;i<n;++i) {
      cell.emplace_back((i+.5)*m/n-.5,m);
      corner.emplace_back(double(i)*m/n,m);
    }
  }
  void lift(Vec q,Vec &result) {
    int s=m*m, f=n*n;
    double meanx=std::accumulate(q.begin()+4*s,q.begin()+5*s,0.)/s;
    double meany=std::accumulate(q.begin()+5*s,q.end(),0.)/s;
    Vec az(s);
    for(int i=1;i<m;++i) az[i]=az[i-1]-(q[5*s+i-1]-meany)/m;
    for(int j=1;j<m;++j) for(int i=0;i<m;++i) {
      int a=(j-1)*m+i;
      az[a+m]=az[a]+(q[4*s+a]-meanx)/m;
    }
    for(int j=0;j<m;++j) for(int i=0;i<m;++i) {
      int a=j*m+i;
      double bx=.5*(q[4*s+a]+q[4*s+j*m+(i+1)%m]);
      double by=.5*(q[5*s+a]+q[5*s+(a+m)%s]);
      double mx=q[s+a], my=q[2*s+a], rho=q[a];
      q[s+a]/=rho; q[2*s+a]/=rho;
      q[3*s+a]-=.5*((mx*mx+my*my)/rho+bx*bx+by*by);
      require(rho>0 && q[3*s+a]>0,"Invalid macro thermodynamics");
    }
    for(int c=0;c<5;++c) {
      auto &w=c==4 ? corner : cell;
      const double *src=c==4 ? az.data() : q.data()+c*s;
      for(int j=0;j<m;++j) for(int i=0;i<n;++i)
        tmp[i*m+j]=w[i].interp(src+j*m,c<4);
      for(int j=0;j<n;++j) for(int i=0;i<n;++i)
        fine[c*f+j*n+i]=w[j].interp(tmp.data()+i*m,c<4);
    }
    auto a=fine.data()+4*f;
    const int b=p*p;
    auto curl=[&](int j,int i) {
      int l=j*n+i;
      return std::array<double,2>{meanx+n*(a[((j+1)%n)*n+i]-a[l]),
                                  meany+n*(a[l]-a[j*n+(i+1)%n])};
    };
    DDGrid grid{result.data(),n,p};
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
      int l=j*n+i, dst=grid.offset(j,i);
      double rho=fine[l], u=fine[f+l], v=fine[2*f+l];
      auto field=curl(j,i);
      double bx=.5*(field[0]+curl(j,(i+1)%n)[0]);
      double by=.5*(field[1]+curl((j+1)%n,i)[1]);
      result[dst]=rho; result[dst+b]=rho*u; result[dst+2*b]=rho*v;
      result[dst+3*b]=fine[3*f+l]+.5*(rho*(u*u+v*v)+bx*bx+by*by);
      result[dst+4*b]=field[0]; result[dst+5*b]=field[1];
    }
  }
};
} // namespace dd
