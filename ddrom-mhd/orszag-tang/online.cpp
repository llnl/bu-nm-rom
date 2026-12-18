// Standalone coupled POD-DDFEM and autoencoder DDFEM on MHD unit vortices.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>
#include "ot_network.hpp"
#include "patch.hpp"
namespace { thread_local std::string last_error; }
#include "sampled.hpp"

namespace dd {
using Clock = std::chrono::steady_clock;
constexpr double gas_gamma = 5./3.;
double cpu() { return double(std::clock())/CLOCKS_PER_SEC; }

std::string config(int nx, int ny, int n) {
  std::ostringstream s;
  s << std::setprecision(17)
    << "<time>\ntlim = 1\ncfl_number = 0.3\nintegrator = vl2\nxorder = 2\n"
    << "<mesh>\nnx1 = " << nx << "\nnx2 = " << ny << "\nnx3 = 1\n"
    << "x1min = 0\nx1max = " << double(nx)/n << "\nx2min = 0\nx2max = " << double(ny)/n
    << "\nx3min = -0.5\nx3max = 0.5\n";
  for (int i=1; i<=3; ++i) for (char c : {'i','o'}) s << c << "x" << i << "_bc = periodic\n";
  s << "<hydro>\ngamma = " << gas_gamma << "\n";
  return s.str();
}

Vec initial(int n, int p, int id) {
  require(id>=0 && id<=120,"Invalid parameter index");
  double ms=(80+4*(id/11))/100., beta=(40+2*(id%11))/15.;
  double pressure=1/(gas_gamma*ms*ms), amplitude=std::sqrt(2*pressure/beta);
  Vec q(6*n*n);
  DDGrid grid{q.data(), n, p};
  for (int j=0;j<n;++j) for(int i=0;i<n;++i) {
    double x=std::acos(-1.)*(2*i+1)/n, y=std::acos(-1.)*(2*j+1)/n;
    double u=-std::sin(y), v=std::sin(x), bx=amplitude*u, by=amplitude*std::sin(2*x);
    int l=grid.offset(j,i), s=p*p;
    q[l]=1; q[l+s]=u; q[l+2*s]=v;
    q[l+3*s]=pressure/(gas_gamma-1)+.5*(u*u+v*v+bx*bx+by*by);
    q[l+4*s]=bx; q[l+5*s]=by;
  }
  return q;
}

struct Stats {
  int local_limited=0;
  double local_fraction=1.;
  int accepted=0, retries=0, limited=0;
  int cycles=0, contractions=0, recovered=0;
  double minrho=INFINITY, minp=INFINITY, fraction=1., time=0;
  void update(double *bounds, double factor) {
    minrho=std::min(minrho,bounds[0]); minp=std::min(minp,bounds[1]);
    fraction=std::min(fraction,factor);
  }
};

// Solve the same ridge-scaled normal equations as the Python graph driver.
// The linear factor and its sample Jacobian are constant across time steps.
struct LeastSquares {
  int d, rows;
  double ridge;
  Vec lower;
  void factor(const Vec &a) {
    lower.resize(d*d);
    cblas_dsyrk(CblasRowMajor,CblasLower,CblasTrans,d,rows,1.,a.data(),d,0.,lower.data(),d);
    double trace=0;
    for(int i=0;i<d;++i) trace+=lower[i*d+i];
    for(int i=0;i<d;++i) {
      lower[i*d+i]+=ridge*trace/d;
      for(int j=0;j<=i;++j) {
        double value=lower[i*d+j];
        for(int k=0;k<j;++k) value-=lower[i*d+k]*lower[j*d+k];
        if(i==j) {
          require(value>0 && std::isfinite(value),"Singular sampled Jacobian");
          lower[i*d+i]=std::sqrt(value);
        } else lower[i*d+j]=value/lower[j*d+j];
      }
    }
  }
  Vec solve(const Vec &a, const Vec &b) const {
    Vec x(d);
    cblas_dgemv(CblasRowMajor,CblasTrans,rows,d,1.,a.data(),d,b.data(),1,0.,x.data(),1);
    for(auto op : {CblasNoTrans,CblasTrans})
      cblas_dtrsv(CblasRowMajor,CblasLower,op,CblasNonUnit,d,lower.data(),d,x.data(),1);
    return x;
  }
};

struct Solver {
  int n,p,r,k,d,w,tiles,steps_per_solve;
  Vec local, north, east, modes, selected, sampled_modes, linear, reference, z, q, work;
  std::vector<int> origins;
  Graph graph;
  LeastSquares ls;
  std::unique_ptr<Patch> predictor, corrector;
  Stats stats;
  bool retract=false;
  double density=.1, pressure=.04;

  Solver(const char *path,int id) {
    Reader in(path);
    n=in.integer(8,2048); p=in.integer(5,128);
    require(n%p==0,"Invalid patch tiling");
    tiles=(n/p)*(n/p);
    r=in.integer(1,512); k=in.integer(r,1024); d=in.integer(1,512);
    w=in.integer(1,std::min(4096,tiles));
    int depth=in.integer(0,12), act=in.integer(0,3);
    steps_per_solve=in.integer(1,20);
    int train=in.integer(1,121);
    double ridge=in.get<double>();
    require(ridge>=0 && std::isfinite(ridge),"Invalid regularization");
    for(int i=0;i<train;++i) require(id!=in.integer(0,120),"Case belongs to training set");
    for(int i=0;i<2*w;++i) {
      int a=in.integer(0,n-1);
      require(a%p+4<p,"Window crosses decoder seam");
      origins.push_back(a);
    }
    int block=6*p*p;
    local=in.read(size_t(block)*k);
    north=in.read(p*k); east=in.read(p*k);
    modes=in.read(size_t(tiles)*r*d);
    graph.load(in,r,k,depth,act);
    require(in.f.peek()==EOF,"Trailing model data");
    selected.resize(size_t(w)*96*k);
    sampled_modes.resize(size_t(w)*r*d);
    linear.resize(size_t(w)*96*d);
    for(int u=0;u<w;++u) {
      int y=origins[2*u], x=origins[2*u+1], tile=y/p*(n/p)+x/p;
      std::copy_n(modes.data()+size_t(tile)*r*d,r*d,sampled_modes.data()+u*r*d);
      for(int i=0;i<96;++i) {
        int row=i/16*p*p+(y%p+(i%16)/4)*p+x%p+i%4;
        std::copy_n(local.data()+row*k,k,selected.data()+(u*96+i)*k);
      }
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,96,d,r,1.,
          selected.data()+u*96*k,k,sampled_modes.data()+u*r*d,d,0.,linear.data()+u*96*d,d);
    }
    ls={d,w*96,ridge,{}};
    if(r==k) ls.factor(linear);
    reference=initial(n,p,id);
    z.resize(d); q=reference; work.resize(q.size());
    predictor.reset(new Patch(config(9,9,n).c_str()));
    corrector.reset(new Patch(config(4,4,n).c_str()));
    double bounds[2];
    require(positive(q,bounds),"Invalid initial state");
    stats.update(bounds,1.);
  }

  Vec codes(const Vec &x, const Vec &basis, int count, Vec *jac=nullptr) const {
    Vec a(count*r);
    cblas_dgemv(CblasRowMajor,CblasNoTrans,count*r,d,1.,basis.data(),d,x.data(),1,0.,a.data(),1);
    return graph.lift(a,count,jac);
  }

  void decode(const Vec &x, Vec &state) const {
    const int s=p*p, m=n/p;
    Vec a=codes(x,modes,tiles);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,tiles,6*s,k,1.,a.data(),k,
                local.data(),k,0.,state.data(),6*s);
    for(int t=0;t<tiles;++t) {
      const double *ny=a.data()+((t+m)%tiles)*k;
      const double *nx=a.data()+(t/m*m+(t%m+1)%m)*k;
      double *b=state.data()+t*6*s;
      for(int j=0;j<p;++j) {
        double bx=0,by=0;
        for(int l=0;l<k;++l) {
          bx+=north[j*k+l]*ny[l];
          by+=east[j*k+l]*nx[l];
        }
        b[5*s-p+j]+=bx;
        b[5*s+j*p+p-1]+=by;
      }
    }
    for(size_t j=0;j<state.size();++j) state[j]+=reference[j];
  }

  Vec sampled(const Vec &x, Vec *jac=nullptr) const {
    Vec dy, a=codes(x,sampled_modes,w,jac ? &dy : nullptr), out(w*96), tmp((k-r)*d);
    if(jac) *jac=linear;
    for(int u=0;u<w;++u) {
      const double *b=selected.data()+u*96*k;
      cblas_dgemv(CblasRowMajor,CblasNoTrans,96,k,1.,b,k,a.data()+u*k,1,0.,out.data()+u*96,1);
      if(jac && k>r) {
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,k-r,d,r,1.,
           dy.data()+u*(k-r)*r,r,sampled_modes.data()+u*r*d,d,0.,tmp.data(),d);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,96,d,k-r,1.,
           b+r,k,tmp.data(),d,1.,jac->data()+u*96*d,d);
      }
    }
    return out;
  }

  Vec propose(Vec update) {
    Vec trial=z;
    if(k==r) {
      Vec dz=ls.solve(linear,update);
      for(int i=0;i<d;++i) trial[i]+=dz[i];
      return trial;
    }
    Vec jac, target=update;
    for(int iter=0;iter<steps_per_solve;++iter) {
      Vec val=sampled(trial,&jac);
      double before=0;
      for(int j=0;j<96*w;++j) {
        if(iter==0) target[j]+=val[j];
        update[j]=target[j]-val[j]; before+=update[j]*update[j];
      }
      ls.factor(jac);
      Vec dz=ls.solve(jac,update), next(d);
      bool accepted=false;
      for(double alpha=1.;alpha>=.0625;alpha*=.5) {
        for(int i=0;i<d;++i) next[i]=trial[i]+alpha*dz[i];
        Vec check=sampled(next);
        double after=0;
        for(int j=0;j<96*w;++j) after+=(target[j]-check[j])*(target[j]-check[j]);
        if(after<=before*(1.+1.e-12)+1.e-25) { trial=next; accepted=true; break; }
      }
      require(accepted,"No descent");
    }
    return trial;
  }

  bool positive(const Vec &state, double *bounds) const {
    return ot_minimum(state.data(),n,p,gas_gamma,bounds) && bounds[0]>=density && bounds[1]>=pressure;
  }

  void accept(const Vec &candidate) {
    Vec trial(d);
    double bounds[2], factor=1., high=1.;
    auto evaluate=[&](double alpha) {
      for(int j=0;j<d;++j) trial[j]=alpha==1 ? candidate[j] : z[j]+alpha*(candidate[j]-z[j]);
      decode(trial,work);
      return positive(work,bounds);
    };
    if(retract && !evaluate(1.)) {
      // Retreat toward the current admissible reference when the previous
      // state is already on the pressure boundary. No cellwise clipping.
      for(double a=.98; a>.0001; a*=.8) {
        for(int j=0;j<d;++j) trial[j]=a*candidate[j];
        decode(trial,work);
        if(positive(work,bounds)) {
          stats.update(bounds,a);
          ++stats.contractions;
          q.swap(work); z.swap(trial);
          return;
        }
      }
      throw std::runtime_error("Infeasible contraction");
    }
    while(!retract && !evaluate(factor)) {
      require(factor>1./4096,"Positivity bound");
      high=factor; factor*=.5;
    }
    if(factor<1.) {
      ++stats.limited;
      for(int k=0;k<5;++k) {
        double mid=.5*(high+factor);
        if(evaluate(mid)) factor=mid; else high=mid;
      }
      require(evaluate(factor),"Invalid limited update");
    }
    stats.update(bounds,factor);
    q.swap(work); z.swap(trial);
  }

  void advance(double dt,int level=0) {
    try {
      Vec update(w*96);
      const char *err=ot_windows(predictor.get(),corrector.get(),q.data(),n,p,
                                 origins.data(),w,dt,update.data());
      if(err) throw std::runtime_error(err);
      for(double &v:update) v*=dt;
      accept(propose(std::move(update)));
    } catch(const std::runtime_error &) {
      if(level>=5) throw;
      ++stats.retries;
      advance(dt*.5,level+1); advance(dt*.5,level+1);
      return;
    }
    stats.time+=dt; ++stats.accepted;
  }
};
} // namespace dd

#include "macro.hpp"
#include "closure.hpp"
#include "magnetic.hpp"

namespace dd {
// An in-process comparison shares the identical one-way predictor. Only the
// native half-grid state is cached. Each variant still pays its full evolution
// time and independently constructs its own 512² references.
struct History {
  std::vector<Vec> snapshots;
  double seconds=0, wall=0;
  int cycles, recovered;
  void save(const char *path,int mesh,int id,double cfl) const {
    std::ofstream f(path,std::ios::binary);
    f.write("OTTR0001",8);
    for(int32_t v:{id,mesh,cycles,recovered}) f.write(reinterpret_cast<char*>(&v),4);
    for(double v:{cfl,seconds,wall}) f.write(reinterpret_cast<char*>(&v),8);
    for(auto &q:snapshots) f.write(reinterpret_cast<const char*>(q.data()),q.size()*8);
    require(bool(f.flush()),"Writing predictor history failed");
  }
  History(const char *path,int mesh,int id,double cfl) {
    Reader r(path,"OTTR0001");
    require(r.integer(0,120)==id && r.integer(16,512)==mesh,"History ID or mesh mismatch");
    cycles=r.integer(100,1000000);
    recovered=r.integer(0,cycles);
    require(r.get<double>()==cfl,"History CFL mismatch");
    seconds=r.get<double>(); wall=r.get<double>();
    require(seconds>0 && wall>0 && std::isfinite(wall+seconds),"Invalid timing");
    for(int j=0;j<20;++j) snapshots.push_back(r.read(6*(mesh+5)*(mesh/2+5)));
    require(r.f.peek()==EOF,"Unexpected data after trajectory");
  }
  History(int mesh,int id,double cfl) {
    Macro m(mesh,id,cfl);
    for(int j=1;j<=100;++j) {
      auto start=Clock::now();
      double c=cpu();
      m.advance(j*.01);
      seconds+=cpu()-c;
      wall+=std::chrono::duration<double>(Clock::now()-start).count();
      if(j%5==0) snapshots.push_back(m.state);
    }
    cycles=m.cycles; recovered=m.recovered;
  }
};

// A macro trajectory B(t) carries the bulk motion. The sampled defect
// drives a relaxing correction to this time-dependent affine reference.
void multirate(Solver &s, int id, int frames, int steps, int mesh, int stride,
               double cfl, double memory, const Closure *closure, const History *history=nullptr,
               const Magnetic *magnetic=nullptr) {
  require(mesh>=16 && mesh<=512 && mesh%2==0 && stride>=0 && stride<=frames &&
          memory>=0 && memory<1,"Invalid coupling");
  Macro macro(mesh,id,cfl);
  Transfer lift(mesh,s.n,s.p);
  s.pressure=1.e-6; s.density=1.e-6; s.retract=true;
  Vec next(s.q.size()), update(s.w*96);
  DDGrid grid{s.q.data(),s.n,s.p};
  for(int j=0;j<frames;++j) {
    if(history) {
      require(frames==100 && stride%5==0,"Invalid comparison interval");
      if((!stride && j+1!=frames) || (stride && (j+1)%stride && j+1!=frames)) continue;
      macro.state=history->snapshots.at((j+1)/5-1);
      macro.time=(j+1)*.01;
      macro.cycles=history->cycles;
      macro.recovered=history->recovered;
    } else macro.advance((j+1)*.01);
    s.stats.cycles=macro.cycles;
    s.stats.recovered=macro.recovered;
    if(!stride || ((j+1)%stride && j+1!=frames)) continue;
    lift.lift(macro.full(),next);
    if(closure) closure->apply(s,next);
    if(magnetic) magnetic->apply(s,next,macro.time);
    const double elapsed=macro.time-s.stats.time;
    double dt=.01/steps;
    const char *err=nullptr;
    for(int k=0;k<=5;++k) {
      err=ot_windows(s.predictor.get(),s.corrector.get(),s.q.data(),s.n,s.p,
                     s.origins.data(),s.w,dt,update.data());
      if(!err) break;
      dt*=.5; ++s.stats.retries;
    }
    if(err) throw std::runtime_error(err);
    for(int a=0;a<s.w;++a) for(int l=0;l<96;++l) {
      int idx=grid.offset(s.origins[2*a]+(l%16)/4,s.origins[2*a+1]+l%4)
              + (l/16)*s.p*s.p;
      double &rhs=update[96*a+l];
      rhs=dt*(rhs-(next[idx]-s.reference[idx])/elapsed);
    }
    for(double &x:s.z) x*=memory;
    s.reference.swap(next);
    s.accept(s.propose(update));
    ++s.stats.accepted;
    s.stats.time=macro.time;
  }
  if(!stride) {
    lift.lift(macro.full(),s.q);
    if(closure) closure->apply(s,s.q);
    if(magnetic) magnetic->apply(s,s.q,macro.time);
    double bounds[2];
    require(s.positive(s.q,bounds),"Invalid control transfer");
    s.stats.update(bounds,1.);
    s.stats.time=macro.time;
  }
}
// The offline sweep charges the same measured advance to each parameter set.
// Only predictor states are cached. All fine work runs online per candidate.
void sweep(int id,int mesh,double cfl,const char *trace,const char *plan,const std::string &out) {
  History history(trace,mesh,id,cfl);
  std::ifstream f(plan);
  require(bool(f),"Cannot open magnetic plan");
  int index,steps,stride,it,expected=0;
  double memory,gh,gb;
  std::string model,local;
  while(f>>index) {
    require(index==expected++ && bool(f>>model>>local>>stride>>steps>>memory>>it>>gh>>gb),
            "Invalid magnetic plan");
    require(steps>0 && steps<=1000,"Invalid relaxation");
    double setup=cpu();
    Solver s(model.c_str(),id);
    std::unique_ptr<Magnetic> mag;
    if(local!="-") mag.reset(new Magnetic(local.c_str(),id,mesh,it,gh,gb));
    setup=cpu()-setup;
    auto start=Clock::now();
    double c=cpu();
    try {
      multirate(s,id,100,steps,mesh,stride,cfl,memory,nullptr,&history,mag.get());
    } catch(const std::runtime_error &e) {
      std::cout<<"FAIL "<<index<<" "<<e.what()<<"\n";
      continue;
    }
    double cost=cpu()-c,wall=history.wall+std::chrono::duration<double>(Clock::now()-start).count();
    auto &r=s.stats;
    std::ofstream file(out+"/"+std::to_string(index)+".bin",std::ios::binary);
    require(r.time==1. && bool(file.write(reinterpret_cast<const char*>(s.q.data()),s.q.size()*8)),
            "Incomplete magnetic forecast");
    std::cout<<std::setprecision(17)<<"MAG "<<index<<" "<<history.seconds<<" "<<cost<<" "
             <<setup<<" "<<wall<<" "<<r.cycles<<" "<<r.recovered<<" "<<r.accepted<<" "
             <<r.minrho<<" "<<r.minp<<" "<<r.contractions<<" "<<r.local_limited<<" "
             <<r.local_fraction<<" "<<r.retries<<"\n";
  }
  require(expected && f.eof(),"Malformed sweep");
}

// Compare separately initialized solvers against one common trajectory.
// The standard CLI below always advances the full predictor independently.
void compare(int id,int mesh,double cfl,const std::string &stem,const std::string &out) {
  require(mesh>=16 && mesh<=512 && mesh%2==0,"Invalid comparison mesh");
  History h(mesh,id,cfl);
  for(const std::string mode:{"control","coupled","prior","fast","augmented"}) {
    for(const std::string model:{"linear","silu2"}) {
      if(mode=="control" && model!="linear") continue;
      double setup=cpu();
      Solver s((stem+"_"+model+".ot").c_str(),id);
      std::unique_ptr<Closure> prior;
      if(mode!="coupled" && mode!="control")
        prior.reset(new Closure((stem+".cl").c_str(),s,id,mesh));
      setup=cpu()-setup;
      int stride=(mode=="prior" || mode=="control") ? 0 : mode=="fast" ? 25 : 5;
      auto start=Clock::now();
      double c=cpu();
      multirate(s,id,100,64,mesh,stride,cfl,.5,prior.get(),&h);
      double incremental=cpu()-c;
      double wall=h.wall+std::chrono::duration<double>(Clock::now()-start).count();
      auto &r=s.stats;
      require(r.time==1.,"Incomplete trajectory");
      std::ofstream file(out+"/"+mode+"_"+model+".bin",std::ios::binary);
      require(bool(file.write(reinterpret_cast<const char*>(s.q.data()),s.q.size()*8)),
              "Failed to save comparison");
      std::cout<<std::setprecision(17)<<"PAIR "<<mode<<" "<<model<<" "<<h.seconds<<" "
        <<incremental<<" "<<setup<<" "<<wall<<" "<<r.cycles<<" "<<r.recovered<<" "
        <<r.accepted<<" "<<r.minrho<<" "<<r.minp<<" "<<r.contractions<<" "
        <<r.local_limited<<" "<<r.local_fraction<<" "<<r.retries<<"\n";
    }
  }
}
} // namespace dd

#include "adaptive.hpp"

int main(int argc,char **argv) {
  using namespace dd;
    if(argc==8 && std::string(argv[1])=="--adaptive") {
      run_adaptive(std::stoi(argv[2]),std::stoi(argv[3]),std::stod(argv[4]),argv[5],argv[6],argv[7]);
      return 0;
    }
  try {
    if(argc==8 && std::string(argv[1])=="--mag-batch") {
      sweep(std::stoi(argv[2]),std::stoi(argv[3]),std::stod(argv[4]),argv[5],argv[6],argv[7]);
      return 0;
    }
    if(argc==6 && std::string(argv[1])=="--history") {
      int id=std::stoi(argv[2]), m=std::stoi(argv[3]);
      double cfl=std::stod(argv[4]);
      require(m>=16 && m<=512 && m%2==0,"Invalid mesh");
      History h(m,id,cfl);
      h.save(argv[5],m,id,cfl);
      std::cout << id << " " << m << " " << h.seconds << " " << h.recovered << "\n";
      return 0;
    }
    if(argc==7 && std::string(argv[1])=="--compare") {
      compare(std::stoi(argv[2]),std::stoi(argv[3]),std::stod(argv[4]),argv[5],argv[6]);
      return 0;
    }
    // Offline pairs use precisely the same solver, time boundaries and lift
    // as the online control. No trained package is needed to create them.
    if(argc==7 && std::string(argv[1])=="--pairs") {
      int id=std::stoi(argv[2]), n=std::stoi(argv[3]), stride=std::stoi(argv[5]);
      double cfl=std::stod(argv[4]);
      require(n>=16 && n<=512 && n%2==0 && stride>0 && 100%stride==0,"Invalid pairs request");
      Macro macro(n,id,cfl);
      Transfer lift(n,512,512);
      Vec q(6*512*512);
      std::ofstream out(argv[6],std::ios::binary);
      for(int i=1;i<=100;++i) {
        macro.advance(i*.01);
        if(i%stride) continue;
        lift.lift(macro.full(),q);
        require(bool(out.write(reinterpret_cast<const char*>(q.data()),q.size()*8)),
                "Cannot write predictor trajectory");
      }
      std::cout << "PAIRS " << id << " " << n << " " << cfl << " " << macro.cycles
                << " " << macro.recovered << "\n";
      return 0;
    }
    if(argc==6 && std::string(argv[1])=="--check-symmetry") {
      int id=std::stoi(argv[2]), n=std::stoi(argv[3]);
      double dt=std::stod(argv[4]);
      require(n>=16 && n<=512 && n%2==0 && dt>0 && dt<.01,"Invalid check");
      Macro macro(n,id,.3);
      macro.advance(dt,false);
      auto q=macro.full();
      std::ofstream out(argv[5],std::ios::binary);
      require(macro.cycles==1 && bool(out.write(reinterpret_cast<const char*>(q.data()),q.size()*8)),
              "Expected one step");
      return 0;
    }
    require(argc==6 || argc==7 || argc==10 || argc==11 || argc==14,
            "Usage: ot_online MODEL CASE FRAMES STEPS STATE_FILE "
            "[retract | guard-low | retract-low | MESH STRIDE CFL MEMORY [CLOSURE | MAG IT GH GB]]");
    int id=std::stoi(argv[2]), frames=std::stoi(argv[3]), steps=std::stoi(argv[4]);
    require(frames>=1 && frames<=100 && steps>=1 && steps<=1000,"Invalid horizon or steps");
    double setup=cpu();
    Solver s(argv[1],id);
    std::unique_ptr<Closure> closure;
    if(argc==11) closure.reset(new Closure(argv[10],s,id,std::stoi(argv[6])));
    std::unique_ptr<Magnetic> mag;
    if(argc==14) mag.reset(new Magnetic(argv[10],id,std::stoi(argv[6]),std::stoi(argv[11]),
                                       std::stod(argv[12]),std::stod(argv[13])));
    setup=cpu()-setup;
    double start=cpu();
    auto wall=Clock::now();
    std::string failure;
    try {
      if(argc>=10) {
        multirate(s,id,frames,steps,std::stoi(argv[6]),std::stoi(argv[7]),
                  std::stod(argv[8]),std::stod(argv[9]),closure.get(),nullptr,mag.get());
      } else {
        if(argc==7) {
          std::string strategy=argv[6];
          require(strategy=="retract" || strategy=="guard-low" || strategy=="retract-low",
                  "Unknown positivity strategy");
          if(strategy!="retract") s.pressure=s.density=1.e-6;
          s.retract=strategy!="guard-low";
        }
        for(int j=0;j<frames*steps;++j) s.advance(.01/steps);
      }
    } catch(const std::runtime_error &e) { failure=e.what(); }
    double seconds=cpu()-start;
    double elapsed=std::chrono::duration<double>(Clock::now()-wall).count();
    if(failure.empty()) {
      std::ofstream out(argv[5],std::ios::binary);
      require(bool(out.write(reinterpret_cast<const char*>(s.q.data()),s.q.size()*8)),
              "Cannot save state");
    }
    std::cout << std::setprecision(17) << "RESULT " << seconds << " " << elapsed << " "
              << setup << " " << s.stats.time << " " << s.stats.accepted << " "
              << s.stats.retries << " " << s.stats.limited << " " << s.stats.fraction
              << " " << s.stats.minrho << " " << s.stats.minp << " " << s.p << " "
              << s.stats.cycles << " " << s.stats.contractions << " " << s.stats.recovered << " "
              << (failure.empty() ? "ok" : failure);
    if((closure || mag) && failure.empty()) std::cout << " " << s.stats.local_limited << " " << s.stats.local_fraction;
    std::cout << "\n";
    return failure.empty() ? 0 : 2;
  } catch(const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
