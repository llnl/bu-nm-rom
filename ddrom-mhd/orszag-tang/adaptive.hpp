#pragma once

// One terminal intrusive correction. Use the sampled VL2 spatial residual of the
// lifted predictor to fit training directions, then decode the updated DD codes.
namespace dd {
struct Options {
  std::string model,bank;
  int budget,policy,clip;
  double gh,gb,ridge,blend,gain,local;

  void read(std::istream &f) {
    require(bool(f>>model>>bank>>gh>>gb>>budget>>policy>>ridge>>clip>>blend>>gain>>local),
            "Incomplete adaptive plan");
    require(budget>=0 && budget<=512 && (policy==0 || policy==1) && ridge>0 && ridge<=10 &&
            (clip==0 || clip==1) && blend>=0 && blend<=1 && gain>=0 && gain<=3 &&
            local>=0 && local<=2 && (budget || (!gain && !local)),"Invalid weighting options");
  }
};

struct Adaptive : Magnetic {
  Options opt;
  int side,count,ns=0;
  static constexpr int nd=5;
  Vec rs,ts,templates,truth,prior;
  std::vector<int> pool;
  std::vector<Layer> weights;
  std::unique_ptr<Patch> pred,corr;
  uint64_t fingerprint=0;
  double update2=0.;
  Adaptive(const Options &opt,int id,int m)
    :Magnetic(opt.model.c_str(),id,m,-1,opt.gh,opt.gb,true),opt(opt),
     side((n+p-1)/p),count(side*side) {
    if(!opt.budget) return;
    Reader f(opt.bank.c_str(),"OTRW0001");
    require(f.integer(4,64)==p,"Bank patch mismatch");
    f.integer(16,512);
    ns=f.integer(opt.budget,std::min(count,512));
    f.integer(nd,nd);
    f.integer(0,3);
    for(int i=0;i<nd;++i) require(f.integer(0,120)!=id,"Case belongs to residual training set");
    std::vector<bool> seen(count);
    for(int i=0;i<ns;++i) {
      int j=f.integer(0,count-1);
      require(!seen[j],"Repeated window");
      seen[j]=true;
      pool.push_back(j);
    }
    rs=f.read(96); ts=f.read(48);
    for(double v:rs) require(v>0,"Invalid residual units");
    for(double v:ts) require(v>0,"Invalid latent units");
    int width=nf+48+96;
    for(int out:{128,128,48}) {
      weights.push_back({width,out,f.read(width*out),f.read(out)});
      width=out;
    }
    templates=f.read(nd*ns*96);
    truth=f.read(nd*count*48);
    prior=f.read(nd*count*48);
    require(f.f.peek()==EOF,"Trailing residual data");
    pred.reset(new Patch(config(9,9,n).c_str()));
    corr.reset(new Patch(config(4,4,n).c_str()));
  }

  void adapt(const Vec &b,const Vec &x,Vec &z) {
    int h=opt.budget;
    std::vector<int> order(ns),origins(2*h);
    std::iota(order.begin(),order.end(),0);
    if(opt.policy) {
      Vec energy(ns);
      for(int a=0;a<ns;++a) for(int l=0;l<48;++l) {
        double v=z[pool[a]*48+l];
        energy[a]+=v*v;
      }
      std::stable_sort(order.begin(),order.end(),[&](int i,int j){return energy[i]>energy[j];});
    }
    for(int a=0;a<h;++a) {
      int t=pool[order[a]];
      origins[2*a]=(t/side*n/side+p/2-2)%n;
      origins[2*a+1]=(t%side*n/side+p/2-2)%n;
      fingerprint=fingerprint*1000003u+t+1;
    }
    Vec rhs(h*96),mat(h*96*nd);
    constexpr double dt=.01/64;
    auto error=ot_windows(pred.get(),corr.get(),b.data(),n,n,origins.data(),h,dt,rhs.data());
    if(error) throw std::runtime_error(error);
    for(int a=0;a<h;++a) for(int l=0;l<96;++l) {
      int j=a*96+l;
      rhs[j]*=dt/rs[l];
      for(int i=0;i<nd;++i) mat[j*nd+i]=templates[(i*ns+order[a])*96+l];
    }
    Vec dz(z.size());
    if(opt.gain) {
      LeastSquares ls{nd,h*96,opt.ridge,{}};
      ls.factor(mat);
      Vec w=ls.solve(mat,rhs);
      for(int i=0;i<nd;++i) {
        double alpha=opt.gain*(opt.clip?std::clamp(w[i],0.,1.):w[i]);
        for(size_t j=0;j<z.size();++j) {
          size_t a=i*z.size()+j;
          dz[j]+=alpha*(truth[a]-prior[a]+opt.blend*(prior[a]-z[j]));
        }
      }
    }
    if(opt.local) {
      constexpr int width=nf+48+96;
      Vec features(2*h*width);
      for(int a=0;a<h;++a) {
        int t=pool[order[a]];
        double *v=features.data()+a*width;
        std::copy_n(x.data()+t*nf,nf,v);
        for(int j=0;j<48;++j) v[nf+j]=z[t*48+j]/ts[j];
        std::copy_n(v,nf+48,v+h*width);
        std::copy_n(rhs.data()+a*96,96,v+nf+48);
      }
      Vec y=network(std::move(features),2*h,weights,1);
      for(int a=0;a<h;++a) for(int j=0;j<48;++j)
        dz[pool[order[a]]*48+j]+=opt.local*(y[a*48+j]-y[(a+h)*48+j]);
    }
    for(size_t j=0;j<z.size();++j) {
      z[j]+=dz[j];
      if(int(j%48)<r) update2+=dz[j]*dz[j];
    }
  }

  Vec solve(const Vec &b,Stats &stats) {
    Vec x=features(b,1.);
    Vec z=network(x,count,layers,activation);
    if(opt.budget) adapt(b,x,z);
    for(int t=0;t<count;++t) for(int l=0;l<r;++l) z[t*r+l]=z[t*48+l];
    z.resize(count*r);
    return correct(b,reconstruct(z,count),stats);
  }
};

// Each plan line is timed independently. A '-' trace runs a standalone forecast
// including the complete trajectory, with the same lift and endpoint operators.
void run_adaptive(int id,int mesh,double cfl,const std::string &trace,const char *plan,
                  const std::string &folder) {
  require(id>=0 && id<=120 && mesh>=16 && mesh<=512 && mesh%2==0,"Invalid adaptive case");
  std::unique_ptr<History> hist;
  if(trace!="-") hist.reset(new History(trace.c_str(),mesh,id,cfl));
  std::ifstream stream(plan);
  require(bool(stream),"Missing adaptive plan");
  int index,expected=0;
  while(stream>>index) {
    require(index==expected++,"Incorrect plan order");
    Options opt;
    opt.read(stream);
    double setup=cpu();
    Adaptive model(opt,id,mesh);
    setup=cpu()-setup;
    auto start=Clock::now();
    double c=cpu();
    try {
      Macro macro(mesh,id,cfl);
      if(hist) {
        macro.state=hist->snapshots.back();
        macro.cycles=hist->cycles;
        macro.recovered=hist->recovered;
      } else for(int i=1;i<=100;++i) macro.advance(.01*i);
      Transfer lift(mesh,512,512);
      Vec b(6*512*512);
      lift.lift(macro.full(),b);
      Stats stats;
      Vec q=model.solve(b,stats);
      double bounds[2];
      require(ot_minimum(q.data(),512,512,gas_gamma,bounds) && bounds[0]>0 && bounds[1]>0,
              "Nonpositive adaptive solution");
      double cost=cpu()-c;
      double wall=std::chrono::duration<double>(Clock::now()-start).count();
      std::ofstream out(folder+"/"+std::to_string(index)+".bin",std::ios::binary);
      require(bool(out.write(reinterpret_cast<const char*>(q.data()),q.size()*8)),"Cannot save solution");
      std::cout<<std::setprecision(17)<<"ADAPT "<<index<<" "<<(hist?hist->seconds:0.)<<" "<<cost
          <<" "<<setup<<" "<<(hist?hist->wall:0.)+wall<<" "<<macro.cycles<<" "<<macro.recovered
          <<" "<<bounds[0]<<" "<<bounds[1]<<" "<<stats.local_limited<<" "<<stats.local_fraction
          <<" "<<model.fingerprint<<" "<<model.update2<<"\n";
    } catch(const std::runtime_error &e) {
      std::cout<<"FAIL "<<index<<" "<<e.what()<<"\n";
    }
  }
  require(expected && stream.eof(),"Bad adaptive plan");
}
} // namespace dd
