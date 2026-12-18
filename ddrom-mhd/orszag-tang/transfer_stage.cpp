// Patch Petrov-Galerkin solve of the Athena++ predictor and corrector.
// The four conservative patch means and constrained-transport faces are exact.
#include "transfer_stage.hpp"
#include "ot_network.hpp"
#include "athena.hpp"
#include "field/field.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include <atomic>
#include <iostream>

namespace {
using dd::Vec;
using dd::require;
struct Trial {
  int p, rank, width, batch;
  double tolerance;
  Vec modes;
  dd::Graph graph;
} model;
std::atomic<long long> stages{0}, rejected{0}, unsafe{0}, floors{0}, limited{0};
std::atomic<double> min_rho{1.e99}, min_pressure{1.e99};
void minimum(std::atomic<double> &value, double x) {
  double old=value.load();
  while(old>x && !value.compare_exchange_weak(old,x)) {}
}
constexpr int conserved[4]={IDN,IM1,IM2,IEN};

// If even the uncompressed stage violates positivity, contract all hydro
// fluctuations toward a common velocity and gas pressure, retaining the local
// magnetic energy. This line segment preserves each of the four patch means.
bool contract(MeshBlock *block, int y, int x, const double *avg, double &rmin, double &pmin) {
  auto &u=block->phydro->u;
  auto &b=block->pfield->b;
  const int p=model.p;
  Vec mag(p*p);
  double sum=0;
  for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
    double bx=.5*(b.x1f(0,y+j,x+i)+b.x1f(0,y+j,x+i+1));
    double by=.5*(b.x2f(0,y+j,x+i)+b.x2f(0,y+j+1,x+i));
    sum+=(mag[j*p+i]=.5*(bx*bx+by*by));
  }
  double mean_mag=sum/(p*p);
  for(double theta=.5;theta>1.e-10;theta*=.5) {
    rmin=pmin=1.e99;
    bool valid=true;
    for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
      double q[4];
      for(int v=0;v<4;++v) {
        double base=avg[v]+(v==3 ? mag[j*p+i]-mean_mag : 0.);
        q[v]=base+theta*(u(conserved[v],0,y+j,x+i)-base);
      }
      double pressure=(2*(q[3]-mag[j*p+i])-(q[1]*q[1]+q[2]*q[2])/q[0])/3;
      rmin=std::min(rmin,q[0]);
      pmin=std::min(pmin,pressure);
      valid &= q[0]>1.e-8 && pressure>1.e-8;
    }
    if(!valid) continue;
    for(int v=0;v<4;++v) for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
      double base=avg[v]+(v==3 ? mag[j*p+i]-mean_mag : 0.);
      double &value=u(conserved[v],0,y+j,x+i);
      value=base+theta*(value-base);
    }
    return true;
  }
  return false;
}
}

void transfer_init(const std::string &path, int nx, int ny, double cells) {
  dd::Reader in(path.c_str(),"OTVL2001");
  int p=model.p=in.integer(2,32);
  require(nx%p==0 && ny%p==0 && cells>=p,"MeshBlock incompatible with local trial space");
  int d=4*p*p;
  int r=model.rank=in.integer(1,d-4);
  int k=model.width=in.integer(r,d-4);
  int layers=in.integer(0,8), activation=in.integer(0,3);
  model.batch=nx*ny/(p*p);
  model.tolerance=in.get<double>();
  require(model.tolerance>=0 && model.tolerance<=2,"Invalid enrichment tolerance");
  model.modes=in.read(k*d);
  model.graph.load(in,r,k,layers,activation);
  require(in.f.peek()==EOF,"Trailing model data");
  for(int l=0;l<k;++l) {
    for(int v=0;v<4;++v) {
      double sum=0;
      for(int i=0;i<p*p;++i) sum+=model.modes[l*d+v*p*p+i];
      require(std::abs(sum)<1.e-9,"Nonconservative patch mode");
    }
    for(int h=0;h<=l;++h) {
      double gram=cblas_ddot(d,&model.modes[l*d],1,&model.modes[h*d],1);
      require(std::abs(gram-(l==h))<1.e-9,"Non-orthogonal patch modes");
    }
  }
}

void transfer_stage(MeshBlock *block, double weight) {
  auto &hydro=*block->phydro;
  auto &u=hydro.u;
  auto &b=block->pfield->b;
  // In explicit VL2 the stage defect is U - a, a=U^n+weight*L(U_previous).
  // Assemble a using the native HLLD fluxes from the preceding decoded stage.
  hydro.AddFluxDivergence(weight,u);
  const int p=model.p, area=p*p, d=4*area, r=model.rank, k=model.width;
  const int m=model.batch, cols=block->block_size.nx1/p;
  thread_local Vec rhs, mean, z, decoded;
  rhs.resize(m*d); mean.resize(m*4); z.resize(m*r); decoded.resize(m*d);
  for(int t=0;t<m;++t) {
    int y=block->js+t/cols*p, x=block->is+t%cols*p;
    for(int v=0;v<4;++v) {
      double sum=0, *a=&rhs[t*d+area*v];
      for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
        a[j*p+i]=u(conserved[v],0,y+j,x+i);
        sum+=a[j*p+i];
      }
      double avg=mean[4*t+v]=sum/area;
      for(int i=0;i<area;++i) a[i]-=avg;
    }
  }
  // The POD test equations give z=V^T a even for the nonlinear graph,
  // since the graph output lives in the orthogonal complement of V.
  cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,r,d,1.,
              rhs.data(),d,model.modes.data(),d,0.,z.data(),r);
  Vec lifted;
  if (k>r) lifted=model.graph.lift(z,m,nullptr);
  cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,d,k,1.,
              k>r ? lifted.data() : z.data(),k,model.modes.data(),d,0.,decoded.data(),d);
  int enrich=0, inadmissible=0, bad=0;
  double lowest_rho=1.e99, lowest_p=1.e99;
  for(int t=0;t<m;++t) {
    int y=block->js+t/cols*p, x=block->is+t%cols*p;
    double err=0, norm=0;
    const double *a=&rhs[t*d];
    double *q=&decoded[t*d];
    for(int i=0;i<d;++i) {
      double e=q[i]-a[i];
      err+=e*e; norm+=a[i]*a[i];
    }
    bool accurate=err<=model.tolerance*model.tolerance*norm+1.e-28;
    for(int v=0;v<4;++v) for(int i=0;i<area;++i)
      q[v*area+i]+=mean[4*t+v];
    bool ok=true, raw_ok=true;
    double rho_min=1.e99, p_min=1.e99, raw_rho_min=1.e99, raw_p_min=1.e99;
    for(int j=0;j<p;++j) for(int i=0;i<p;++i) {
      int l=j*p+i, jj=j+y, ii=i+x;
      double rho=q[l], mx=q[l+area], my=q[l+2*area];
      double bx=.5*(b.x1f(0,jj,ii)+b.x1f(0,jj,ii+1));
      double by=.5*(b.x2f(0,jj,ii)+b.x2f(0,jj+1,ii));
      double r0=u(IDN,0,jj,ii), mx0=u(IM1,0,jj,ii), my0=u(IM2,0,jj,ii);
      double mag=bx*bx+by*by;
      double p0=(2*u(IEN,0,jj,ii)-mag-(mx0*mx0+my0*my0)/r0)/3;
      double pr=(2*q[l+3*area]-mag-(mx*mx+my*my)/rho)/3;
      raw_rho_min=std::min(raw_rho_min,r0);
      raw_p_min=std::min(raw_p_min,p0);
      rho_min=std::min(rho_min,rho);
      p_min=std::min(p_min,pr);
      ok &= std::abs(rho-r0)<=.15*r0 && std::abs(pr-p0)<=.2*p0 && pr>.04;
      raw_ok &= r0>1.e-8 && p0>1.e-8;
    }
    // Enrich the entire patch to the identity space at shocks or if
    // a projection loses admissibility. This preserves all four means.
    if(!raw_ok) {
      ok=false;
      if(contract(block,y,x,&mean[4*t],raw_rho_min,raw_p_min)) ++limited;
      else ++bad;
    }
    lowest_rho=std::min(lowest_rho,accurate && ok ? rho_min : raw_rho_min);
    lowest_p=std::min(lowest_p,accurate && ok ? p_min : raw_p_min);
    if(!accurate) { ++enrich; continue; }
    if(!ok) { ++inadmissible; continue; }
    for(int v=0;v<4;++v) for(int j=0;j<p;++j) for(int i=0;i<p;++i)
      u(conserved[v],0,y+j,x+i)=q[v*area+j*p+i];
  }
  stages.fetch_add(m,std::memory_order_relaxed);
  rejected.fetch_add(enrich,std::memory_order_relaxed);
  unsafe.fetch_add(inadmissible,std::memory_order_relaxed);
  floors.fetch_add(bad,std::memory_order_relaxed);
  minimum(min_rho,lowest_rho);
  minimum(min_pressure,lowest_p);
}

#ifdef HISTORY_OT
static std::atomic<long long> reused{0};
void history_guard(MeshBlock *block) {
  const int p=model.p;
  auto &u=block->phydro->u;
  auto &f=block->pfield->b;
  double rho=1.e99, pr=1.e99;
  for(int y=block->js;y<=block->je;y+=p) for(int x=block->is;x<=block->ie;x+=p) {
    bool safe=true;
    double rmin=1.e99, pmin=1.e99;
    for(int j=y;j<y+p;++j) for(int i=x;i<x+p;++i) {
      double r=u(IDN,0,j,i), mx=u(IM1,0,j,i), my=u(IM2,0,j,i);
      double bx=.5*(f.x1f(0,j,i)+f.x1f(0,j,i+1));
      double by=.5*(f.x2f(0,j,i)+f.x2f(0,j+1,i));
      double p0=(2*u(IEN,0,j,i)-bx*bx-by*by-(mx*mx+my*my)/r)/3;
      safe &= r>1.e-8 && p0>1.e-8;
      rmin=std::min(rmin,r);
      pmin=std::min(pmin,p0);
    }
    if(!safe) {
      double avg[4]={};
      for(int v=0;v<4;++v) {
        for(int j=y;j<y+p;++j) for(int i=x;i<x+p;++i) avg[v]+=u(conserved[v],0,j,i);
        avg[v]/=p*p;
      }
      if(contract(block,y,x,avg,rmin,pmin)) ++limited;
      else ++floors;
    }
    rho=std::min(rho,rmin);
    pr=std::min(pr,pmin);
  }
  minimum(min_rho,rho);
  minimum(min_pressure,pr);
  reused+=model.batch;
}
#endif

void transfer_report() {
#ifdef HISTORY_OT
  std::cout<<"reused_stages="<<reused.load()<<std::endl;
#endif
  std::cout<<"patch_stages="<<stages.load()<<" enriched="<<rejected.load()
           <<" inadmissible="<<unsafe.load()<<" bad_states="<<floors.load()
           <<" limited="<<limited.load()<<" min_density="<<min_rho.load()
           <<" min_pressure="<<min_pressure.load()<<std::endl;
}
