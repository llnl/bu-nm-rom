// Space-time sampling for the uniform, planar VL2 predictor. Every corrector
// overwrites the face fluxes and corner EMFs, which are retained in Athena++
// until the next predictor. Unsampled entries are never older than one stage.
#include "transfer_stage.hpp"
#include "athena.hpp"
#include "field/field.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "reconstruct/reconstruction.hpp"
#include <atomic>
#include <iostream>
#include <stdexcept>

namespace {
int band, period, reset;
using Counter=std::atomic<long long>;
Counter faces{0}, corners{0}, all_faces{0}, all_corners{0};

struct Pattern {
  int start;
  bool full;
  explicit Pattern(MeshBlock *b) {
    int n=b->pmy_mesh->ncycle;
    full=n==0 || (reset>0 && n%reset==0);
    // Global coordinates give the same decision at either copy of a seam.
    start=(b->loc.lx2*b->block_size.nx2-b->js-(n-1LL)*band)%period;
  }
  bool edge(int j) const { return full || (start+j+period)%period<band; }
  bool xface(int j) const { return edge(j) || edge(j+1); }
};

// Scratch arrays per OpenMP worker, never shared across MeshBlocks.
struct Line {
  AthenaArray<Real> left, right, other, dx;
  explicit Line(int n):left(NWAVE,n),right(NWAVE,n),other(NWAVE,n),dx(n) {}
};
}

void sample_init(ParameterInput *pin, int width) {
  band=pin->GetInteger("problem","sample_rows");
  period=pin->GetInteger("problem","sample_period");
  reset=pin->GetInteger("problem","sample_reset");
#ifdef HISTORY_OT
  if(band!=0) throw std::runtime_error("Increment reuse requires temporal sampling");
#endif
  if (period<1 || width%period || band<0 || band>period || reset<0 ||
      pin->GetInteger("time","xorder")!=2)
    throw std::runtime_error("Invalid periodic sampling pattern or reconstruction order");
}

void sample_hlld(MeshBlock *b) {
  auto &h=*b->phydro;
  auto &f=*b->pfield;
  const int x=b->is, end=b->ie+1, nx=end-x, ny=b->je-b->js+1;
  const int total=(nx+1)*(ny+2)+(nx+2)*(ny+1);
  all_faces+=total;
  Pattern pattern(b);
  if(pattern.full) {
    h.CalculateFluxes(h.w,f.b,f.bcc,1);
    faces+=total;
    return;
  }
  if(!band) return;
  thread_local Line line(b->ncells1);
  int work=0;
  // A sampled edge needs the two x-normal faces above/below and the
  // two y-normal faces to its left/right, including transverse ghost faces.
  for(int j=b->js-1;j<=b->je+1;++j) {
    if(!pattern.xface(j)) continue;
    b->precon->DonorCellX1(0,j,x-1,end,h.w,f.bcc,line.left,line.right);
    b->pcoord->CenterWidth1(0,j,x,end,line.dx);
    h.RiemannSolver(0,j,x,end,IVX,f.b.x1f,line.left,line.right,h.flux[X1DIR],
                    f.e3_x1f,f.e2_x1f,f.wght.x1f,line.dx);
    work+=nx+1;
  }
  for(int j=b->js;j<=b->je+1;++j) {
    if(!pattern.edge(j)) continue;
    b->precon->DonorCellX2(0,j-1,x-1,end,h.w,f.bcc,line.left,line.other);
    b->precon->DonorCellX2(0,j,x-1,end,h.w,f.bcc,line.other,line.right);
    b->pcoord->CenterWidth2(0,j,x-1,end,line.dx);
    h.RiemannSolver(0,j,x-1,end,IVY,f.b.x2f,line.left,line.right,h.flux[X2DIR],
                    f.e1_x2f,f.e3_x2f,f.wght.x2f,line.dx);
    work+=nx+2;
  }
  faces+=work;
}

void sample_emf(MeshBlock *b) {
  auto &f=*b->pfield;
  auto &w=b->phydro->w;
  const int nx=b->ie-b->is+1, ny=b->je-b->js+1;
  const int total=(nx+1)*(ny+1);
  all_corners+=total;
  Pattern pattern(b);
  if(pattern.full) {
    f.ComputeCornerE(w,f.bcc);
    corners+=total;
    return;
  }
  if(!band) return;
  // In planar MHD the only nonzero EMF is E_z. Reconstruct its sampled
  // values with the same upwind interpolation as Athena++'s 2-D CT kernel.
  auto &wx=f.wght.x1f, &wy=f.wght.x2f;
  auto &ex=f.e3_x1f, &ey=f.e3_x2f;
  auto cell=[&](int j,int i) {
    return w(IVY,0,j,i)*f.bcc(IB1,0,j,i)-w(IVX,0,j,i)*f.bcc(IB2,0,j,i);
  };
  auto blend=[](double w,double a,double b) { return (1-w)*a+w*b; };
  int work=0;
  for(int j=b->js;j<=b->je+1;++j) {
    if(!pattern.edge(j)) continue;
    for(int i=b->is;i<=b->ie+1;++i) {
      double a=cell(j-1,i-1), c=cell(j-1,i), d=cell(j,i-1), g=cell(j,i);
      double l=ey(0,j,i-1), r=ey(0,j,i), lo=ex(0,j-1,i), hi=ex(0,j,i);
      double dl=blend(wy(0,j,i-1),hi-d,lo-a), dr=blend(wy(0,j,i),hi-g,lo-c);
      double db=blend(wx(0,j-1,i),r-c,l-a), dt=blend(wx(0,j,i),r-g,l-d);
      f.e.x3e(0,j,i)=.25*(dl+dr+db+dt+l+r+lo+hi);
    }
    work+=nx+1;
  }
  corners+=work;
}

void sample_report() {
  // All counters include transverse ghost work and duplicated block seams.
  // The full PLM corrector always costs exactly one complete face/edge pass.
  std::cout<<"predictor_faces="<<faces.load()<<" full_faces="<<all_faces.load()
           <<" predictor_edges="<<corners.load()<<" full_edges="<<all_corners.load()
           <<std::endl;
}

#ifdef HISTORY_OT
// In this variant the temporal sample is the entire accepted residual,
// including the patch projection and curl, divided by its own step length.
// VL2 has just restored the n-th state into the working register. Save it
// before updating, including both copies of each shared high-side face.
bool history_field(MeshBlock *b) {
  auto &old=b->ruser_meshblock_data[1];
  auto &field=b->pfield->b;
  bool reuse=!Pattern(b).full;
  double scale=reuse ? .5*b->pmy_mesh->dt/old(6,0,0) : 0.;
  for(int v=0;v<2;++v) {
    auto &f=v==0 ? field.x1f : field.x2f;
    for(int j=b->js;j<=b->je+(v==1);++j) for(int i=b->is;i<=b->ie+(v==0);++i) {
      double x=f(0,j,i);
      if(reuse) f(0,j,i)=x+scale*(x-old(4+v,j,i));
      old(4+v,j,i)=x;
    }
  }
  return reuse;
}

bool history_hydro(MeshBlock *b) {
  auto &old=b->ruser_meshblock_data[1];
  auto &u=b->phydro->u;
  bool reuse=!Pattern(b).full;
  double scale=reuse ? .5*b->pmy_mesh->dt/old(6,0,0) : 0.;
  old(6,0,0)=b->pmy_mesh->dt;
  const int vars[]={IDN,IM1,IM2,IEN};
  for(int v=0;v<4;++v) for(int j=b->js;j<=b->je;++j) for(int i=b->is;i<=b->ie;++i) {
    double x=u(vars[v],0,j,i);
    if(reuse) u(vars[v],0,j,i)=x+scale*(x-old(v,j,i));
    old(v,j,i)=x;
  }
  if(reuse) history_guard(b);
  return reuse;
}
#endif
