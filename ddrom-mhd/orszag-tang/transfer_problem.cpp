// Uniform, periodic 2-D MHD problem for single-process OpenMP Athena++.
// Binary fields are [rho,mx,my,E,Bx(left),By(bottom)] in C order.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "field/field.hpp"
#include "hydro/hydro.hpp"
#include "parameter_input.hpp"

namespace {
std::vector<Real> data, targets;
int width, stride, saved;
const int fields[] = {IDN, IM1, IM2, IEN};
static_assert(sizeof(Real)==8 && NHYDRO==5 && MAGNETIC_FIELDS_ENABLED, "FP64 MHD required");

Real next_output(MeshBlock *b) {
  Real t = b->ruser_meshblock_data[0](0);
  auto it = std::upper_bound(targets.begin(), targets.end(), t);
  return it == targets.end() ? 1.e9 : *it - t;
}

void copy_field(MeshBlock *b, bool load) {
  int nx = b->block_size.nx1, ny = b->block_size.nx2;
  int x = b->loc.lx1 * nx, y = b->loc.lx2 * ny;
  auto sync = [load](int n, int j, int i, Real &a) {
    Real &v = data[(n * width + j % width)*width + i % width];
    if (load) a = v;
    else v = a;
  };
  auto &f = b->pfield->b;
  auto &u = b->phydro->u;
  if (load) f.x3f.ZeroClear();
  for (int j=0; j<ny; ++j) {
    for (int i=0; i<nx; ++i) {
      int jj=b->js+j, ii=b->is+i;
      for (int k=0; k<4; ++k) sync(k,y+j,x+i,u(fields[k],0,jj,ii));
      if (load) u(IM3,0,jj,ii)=0;
      sync(4,y+j,x+i,f.x1f(0,jj,ii));
      sync(5,y+j,x+i,f.x2f(0,jj,ii));
    }
    if (load) sync(4,y+j,x+nx,f.x1f(0,b->js+j,b->ie+1));
  }
  if (load)
    for (int i=0; i<nx; ++i) sync(5,y+ny,x+i,f.x2f(0,b->je+1,b->is+i));
}

void snapshot(Mesh *m, int index) {
  for (int i=0; i<m->nblocal; ++i) copy_field(m->my_blocks(i), false);
  std::ofstream file("q"+std::to_string(index)+".bin", std::ios::binary);
  file.write(reinterpret_cast<char *>(data.data()), data.size()*sizeof(Real));
  file.close();
  if (!file) throw std::runtime_error("Cannot write MHD state");
  saved=index;
}
}

void Mesh::InitUserMeshData(ParameterInput *pin) {
  width=mesh_size.nx1;
  stride=pin->GetInteger("problem","stride");
  Real dtout=pin->GetReal("problem","save_dt");
  if (mesh_size.nx2!=width || mesh_size.nx3!=1 || adaptive || multilevel ||
      dtout<=0 || stride<1 || pin->GetString("time","integrator")!="vl2")
    throw std::runtime_error("Require uniform square VL2 mesh and positive output strides");
  data.resize(6ULL*width*width);
  std::ifstream file(pin->GetString("problem","ic"),std::ios::binary);
  file.read(reinterpret_cast<char *>(data.data()),data.size()*sizeof(Real));
  if (!file || file.peek()!=EOF) throw std::runtime_error("Invalid initial state");
  for (Real t=dtout; t<tlim-1.e-12; t+=dtout) targets.push_back(t);
  targets.push_back(tlim);
  EnrollUserTimeStepFunction(next_output);
#ifdef SAMPLED_OT
  sample_init(pin,width);
#endif
#ifdef REDUCED_OT
  transfer_init(pin->GetString("problem","model"), block_size.nx1, block_size.nx2,
                width/mesh_size.x1max);
#endif
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *) {
#ifdef HISTORY_OT
  AllocateRealUserMeshBlockDataField(2);
  ruser_meshblock_data[1].NewAthenaArray(7,ncells2,ncells1);
  ruser_meshblock_data[1].ZeroClear();
#else
  AllocateRealUserMeshBlockDataField(1);
#endif
  ruser_meshblock_data[0].NewAthenaArray(1);
  ruser_meshblock_data[0](0)=0;
}

void MeshBlock::ProblemGenerator(ParameterInput *) { copy_field(this,true); }

void MeshBlock::UserWorkInLoop() {
  ruser_meshblock_data[0](0)=pmy_mesh->time+pmy_mesh->dt;
}

void Mesh::UserWorkInLoop() {
  int i=saved+stride;
  if (i<static_cast<int>(targets.size()) && time+dt>=targets[i-1]-1.e-12)
    snapshot(this,i);
}

void Mesh::UserWorkAfterLoop(ParameterInput *) {
  if (time>=tlim-1.e-12) snapshot(this,targets.size());
#ifdef SAMPLED_OT
  sample_report();
#endif
#ifdef REDUCED_OT
  transfer_report();
#endif
}
