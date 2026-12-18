#pragma once
#include <string>
class MeshBlock;
void transfer_init(const std::string &path, int nx, int ny, double cells);
void transfer_stage(MeshBlock *block, double weight);
void transfer_report();
#ifdef SAMPLED_OT
class ParameterInput;
void sample_init(ParameterInput *pin, int width);
void sample_hlld(MeshBlock *block);
void sample_emf(MeshBlock *block);
void sample_report();
#endif
#ifdef HISTORY_OT
bool history_field(MeshBlock *block);
bool history_hydro(MeshBlock *block);
void history_guard(MeshBlock *block);
#endif
