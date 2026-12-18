"""Build an isolated OpenMP Athena++ and its intrusive VL2 variant."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile

from build import BUILD, HERE, VORTEX_REV, VORTEX_DIGEST


def build(archive, jobs, omp, reduced=False, sampled=False, history=False):
    sampled = sampled or history
    out = BUILD / "transfer"
    out.mkdir(exist_ok=True, parents=True)
    source = out / f"athena-{VORTEX_REV}"
    mac = sys.platform == "darwin"
    if not (source / "Makefile").is_file():
        if hashlib.sha256(archive.read_bytes()).hexdigest() != VORTEX_DIGEST:
            raise ValueError("Require the pinned MHD Athena++ archive")
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter="data")
        args = ["--cxx=clang++-apple" if mac else "--cxx=g++"]
        if omp:
            args += [f"--include={omp}/include", f"--lib_path={omp}/lib",
                     f"--cflag=-Wl,-rpath,{omp}/lib"]
        subprocess.run([sys.executable, "configure.py", "--prob=orszag_tang", "-b",
                        "--flux=hlld", "-omp", *args], cwd=source, check=True)
    for subdir in ("obj", "bin"):
        (source / subdir).mkdir(exist_ok=True)
    subprocess.run(["make", "-sj", str(jobs)], cwd=source, check=True)
    skip = {"orszag_tang.o"}
    sources = [HERE / "transfer_problem.cpp"]
    opts = ["clang++", "-Xpreprocessor", "-fopenmp"] if mac else ["g++", "-fopenmp"]
    if omp:
        opts += [f"-I{omp}/include", f"-L{omp}/lib", f"-Wl,-rpath,{omp}/lib"]
    if reduced or sampled:
        skip.add("time_integrator.o")
        file = source / "src/task_list/time_integrator.cpp"
        code = file.read_text()
        marker = "ph->AddFluxDivergence(wght, ph->u);"
        if code.count(marker) != 1:
            raise RuntimeError("Unrecognized integrator")
        variant = out / ("sampled_vl2.cpp" if sampled else "reduced_vl2.cpp")
        if history:
            variant = out / "history_vl2.cpp"
        # Wait for the CT update so the stage limiter sees the correct face field.
        task = "AddTask(INT_HYD, CALC_HYDFLX);"
        if code.count(task) != 1:
            raise RuntimeError("Unrecognized Athena++ task graph")
        code = code.replace(task, "AddTask(INT_HYD, (CALC_HYDFLX|INT_FLD));")
        if sampled:
            # Route only the first-stage Riemann and corner integrations through
            # the sampler. Leave the corrector, CT curl and EMF exchange intact.
            for old,new in [
                ("phydro->CalculateFluxes(phydro->w,  pfield->b,  pfield->bcc, 1);",
                 "sample_hlld(pmb);"),
                ("pmb->pfield->ComputeCornerE(pmb->phydro->w,  pmb->pfield->bcc);",
                 "if (stage==1) sample_emf(pmb); else "
                 "pmb->pfield->ComputeCornerE(pmb->phydro->w, pmb->pfield->bcc);")]:
                if code.count(old)!=1:
                    raise RuntimeError("Unrecognized VL2 sampling site")
                code=code.replace(old,new)
            sources.append(HERE/"transfer_sampling.cpp")
            opts += ["-DSAMPLED_OT"]
        update="transfer_stage(pmb, wght);"
        if history:
            opts += ["-DHISTORY_OT"]
            ct="pf->CT(stage_wghts[stage-1].beta*pmb->pmy_mesh->dt, pf->b);"
            if code.count(ct)!=1:
                raise RuntimeError("Unrecognized CT update")
            code=code.replace(ct,"if (stage!=1 || !history_field(pmb)) "+ct)
            update="if (stage!=1 || !history_hydro(pmb)) "+update
        variant.write_text(code.replace(marker,update))
        sources.extend([variant, HERE / "transfer_stage.cpp"])
        opts += ["-I", file.parent, "-include", HERE / "transfer_stage.hpp", "-DREDUCED_OT"]
        opts += ["-framework", "Accelerate", "-Wno-deprecated-declarations"] if mac else ["-lopenblas"]
    objs = sorted(p for p in (source / "obj").glob("*.o") if p.name not in skip)
    binary = out / ("sampled" if sampled else "ddfem" if reduced else "native")
    if history:
        binary=out/"history"
    subprocess.run([*opts, "-O3", "-std=c++17", "-I", source / "src", *sources,
                    *objs, "-lomp" if mac else "-lgomp", "-o", binary], check=True)
    print(binary)
    if sampled and (out/"map.so").exists():
        return
    subprocess.run(["clang++" if mac else "g++", "-O3", "-std=c++17", "-fPIC",
                    "-dynamiclib" if mac else "-shared", HERE/"transfer_map.cpp",
                    "-o",out/"map.so"],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BUILD/"athena-vortex.tar.gz")
    parser.add_argument("--omp", type=Path, help="prefix containing include/omp.h and lib/libomp")
    parser.add_argument("-j", type=int, default=6)
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--sampled", action="store_true",help="build the sampled DDFEM solver separately")
    parser.add_argument("--history", action="store_true",help="reuse accepted reduced increments in time")
    args = parser.parse_args()
    build(args.archive, args.j, args.omp, args.reduced,args.sampled,args.history)
