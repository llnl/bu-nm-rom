# run_NS_ddrom_single.py
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import re
import json
import pickle
import numpy as np

from NS_ddrom_core import (
    DDPartition,
    make_linear_manifold_with_dir_subnets,
    build_np_sp_AE_with_dir_subnets,
    build_np_dense_AE_with_dir_subnets,
    build_np_MoE_with_dir_subnets,
    VarSeparatedManifoldPack,
    run_ddrom_case,
)

# def _load_ksub_models(
#     ksub_dir: str,
#     fields,
#     r_by_fields,
#     K=None,
# ) -> dict:
    
#     r_by_field = r_by_fields
#     out = {}

#     for field in fields:
#         r = int(r_by_field[field])
#         if K is None:
#             pat = re.compile(rf"^ksub_{field}_K\d+_r{r}__final\.pkl$")
#         else:
#             pat = re.compile(rf"^ksub_{field}_K{K}_r{r}__sweep\.pkl$")
#         files = [f for f in os.listdir(ksub_dir) if pat.match(f)]
#         if not files:
#             raise FileNotFoundError(f"ksub model not found: field={field}, r={r}")
#         path = os.path.join(ksub_dir, sorted(files)[0])
#         # print(path)
#         with open(path, "rb") as fp:
#             d = pickle.load(fp)
#         out[field] = {"mus": d["mus"], "Phis": d["Phis"]}

#         # Testing: repeat mus and Phis to make artificially lager ksub
#         # mus0 = d["mus"][:1] 
#         # Phi0 = d["Phis"][:1]    
#         # out[field]["mus"] = np.concatenate([d["mus"], np.repeat(mus0, 11, axis=0)], axis=0)
#         # out[field]["Phis"] = np.concatenate([d["Phis"], np.repeat(Phi0, 11, axis=0)], axis=0)

#     return out
def _load_kclus_models(kclus_dir: str, fields, r_by_fields=None, e_by_fields=None, K=None, stage=None) -> dict:
    out = {}

    # stage: None -> (K is None ? final : sweep), else use provided
    if stage is None:
        stage = "final" if K is None else "sweep"
    if stage not in ("final", "sweep"):
        raise ValueError("stage must be one of: None, 'final', 'sweep'")

    # require exactly one of r_by_fields / e_by_fields
    if (r_by_fields is None) == (e_by_fields is None):
        raise ValueError("Provide exactly one of r_by_fields or e_by_fields.")

    Kpat = r"\d+" if K is None else str(int(K))

    for field in fields:
        if r_by_fields is not None:
            tag = f"r{int(r_by_fields[field])}"
        else:
            e = str(e_by_fields[field]).strip()
            if e.startswith("e"):
                e = e[1:]
            tag = f"e{e}"

        pat = re.compile(rf"^kcluster_{field}_K{Kpat}_{tag}__{stage}\.pkl$")
        files = [f for f in os.listdir(kclus_dir) if pat.match(f)]
        if not files:
            raise FileNotFoundError(f"kcluster model not found: field={field}, tag={tag}, K={K}, stage={stage}")

        path = os.path.join(kclus_dir, sorted(files)[0])
        print(path)
        with open(path, "rb") as fp:
            d = pickle.load(fp)

        rec = {"mus_feat": d["mus_feat"], "mu_next": d["mu_next"], "Phis": d["Phis"]}

        # energy-based: representative r = mean(Phi.shape[1])
        if e_by_fields is not None:
            rec["r_eff"] = int(np.mean([Phi.shape[1] for Phi in d["Phis"]]))
            rec["energy"] = float(tag[1:])

        out[field] = rec

    return out


def _load_pod_manifold(*, part: DDPartition, pod_dir: str, field: str, r_target: int):
    rows_by_dir = part.lidx_template_by_dir

    # Strictly match filenames of the form pod_u_r5.pkl.
    pat = re.compile(rf"^pod_{re.escape(field)}_r(\d+)\.pkl$")

    matches = []
    for f in os.listdir(pod_dir):
        m = pat.match(f)
        if m is None:
            continue
        r = int(m.group(1))
        if r == int(r_target):
            matches.append(os.path.join(pod_dir, f))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Cannot find POD pickle for field='{field}', r={r_target} under: {pod_dir}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous POD pickles for field='{field}', r={r_target} under: {pod_dir}\n"
            f"Matches:\n  " + "\n  ".join(matches)
        )

    fname = matches[0]
    with open(fname, "rb") as fp:
        d = pickle.load(fp)

    Phi = np.asarray(d["Phi"])
    mu = np.asarray(d.get("mu", np.zeros(Phi.shape[0])))
    r = int(d.get("r", r_target))  # Use a fallback; r in the file may differ from r in its name.
    if r != int(r_target):
        # Replace this warning with a raise for stricter validation if desired.
        print(f"[WARN] POD file r={r} != requested r_target={r_target}: {fname}")

    mani = make_linear_manifold_with_dir_subnets(Phi, mu, rows_by_dir)
    return mani, r

def _load_ae_manifold(*, part: DDPartition, ae_dir: str, field: str, z_target: int):
    rows_by_dir = part.lidx_template_by_dir

    # Parse z from filenames of the form ae_p_..._z5_..._AE_scaled.pkl.
    # - field is fixed in the leading ae_{field}_ prefix.
    # - Parse z with the pattern _z(\d+)_.
    # - The suffix is fixed to _AE_scaled.pkl (plain .pkl files could be allowed if desired).
    pat = re.compile(
        rf"^ae_{re.escape(field)}_.*_z(\d+)_.*_AE_scaled\.pkl$"
    )
    matches = []
    for f in os.listdir(ae_dir):
        m = pat.match(f)
        if m is None:
            continue
        z = int(m.group(1))
        if z == int(z_target):
            matches.append(os.path.join(ae_dir, f))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Cannot find AE pickle for field='{field}', z={z_target} under: {ae_dir}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous AE pickles for field='{field}', z={z_target} under: {ae_dir}\n"
            f"Matches:\n  " + "\n  ".join(matches)
        )

    ae_file_path = matches[0]

    mani, r = build_np_sp_AE_with_dir_subnets(ae_file_path, rows_by_dir)

    # Sanity check: normally r should equal z_target.
    if int(r) != int(z_target):
        print(f"[WARN] AE returned r={r} != requested z_target={z_target}: {ae_file_path}")

    return mani, int(r)

def _load_aeDense_manifold(*, part: DDPartition, ae_file_path: str):
    rows_by_dir = part.lidx_template_by_dir

    mani, r = build_np_dense_AE_with_dir_subnets(ae_file_path, rows_by_dir)

    return mani, int(r)

def _load_moe_manifold(*, part: DDPartition, moe_file_path: str):
    rows_by_dir = part.lidx_template_by_dir

    mani, r = build_np_MoE_with_dir_subnets(moe_file_path, rows_by_dir)

    return mani, int(r)

def _load_field_manifold(
    *, part: DDPartition, kind: str, model_dir: str, field: str, latent_dim: int
):
    kind = str(kind).lower()
    if kind == "pod":
        return _load_pod_manifold(part=part, pod_dir=model_dir, field=field, r_target=int(latent_dim))
    if kind == "ae":
        return _load_ae_manifold(part=part, ae_dir=model_dir, field=field, z_target=int(latent_dim))
    raise ValueError(f"Unknown kind='{kind}' for field='{field}' (expected 'pod', 'ae')")


def main():
    nsub_x=15; nsub_y=15

    a=np.load(f"../bench/cases/angles_test_{nsub_x:02d}x{nsub_y:02d}_y90_pm10_sobol.npy")
    # b=np.load(f"../bench/cases/sparsity_test_{nsub_x:02d}x{nsub_y:02d}_p075_sig1.npy")
    # c=np.load(f"../bench/cases/jitter_test_{nsub_x:02d}x{nsub_y:02d}_u02_sobol.npy")
    # d=np.load(f"../bench/cases/forces_test_{nsub_x:02d}x{nsub_y:02d}.npy")

    angles_deg=a[0]
    sparsity=None
    jitter=None
    forces=None
    
    for ru, rv, rp in [(46,42,37)]:
    # for energy in [0.99]:
        # for solver in ["pcg", "dense", "sparse"]:
        for solver in ["pcg"]:
            print(f"u_dim={ru}, v_dim={rv}, p_dim={rp}, solver={solver}")
            # print(f"energy={energy}, solver={solver}")

            # out_dir = f"../results_ddrom_sparsity_jitter_test_{nsub_x}x{nsub_y}_ae_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            out_dir = f"../results_ddrom_test_{nsub_x}x{nsub_y}_pod_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            # out_dir = f"../results_ddrom_sparsity_jitter_test_{nsub_x}x{nsub_y}_kclus_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            # out_dir = f"../results_ddrom_sparsity_jitter_test_{nsub_x}x{nsub_y}_pod_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            # out_dir = f"../results_ddrom_sparsity_jitter_test_{nsub_x}x{nsub_y}_kclusEn_e{energy}_{solver}_single_threading"
            # out_dir = f"../results_ddrom_forces_test_{nsub_x}x{nsub_y}_kclus_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            # out_dir = f"../results_ddrom_forces_test_{nsub_x}x{nsub_y}_aeDense_u{ru}_v{rv}_p{rp}_{solver}_single_threading"
            os.makedirs(out_dir, exist_ok=True)

            # -----------------------
            # (2) config (keys read by ddrom_case)
            # -----------------------
            config = {
                "nx": 40*nsub_x,
                "ny": 40*nsub_y,
                "Lx": 1.0*nsub_x,
                "Ly": 1.0*nsub_y,
                "nt": 2,
                "dt": 1e-1,
                "save_every": 1,
                "nu": 1e-4,
                "tau": 1e-4 * (1.0*nsub_x/(40*nsub_x-1)) ** 2,
                "nsub_x": nsub_x,
                "nsub_y": nsub_y,
                "center_box": (0.4, 0.6, 0.4, 0.6),
                "smooth": ("gaussian", 0.06),
                "apply_time_decay": True,
                "make_animation": True,
                "solver": solver,          # "dense" / "sparse"/ "cg"
                "linesearch": False,
                "backend": None,            # None / "threading" / "mp_shm"
                "threads": None,            # int
                "threadpool": None,         # int (threadpoolctl)
                # pressure mean weak constraint
                "pmean_penalty": 1.0,
                "pmean_target": 0.0,
            }

            print(
                f"[RUN] DDROM single case | "
                f"nsub=({config['nsub_x']},{config['nsub_y']})"
            )

            # -----------------------
            # (3) Create the partition first, then construct the manifold.
            # -----------------------
            part = DDPartition(config["nx"], config["ny"], config["nsub_x"], config["nsub_y"])
            # spec = {
            #     "u": {"kind": "ae",  "dir": "../ddrom/models/nsub_03x03/ae",  "dim": ru},
            #     "v": {"kind": "ae",  "dir": "../ddrom/models/nsub_03x03/ae",  "dim": rv},
            #     "p": {"kind": "ae",  "dir": "../ddrom/models/nsub_03x03/ae",  "dim": rp},
            # }
            spec = {
                "u": {"kind": "pod",  "dir": "../ddrom/models/nsub_03x03/pod",  "dim": ru},
                "v": {"kind": "pod",  "dir": "../ddrom/models/nsub_03x03/pod",  "dim": rv},
                "p": {"kind": "pod",  "dir": "../ddrom/models/nsub_03x03/pod",  "dim": rp},
            }
            mani_u, r_u = _load_field_manifold(part=part, kind=spec["u"]["kind"], model_dir=spec["u"]["dir"], field="u", latent_dim=spec["u"]["dim"])
            mani_v, r_v = _load_field_manifold(part=part, kind=spec["v"]["kind"], model_dir=spec["v"]["dir"], field="v", latent_dim=spec["v"]["dim"])
            mani_p, r_p = _load_field_manifold(part=part, kind=spec["p"]["kind"], model_dir=spec["p"]["dir"], field="p", latent_dim=spec["p"]["dim"])
            manifold = VarSeparatedManifoldPack(u=mani_u, v=mani_v, p=mani_p, r_u=r_u, r_v=r_v, r_p=r_p, kclus_models=None)
            
            # # aeDense
            # aeDense_u_path = "../ddrom/models_forces/nsub_03x03/aeDense/aeDense_u_z14_h1120-1120-1120_actsilu_AE_scaled.pkl"
            # aeDense_v_path = "../ddrom/models_forces/nsub_03x03/aeDense/aeDense_v_z14_h1120-1120-1120_actsilu_AE_scaled.pkl"
            # aeDense_p_path = "../ddrom/models_forces/nsub_03x03/aeDense/aeDense_p_z14_h1120-1120-1120_actsilu_AE_scaled.pkl"
            # part = DDPartition(config["nx"], config["ny"], config["nsub_x"], config["nsub_y"])
            # mani_u, r_u = _load_aeDense_manifold(part=part, ae_file_path=aeDense_u_path)
            # mani_v, r_v = _load_aeDense_manifold(part=part, ae_file_path=aeDense_v_path)
            # mani_p, r_p = _load_aeDense_manifold(part=part, ae_file_path=aeDense_p_path)
            # manifold = VarSeparatedManifoldPack(u=mani_u, v=mani_v, p=mani_p, r_u=r_u, r_v=r_v, r_p=r_p, kclus_models=None)
            

            # kclus_dir = "../ddrom/models_sparsity_jitter/nsub_03x03/kclus"
            # kclus_models = _load_kclus_models(kclus_dir, fields=["u","v","p"], r_by_fields={"u": ru, "v": rv, "p": rp}, e_by_fields= None, K=32, stage="final")

            # kclus_dir = "../ddrom/models_forces/nsub_03x03/kclus"
            # fields = ["u","v","p"]
            # # r_by_fields={"u": 75, "v": 75, "p": 72}
            # e_by_fields={"u": energy, "v": energy, "p": energy}
            # K=32
            # stage="final"
            # kclus_models = _load_kclus_models(kclus_dir, fields, None, e_by_fields, K, stage)
            # ru=kclus_models['u']['r_eff']
            # rv=kclus_models['v']['r_eff']
            # rp=kclus_models['p']['r_eff']
            # manifold = VarSeparatedManifoldPack(u=None, v=None, p=None,r_u=ru, r_v=rv, r_p=rp, kclus_models=kclus_models)

            # -----------------------
            # (4) run & save summary
            # -----------------------
            summary = run_ddrom_case(
                angles_deg=angles_deg,
                sparsity=sparsity,
                jitter=jitter,
                forces=forces,
                out_dir=out_dir,
                config=config,
                manifold=manifold,
            )

            summary_path = os.path.join(out_dir, "summary.json")
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[SAVE] summary written to {summary_path}")

if __name__ == "__main__":
    main()

'''
cd ddrom
python run_NS_ddrom_single.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 python run_NS_ddrom_single.py
'''
