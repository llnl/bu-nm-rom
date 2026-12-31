"""Local shear-transport donors and nested bases. No global files or solves."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

DX = 0.125
DT = 1.2079259282284778 / 80
N = 48
SIZES = (4, 8, 16)
STEPS = np.r_[0:81:4, 120:801:40]
TRAIN = tuple(range(7100, 7112))
VALID = tuple(range(7112, 7115))
# A 6 m square periodic in x, with vertical position varying by parent.
HEIGHTS = (
    0.0,
    0.0,
    0.0,
    0.5,
    2.0,
    3.0,
    5.0,
    7.0,
    11.0,
    15.0,
    21.0,
    26.0,
    0.0,
    6.0,
    24.0,
)
LONG_WEIGHT = 0.05


def parameters(seed):
    rng = np.random.default_rng(seed)
    z_base = HEIGHTS[(TRAIN + VALID).index(seed)]
    radius = rng.uniform(1.65, 2.95)
    return {
        "seed": seed,
        "split": "train" if seed in TRAIN else "validation",
        "z_base": z_base,
        "speed": rng.uniform(6, 9.6),
        "amplitude": rng.uniform(0.75, 1.2),
        "radius": radius,
        "x_center": rng.uniform(0, N * DX),
        "z_center": z_base + rng.uniform(radius, N * DX - radius),
    }


def donor(seed):
    """Solve one independent initial-value problem on a periodic local grid.

    The Fourier symbol is the native three-stage RK polynomial applied to
    the third-order upwind stencil. No analytical translation is substituted.
    """
    prm = parameters(seed)
    x = (np.arange(N) + 0.5) * DX
    z = x + prm["z_base"]
    dx = (x - prm["x_center"] + N * DX / 2) % (N * DX) - N * DX / 2
    r = np.hypot(dx[:, None], z - prm["z_center"])
    initial = (
        0.25
        * prm["amplitude"]
        * (1 + np.cos(np.pi * np.minimum(1.0, r / prm["radius"])))
    )
    velocity = prm["speed"] * np.log1p(z / 0.1) / np.log1p(80 / 0.1)
    q = np.exp(-2j * np.pi * np.fft.rfftfreq(N))[:, None]
    a = (-DT / (6 * DX)) * (q * q - 6 * q + 3 + 2 * q.conj()) * velocity
    rk = 1 + a * (1 + 0.5 * a * (1 + a / 3))
    factors = rk[None, :, :] ** STEPS[:, None, None]
    fields = np.fft.irfft(np.fft.rfft(initial, axis=0) * factors, n=N, axis=1)
    fields[0] = initial
    return fields


def verify_donor():
    """Check direct physical-space stages against every saved Fourier field."""
    seed = TRAIN[0]
    u = donor(seed)
    z = (np.arange(N) + 0.5) * DX + parameters(seed)["z_base"]
    wind = parameters(seed)["speed"] * np.log1p(z / 0.1) / np.log1p(800.0)

    def rate(c):
        return (
            -wind
            * (
                np.roll(c, 2, axis=0)
                - 6 * np.roll(c, 1, axis=0)
                + 3 * c
                + 2 * np.roll(c, -1, axis=0)
            )
            / (6 * DX)
        )

    cur = u[0]
    errors = []
    output = dict(zip(STEPS, u))
    for j in range(1, int(STEPS[-1]) + 1):
        stage = cur + DT / 3 * rate(cur)
        stage = cur + DT / 2 * rate(stage)
        cur = cur + DT * rate(stage)
        if j in output:
            errors.append(np.linalg.norm(cur - output[j]) / np.linalg.norm(cur))
    peak = float(max(errors))
    if not peak < 2.0e-12:
        raise ArithmeticError("Local periodic donor failed the direct RK3 comparison")
    return peak


def samples(fields, b, width):
    """Rows ordered by parent, time, patch x, patch z, then local (x,z)."""
    if b not in SIZES or width != b:
        raise ValueError("Expected a square 4, 8 or 16 cell patch")
    count = N // b
    tiles = fields.reshape(-1, count, b, count, b).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(tiles.reshape(-1, b * b))


def _pod(rows, b):
    # Equal cell volumes. Reserve the mean exactly, then fit its complement.
    d = rows.shape[1]
    ones = np.ones(d) / np.sqrt(d)
    u = ones.copy()
    u[0] += 1
    complement = (np.eye(d) - np.outer(u, u) / u[0])[:, 1:]
    residual = rows @ complement
    short = residual.reshape(-1, len(STEPS), (N // b) ** 2, d - 1)[:, STEPS <= 80]
    short = short.reshape(-1, d - 1)
    early, full = short.T @ short, residual.T @ residual
    gram = (1 - LONG_WEIGHT) * early / np.trace(early) + LONG_WEIGHT * full / np.trace(
        full
    )
    values, vectors = np.linalg.eigh(gram)
    basis = np.column_stack((ones, complement @ vectors[:, ::-1]))
    return basis, values[::-1]


def _legendre(n):
    x = (2 * np.arange(n) + 1) / n - 1
    q, r = np.linalg.qr(np.polynomial.legendre.legvander(x, n - 1))
    return q * np.sign(np.diag(r))


def _modal(b, width):
    x, z = _legendre(width), _legendre(b)
    order = sorted((i + j, j, i) for i in range(width) for j in range(b))
    return np.column_stack([np.outer(x[:, i], z[:, j]).ravel() for _, j, i in order])


def geometries():
    return ((b, b) for b in SIZES)


def _fit(fields):
    archive = {}
    for b, width in geometries():
        pod, eig = _pod(samples(fields, b, width), b)
        archive[f"pod_{b}_{width}"] = pod
        archive[f"spectrum_{b}_{width}"] = eig
        archive[f"modal_{b}_{width}"] = _modal(b, width)
    return archive


def fit(*, archived=False, folder=None):
    """Recompute from disjoint local donors or verify and load the measured modes.

    Eigenvectors can change sign or rotate within repeated eigenspaces on
    different LAPACK builds. Check archive bytes, mean and orthogonality
    directly and verify the weighted covariance against a fresh local fit.
    """
    fitted = _fit(np.stack([donor(seed) for seed in TRAIN]))
    if not archived:
        return fitted
    folder = (
        Path(folder)
        if folder is not None
        else Path(__file__).parent / "results/training"
    )
    audit = json.loads((folder / "audit.json").read_text())
    if audit["global_training_runs"] != 0 or audit["local_training_runs"] != len(TRAIN):
        raise ValueError("Inconsistent training audit")
    seeds = [(row["seed"], row["split"]) for row in audit["parents"]]
    if seeds != [(s, parameters(s)["split"]) for s in TRAIN + VALID]:
        raise ValueError("Unexpected local training or validation split")
    with np.load(folder / "bases.npz", allow_pickle=False) as bundle:
        stored = {k: bundle[k] for k in fitted}
    for k, a in stored.items():
        if a.shape != fitted[k].shape or signature(a) != audit["array_sha256"][k]:
            raise ValueError(f"Patch array failed its audit for {k}")

    def covariance(a, q, e):
        modes = a[q][:, 1:]
        return (modes * a[e]) @ modes.T

    for b in SIZES:
        q = f"pod_{b}_{b}"
        e = f"spectrum_{b}_{b}"
        m = f"modal_{b}_{b}"
        np.testing.assert_allclose(stored[q][:, 0], 1 / b, atol=2.0e-14, rtol=0)
        np.testing.assert_allclose(
            stored[q].T @ stored[q], np.eye(b * b), atol=2.0e-12, rtol=0
        )
        np.testing.assert_allclose(stored[e], fitted[e], atol=2.0e-12, rtol=0)
        np.testing.assert_allclose(
            abs(stored[m].T @ fitted[m]), np.eye(b * b), atol=2.0e-12, rtol=0
        )

        np.testing.assert_allclose(
            covariance(stored, q, e), covariance(fitted, q, e), atol=2.0e-12, rtol=0
        )
    return stored


def basis(fit, b, width, rank, kind):
    """Orthonormal patch columns in C order, with z varying fastest."""
    if b not in SIZES or width != b or kind not in ("modal", "pod"):
        raise ValueError("Unknown patch or basis")
    if not 1 <= rank <= b * width:
        raise ValueError("Rank outside the independent patch dimension")
    return np.ascontiguousarray(fit[f"{kind}_{b}_{width}"][:, :rank])


def signature(array):
    """Hash C-order values, independent of ZIP metadata."""
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def validation_rows(archive, valid):
    """Unweighted relative projection errors for every rank on held-out donors."""
    for b, width in geometries():
        held_out = samples(valid, b, width)
        for kind in ("pod", "modal"):
            q = basis(archive, b, width, b * width, kind)
            coef = held_out @ q
            energy = np.einsum("ij,ij->j", coef, coef)
            remaining = np.r_[np.cumsum(energy[::-1])[::-1], 0.0]
            for rank in range(1, len(energy) + 1):
                yield {
                    "b": b,
                    "width": width,
                    "kind": kind,
                    "rank": rank,
                    "rows": len(held_out),
                    "relative_projection": float(
                        np.sqrt(remaining[rank] / remaining[0])
                    ),
                }


def export(path):
    path.mkdir(parents=True, exist_ok=False)
    error = verify_donor()
    train = np.stack([donor(s) for s in TRAIN])
    archive = _fit(train)
    valid = np.stack([donor(s) for s in VALID])
    np.savez(path / "bases.npz", **archive)
    prm = parameters(TRAIN[0])
    x = (np.arange(N) + 0.5) * DX
    np.savez(
        path / "donor.npz",
        fields=train[0],
        steps=STEPS,
        times=STEPS * DT,
        x=x,
        z=x + prm["z_base"],
        seed=TRAIN[0],
    )
    with (path / "validation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            ("b", "width", "kind", "rank", "rows", "relative_projection"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(validation_rows(archive, valid))
    records = []
    for seeds, batch in ((TRAIN, train), (VALID, valid)):
        for seed, fields in zip(seeds, batch):
            mass = fields.sum(axis=(1, 2))
            drift = np.max(np.abs(mass / mass[0] - 1))
            if not drift < 1.0e-12:
                raise ArithmeticError("Local donor lost tracer mass")
            records.append(
                dict(
                    **parameters(seed),
                    relative_mass_drift=float(drift),
                    trajectory_sha256=signature(fields),
                )
            )
    manifest = {
        "local_training_runs": len(TRAIN),
        "global_training_runs": 0,
        "local_validation_runs": len(VALID),
        "parents": records,
        "domain": "Independent 6 m by 6 m square, x periodic, no vertical flux",
        "grid": [N, N],
        "cell_size_m": DX,
        "dt_s": DT,
        "steps": STEPS.tolist(),
        "initial": "Periodic cosine bell with per-parent center, radius and amplitude",
        "equation": "Conservative third-order upwind shear advection with prescribed log wind",
        "integrator": "Native RK3 polynomial applied by Fourier modes in x",
        "max_direct_rk3_discrepancy": error,
        "extraction": (
            "C-order rows (parent,step,ix,iz), ix and iz in range(48//b). "
            "Patch origin (ix*b,iz*b) in cell indices. Rows flatten (x,z), "
            "periodic x wrap for the right seam. No data augmentation."
        ),
        "spaces": {"b": "owned"},
        "patch_rows_per_space": {
            str(b): len(TRAIN) * len(STEPS) * (N // b) ** 2 for b in SIZES
        },
        "pod": (
            "Reserve the normalized constant then diagonalize the residual covariance "
            "in its orthogonal complement. Uniform cell metric. Trace-normalize early "
            "and full covariances independently. No fitted centering or correction."
        ),
        "weights": {"steps_0_to_80": 1 - LONG_WEIGHT, "steps_0_to_800": LONG_WEIGHT},
        "modal": "Tensor Legendre products in order of total degree then z degree",
        "validation": "Held-out local parents only. Relative Frobenius norm over all patch rows.",
        "frozen": "Fixed weights and parent split. No tuning with global data.",
        "hash_convention": "SHA256 of little-endian FP64 arrays in C order",
        "array_sha256": {k: signature(v) for k, v in archive.items()},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
    }
    (path / "audit.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return archive
