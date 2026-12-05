"""Exploratory POD training comparison for the 800-step tracer test."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from demo import BLOCK, DT, ROOT, STEPS, TracerROM, initial, integrate, transport
from scaleup import N, PLUMES, RANK
from demo import train, read_gold, rel
from long_run import CHUNKS

# Wind speed, radius, x center, z center. Each training run contains one bell.
ORIGINAL = [(6, 1.1, 1.7, 1.6), (9, 1.3, 2.2, 2.4), (7, 1.5, 2, 2), (10, 1.2, 1.5, 2.1)]
WIDE = [(6, 2.2, 3, 2.3), (9, 2.8, 3, 2.85), (7, 2.5, 3, 2.6), (10, 2.9, 3, 3)]


def load_modes():
    # Only the original four 32 x 32 trajectories enter training.
    path = ROOT / "shared_pod.npy"
    if not path.exists():
        modes, _ = train()
        small = TracerROM(modes, RANK).predict(initial(64, 2, 4, 4))
        assert abs(rel(small[-1], read_gold()) - 0.009641610566478455) < 1e-10
        np.save(path, modes[:, : RANK - 1])
    return np.load(path, allow_pickle=False)


def covariances(n, cases):
    short = np.zeros((BLOCK**2, BLOCK**2))
    long = np.zeros_like(short)
    for speed, radius, x, z in cases:
        operator = transport(n, speed)
        state = initial(n, radius, x, z).ravel()
        for chunk in range(CHUNKS):
            frames = integrate(operator, state)
            state = frames[-1]
            patches = frames[int(chunk > 0) :].reshape(
                -1, n // BLOCK, BLOCK, n // BLOCK, BLOCK
            )
            samples = patches.transpose(0, 1, 3, 2, 4).reshape(-1, BLOCK**2)
            # Reserve the constant direction before optimizing the other modes.
            samples = samples - samples.mean(axis=1, keepdims=True)
            gram = samples.T @ samples
            long += gram
            if chunk == 0:
                short += gram
    return short / np.trace(short), long / np.trace(long)


def pod(short, long, weight):
    return np.linalg.eigh((1 - weight) * short + weight * long)[1][:, ::-1]


def compare(models):
    field = sum(a * initial(N, r, x, z) for x, z, r, a in PLUMES)
    operator = transport(N, 8)
    state = field.ravel()
    reduced = {key: model.project(field) for key, model in models.items()}
    errors = {key: [] for key in models}
    results = {key: dict(mass_drift=0.0, error_energy=0.0) for key in models}
    energy = 0.0
    for chunk in range(CHUNKS):
        ref = integrate(operator, state).reshape(-1, N, N)
        state = ref[-1].ravel()
        start = int(chunk > 0)
        norms = np.sum(ref[start:] ** 2, axis=(1, 2))
        energy += norms.sum()
        for key, model in models.items():
            history = model.advance(reduced[key])
            reduced[key] = history[:, -1].copy()
            pred = model.reconstruct(history)[start:]
            delta = pred - ref[start:]
            squared = np.sum(delta**2, axis=(1, 2))
            errors[key].extend(np.sqrt(squared / norms).tolist())
            result = results[key]
            result["error_energy"] += squared.sum()
            drift = abs(pred.sum(axis=(1, 2)) / field.sum() - 1).max()
            result["mass_drift"] = max(result["mass_drift"], float(drift))
            result["final_min"] = float(pred[-1].min())
            result["bottom_4m_squared_error_fraction"] = float(
                np.sum(delta[-1, :, :32] ** 2) / squared[-1]
            )
    for key, result in results.items():
        result["space_time_error"] = float(np.sqrt(result.pop("error_energy") / energy))
        result["checkpoints"] = {
            str(i): errors[key][i] for i in range(0, len(errors[key]), STEPS)
        }
        result["rank"] = models[key].rank
        assert len(errors[key]) == 801 and result["mass_drift"] < 1e-12
    return results, errors


def main():
    small = covariances(32, ORIGINAL)
    wide = covariances(48, WIDE)
    revised = pod(*wide, 0.05)
    models = {
        "original": TracerROM(load_modes(), 12, N),
        "small_short": TracerROM(pod(*small, 0), 12, N),
        "small_long": TracerROM(pod(*small, 1), 12, N),
        "small_mixed": TracerROM(pod(*small, 0.025), 12, N),
        "wide_short": TracerROM(pod(*wide, 0), 12, N),
        "wide_mixed": TracerROM(revised, 12, N),
        "wide_long_24": TracerROM(pod(*wide, 1), 24, N),
    }
    results, errors = compare(models)
    for key, result in results.items():
        print(
            key,
            result["checkpoints"]["80"],
            result["checkpoints"]["800"],
            result["space_time_error"],
            result["final_min"],
        )
    (ROOT / "pod_study.json").write_text(json.dumps(results, indent=2) + "\n")
    np.save(ROOT / "wide_pod_12.npy", revised[:, :11])
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.19, top=0.80)
    fig.text(
        0.09,
        0.91,
        "Long-time tracer error depends on the training snapshots",
        size=19,
        weight="bold",
        color="#102f47",
    )
    fig.text(
        0.09,
        0.85,
        "Eight plumes on a 256 × 256 grid with 12 shared modes per patch",
        size=13,
        color="#335268",
    )
    for name, label, color in [
        ("original", "Original training, 32 × 32", "#a34422"),
        ("small_mixed", "Mixed horizons, 32 × 32", "#4663a0"),
        ("wide_mixed", "Wider plumes and mixed horizons, 48 × 48", "#00766a"),
    ]:
        y = np.array(errors[name]) * 100
        ax.plot(np.arange(len(y)) * DT, y, color=color, label=label, lw=2.6)
        ax.text(12.21, y[-1], f"{y[-1]:.2f}%", va="center", color=color, weight="bold")
    ax.set(
        xlim=(0, 13.5),
        ylim=(0, 12),
        xlabel="Simulation time (s)",
        ylabel="Relative L² error (%)",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.text(
        0.09,
        0.04,
        "Exploratory comparison against the full-grid Python solver. Training used four single-plume runs per configuration.",
        fontsize=10,
    )
    fig.savefig(ROOT / "pod_study.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
