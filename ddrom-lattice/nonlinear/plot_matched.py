"""Show the measured matched speedup and the two-load accuracy check."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_matched import DEST


def plot():
    report = json.loads((DEST / "benchmark.json").read_text())
    original = [v for v in report.values() if not v["shifted"]]
    n = max(r["cells"] for r in original)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    fig.suptitle(
        "Full FEM and DD-FEM with the same solver optimizations",
        weight="bold",
        fontsize=14,
    )
    y = np.arange(len(report))
    for key, offset, color, title in [
        ("full", -0.18, "#647589", "Full FEM"),
        ("ddfem", 0.18, "#007C78", "DD-FEM"),
    ]:
        vals = [r["median_s"][key] for r in report.values()]
        left.barh(y + offset, vals, height=0.33, color=color, label=title)
        for pos, v in zip(y, vals):
            left.text(
                v + 0.018 * left.get_xlim()[1],
                pos + offset,
                f"{v:.3f}",
                va="center",
                fontsize=9,
            )
    left.set_yticks(
        y,
        [
            f"{r['cells']**3:,}" + (" shifted" if r["shifted"] else "")
            for r in report.values()
        ],
    )
    left.set_xlim(0, 1.24 * max(v["median_s"]["full"] for v in report.values()))
    left.invert_yaxis()
    left.set_xlabel("Median time including setup (s)")
    left.legend(loc="upper right", frameon=False)
    left.set_title("Runtime by cell count")
    for case, color, title in [
        (str(n), "#007C78", "Original load"),
        (f"shifted_{n}", "#B25724", "Shifted load"),
    ]:
        r = report[case]
        right.plot(
            [100 * row["strain"] for row in r["steps"]["full"]],
            100 * np.array(r["comparison"]["ddfem"]["relative_errors"]["displacement"]),
            color=color,
            marker="o",
            label=title,
        )
    right.set_xlabel("Nominal compression (%)")
    right.set_title(f"Displacement error on {n**3:,} cells (%)")
    right.set_ylim(bottom=0)
    right.grid(axis="y", alpha=0.22)
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DEST / "matched.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
