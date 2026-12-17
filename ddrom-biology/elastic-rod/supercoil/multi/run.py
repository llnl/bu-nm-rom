import sys
import time
import numpy as np
import symmetric
import multi
import native

TURNS = np.arange(89, 201) / 100


def run(key):
    if key not in (
        "full",
        "sampled",
        "fused_full",
        "fused_sampled",
        "native_full",
        "native_sampled",
        "previous_full",
        "previous_sampled",
        "python_full",
        "python_sampled",
        "contact_sampled",
        "condensed_sampled",
    ):
        raise ValueError(key)
    solver = multi if key.startswith("previous_") else symmetric
    m, h = solver.start(key.endswith("sampled"))
    if key in (
        "fused_full",
        "fused_sampled",
        "native_full",
        "native_sampled",
        "full",
        "sampled",
        "contact_sampled",
        "condensed_sampled",
    ):
        native.setup(
            m,
            key != "condensed_sampled",
            key in ("sampled", "fused_sampled", "native_sampled", "condensed_sampled"),
        )
    if key in ("full", "sampled"):
        native.setup_packed(m)
    elif key in ("fused_full", "fused_sampled"):
        native.setup_fused(m)
    history = list(zip([0.87, 0.88], h))
    rows = []
    elapsed = 0
    for turn in TURNS:
        t = time.perf_counter()
        q, x, p, f, tau, res, it = solver.advance(m, history, turn)
        elapsed += time.perf_counter() - t
        rows.append((q, x, tau, res, it, f.sum(), len(p)))
        if round(100 * turn) % 10 == 0:
            print(key, turn, elapsed, len(history), tau, f.sum(), flush=True)
    np.savez(
        key + ".npz",
        **dict(
            zip(
                ["q", "x", "torque", "residual", "iterations", "reaction", "pairs"],
                map(np.asarray, zip(*rows)),
            )
        ),
        seconds=elapsed,
        fallbacks=getattr(m, "fallbacks", 0),
        substeps=len(history) - 2 - len(rows)
    )


if __name__ == "__main__":
    run(sys.argv[1])
