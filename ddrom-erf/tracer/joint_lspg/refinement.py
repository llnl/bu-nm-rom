"""Check native tracer space and time errors against exact periodic translation.

Run python -B refinement.py. All computations are independent of the DD models.
Frame histories use the prescribed output node locations. There is no derivative
in z, so a discrete row can be queried at an arbitrary physical height. A separate
square-grid check uses *all* cell centers of each successively finer mesh.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "refinement"
DX = .125
DT = 1.2079259282284778 / 80
# Assumed resolution criteria for interpreting one-percent model errors.
LIMIT = .001
MASS_LIMIT = 1.e-10
PLUMES = (
    (5., 2.7, 2.7, 1.), (20.3, 6.4, 2.5, .81),
    (28.5, 10.2, 2.9, .95), (10.3, 13.8, 3., .86),
    (19.7, 17.7, 2.6, .93), (4.2, 21.6, 2.3, .78),
    (25.2, 25.7, 2.8, 1.), (13.1, 29.4, 2.6, .88),
)
# cells per side, native steps, output stride, (x, z, radius, amplitude)
CASES = {
    "single": (64, 80, 1, ((4., 4., 2., 1.),)),
    "eight": (256, 80, 1, PLUMES),
    "long": (256, 800, 4, PLUMES),
}


def velocity(z):
    return 8. * np.log1p(z / .1) / np.log(801.)


def profile(x, z, length, plumes, t):
    """Exact solution on (z, x) points, including all periodic wraps."""
    u = np.zeros((z.size, x.size))
    foot = x[None, :] - (velocity(z)*t)[:, None]
    for x0, z0, r, amp in plumes:
        rows = np.flatnonzero(abs(z - z0) < r)
        if not rows.size:
            continue
        offset = (foot[rows] - x0 + .5*length) % length - .5*length
        dist = np.sqrt(offset**2 + (z[rows, None] - z0)**2)
        u[rows] += .25*amp*(1 + np.cos(np.pi*np.minimum(1., dist/r)))
    return u


def multiplier(n, z, dx, dt):
    """One step of the upstream third-order upwind divergence and RK3."""
    angle = 2*np.pi*np.fft.rfftfreq(n)
    symbol = (np.exp(-2j*angle) - 6*np.exp(-1j*angle) + 3 + 2*np.exp(1j*angle))/6
    a = -(dt/dx)*velocity(z)[:, None]*symbol
    updated = 1 + a*(1 + a*(.5 + a/6))
    if np.max(abs(updated)) > 1 + 2.e-14:
        raise ValueError("Unstable RK3 Fourier mode")
    return updated


def series(case, space, time):
    """Return (output, z, x) values at the original cell centers and mass drift.

    The fine x grid is staggered relative to the requested x coordinates.
    A Fourier phase translates its periodic trigonometric interpolant before
    subsampling. Conservation is checked before subsampling.
    """
    n, steps, stride, plumes = CASES[case]
    size = space*n
    dx = DX/space
    x = (np.arange(size) + .5)*dx
    z = (np.arange(n) + .5)*DX
    field = profile(x, z, n*DX, plumes, 0.)
    step = multiplier(size, z, dx, DT/time)**(stride*time)
    phase = np.exp(2j*np.pi*np.fft.rfftfreq(size)*(.5*space-.5))
    spectrum = np.fft.rfft(field)*phase
    solution = np.empty((steps//stride + 1, n, n))
    initial_mass = dx*DX*np.sum(field)
    drift = np.empty(len(solution))
    for index in range(len(solution)):
        if index:
            spectrum *= step
        values = np.fft.irfft(spectrum, n=size)
        solution[index] = values[:, ::space]
        drift[index] = dx*DX*values.sum()/initial_mass - 1
    return solution, drift


def square(case, space, time):
    """Final field and mass at every cell center on the full refined square."""
    n, steps, _, plumes = CASES[case]
    dx = DX/space
    x = (np.arange(n*space)+.5)*dx
    mass = final = norm = error = 0.
    for start in range(0, len(x), 64):
        z = x[start:start+64]
        initial = profile(x, z, n*DX, plumes, 0.)
        exact = profile(x, z, n*DX, plumes, steps*DT)
        factor = multiplier(len(x), z, dx, DT/time)
        out = np.fft.irfft(np.fft.rfft(initial)*factor**(steps*time), n=len(x))
        norm += np.sum(exact**2)
        error += np.sum((out-exact)**2)
        mass += dx**2*initial.sum()
        final += dx**2*out.sum()
    analytic = .5*np.pi*(.5-2/np.pi**2)*sum(a*r*r for _, _, r, a in plumes)
    return dict(square_final=float(np.sqrt(error/norm)), square_mass=float(mass),
                square_mass_error=abs(float(mass/analytic)-1),
                square_mass_drift=abs(float(final/mass)-1))


def metrics(actual, ref):
    delta = ((actual-ref)**2).sum(axis=(1, 2))
    norm = (ref**2).sum(axis=(1, 2))
    by_time = np.sqrt(delta/norm)
    peak = actual.max(axis=(1, 2))
    exact_peak = ref.max(axis=(1, 2))
    return dict(space_time=float(np.sqrt(delta.sum()/norm.sum())),
                worst_frame=float(by_time.max()), final=float(by_time[-1]),
                peak=float(abs(peak/exact_peak-1).max())), by_time, peak, exact_peak


def table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def study(case, last=16):
    n, steps, stride, plumes = CASES[case]
    z = (np.arange(n)+.5)*DX
    t = np.arange(0, steps+1, stride)*DT
    reference = np.array([profile(z, z, n*DX, plumes, s) for s in t])
    if last < 4 or (last & (last-1)):
        raise ValueError("Use a power of two of at least 4")
    levels = [2**k for k in range(last.bit_length())]
    # t sweeps at the native mesh and x sweeps with fixed finest dt.
    # Cross the two finest levels of both axes. Include 2x2 at the baseline.
    # At x=last and t=last//2 the native CFL is too large. Double t
    # for every point in the finest x sweep to permit the whole 2x2 block.
    plan = ([(1, j) for j in levels + [2*last]]
            + [(i, 2*last) for i in levels[1:]]
            + [(last//2, last), (last, last), (2, 2)])
    rows, frames, changes = [], [], []
    retained = {}
    def neighbors(a, b):
        i, j = a
        u, v = b
        return ((j == v and max(i, u) == 2*min(i, u))
                or (i == u and max(j, v) == 2*min(j, v)))

    for index, (i, j) in enumerate(plan):
        key = (i, j)
        actual, drift = series(case, i, j)
        stats, err, peak, peak_ref = metrics(actual, reference)
        field = dict(case=case, space=i, time=j)
        row = dict(**field, cells=n*i, dx=DX/i, dt=DT/j, accepted_steps=steps*j,
                   cfl=float(velocity((n-.5/i)*DX)*DT*i/(DX*j)),
                   **stats, mass_drift=float(np.max(abs(drift))), **square(case, i, j))
        rows.append(row)
        frames.extend(dict(**field, seconds=s, error=e, peak=p, exact_peak=q, mass_change=d)
                      for s, e, p, q, d in zip(t, err, peak, peak_ref, drift))
        # Retain only a handful of histories. Each difference uses the
        # finer field in its denominator, irrespective of evaluation order.
        for other in list(retained):
            u, v = other
            if neighbors(key, other):
                a, b = sorted([other, key])
                old, new = ((retained[other], actual) if a == other else (actual, retained[other]))
                change, *_ = metrics(old, new)
                changes.append(dict(case=case, axis="space" if j == v else "time",
                                    space=a[0], time=a[1], fine_space=b[0], fine_time=b[1], **change))
        retained[key] = actual
        retained = {k: v for k, v in retained.items()
                    if any(neighbors(k, p) for p in plan[index+1:])}
        print(case, i, j, "relative field error", stats["space_time"], flush=True)
    corners = [r for r in rows if r["space"] >= last//2 and r["time"] >= last]
    sides = [r for r in changes if r["space"] >= last//2 and r["time"] >= last]
    assert len(corners) == len(sides) == 4
    native = rows[0]
    screening = {}
    for metric in ("space_time", "worst_frame", "final", "peak",
                   "square_final", "square_mass_error", "mass_drift", "square_mass_drift"):
        tol = MASS_LIMIT if "drift" in metric else LIMIT
        change = max((r[metric] for r in sides if metric in r), default=None)
        error = max(r[metric] for r in corners)
        screening[metric] = dict(tolerance=tol, native=native[metric],
                                 native_pass=native[metric] <= tol, finest_block_max=error,
                                 finest_axis_change=change, refined_pass=max(error, change or 0.) <= tol)
    return rows, frames, changes, screening


def main(dest, last):
    dest.mkdir(exist_ok=True, parents=True)
    rows, frames, changes = [], [], []
    summaries = {}
    for case in CASES:
        measurements, history, compare, screening = study(case, last)
        rows.extend(measurements)
        frames.extend(history)
        changes.extend(compare)
        summaries[case] = screening
        table(dest/"levels.csv", rows)
        table(dest/"frames.csv", frames)
        table(dest/"changes.csv", changes)
        (dest/"resolution.json").write_text(json.dumps(summaries, indent=2)+"\n")
    return rows, changes


def plot(dest):
    """Plot completed runs from saved records, without rerunning the study."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, LogFormatterMathtext

    def load(name):
        with (dest / name).open(newline="") as stream:
            return [{k: v if k in ("case", "axis") else float(v) for k, v in row.items()}
                    for row in csv.DictReader(stream)]

    rows, changes, frames = map(load, ("levels.csv", "changes.csv", "frames.csv"))
    last = int(max(r["space"] for r in rows))
    deep, amber, blue, teal, red = "#1c3042", "#b65219", "#155c9d", "#08766b", "#9c3a61"
    fig, axes = plt.subplots(3, 4, figsize=(17, 9.25))
    fig.subplots_adjust(top=.805, left=.088, right=.987, bottom=.10,
                        hspace=.34, wspace=.27)
    fig.text(.024, .946, "Tracer convergence under periodic shear", fontsize=21,
             weight="bold", color=deep)
    fig.text(.025, .905, "Relative errors in percent against translated cosine bells"
             "     •     Thin dashed line marks 0.1%     •     Spacing and time step halve at each refinement",
             color=deep, fontsize=12)
    titles = ("Space at fixed time step", "Time at fixed mesh", "Field error by snapshot",
              "Mass on the square mesh")
    labels = ("One plume\n80 steps", "Eight plumes\n80 steps", "Eight plumes\n800 steps")
    handles = [
        Line2D([], [], color=blue, marker="o", label="Space–time field"),
        Line2D([], [], color=teal, marker="^", label="Worst peak"),
        Line2D([], [], color=amber, marker="s", label="Successive fields"),
        Line2D([], [], color=deep, label="Native"),
        Line2D([], [], color=teal, label="Finest"),
        Line2D([], [], color=red, marker="o", label="Initial mass error"),
        Line2D([], [], color=amber, marker="s", label="Final mass drift"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.017, .892),
               ncol=7, frameon=False, fontsize=10.5, handlelength=2, columnspacing=1.7)
    for row_id, case in enumerate(CASES):
        selected = [r for r in rows if r["case"] == case]
        group = axes[row_id]
        group[0].set_ylabel(labels[row_id], size=11, weight="bold", color=deep, labelpad=6)
        for j, ax in enumerate(group):
            if not row_id:
                ax.set_title(titles[j], fontsize=12, weight="bold", color=deep, pad=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#abbcc5")
            ax.tick_params(axis="both", which="both", length=0, colors=deep, labelsize=9)
            ax.grid(axis="y", color="#dbe4e8", lw=.65)
            ax.set_axisbelow(True)
            if j != 3:
                ax.axhline(LIMIT*100, color="#758695", ls="--", lw=1)
            if j == 2:
                for i, q, color in [(1, 1, deep), (last, 2*last, teal)]:
                    picked = [r for r in frames if r["case"] == case and r["space"] == i and r["time"] == q]
                    ax.plot([p["seconds"] for p in picked], [100*p["error"] for p in picked],
                            color=color, lw=2.)
                ax.set_xlim(left=0)
                ax.set_ylim(bottom=0)
                continue
            varying, fixed, level = ("time", "space", 1) if j == 1 else ("space", "time", 2*last)
            sequence = [p for p in selected if p[fixed] == level]
            factors = [int(p[varying]) for p in sequence]
            ax.set_xscale("log", base=2)
            ax.set_xticks(factors, [f"{f}×" for f in factors])
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10., numticks=5))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            if j == 3:
                for key, color, mark in (("square_mass_error", red, "o"), ("square_mass_drift", amber, "s")):
                    ax.plot(factors, [max(1.e-14, 100*p[key]) for p in sequence],
                            color=color, marker=mark, ms=5)
                ax.set_ylim(2.e-15, .01)
                ax.set_yticks([1.e-14, 1.e-11, 1.e-8, 1.e-5, 1.e-2])
                continue
            for key, color, mark in (("space_time", blue, "o"), ("peak", teal, "^")):
                ax.plot(factors, [100*p[key] for p in sequence], color=color, marker=mark, ms=5)
            seq = [p for p in changes if p["case"] == case and p["axis"] == varying and p[fixed] == level]
            ax.plot([p["fine_"+varying] for p in seq], [100*p["space_time"] for p in seq],
                    color=amber, marker="s", ms=5)
    for ax, label in zip(axes[-1], ("Cells per side / native", "Steps / native", "Time (s)",
                                    "Cells per side / native")):
        ax.set_xlabel(label, fontsize=11, color=deep, labelpad=6)
    fig.text(.025, .018, "Snapshot error uses common cell centers. Mass drift below 10⁻¹⁴% is plotted at 10⁻¹⁴%."
             " The fixed time step is the finest tested. The fixed mesh is the native mesh.", fontsize=10, color=deep)
    fig.savefig(dest / "convergence.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--finest", type=int, default=16)
    parser.add_argument("--plot-only", action="store_true")
    options = parser.parse_args()
    if not options.plot_only:
        main(options.directory, options.finest)
    plot(options.directory)
