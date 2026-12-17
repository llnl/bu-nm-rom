"""Render a small periodic POD transfer using the full and reduced Burgers solvers."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ddom_burgers.config import BoundaryConfig, LinearSolverConfig, NewtonConfig
from ddom_burgers.ddfom import BurgersDDFOMModel
from ddom_burgers.ddrom import (
    BurgersDDROMModel, GaussNewtonConfig, ReducedLinearSolverConfig, solve_gauss_newton_time_step,
)
from ddom_burgers.ddrom.manifolds import AffinePODManifold
from ddom_burgers.fom.newton import solve_newton_time_step
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import SubdomainLayout


def problem(tiles, phase):
    width = 6
    n = width * tiles
    grid = CellCenteredGrid(0, tiles, 0, tiles, Nx=n, Ny=n)
    model = BurgersDDFOMModel(grid, SubdomainLayout(grid, tiles, tiles),
                              BoundaryConfig("periodic"), nu=0.005, epsilon_up=1.5e-6)
    y, x = 2 * np.pi * (np.indices((n, n)) + 0.5) / n
    state = np.r_[np.sin(x + phase).ravel() * np.cos(y).ravel(),
                  (-np.cos(x + phase) * np.sin(y)).ravel()]
    return model, model.from_fom_state(state)


def main():
    dt = 0.03
    snapshots = []
    for phase in (0.0, 0.4, 1.2):
        model, state = problem(3, phase)
        for step in range(1, 5):
            result = solve_newton_time_step(model, state, t_new=step*dt, dt=dt,
                                            newton_config=NewtonConfig(), linear_solver_config=LinearSolverConfig())
            assert result.status == "converged"
            state = result.state
            snapshots.extend(state.reshape(9, 2, 36))
    samples = np.stack(snapshots)
    bases = []
    for fields in samples.transpose(1, 0, 2):
        mean = fields.mean(axis=0)
        modes = np.linalg.svd(fields - mean, full_matrices=False)[2][:6].T
        bases.append(AffinePODManifold(mean, modes))
    model, initial = problem(15, 0.7)
    rom = BurgersDDROMModel(model, *bases)
    z = rom.encode_global(initial)
    field = rom.decode_global(z)
    for step in range(1, 5):
        result, field, _ = solve_gauss_newton_time_step(
            rom, z, field, t_new=step*dt, dt=dt, gauss_newton_config=GaussNewtonConfig(
                absolute_gradient_tolerance=1e-9, relative_gradient_tolerance=1e-8,
                relative_residual_change_tolerance=1e-12, hessian_symmetry_tolerance=1e-11,
                max_iterations=20),
            linear_solver_config=ReducedLinearSolverConfig("sparse_direct"),
        )
        assert result.status == "converged", result.failure_reason
        z = result.state
    u = model.to_fom_state(field)[:90**2].reshape(90, 90)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), layout="constrained")
    for ax, values, title in zip(axes, [samples[4, 0].reshape(6, 6), bases[0].Phi[:, 0].reshape(6, 6), u],
                                  ["One training tile · u", "First local u mode", "15 × 15 tiles · decoded u"]):
        image = ax.imshow(values, origin="lower", cmap="RdBu_r")
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, shrink=.7)
    for i in range(6, 90, 6):
        axes[-1].axvline(i-.5, color="black", lw=.35, alpha=.5)
        axes[-1].axhline(i-.5, color="black", lw=.35, alpha=.5)
    fig.savefig(ROOT / "media/pod-transfer.png", dpi=135)


if __name__ == "__main__":
    main()
