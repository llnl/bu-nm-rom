"""Plot transfer of a local shear POD mode onto a larger periodic domain."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ddrom import NS_ddrom_core as dd
from fom import NS_fom_core as fom


def forcing(phase):
    def shear(t, x, y):
        return np.stack(((1 + t) * np.cos(2 * np.pi * y / 3 + phase), np.zeros_like(y)), axis=-1)
    return shear


def settings(tiles):
    n = 6 * tiles
    return n, n, (n-1)/6, (n-1)/6, 4, .03, .02, .002


def main():
    local = dd.DDPartition(18, 18, 3, 3)
    samples = []
    for phase in (0.0, .45, 1.2):
        fields, *_ = fom.run_fom_simulation(*settings(3), forcing_fun=forcing(phase))
        for velocity in fields:
            samples.extend(velocity[..., 0].ravel()[rows] for rows in local.rows)
    modes = np.linalg.svd(np.stack(samples), full_matrices=False)[2][:2].T
    # The transverse velocity and pressure vanish for this shear solution.
    constant = np.ones((36, 1)) / 6
    nx, ny, lx, ly, nt, dt, nu, tau = settings(15)
    part = dd.DDPartition(nx, ny, 15, 15)
    def manifold(basis):
        return dd.make_linear_manifold_with_dir_subnets(basis, None, part.lidx_template_by_dir)
    pack = dd.VarSeparatedManifoldPack(manifold(modes), manifold(constant), manifold(constant), 2, 1, 1)
    dx, dy, lap = fom.build_2d_fd_operators(nx, ny, lx, ly)
    linear = fom.build_I_dt_minus_nu_Lap(lap, dt, nu)
    velocity, *_ = dd.run_dd_nm_rom(nx, ny, lx, ly, nt, dt, nu, tau, 15, 15, part, dx, dy,
                                     linear, lap, forcing_fun=forcing(.7), manifold=pack,
                                     solver="sparse", pmean_penalty=1.0)
    u = velocity[-1][..., 0]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), layout="constrained")
    for ax, values, title in zip(axes, [samples[4].reshape(6, 6), modes[:, 0].reshape(6, 6), u],
                                  ["One training tile · u", "First local u mode", "15 × 15 tiles · decoded u"]):
        image = ax.imshow(values.T, origin="lower", cmap="RdBu_r")
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, shrink=.7)
    for i in range(6, nx, 6):
        axes[-1].axvline(i-.5, color="black", lw=.35, alpha=.5)
        axes[-1].axhline(i-.5, color="black", lw=.35, alpha=.5)
    fig.savefig(Path(__file__).parent / "media/pod-transfer.png", dpi=135)


if __name__ == "__main__":
    main()
