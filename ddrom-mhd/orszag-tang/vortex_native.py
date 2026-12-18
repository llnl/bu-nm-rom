"""Generate or read single-block HDF5 references from ideal-ot-athena."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np

from ddom_ot import OTDDFOMModel
from vortex import catalog, initialize, layouts, parameters

TRAIN = ((3, 0), (3, 1), (3, 2))
TEST = ((3, 5), (6, 0))
FRAMES = 301
SAVE_DT = 0.01


def input_file(n, cells, *, pair=None, frames=FRAMES):
    ms, beta = (1, 10/3) if pair is None else pair
    ic = "initial_conditions_file = ic.h5\n" if pair is None else ""
    return f"""<job>
problem_id = MHD
<time>
cfl_number = 0.3
nlim = 1000000
tlim = {(frames-1)*SAVE_DT}
integrator = vl2
xorder = 2
ncycle_out = 1
<mesh>
nx1 = {n*cells}
x1min = 0
x1max = {n}
ix1_bc = periodic
ox1_bc = periodic
nx2 = {n*cells}
x2min = 0
x2max = {n}
ix2_bc = periodic
ox2_bc = periodic
nx3 = 1
x3min = 0
x3max = 1
ix3_bc = periodic
ox3_bc = periodic
<hydro>
gamma = 1.6666666666666667
dfloor = 1.56954e-17
pfloor = 1.56954e-17
<problem>
ms = {ms}
beta = {beta}
save_dt = 0.01
{ic}<output1>
file_type = hdf5
variable = cons,b
id = state
data_format = fp64
dt = 0.01
next_time = 0.0
"""


@dataclass(frozen=True)
class NativeCase:
    root: Path
    n: int
    index: int
    cells: int = 40
    patch: int | None = None
    frames: int = FRAMES

    def __post_init__(self):
        if self.n < 1 or self.cells < 4 or self.index < 0 or self.frames < 2:
            raise ValueError("Invalid case, resolution or trajectory length")
        if self.patch is not None and (self.patch < 4 or self.cells % self.patch):
            raise ValueError("Patch width must divide cells per unit tile and be at least 4")

    @property
    def tiles(self):
        if self.n == 1:
            return catalog()[self.index].reshape(1, 1, 2)
        return layouts(self.n)[0][self.index]

    @property
    def folder(self):
        return self.root / f"native_{self.n}_{self.index:03d}"

    @property
    def model(self):
        size = self.n * self.cells
        count = size // (self.patch or self.cells)
        return OTDDFOMModel(size, size, count, count, lx=self.n, ly=self.n, vortex=True)

    def generate(self, binary):
        """Use the external project's unmodified generator and executable."""
        pair = self.tiles[0, 0] if self.n == 1 else None
        if self.n > 1:
            from otmhd.initial_conditions import generate, write_initial_conditions
            config = dict(name=f"case_{self.index:03d}", cells_per_tile=self.cells, transition_width=0.2,
                          tiles=[[dict(Ms=float(ms), beta0=float(b)) for ms, b in row] for row in self.tiles])
            state = generate(config)
        self.folder.mkdir(parents=True, exist_ok=False)
        if self.n > 1:
            write_initial_conditions(self.folder / "ic.h5", state)
        spec = input_file(self.n, self.cells, pair=pair, frames=self.frames)
        (self.folder / "in").write_text(spec)
        with (self.folder / "native.log").open("w") as log:
            subprocess.run([binary.resolve(), "-i", "in"], cwd=self.folder, stdout=log, check=True)

    def frame(self, j):
        """Read actual face fields, never Bcc or duplicated high faces."""
        # Athena++ allows a user-supplied problem_id in the output prefix.
        matches = list(self.folder.glob(f"*.state.{j:05d}.athdf"))
        if len(matches) != 1:
            raise ValueError(f"Expected one state file for frame {j} in {self.folder}")
        with h5py.File(matches[0]) as f:
            if not np.isclose(f.attrs["Time"], SAVE_DT*j, atol=1e-10, rtol=0):
                raise ValueError(f"Wrong output time for frame {j}")
            names = list(f.attrs["VariableNames"])
            fields = [names.index(k) for k in (b"dens", b"mom1", b"mom2", b"Etot", b"B1", b"B2")]
            data = f["hydro"]
            if data.dtype.itemsize != 8 or data.shape[1:3] != (1, 1):
                raise ValueError("Expected a single planar MeshBlock in double precision")
            size = self.cells*self.n
            if data.shape[-2:] != (size, size):
                raise ValueError(f"Expected native {size}x{size} fields. Check the resolution.")
            # Read only the conserved variables and the two staggered fields.
            q = np.empty((6, size, size))
            for dst, src in enumerate(fields):
                data.read_direct(q[dst], np.s_[src, 0, 0, :, :])
            return self.model.from_fom_state(q)

    def intervals(self):
        """Group the actual CFL schedule by output, omitting unused terminal dt."""
        pattern = r"^cycle=(\d+) time=(\S+) dt=(\S+)"
        matches = re.findall(pattern, (self.folder / "native.log").read_text(), re.M)
        if len(matches) < self.frames:
            raise ValueError("Incomplete native run log")
        cycles, times, dt = np.asarray(matches, dtype=float).T
        edges = np.arange(self.frames)*SAVE_DT
        indices = np.searchsorted(times, edges - 1e-10)
        if (not np.array_equal(cycles, np.arange(len(cycles))) or indices[-1] != len(times)-1
                or not np.allclose(times[indices], edges, atol=1e-10, rtol=0)
                or not np.allclose(np.diff(times), dt[:-1], atol=1e-12, rtol=0)
                or not np.all(dt[:-1] > 0)):
            raise ValueError("Invalid native cycle sequence or output schedule")
        return np.split(dt[:-1], indices[1:-1])

    def check_initial(self):
        tiles = self.tiles
        m = self.model
        initial = initialize(m, tiles)
        native = self.frame(0)
        np.testing.assert_allclose(initial, native, rtol=0, atol=1e-10)
        measured = parameters(m, initial)
        np.testing.assert_allclose(measured, tiles, rtol=1e-11, atol=0)
        return dict(max_state_error=float(abs(initial-native).max()),
                    max_relative_parameter_error=float(abs(measured/tiles-1).max()),
                    max_div_b=float(abs(m.div_b(initial)).max()))


def check_catalog(source):
    """Check every sampled pair and split against the external case manifests."""
    for n in (3, 6):
        tiles, labels = layouts(n)
        path = source / "configs" / f"lsem_{n}x{n}_{len(labels)}_t3.json"
        cases = json.loads(path.read_text())["tile"]["cases"]
        np.testing.assert_array_equal([c["split"] for c in cases], labels)
        for i, case in enumerate(cases):
            pairs = [[[d["Ms"], d["beta0"]] for d in row] for row in case["tiles"]]
            np.testing.assert_array_equal(tiles[i], pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/vortex"))
    parser.add_argument("--binary", type=Path, help="Generate new cases with ot_parameterized")
    parser.add_argument("--source", type=Path, help="Verify the ideal-ot-athena case manifests")
    args = parser.parse_args()
    if args.source:
        check_catalog(args.source)
    for size, index in TRAIN + TEST:
        case = NativeCase(args.output, size, index)
        if args.binary:
            case.generate(args.binary)
        print(case.folder.name, case.check_initial(), sum(map(len, case.intervals())), "cycles")
