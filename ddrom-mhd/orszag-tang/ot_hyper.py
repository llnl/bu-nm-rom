"""Windowed residual minimization with shared local manifolds and optional coupling."""
from dataclasses import dataclass
import json

import numpy as np

from ot_graph import Graph
from ot_patches import PatchDecoder
from ot_pod import SharedPOD
from ot_windows import PositiveStep, Windows


@dataclass(frozen=True)
class Config:
    patch: int
    rank: int
    network: str = "linear"
    dimension: int = 8     # zero keeps the independent coordinates of every patch
    windows: int = 32      # total for coupled models, per patch for independent ones
    steps: int = 4         # per interval of length 0.01
    iterations: int = 2    # sampled Gauss-Newton iterations
    ridge: float = 1.e-9
    seed: int = 721

    def __post_init__(self):
        if (min(self.patch-3, self.rank, self.windows, self.steps, self.iterations) < 1
                or self.dimension < 0 or self.ridge < 0 or not np.isfinite(self.ridge)):
            raise ValueError("Invalid hyper-reduction configuration")


def load_trial(directory, cfg, index):
    folder = directory/f"p{cfg.patch}_r{cfg.rank}"
    info = json.loads((folder/"training.json").read_text())
    if index in info["train"]:
        raise ValueError("Evaluation trajectory used during training")
    basis = SharedPOD.load(folder/"pod.npz")
    graph = None if cfg.network == "linear" else Graph.load(folder/f"{cfg.network}.npz")
    if graph is not None and any(graph.meta[key] != value for key, value in info.items()):
        raise ValueError("Mismatched graph metadata")
    modes = None
    if cfg.dimension:
        with np.load(folder/"spatial.npz", allow_pickle=False) as data:
            modes = data["modes"][:, :cfg.dimension].copy()
    return basis, graph, modes


def window_positions(model, cfg):
    """Sample local rows only where both faces use this patch's potential.

    The VL2 flux stencil may still cross patch boundaries. Uniform random
    selection is seeded and independent of the test state and its solution.
    """
    rng = np.random.default_rng(cfg.seed)
    p, nt = cfg.patch, model.shape[0]
    if cfg.dimension:
        if cfg.windows > nt:
            raise ValueError("Too many distinct sampled patches")
        ids = rng.permutation(nt)[:cfg.windows]
        local = rng.integers(2, p-5, size=(cfg.windows, 2)) if p >= 8 else np.zeros((cfg.windows, 2), int)
    else:
        pool = np.array([(j, i) for j in range(0, p-4, 4) for i in range(0, p-4, 4)])
        if len(pool) < cfg.windows:
            raise ValueError("Too many windows per patch")
        ids = np.repeat(np.arange(nt), cfg.windows)
        local = pool[rng.permutation(len(pool))[:cfg.windows]]
    origins = np.column_stack(divmod(ids, model.nsub_x))*p + np.tile(local, (len(ids)//len(local), 1))
    rows = np.arange(6*p*p).reshape(6, p, p)
    selected = np.stack([rows[:, j:j+4, i:i+4].ravel() for j, i in local])
    return origins, ids, selected


def _solve(jac, rhs, ridge):
    """Small batched Tikhonov least-squares solves, ridge relative to mean curvature."""
    jt = jac.swapaxes(-1, -2)
    normal = jt @ jac
    r = normal.shape[-1]
    scale = np.trace(normal, axis1=-2, axis2=-1)/r
    normal += (ridge*scale)[..., None, None]*np.eye(r)
    return np.linalg.solve(normal, jt @ rhs)


class HyperROM:
    def __init__(self, model, initial, cfg, basis, graph=None, modes=None):
        self.cfg, self.model, self.graph = cfg, model, graph
        nt, _, sy, sx = model.shape
        if (sy != cfg.patch or sy != sx or sy < 5
                or (graph is None) != (cfg.network == "linear")
                or (modes is None) != (cfg.dimension == 0)):
            raise ValueError("Model dimensions do not match configuration")
        r = cfg.rank
        if graph is None:
            basis = basis.truncate(r)
        elif graph.rank != r or r + len(graph.layers[-1][1]) != basis.rank:
            raise ValueError("Graph rank does not match basis")
        self.decoder = PatchDecoder(model, initial, basis)
        origins, ids, rows = window_positions(model, cfg)
        self.sampler = Windows(model, origins)
        self.modes = modes
        if modes is not None:
            if modes.shape != (nt*r, cfg.dimension):
                raise ValueError("Incorrect stacked patch basis")
            self.coord = modes.reshape(nt, r, cfg.dimension)[ids]
            self.map = self.decoder.local[rows]
            self.linear = (self.map[:, :, :r] @ self.coord).reshape(-1, cfg.dimension)
            self.shape = (cfg.dimension,)
        else:
            self.map = self.decoder.local[rows.ravel()]
            self.linear = self.map[:, :r]
            self.shape = (nt, r)
        if graph is None:
            # Form a stable regularized inverse once, without an identity of sample size.
            u, s, vt = np.linalg.svd(self.linear, full_matrices=False)
            reg = cfg.ridge*(s@s)/self.linear.shape[-1]
            if not reg and (len(s) < self.linear.shape[-1] or s[-1] <= 1e-13*s[0]):
                raise ValueError("Rank-deficient samples")
            self.inverse = (vt.T * (s/(s*s+reg))) @ u.T

    def decode(self, z):
        coeff = z if self.modes is None else (self.modes @ z).reshape(-1, self.cfg.rank)
        if self.graph is not None:
            coeff = self.graph.lift(coeff)
        return self.decoder.decode_global(coeff.ravel()).reshape(self.model.shape)

    def sampled(self, z, derivative=False):
        """Sampled physical increments and their exact reduced Jacobian."""
        if self.graph is None:
            delta = self.linear @ z if self.modes is not None else z @ self.linear.T
            return (delta, self.linear) if derivative else delta
        local = z if self.modes is None else self.coord @ z
        result = self.graph.lift(local, jacobian=derivative)
        coeff = result[0] if derivative else result
        if self.modes is None:
            delta = coeff @ self.map.T
        else:
            delta = (self.map @ coeff[..., None]).ravel()
        if not derivative:
            return delta
        r = self.cfg.rank
        jac = self.map[..., :r] + self.map[..., r:] @ result[1]
        if self.modes is not None:
            jac = (jac @ self.coord).reshape(-1, self.cfg.dimension)
        return delta, jac

    def propose(self, q, previous, dt):
        update = self.sampler.rhs(q, dt)*dt
        update = update.ravel() if self.modes is not None else update.reshape(len(previous), -1)
        if self.graph is None:
            dz = self.inverse @ update if self.modes is not None else update @ self.inverse.T
            return previous + dz
        trial = previous
        for iteration in range(self.cfg.iterations):
            value, jac = self.sampled(trial, derivative=True)
            if iteration == 0:
                target = value + update
            diff = target-value
            dz = _solve(jac, diff[..., None], self.cfg.ridge)[..., 0]
            # Require a decreasing sampled defect, including for sparse graphs.
            before = np.sum(diff*diff)
            for scale in (1., .5, .25, .125, .0625):
                candidate = trial + scale*dz
                if np.sum((target-self.sampled(candidate))**2) <= before*(1.+1.e-12)+1.e-25:
                    trial = candidate
                    break
            else:
                raise RuntimeError("No descent in sampled defect")
        return trial

    def forecast(self, outputs=1, density=.1, pressure=.04, subdivisions=5, collect=False,
                 schedule=None):
        """Advance without reading evolved states or a reference time schedule."""
        if outputs < 1 or subdivisions < 0:
            raise ValueError("Invalid horizon or step subdivision limit")
        if schedule is not None and (len(schedule) != outputs or any(
                not np.all(np.asarray(steps) > 0) or abs(sum(steps)-.01) > 1.e-10
                for steps in schedule)):
            raise ValueError("Invalid prescribed time intervals")
        z = np.zeros(self.shape)
        q = self.decoder.reference.reshape(self.model.shape)
        guard = PositiveStep(self.sampler, density, pressure)
        guard.check_initial(q)
        info = dict(steps=0, retries=0, time=0., status="ok", total_windows=len(self.sampler.origins))
        history = []
        for frame in range(outputs):
            pending = ([(.01/self.cfg.steps, 0)]*self.cfg.steps if schedule is None else
                       [(float(dt), 0) for dt in reversed(schedule[frame])])
            while pending:
                dt, level = pending.pop()
                try:
                    candidate = self.propose(q, z, dt)
                    state, trial = guard.accept(self.decode, z, candidate)
                except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                    if level >= subdivisions:
                        info.update(status="failed", reason=str(exc), failed_dt=dt)
                        break
                    pending.extend([(dt/2, level+1)]*2)
                    info["retries"] += 1
                    continue
                q, z = state, trial
                info["steps"] += 1
                info["time"] += dt
            if info["status"] != "ok":
                break
            if collect:
                history.append(z.copy())
        info.update(limited=guard.limited, min_factor=guard.min_factor)
        if info["steps"]:
            info.update(min_density=float(guard.minima[0]), min_pressure=float(guard.minima[1]))
        return q, z, info, history
