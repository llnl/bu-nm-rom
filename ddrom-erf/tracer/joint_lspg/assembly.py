"""Joint LSPG with disjoint square patches and a periodic horizontal stencil.

The shear has no vertical flux. Complete horizontal bands can therefore
use different patch sizes without introducing a boundary condition at 4 m.
The basis is orthonormal, so the global least-squares update projects the
full RK3 polynomial. Projecting between its stages would change the solver.
"""

import numpy as np
from scipy import fft

from .problem import DT, DX, stages, wind_profile
from .training import basis

CUT = 32  # cells below z = 4 m


def shift(v, offset, phase, b):
    """Read local x+offset, using the neighboring component for a crossed seam."""
    idx = np.arange(b) + offset
    value = v.reshape(len(phase), b, b, -1)[:, idx % b]
    return (value * (phase[:, None] ** (idx // b))[:, :, None, None]).reshape(v.shape)


def _unpacked(D, b, phase, lo, hi, verify):
    """Control assembly. Apply the periodic stencil explicitly to each column."""
    r = D.shape[1]
    q = (hi - lo) // b
    V = np.broadcast_to(D, (len(phase), *D.shape)).astype(complex)
    W = V.conj().swapaxes(-1, -2)
    z = (np.arange(lo, hi) + 0.5) * DX
    speed = -DT / DX * wind_profile(z, 8.0).reshape(q, b)

    def difference(v):
        return (
            shift(v, -2, phase, b)
            - 6 * shift(v, -1, phase, b)
            + 3 * v
            + 2 * shift(v, 1, phase, b)
        ) / 6

    def apply(J, scale):
        L = W.reshape(len(phase), r, b, b).transpose(0, 3, 1, 2)
        R = J.reshape(len(phase), b, b, r).transpose(0, 2, 1, 3)
        local = (L @ R).transpose(1, 0, 2, 3).reshape(b, -1)
        return (scale @ local).reshape(q, len(phase), r, r)

    G = difference(V)
    G2 = difference(G)
    G3 = difference(G2)
    K = apply(G, speed)
    step = np.eye(r) + K + 0.5 * apply(G2, speed**2) + apply(G3, speed**3) / 6
    return step, K if verify else None


def _operators(D, b, phase, lo, hi, verify):
    """Project the exact RK3 polynomial before combining periodic neighbors.

    A power of the x stencil can reach two patches upstream when b is four.
    Separate the real coupling blocks by patch offset, then apply the phase
    once per reduced block. No stage is projected inside a stencil power.
    """
    r = D.shape[1]
    offsets = np.arange(-6 // b, 2)
    x = np.arange(b)
    delta = offsets[:, None, None] * b + x[None, :] - x[:, None]
    stencil = np.array([1.0, -6.0, 3.0, 2.0]) / 6
    power = np.ones(1)
    taps = []
    for degree in (1, 2, 3):
        power = np.convolve(power, stencil)
        # The first coefficient of the degree-p stencil reads x - 2p.
        # The zero padding also covers all shifts outside its support.
        taps.append(np.pad(power, 1).take(delta + 2 * degree + 1, mode="clip"))
    rows = D.reshape(b, b, r).transpose(1, 0, 2)  # local z, local x, POD
    action = np.stack(taps, axis=1)[:, :, None] @ rows
    blocks = rows.swapaxes(-1, -2) @ action  # offset, degree, z, test, trial
    phases = phase[:, None] ** offsets
    z = (np.arange(lo, hi) + 0.5) * DX
    speed = -DT / DX * wind_profile(z, 8.0).reshape(-1, b)

    def combine(weights, projected):
        local = weights @ projected.reshape(len(offsets), weights.shape[1], r * r)
        return (phases @ local.transpose(1, 0, 2)).reshape(len(speed), len(phase), r, r)

    weights = np.concatenate((speed, speed**2 / 2, speed**3 / 6), axis=1)
    step = combine(weights, blocks)
    step += np.eye(r)
    increment = combine(speed, blocks[:, 0]) if verify else None
    return step, increment


class Zone:
    """A complete set of horizontal rings at their absolute heights."""

    def __init__(self, case, fit, b, r, lo, hi, kind, verify, optimized):
        if (
            b <= 0
            or case.n % b
            or case.n // b < 2
            or case.steps % case.stride
            or not 0 <= lo < hi <= case.n
            or lo % b
            or hi % b
        ):
            raise ValueError("Need complete periodic components and tiled height bands")
        self.s, self.b, self.r = case, b, r
        self.lo, self.hi = lo, hi
        self.q, self.nz = case.n // b, (hi - lo) // b
        self.patches = self.q * self.nz
        self.dofs = self.patches * r

        self.D = basis(fit, b, b, r, kind)
        self.phase = np.exp(2j * np.pi * np.fft.rfftfreq(self.q))
        operator = _operators if optimized else _unpacked
        step, increment = operator(self.D, b, self.phase, lo, hi, verify)
        if verify:
            self.K, self.step = increment, step
        # Compose the reduced update once per native time step, even when
        # only every fourth field is requested.
        saved = np.linalg.matrix_power(step, case.stride)
        self.powers = [np.ascontiguousarray(saved.swapaxes(-1, -2))]
        while 2 ** len(self.powers) < case.frames:
            self.powers.append(self.powers[-1] @ self.powers[-1])

    def encode(self, u):
        patches = u[:, self.lo : self.hi].reshape(self.q, self.b, self.nz, self.b)
        rows = patches.transpose(2, 0, 1, 3).reshape(self.nz, self.q, self.b**2)
        return fft.rfft(rows @ self.D, axis=1)

    def rollout(self, c):
        """Apply successively doubled powers to disjoint output blocks."""
        n = self.s.frames
        h = np.empty((*c.shape[:-1], n, self.r), complex)
        h[:, :, 0] = c
        for level, A in enumerate(self.powers):
            width = 2**level
            np.matmul(
                h[:, :, : min(width, n - width)],
                A,
                out=h[:, :, width : min(2 * width, n)],
            )
        return h

    def write(self, coeff, out):
        """Invert only the owned bands and decode directly into the requested output."""
        q, b, r, h = self.q, self.b, self.r, self.nz
        y = fft.irfft(coeff, n=q, axis=1, overwrite_x=True)
        frames = y.shape[2]
        dest = out[:, :, self.lo : self.hi].reshape(frames, q, b, h, b)
        for t in range(0, frames, 8):
            block = y[:, :, t : t + 8].transpose(2, 1, 0, 3).copy()
            a = block.reshape(-1, r)
            values = (a @ self.D.T).reshape(len(block), q, h, b * b)
            dest[t : t + 8] = values.reshape(len(block), q, h, b, b).transpose(
                0, 1, 3, 2, 4
            )

    def write_state(self, c, out):
        self.write(c[:, :, None, :], out[None])


class Joint:
    """A shared horizontal assembly, with one or two patch sizes."""

    form = "lspg"

    def __init__(self, case, kind, zones):
        self.s, self.kind, self.zones = case, kind, zones
        self.lower, self.upper = zones[0], zones[-1]
        self.dofs = sum(z.dofs for z in zones)
        self.patches = sum(z.patches for z in zones)

    def run(self, initial):
        s = self.s
        out = np.empty((s.frames, s.n, s.n))
        for zone in self.zones:
            zone.write(zone.rollout(zone.encode(initial)), out)
        return out

    def project(self, u):
        out = np.empty((self.s.n, self.s.n))
        for z in self.zones:
            z.write_state(z.encode(u), out)
        return out

    def _apply(self, u, attribute):
        out = np.empty((self.s.n, self.s.n))
        for z in self.zones:
            if not hasattr(z, attribute):
                raise ValueError("Reassemble with verify=True to inspect stage fields")
            c = (getattr(z, attribute) @ z.encode(u)[..., None])[..., 0]
            z.write_state(c, out)
        return out

    def increment(self, u):
        return self._apply(u, "K")

    def advance_stages(self, u):
        """Inspect the two explicit internal fields and the assembled step."""
        speed = -DT / (6 * DX) * wind_profile((np.arange(self.s.n) + 0.5) * DX, 8.0)

        def load(x):
            return speed * (
                np.roll(x, 2, 0) - 6 * np.roll(x, 1, 0) + 3 * x + 2 * np.roll(x, -1, 0)
            )

        a, v, _ = stages(self.project(u), load)
        return a, v, self._apply(u, "step")


def assemble(
    case,
    fit,
    b,
    r,
    top_b=None,
    top_rank=None,
    *,
    verify=False,
    kind="pod",
    optimized=True,
    cache=None,
):
    """Build uniform or layered LSPG. Only static operators may be shared."""
    if (top_b is None) != (top_rank is None):
        raise ValueError("Upper patch size and rank must be specified together")

    def zone(width, rank, lo, hi):
        key = (case, kind, width, rank, lo, hi, verify, optimized)
        if cache is None:
            return Zone(case, fit, width, rank, lo, hi, kind, verify, optimized)
        if key not in cache:
            cache[key] = Zone(case, fit, width, rank, lo, hi, kind, verify, optimized)
        return cache[key]

    if top_b is None:
        zones = (zone(b, r, 0, case.n),)
    else:
        if b >= top_b or case.n <= CUT:
            raise ValueError("Need smaller lower patches and two nonempty layers")
        zones = (zone(b, r, 0, CUT), zone(top_b, top_rank, CUT, case.n))
    return Joint(case, kind, zones)
