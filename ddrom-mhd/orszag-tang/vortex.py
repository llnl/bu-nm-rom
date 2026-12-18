"""Orszag–Tang MHD cases on periodic unit tiles in Athena++ face ordering."""
import numpy as np


def catalog():
    """The 11 by 11 grid in (sonic Mach number, initial plasma beta)."""
    i, j = np.divmod(np.arange(121), 11)
    return np.column_stack(((80 + 4*i) / 100, (40 + 2*j) / 15))


def layouts(n):
    """Return parameters [case, y, x, parameter] and split labels in case order."""
    if n not in (3, 6):
        raise ValueError("MHD tiled cases have size 3 or 6")
    count, seed = (100, 42) if n == 3 else (10, 44)
    rng = np.random.default_rng(seed)
    tiles = catalog()[rng.integers(121, size=(count, n, n))]
    labels = np.full(count, "test", dtype="U10")
    if n == 3:
        order = rng.permutation(count)
        labels[order[:70]] = "train"
        labels[order[70:85]] = "validation"
    return tiles, labels


def _weights(x, count, width):
    """Distribute each point between the two tiles meeting at its nearest edge."""
    edge = np.floor(x + 0.5).astype(int)
    t = np.clip((x - edge) / width + 0.5, 0, 1)
    right = t**3 * (10 + t * (6*t - 15))
    unit = np.eye(count)
    return unit[(edge - 1) % count] * (1-right[:, None]) + unit[edge % count] * right[:, None]


def _solenoidal(bx, by):
    """Remove the longitudinal Fourier component for forward face differences."""
    dx = np.expm1(2j*np.pi * np.fft.fftfreq(bx.shape[1]))[None, :]
    dy = np.expm1(2j*np.pi * np.fft.fftfreq(bx.shape[0]))[:, None]
    norm = abs(dx)**2 + abs(dy)**2
    norm[0, 0] = 1.0
    x, y = np.fft.fft2([bx, by])
    longitudinal = (dx*x + dy*y) / norm
    return np.fft.ifft2([x - dx.conj()*longitudinal, y - dy.conj()*longitudinal]).real


def magnetic_squared(bx, by):
    """Interpolate left and bottom face fields to cell centers before squaring."""
    return 0.25 * ((bx + np.roll(bx, -1, 1))**2 + (by + np.roll(by, -1, 0))**2)


def pressure(model, state):
    """Unfloored gas pressure in canonical order, including cross-tile faces."""
    rho, mx, my, energy, bx, by = model.to_fom_state(state)
    if np.any(rho <= 0):
        raise ValueError("Nonpositive density")
    return (model.gamma - 1) * (energy - 0.5 * ((mx**2 + my**2)/rho + magnetic_squared(bx, by)))


def _means(field, rows, cols):
    ny, nx = field.shape
    return field.reshape(rows, ny//rows, cols, nx//cols).mean(axis=(1, 3))


def parameters(model, state):
    """Measure Ms and beta0 from tile means, independent of the numerical DD."""
    rho, mx, my, _, bx, by = model.to_fom_state(state)
    rows, cols = int(model.ly), int(model.lx)
    p = _means(pressure(model, state), rows, cols)
    speed2 = _means((mx**2 + my**2)/rho**2, rows, cols)
    b2 = _means(magnetic_squared(bx, by), rows, cols)
    return np.stack([np.sqrt(speed2 / (model.gamma*p)), 2*p/b2], axis=-1)


def initialize(model, tiles, width=0.2):
    """Set a single (Ms, beta0) pair or a [row, col, 2] array of unit tiles.

    Physical and numerical partitions can differ. Match mean gas pressure
    by separable linear solves. Rescale magnetic amplitudes iteratively after
    periodic face projection to recover the requested magnetic energy per tile.
    """
    tiles = np.asarray(tiles, dtype=float)
    if tiles.shape == (2,):
        tiles = tiles[None, None, :]
    if (tiles.ndim != 3 or tiles.shape[-1] != 2 or tiles.size == 0
            or not np.isfinite(tiles).all() or np.any(tiles < [0.8, 8/3])
            or np.any(tiles > [1.2, 4])):
        raise ValueError("Expected unit tiles with Ms in [0.8,1.2] and beta0 in [8/3,4]")
    rows, cols, _ = tiles.shape
    cells = model.nx // cols
    if ((model.ly, model.lx) != (rows, cols) or (model.ny, model.nx) != (cells*rows, cells*cols)
            or cells < 8 or not 0 < width < 0.5 or (rows*cols > 1 and width*cells < 8)):
        raise ValueError("Use square cells, at least 8 per unit tile and 8 across each transition")
    x = (np.arange(model.nx) + 0.5) / cells
    y = (np.arange(model.ny) + 0.5) / cells
    u, v = np.broadcast_arrays(-np.sin(2*np.pi*y[:, None]), np.sin(2*np.pi*x))
    wave = np.sin(4*np.pi*x)
    ms, beta = tiles.transpose(2, 0, 1)
    target_p = 1 / (model.gamma * ms**2)
    target_b2 = 2 * target_p / beta
    amplitude = np.sqrt(target_b2)
    if rows*cols == 1:
        p = target_p.item()
        bx = amplitude.item() * u
        by = np.broadcast_to(amplitude.item() * wave, u.shape)
    else:
        cx, cy = _weights(x, cols, width), _weights(y, rows, width)
        fx = _weights(np.arange(model.nx)/cells, cols, width)
        fy = _weights(np.arange(model.ny)/cells, rows, width)
        ax, ay = cx.reshape(cols, cells, cols).mean(1), cy.reshape(rows, cells, rows).mean(1)
        coefficients = np.linalg.solve(ax, np.linalg.solve(ay, target_p).T).T
        p = cy @ coefficients @ cx.T
        if np.min(p) <= 0:
            raise ValueError("Blended pressure is nonpositive")
        for _ in range(40):
            bx, by = _solenoidal(u * (cy @ amplitude @ fx.T), wave * (fy @ amplitude @ cx.T))
            ratio = target_b2 / _means(magnetic_squared(bx, by), rows, cols)
            if np.max(abs(ratio - 1)) < 1e-13:
                break
            amplitude *= np.sqrt(ratio)
        else:
            raise RuntimeError("Magnetic tile calibration did not converge")
    energy = p/(model.gamma-1) + 0.5 * (u*u + v*v + magnetic_squared(bx, by))
    return model.from_fom_state(np.stack([np.ones_like(u), u, v, energy, bx, by]))
