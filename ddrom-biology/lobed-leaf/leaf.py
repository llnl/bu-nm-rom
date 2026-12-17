import numpy as np


def geometry():
    n = 96
    y, x = np.indices((n, n)) + 0.5
    y -= n / 2
    # Smooth widening from petiole to palm, then five tapered fingers.
    half = np.interp(x, [0, 9, 17, 26, 30, 34], [7, 7, 18, 34, 38, 40])
    mask = (x < 34) & (abs(y) < half)
    lobe = np.zeros_like(x, dtype=int)
    p = 0.022 + 0.012 * np.exp(-(((x - 24) / 10) ** 2) - (y / 28) ** 2)
    for j in (-2, -1, 0, 1, 2):
        end = [78, 70, 56][abs(j)]
        t = np.clip((x - 33) / (end - 33), 0, 1)
        mid = j * (15.6 + 4 * t)
        radius = np.interp(t, [0, 0.22, 0.57, 0.86, 1], [7.9, 7.6, 7.1, 4.4, 1.2])
        active = (x >= 34) & (x < end) & (abs(y - mid) < radius)
        mask |= active
        lobe[active] = j
        side = np.clip((y - mid) / radius, -1, 1)
        gradient = -np.sign(j) * side if j else 0.58 * np.sin(2 * np.pi * t) * side
        pressure = 0.042 + 0.031 * gradient + 0.007 * np.sin(3 * np.pi * t + j)
        p[active] = pressure[active]
    return mask, p[mask], lobe[mask]
