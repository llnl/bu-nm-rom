import numpy as np

from rod import DS, PATCH, Rod, reference

PATCHES = 128
L = PATCHES * PATCH
D = 0.09


def model(reduced=True):
    d = np.load("frozen.npz")
    m = (
        Rod(reference(PATCHES), d["basis"], (d["ids"], d["weights"]))
        if reduced
        else Rod(reference(PATCHES))
    )
    s = (m.indices + 0.5) * DS
    phase = s * 2 * np.pi
    m.spring = np.array([65.0, 85.0, 32.0])
    m.target = np.column_stack(
        (
            -0.55 * np.sin(phase) * np.cos(np.pi * s / L),
            -0.42 * np.exp(-0.5 * ((s - L / 2) / 0.60) ** 2),
            0.48 * np.sin(2 * np.pi * s / L),
        )
    )
    return m
