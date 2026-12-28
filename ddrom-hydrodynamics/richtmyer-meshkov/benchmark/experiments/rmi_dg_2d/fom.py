"""Nondimensional single-interface Richtmyer–Meshkov DG(0) benchmark."""

from dataclasses import dataclass
from functools import cache
import ctypes as ct
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


SOURCE = Path(__file__).with_name("dg_kernel.c")


@dataclass(frozen=True)
class Config:
    nx: int = 384
    ny: int = 96
    width: float = 4.0
    height: float = 1.0
    final_time: float = 3.0
    frames: int = 61
    cfl: float = 0.42
    mach: float = 1.35
    density_left: float = 1.0
    density_right: float = 2.5
    pressure: float = 1.0
    shock_x: float = 0.35
    interface_x: float = 1.10
    amplitude: float = 0.045
    mode: int = 1
    phase: float = 0.0
    gamma: float = 1.4
    interface_thickness: float = 0.01

    def __post_init__(self):
        if not all(isinstance(v, (int, np.integer)) for v in (self.nx, self.ny, self.frames, self.mode)):
            raise ValueError("Mesh, output count and interface mode must be integers")
        if min(self.nx, self.ny, self.frames) < 2 or self.mode < 1:
            raise ValueError("Use at least two cells per axis, two frames, and a positive mode")
        values = (self.width, self.height, self.final_time, self.cfl, self.mach, self.density_left,
                  self.density_right, self.pressure, self.shock_x, self.interface_x, self.amplitude,
                  self.phase, self.gamma, self.interface_thickness)
        if not all(np.isfinite(values)):
            raise ValueError("Configuration values must be finite")
        if min(self.width, self.height, self.final_time, self.density_left, self.density_right,
               self.pressure, self.interface_thickness) <= 0:
            raise ValueError("Box, time, thermodynamic states and interface thickness must be positive")
        if not (0 < self.cfl <= 0.5 and self.mach > 1 and self.gamma > 1 and self.amplitude >= 0):
            raise ValueError("Require CFL in (0,0.5], a supersonic incident shock and gamma > 1")
        if (not 0 < self.shock_x < self.interface_x - self.amplitude
                or self.interface_x + self.amplitude + self.interface_thickness >= self.width):
            raise ValueError("The incident shock must start left of the entire interface")

    @property
    def dx(self):
        return self.width / self.nx

    @property
    def dy(self):
        return self.height / self.ny


def conserved(primitive_state, gamma=1.4):
    """Map density, two velocities, pressure and heavy-gas fraction to conserved fields."""
    density, u, v, pressure, fraction = np.moveaxis(np.asarray(primitive_state, dtype=float), -1, 0)
    energy = pressure / (gamma - 1) + 0.5 * density * (u*u + v*v)
    return np.stack((density, density*u, density*v, energy, density*fraction), axis=-1)


def primitive(state, gamma=1.4):
    density, mx, my, energy, tracer = np.moveaxis(state, -1, 0)
    u, v = mx / density, my / density
    pressure = (gamma - 1) * (energy - 0.5 * (mx*u + my*v))
    return np.stack((density, u, v, pressure, tracer / density), axis=-1)


def shock_data(config):
    """Normal-shock Rankine–Hugoniot states, in a still pre-shock light gas."""
    gamma, mach = config.gamma, config.mach
    ratio = ((gamma + 1) * mach**2) / ((gamma - 1) * mach**2 + 2)
    pa = config.pressure * (1 + (2 * gamma / (gamma + 1)) * (mach**2 - 1))
    speed = mach * np.sqrt(gamma * config.pressure / config.density_left)
    u = speed * (1 - 1 / ratio)
    return {"incident_shock_speed": float(speed), "postshock_density": float(config.density_left * ratio),
            "postshock_velocity": float(u), "postshock_pressure": float(pa)}


@cache
def inflow(config):
    shock = shock_data(config)
    return conserved([shock["postshock_density"], shock["postshock_velocity"], 0,
                      shock["postshock_pressure"], 0], config.gamma)


def initial(config):
    """Cell averages with an incident shock and a finite-thickness sinusoidal contact."""
    x = (np.arange(config.nx) + 0.5) * config.dx
    y = (np.arange(config.ny) + 0.5) * config.dy
    nodes, weights = np.polynomial.legendre.leggauss(4)
    smooth = np.zeros((config.ny, config.nx, 5))
    for node_y, weight_y in zip(nodes, weights, strict=True):
        angle = 2 * np.pi * config.mode * (y + 0.5 * config.dy * node_y) / config.height + config.phase
        interface = config.interface_x + config.amplitude * np.cos(angle)
        for node_x, weight_x in zip(nodes, weights, strict=True):
            fraction = 0.5 * (1 + np.tanh(((x + 0.5 * config.dx * node_x)[None, :] - interface[:, None])
                                          / config.interface_thickness))
            density = config.density_left + (config.density_right - config.density_left) * fraction
            weight = 0.25 * weight_y * weight_x
            smooth[..., 0] += weight * density
            smooth[..., 4] += weight * density * fraction
    smooth[..., 3] = config.pressure / (config.gamma - 1)
    shocked = np.clip((config.shock_x - (x - 0.5 * config.dx)) / config.dx, 0, 1)[None, :, None]
    return (1 - shocked) * smooth + shocked * inflow(config)


@cache
def native():
    directory = TemporaryDirectory(prefix="rmi-dg-")
    if sys.platform == "darwin":
        output = Path(directory.name) / "rmi_dg.dylib"
        linker = "-dynamiclib"
    else:
        output = Path(directory.name) / "rmi_dg.so"
        linker = "-shared"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O3", "-fPIC", linker,
                    str(SOURCE), "-o", str(output), "-lm"], check=True)
    library = ct.CDLL(str(output))
    pointer = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    library.rmi_rhs.argtypes = [pointer, ct.c_int, ct.c_int, ct.c_double, ct.c_double,
                                ct.c_double, pointer, pointer, pointer, pointer]
    library.rmi_rhs.restype = ct.c_int
    library.rmi_maximum_rate.argtypes = [pointer, ct.c_size_t, ct.c_double, ct.c_double,
                                         ct.c_double, pointer]
    library.rmi_maximum_rate.restype = ct.c_double
    return directory, library


def as_state(state, config):
    array = np.ascontiguousarray(state, dtype=np.float64)
    if array.shape != (config.ny, config.nx, 5):
        raise ValueError(f"Expected state shape {(config.ny, config.nx, 5)}")
    return array


def rhs(state, config):
    """Evaluate the DG rate and the integrated net influx across physical boundaries."""
    state = as_state(state, config)
    derivative = np.empty_like(state)
    scratch = np.empty((config.ny, config.nx, 4))
    net = np.empty(5)
    error = native()[1].rmi_rhs(state, config.nx, config.ny, config.dx, config.dy, config.gamma,
                                inflow(config), scratch, derivative, net)
    if error:
        raise FloatingPointError("DG stage contains nonfinite or nonpositive density or pressure")
    return derivative, net


def time_step(state, config):
    """CFL step estimate using the maximum physical wavespeed in each direction."""
    state = as_state(state, config)
    rate = native()[1].rmi_maximum_rate(state, config.nx * config.ny, config.dx, config.dy, config.gamma,
                                       inflow(config))
    if not np.isfinite(rate) or rate <= 0:
        raise FloatingPointError("Cannot estimate a stable step from an inadmissible state")
    return config.cfl / rate


def solve(config, initial_state=None, *, observe=None):
    """Advance SSPRK2 (Heun), clipping the last step at each requested output time."""
    state = initial(config) if initial_state is None else as_state(initial_state, config).copy()
    native()
    times = np.linspace(0, config.final_time, config.frames)
    area = config.dx * config.dy
    total_initial = state.sum(axis=(0, 1)) * area
    net_total = np.zeros(5)
    saved = np.empty((config.frames, config.ny, config.nx, 5))
    errors = np.empty((config.frames, 5))
    steps = []
    t = 0.0
    started = perf_counter()
    for index, target in enumerate(times):
        while t < target:
            remaining = target - t
            dt = min(time_step(state, config), remaining)
            rate, boundary = rhs(state, config)
            stage = state + dt * rate
            next_rate, next_boundary = rhs(stage, config)
            state += (0.5 * dt) * (rate + next_rate)
            net_total += (0.5 * dt) * (boundary + next_boundary)
            steps.append(dt)
            t = target if dt == remaining else t + dt
        saved[index] = state
        errors[index] = state.sum(axis=(0, 1)) * area - total_initial - net_total
        if observe is not None:
            observe(index, t, state)
    elapsed = perf_counter() - started
    rho = saved[..., 0]
    momentum = saved[..., 1:3]
    pressure = (config.gamma - 1) * (saved[..., 3] - 0.5 * (momentum**2).sum(axis=-1) / rho)
    fraction = saved[..., 4] / rho
    if not np.all(np.isfinite(saved)) or np.min(rho) <= 0 or np.min(pressure) <= 0:
        raise FloatingPointError("DG trajectory contains an inadmissible saved state")
    return dict(times=times, states=saved, conservation_residual=errors,
                integrated_boundary_total=net_total, time_steps=np.array(steps), step_count=len(steps),
                wall_seconds=elapsed, time_step_min=min(steps), time_step_max=max(steps),
                min_density=float(np.min(rho)), min_pressure=float(np.min(pressure)),
                min_heavy_fraction=float(np.min(fraction)), max_heavy_fraction=float(np.max(fraction)))
