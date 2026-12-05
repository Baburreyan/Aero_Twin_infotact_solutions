"""Transient heat conduction in a rod using explicit FTCS."""
import numpy as np
from .config_loader import validate_config, thermal_diffusivity
from .discretization import spatial_grid, time_grid
from .stability import stable_dt


def step_1d(old, r, left, right):
    new = old.copy()
    new[1:-1] = old[1:-1] + r * (old[2:] - 2 * old[1:-1] + old[:-2])
    new[0], new[-1] = left, right
    return new


def hot_boundary(c, t):
    fraction = min(t / c['heating_ramp_seconds'], 1.0)
    return c['initial_temperature'] + fraction * (c['hot_boundary_temperature'] - c['initial_temperature'])


def solve_1d(config, nx=51, requested_dt=0.1):
    validate_config(config)
    a = thermal_diffusivity(config)
    x = spatial_grid(config['geometry']['length'], nx)
    dx = x[1] - x[0]
    t = time_grid(config['simulation']['duration'], stable_dt(a, dx, requested=requested_dt))
    if len(t) * nx > 10_000_000:
        raise ValueError('Temperature history exceeds prototype memory limit')
    r = a * (t[1] - t[0]) / dx**2
    c = config['conditions']
    history = np.empty((len(t), nx))
    history[0] = c['initial_temperature']
    for n in range(1, len(t)):
        history[n] = step_1d(history[n-1], r, hot_boundary(c, t[n]), c['cold_boundary_temperature'])
    return x, t, history
