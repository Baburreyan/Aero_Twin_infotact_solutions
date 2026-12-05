"""Rectangular plate FTCS; insulated y edges via reflected ghost nodes."""
import numpy as np
from .config_loader import validate_config, thermal_diffusivity
from .discretization import spatial_grid, time_grid
from .stability import stable_dt
from .solver_1d import hot_boundary
from ..physical_modelling.boundary_conditions import initial_temperature, right_temperature


def step_2d(old, rx, ry, left, right):
    # Array order is (y, x). Reflect y neighbours to enforce zero normal flux.
    padded = np.pad(old, ((1, 1), (0, 0)), mode='reflect')
    center = old[:, 1:-1]
    new = old.copy()
    new[:, 1:-1] = center + rx * (old[:, 2:] - 2 * center + old[:, :-2]) + ry * (padded[2:, 1:-1] - 2 * center + padded[:-2, 1:-1])
    new[:, 0], new[:, -1] = left, right
    return new


def solve_2d(config, nx=51, ny=26, requested_dt=0.1):
    validate_config(config)
    a = thermal_diffusivity(config)
    x = spatial_grid(config['geometry']['length'], nx)
    y = spatial_grid(config['geometry']['width'], ny)
    dx, dy = x[1] - x[0], y[1] - y[0]
    t = time_grid(config['simulation']['duration'], stable_dt(a, dx, dy, requested=requested_dt))
    if len(t) * nx * ny > 10_000_000:
        raise ValueError('Temperature history exceeds prototype memory limit')
    rx, ry = a * (t[1] - t[0]) / dx**2, a * (t[1] - t[0]) / dy**2
    c = config['conditions']
    history = np.empty((len(t), ny, nx))
    history[0] = initial_temperature(c)
    for n in range(1, len(t)):
        history[n] = step_2d(history[n-1], rx, ry, hot_boundary(c, t[n]), right_temperature(c))
    return x, y, t, history
