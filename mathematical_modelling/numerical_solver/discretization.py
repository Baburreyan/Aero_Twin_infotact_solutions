"""Uniform grids including both endpoints."""
import math
import numpy as np


def spatial_grid(length, points):
    if not math.isfinite(length) or length <= 0 or not isinstance(points, int) or points < 3:
        raise ValueError('Require positive length and at least three grid points')
    return np.linspace(0, length, points)


def time_grid(duration, max_dt):
    if not all(math.isfinite(v) and v > 0 for v in (duration, max_dt)):
        raise ValueError('Duration and time step must be positive and finite')
    steps = math.ceil(duration / max_dt)
    if steps > 1_000_000:
        raise ValueError('Too many time steps; use a coarser grid')
    return np.linspace(0, duration, steps + 1)
