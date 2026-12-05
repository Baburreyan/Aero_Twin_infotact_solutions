"""Independent exact-solution tests for the FTCS stepping kernels."""
import numpy as np
from .discretization import spatial_grid, time_grid
from .stability import stable_dt
from .solver_1d import step_1d
from .solver_2d import step_2d


def error_metrics(reference, predicted):
    a, b = np.asarray(reference), np.asarray(predicted)
    if a.shape != b.shape or a.size == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Require matching nonempty finite arrays')
    d = b - a
    return {'mae_K': float(np.mean(np.abs(d))), 'rmse_K': float(np.sqrt(np.mean(d*d))), 'max_error_K': float(np.max(np.abs(d)))}


def analytical_1d(nx=51):
    alpha, length, duration = 20 / (8200 * 500), 0.1, 10
    x = spatial_grid(length, nx)
    dx = x[1] - x[0]
    t = time_grid(duration, stable_dt(alpha, dx, requested=0.1*(50/(nx-1))**2))
    r = alpha * (t[1]-t[0]) / dx**2
    mode = 100*np.sin(np.pi*x/length)
    old = 300 + mode
    for _ in t[1:]:
        old = step_1d(old, r, 300, 300)
    exact = 300 + mode*np.exp(-alpha*(np.pi/length)**2*duration)
    return error_metrics(exact, old)


def analytical_2d(nx=51, ny=26):
    alpha, length, width, duration = 20 / (8200*500), 0.1, 0.05, 10
    x, y = spatial_grid(length, nx), spatial_grid(width, ny)
    dx, dy = x[1]-x[0], y[1]-y[0]
    t = time_grid(duration, stable_dt(alpha, dx, dy, requested=0.1*(50/(nx-1))**2))
    rx, ry = alpha*(t[1]-t[0])/dx**2, alpha*(t[1]-t[0])/dy**2
    X, Y = np.meshgrid(x, y)
    mode = 100*np.sin(np.pi*X/length)*np.cos(np.pi*Y/width)
    old = 300 + mode
    for _ in t[1:]:
        old = step_2d(old, rx, ry, 300, 300)
    exact = 300 + mode*np.exp(-alpha*((np.pi/length)**2+(np.pi/width)**2)*duration)
    return error_metrics(exact, old)
