"""Dimensional heat-equation derivatives and residual in K/s."""
import torch
from ..shared.config import thermal_diffusivity, validate_config


def _gradient(value, points):
    if not value.requires_grad:
        return points * 0
    gradient = torch.autograd.grad(value, points, torch.ones_like(value),
                                   create_graph=True, allow_unused=True)[0]
    return points * 0 if gradient is None else gradient


def temperature_derivatives(temperature_fn, points):
    """Differentiate independent pointwise predictions; time is the last column.

    Caller must use floating physical coordinates with requires_grad=True.
    This assumes the model does not mix samples (e.g. no batch coupling).
    """
    if points.ndim != 2 or points.shape[1] not in (2, 3, 4) or points.shape[0] == 0:
        raise ValueError('Expected nonempty (N, 2/3/4) coordinates')
    if not points.is_floating_point() or not points.requires_grad:
        raise ValueError('Physical coordinates must be floating tensors requiring gradients')
    temperature = temperature_fn(points)
    if temperature.shape != (points.shape[0], 1):
        raise ValueError('Expected temperature shape (N, 1)')
    first = _gradient(temperature, points)
    spatial_second = [_gradient(first[:, i:i+1], points)[:, i:i+1]
                      for i in range(points.shape[1]-1)]
    return temperature, first[:, -1:], spatial_second


def heat_residual(temperature_fn, points, config):
    """Return T_t - alpha * Laplacian(T), in dimensional units K/s."""
    alpha = thermal_diffusivity(validate_config(config))
    _, time_derivative, spatial_second = temperature_derivatives(temperature_fn, points)
    return time_derivative - alpha * sum(spatial_second)
