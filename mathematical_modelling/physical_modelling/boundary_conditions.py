"""Shared physical boundary laws for finite differences and future PINNs.

Scalar helpers require no PyTorch; tensor wrappers import it only when called.
All temperatures and ramp durations come from the shared SI configuration.
"""
import math
from ..shared.config import load_config


def initial_temperature(conditions):
    return conditions['initial_temperature']


def right_temperature(conditions):
    return conditions['cold_boundary_temperature']


def left_temperature(t, conditions, ramp_duration=None):
    """Linear ramp, clamped to the initial and final temperatures."""
    ramp = conditions['heating_ramp_seconds'] if ramp_duration is None else ramp_duration
    if isinstance(ramp, bool) or not isinstance(ramp, (int, float)) or not math.isfinite(ramp) or ramp <= 0:
        raise ValueError('Heating ramp duration must be finite and positive')
    fraction = t / ramp
    if hasattr(fraction, 'clamp'):  # torch.Tensor: preserve autograd
        fraction = fraction.clamp(0.0, 1.0)
    else:
        fraction = min(max(fraction, 0.0), 1.0)
    start = initial_temperature(conditions)
    return start + (conditions['hot_boundary_temperature'] - start) * fraction


def _conditions(config):
    return (load_config() if config is None else config)['conditions']


def initial_condition(x, y, config=None):
    import torch
    return torch.full_like(x, initial_temperature(_conditions(config)))


def left_boundary_condition(t, ramp_duration=None, config=None):
    return left_temperature(t, _conditions(config), ramp_duration)


def right_boundary_condition(t, config=None):
    import torch
    return torch.full_like(t, right_temperature(_conditions(config)))


def insulated_boundary_condition(normal_gradient):
    """PINN residual: target zero. FTCS enforces insulation with ghost nodes."""
    return normal_gradient
