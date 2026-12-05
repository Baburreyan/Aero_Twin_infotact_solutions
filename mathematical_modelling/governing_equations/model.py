"""Smooth coordinate-to-temperature MLP, using physical SI inputs."""
import math
import torch
from torch import nn
from ..shared.config import load_config, validate_config


class TemperatureMLP(nn.Module):
    """Input columns are spatial coordinates in metres, then time in seconds.

    Output is (N, 1) in kelvin. Normalization is internal so autograd
    differentiates with respect to physical coordinates. No BC is enforced
    by the architecture; predictions are not scientifically valid until trained.
    """
    def __init__(self, dimension=2, config=None, *, depth=None, width=64, hidden_layers=3):
        super().__init__()
        if dimension not in (1, 2, 3):
            raise ValueError('dimension must be 1, 2 or 3')
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (width, hidden_layers)):
            raise ValueError('width and hidden_layers must be positive integers')
        c = load_config() if config is None else validate_config(config)
        scales = [c['geometry']['length']]
        if dimension >= 2:
            scales.append(c['geometry']['width'])
        if dimension == 3:
            if depth is None or not math.isfinite(depth) or depth <= 0:
                raise ValueError('3D scaffold requires explicit positive depth in metres')
            scales.append(depth)
        scales.append(c['simulation']['duration'])
        self.dimension = dimension
        self.register_buffer('input_scales', torch.tensor(scales, dtype=torch.get_default_dtype()))
        initial = c['conditions']['initial_temperature']
        delta = max(c['conditions']['hot_boundary_temperature'] - initial, 1.0)
        self.register_buffer('temperature_offset', torch.tensor(float(initial)))
        self.register_buffer('temperature_scale', torch.tensor(float(delta)))
        layers = []
        inputs = dimension + 1
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(inputs, width), nn.Tanh()])
            inputs = width
        layers.append(nn.Linear(inputs, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, coordinates):
        if coordinates.ndim != 2 or coordinates.shape[1] != self.dimension + 1:
            raise ValueError('Expected (N, dimension+1) physical coordinates')
        normalized = 2 * coordinates / self.input_scales - 1
        return self.temperature_offset + self.temperature_scale * self.network(normalized)
