"""Run an untrained MLP and independent manufactured-solution check."""
import math
import torch
from .model import TemperatureMLP
from .derivatives import heat_residual
from ..shared.config import load_config, thermal_diffusivity
from ..physical_modelling.boundary_conditions import left_boundary_condition


def main():
    torch.manual_seed(42)
    c = load_config()
    alpha = thermal_diffusivity(c)
    length = c['geometry']['length']
    width = c['geometry']['width']
    duration = c['simulation']['duration']
    points = torch.tensor([[0., 0., 0.], [length/2, width/2, duration/2],
                           [length, width, duration]], dtype=torch.float64, requires_grad=True)
    model = TemperatureMLP(2, c).double()
    print('AeroTwin Module 1: untrained neural network foundation')
    print(f'Thermal diffusivity: {alpha:.8e} m^2/s')
    print(f'Input shape: {tuple(points.shape)}; output shape: {tuple(model(points).shape)}')
    print(f'Trainable parameters: {sum(p.numel() for p in model.parameters())}')
    print('Untrained network residual RMS (K/s):', heat_residual(model, points, c).square().mean().sqrt().item())
    def exact(p):
        x, y, t = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        return 300 + 100*torch.sin(math.pi*x/length)*torch.cos(math.pi*y/width)*torch.exp(-alpha*((math.pi/length)**2+(math.pi/width)**2)*t)
    print('Manufactured solution maximum residual (K/s):', heat_residual(exact, points, c).abs().max().item())
    ramp = c['conditions']['heating_ramp_seconds']
    print('Shared left boundary (K):', left_boundary_condition(torch.tensor([0., ramp/2, ramp]), config=c).tolist())
    print('No PINN training or real turbine prediction has been performed.')


if __name__ == '__main__':
    main()
