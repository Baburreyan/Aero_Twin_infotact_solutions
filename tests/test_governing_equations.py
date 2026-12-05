import math
import pytest

torch = pytest.importorskip('torch')
from mathematical_modelling.governing_equations.model import TemperatureMLP
from mathematical_modelling.governing_equations.derivatives import temperature_derivatives, heat_residual
from mathematical_modelling.shared.config import load_config, thermal_diffusivity
from mathematical_modelling.physical_modelling.boundary_conditions import left_boundary_condition


@pytest.mark.parametrize('dimension', [1, 2, 3])
def test_mlp_shape_and_residual_gradient(dimension):
    c = load_config()
    model = TemperatureMLP(dimension, c, depth=0.02 if dimension == 3 else None).double()
    points = torch.full((5, dimension+1), 0.01, dtype=torch.float64, requires_grad=True)
    assert model(points).shape == (5, 1)
    residual = heat_residual(model, points, c)
    assert residual.shape == (5, 1)
    residual.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_3d_requires_depth():
    with pytest.raises(ValueError):
        TemperatureMLP(3)


def test_known_derivatives():
    p = torch.tensor([[0.2, 0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    def polynomial(z):
        return z[:, 0:1]**2 + 3*z[:, 1:2]**2 + 4*z[:, 2:3]
    _, dt, spatial = temperature_derivatives(polynomial, p)
    assert dt.item() == pytest.approx(4)
    assert [v.item() for v in spatial] == pytest.approx([2, 6])


@pytest.mark.parametrize('dimension', [1, 2, 3])
def test_manufactured_heat_solution(dimension):
    c = load_config()
    alpha = thermal_diffusivity(c)
    lengths = [0.1, 0.05, 0.02][:dimension]
    p = torch.tensor([[length*0.37 for length in lengths]+[0.7]], dtype=torch.float64, requires_grad=True)
    def exact(z):
        mode = torch.sin(math.pi*z[:, 0:1]/lengths[0])
        for i in range(1, dimension):
            mode = mode * torch.cos(math.pi*z[:, i:i+1]/lengths[i])
        return 300+100*mode*torch.exp(-alpha*sum((math.pi/l)**2 for l in lengths)*z[:, -1:])
    assert heat_residual(exact, p, c).abs().max().item() < 1e-10


def test_constant_temperature_residual():
    p = torch.ones((2, 3), dtype=torch.float64, requires_grad=True)
    assert torch.equal(heat_residual(lambda z: torch.full_like(z[:, :1], 300), p, load_config()), torch.zeros_like(p[:, :1]))


def test_shared_ramp():
    c = load_config()
    b = c['conditions']
    ramp = b['heating_ramp_seconds']
    t = torch.tensor([0., ramp/2, ramp], dtype=torch.float64)
    start, end = b['initial_temperature'], b['hot_boundary_temperature']
    assert left_boundary_condition(t, config=c).tolist() == pytest.approx([start, (start+end)/2, end])
