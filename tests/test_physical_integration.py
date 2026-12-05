import numpy as np
import pytest
from mathematical_modelling.shared.config import load_config, thermal_diffusivity
from mathematical_modelling.physical_modelling.boundary_conditions import (
    initial_temperature, left_temperature, right_temperature,
    initial_condition, left_boundary_condition, right_boundary_condition,
    insulated_boundary_condition,
)
from mathematical_modelling.numerical_solver.solver_1d import solve_1d
from mathematical_modelling.numerical_solver.solver_2d import solve_2d


def test_shared_config():
    c = load_config()
    m = c['material']
    assert thermal_diffusivity(c) == pytest.approx(m['thermal_conductivity'] / (m['density'] * m['specific_heat_capacity']))


def changed_config():
    c = load_config()
    c['conditions'].update(initial_temperature=310, cold_boundary_temperature=310,
                           hot_boundary_temperature=710, heating_ramp_seconds=2)
    c['simulation']['duration'] = 4
    return c


def test_boundary_law():
    b = changed_config()['conditions']
    assert initial_temperature(b) == right_temperature(b) == 310
    assert [left_temperature(t, b) for t in [-1, 0, 1, 2, 3]] == [310, 310, 510, 710, 710]


@pytest.mark.parametrize('ramp', [0, -1, float('nan'), float('inf')])
def test_invalid_ramp(ramp):
    with pytest.raises(ValueError):
        left_temperature(1, changed_config()['conditions'], ramp)


def test_both_solvers_use_shared_boundaries():
    c = changed_config()
    x, t, h = solve_1d(c, nx=11)
    x2, y, t2, h2 = solve_2d(c, nx=11, ny=6)
    b = c['conditions']
    assert np.all(h[0] == 310) and np.all(h2[0] == 310)
    assert np.allclose(h[:, 0], [left_temperature(v, b) for v in t])
    assert np.allclose(h2[:, :, 0], np.array([left_temperature(v, b) for v in t2])[:, None])
    assert np.all(h[:, -1] == 310) and np.all(h2[:, :, -1] == 310)
    assert np.allclose(h2, h2[:, :1, :])


def test_tensor_boundaries():
    torch = pytest.importorskip('torch')
    c = changed_config()
    t = torch.tensor([0., 1., 2., 3.], requires_grad=True)
    assert torch.allclose(initial_condition(t, t, c), torch.full_like(t, 310))
    actual = left_boundary_condition(t, config=c)
    assert torch.allclose(actual, torch.tensor([310., 510., 710., 710.]))
    actual.sum().backward()
    assert t.grad[1].item() == pytest.approx(200)
    assert torch.allclose(right_boundary_condition(t, c), torch.full_like(t, 310))
    assert insulated_boundary_condition(t) is t
