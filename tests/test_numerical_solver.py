from pathlib import Path
import numpy as np
import pytest
from mathematical_modelling.numerical_solver.config_loader import load_config as read_config, validate_config, thermal_diffusivity
from mathematical_modelling.numerical_solver.stability import max_stable_dt, stable_dt
from mathematical_modelling.numerical_solver.discretization import spatial_grid, time_grid
from mathematical_modelling.numerical_solver.solver_1d import solve_1d
from mathematical_modelling.numerical_solver.solver_2d import solve_2d
from mathematical_modelling.numerical_solver.validation import analytical_1d, analytical_2d, error_metrics
from mathematical_modelling.numerical_solver.export import export_1d, export_2d


def load_config():
    return read_config(Path(__file__).parent / 'fixtures' / 'baseline_material_config.json')


def test_config():
    c = load_config()
    assert thermal_diffusivity(c) == pytest.approx(20/(8200*500))
    c['material']['density'] = 0
    with pytest.raises(ValueError):
        validate_config(c)


def test_grids():
    assert np.allclose(spatial_grid(0.1, 11), np.arange(11)*0.01)
    assert time_grid(1, 0.3)[-1] == 1
    assert max(np.diff(time_grid(1, 0.3))) <= 0.3


def test_stability():
    a = thermal_diffusivity(load_config())
    for spacing in [(0.002,), (0.002, 0.002)]:
        dt = stable_dt(a, *spacing, requested=10)
        assert dt <= max_stable_dt(a, *spacing)
        assert a*dt*sum(1/h**2 for h in spacing) <= 0.5


def test_1d():
    x, t, H = solve_1d(load_config())
    assert H.shape == (101, 51)
    assert np.all(H[0] == 300)
    assert np.allclose(H[:, 0], 300 + 500*np.minimum(t, 1))
    assert np.all(H[:, -1] == 300)
    assert H.min() >= 300-1e-9 and H.max() <= 800+1e-9


def test_2d():
    x, y, t, H = solve_2d(load_config())
    assert H.shape == (101, 26, 51)
    assert np.all(H[0] == 300)
    assert np.allclose(H[:, :, 0], (300+500*np.minimum(t, 1))[:, None])
    assert np.all(H[:, :, -1] == 300)
    assert np.allclose(H, H[:, :1, :])
    assert H.min() >= 300-1e-9 and H.max() <= 800+1e-9


def test_analytical_convergence():
    assert analytical_1d(101)['rmse_K'] < analytical_1d()['rmse_K'] < 0.01
    assert analytical_2d(101, 51)['rmse_K'] < analytical_2d()['rmse_K'] < 0.1


def test_metrics():
    assert error_metrics([1, 2], [1, 4])['mae_K'] == 1
    with pytest.raises(ValueError):
        error_metrics([1], [1, 2])


def test_export(tmp_path):
    c = load_config()
    x, t, H = solve_1d(c, 5)
    x2, y, t2, H2 = solve_2d(c, 5, 3)
    export_1d(tmp_path/'a.csv', x, t, H)
    export_2d(tmp_path/'b.csv', x2, y, t2, H2)
    assert len((tmp_path/'a.csv').read_text().splitlines()) == H.size+1
    assert len((tmp_path/'b.csv').read_text().splitlines()) == H2.size+1


def test_2d_reflected_insulated_boundary_stencil():
    from mathematical_modelling.numerical_solver.solver_2d import step_2d

    old = np.array([
        [10., 20., 30., 40., 50.],
        [20., 30., 40., 50., 60.],
        [30., 40., 50., 60., 70.],
        [40., 50., 60., 70., 80.],
    ])

    result = step_2d(old, rx=0.0, ry=0.1, left=-1.0, right=-2.0)

    # Bottom and top reflected-edge calculations
    assert np.allclose(result[0, 1:-1], [22., 32., 42.])
    assert np.allclose(result[-1, 1:-1], [48., 58., 68.])

    # Interior rows remain unchanged
    assert np.allclose(result[1:-1, 1:-1], old[1:-1, 1:-1])

    # Left and right prescribed boundaries
    assert np.all(result[:, 0] == -1.0)
    assert np.all(result[:, -1] == -2.0)
