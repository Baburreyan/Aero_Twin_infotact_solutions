import numpy as np
import pytest
import torch

from mathematical_modelling.governing_equations.pinn_engine.collocation import (
    load_config,
    sample_collocation,
    sample_training_and_audit,
)
from mathematical_modelling.governing_equations.pinn_engine.constraints import (
    initial_temperature_targets,
    boundary_temperature_targets,
    boundary_normals,
    insulated_gradient_targets,
)
from mathematical_modelling.governing_equations.pinn_engine.physics_audit import (
    run_physics_audit,
)


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def datasets(config):
    return sample_training_and_audit(config)


def test_collocation_shapes(datasets):
    training, audit = datasets

    expected = {
        "interior": 4000,
        "initial": 500,
        "left": 500,
        "right": 500,
        "top": 500,
        "bottom": 500,
    }

    for name, count in expected.items():
        assert training[name].shape == (count, 3)
        assert audit[name].shape == (count, 3)


def test_collocation_bounds_and_interior(config, datasets):
    training, _ = datasets
    length = config["geometry"]["length"]
    width = config["geometry"]["width"]
    duration = config["simulation"]["duration"]

    for points in training.values():
        assert np.all(points[:, 0] >= 0)
        assert np.all(points[:, 0] <= length)
        assert np.all(points[:, 1] >= 0)
        assert np.all(points[:, 1] <= width)
        assert np.all(points[:, 2] >= 0)
        assert np.all(points[:, 2] <= duration)

    interior = training["interior"]
    assert np.all((interior[:, 0] > 0) & (interior[:, 0] < length))
    assert np.all((interior[:, 1] > 0) & (interior[:, 1] < width))


def test_boundary_membership(config, datasets):
    training, _ = datasets
    length = config["geometry"]["length"]
    width = config["geometry"]["width"]

    assert np.all(training["left"][:, 0] == 0)
    assert np.all(training["right"][:, 0] == length)
    assert np.all(training["top"][:, 1] == width)
    assert np.all(training["bottom"][:, 1] == 0)


def test_reproducibility(config):
    first = sample_collocation(config, seed=42)
    second = sample_collocation(config, seed=42)

    for name in first:
        assert np.array_equal(first[name], second[name])


def test_training_and_audit_are_distinct(datasets):
    training, audit = datasets

    for name in training:
        train_rows = {tuple(row) for row in training[name]}
        audit_rows = {tuple(row) for row in audit[name]}
        assert train_rows.isdisjoint(audit_rows)


def test_initial_temperature_targets(config):
    points = np.array([
        [0.02, 0.01, 0.0],
        [0.05, 0.02, 0.0],
    ])

    targets = initial_temperature_targets(points, config)

    assert targets.shape == (2, 1)
    assert np.allclose(targets, 300.0)


def test_heating_ramp_targets(config):
    times = np.array([0.0, 0.5, 1.0, 2.0])
    points = np.column_stack((
        np.zeros(4),
        np.full(4, config["geometry"]["width"] / 2),
        times,
    ))

    targets = boundary_temperature_targets(points, "left", config)

    assert np.allclose(targets[:, 0], [300.0, 550.0, 800.0, 800.0])


def test_cold_boundary_targets(config):
    points = np.array([
        [config["geometry"]["length"], 0.01, 0.0],
        [config["geometry"]["length"], 0.02, 5.0],
    ])

    targets = boundary_temperature_targets(points, "right", config)

    assert np.allclose(targets, 300.0)


def test_outward_boundary_normals():
    assert np.allclose(boundary_normals("left"), [-1.0, 0.0])
    assert np.allclose(boundary_normals("right"), [1.0, 0.0])
    assert np.allclose(boundary_normals("top"), [0.0, 1.0])
    assert np.allclose(boundary_normals("bottom"), [0.0, -1.0])


def test_insulated_gradient_targets(datasets):
    training, _ = datasets

    for edge in ("top", "bottom"):
        targets = insulated_gradient_targets(training[edge], edge)
        assert targets.shape == (500, 1)
        assert np.allclose(targets, 0.0)


def test_invalid_initial_points_raise():
    points = np.array([[0.02, 0.01, 1.0]])

    with pytest.raises(ValueError):
        initial_temperature_targets(points)


def test_physics_audit_smoke(config, datasets):
    _, audit = datasets

    class AnalyticalSmokeModel(torch.nn.Module):
        def forward(self, coords):
            x = coords[:, 0:1]
            y = coords[:, 1:2]
            t = coords[:, 2:3]
            return 300.0 + 10.0 * t + x**2 + y**2

    report = run_physics_audit(
        AnalyticalSmokeModel(),
        audit,
        config,
    )

    expected_metrics = [
        "pde_residual_K_per_s",
        "initial_temperature_K",
        "left_temperature_K",
        "right_temperature_K",
        "top_normal_gradient_K_per_m",
        "bottom_normal_gradient_K_per_m",
    ]

    for name in expected_metrics:
        assert name in report["errors"]
        assert report["errors"][name]["sample_count"] == 500 if name != "pde_residual_K_per_s" else report["errors"][name]["sample_count"] == 4000

    assert report["thermal_diffusivity_m2_per_s"] > 0
