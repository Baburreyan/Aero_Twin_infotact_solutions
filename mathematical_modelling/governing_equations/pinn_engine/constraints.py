"""Physical constraints for AeroTwin 2D heat-transfer PINN."""

from __future__ import annotations

import numpy as np

from .collocation import load_config


def _validate_points(points: np.ndarray) -> np.ndarray:
    """Validate coordinate arrays in [x, y, t] order."""
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3) in [x, y, t] order.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Points must contain only finite values.")

    return points


def initial_temperature_targets(
    points: np.ndarray,
    config: dict | None = None,
) -> np.ndarray:
    """Return initial temperature targets in Kelvin."""
    points = _validate_points(points)
    config = config or load_config()

    initial_temperature = float(
        config["conditions"]["initial_temperature"]
    )

    if not np.allclose(points[:, 2], 0.0):
        raise ValueError("Initial-condition points must have t = 0.")

    return np.full((len(points), 1), initial_temperature)


def boundary_temperature_targets(
    points: np.ndarray,
    edge: str,
    config: dict | None = None,
) -> np.ndarray:
    """Return time-dependent Dirichlet targets for left or right edges."""
    points = _validate_points(points)
    config = config or load_config()

    conditions = config["conditions"]
    geometry = config["geometry"]

    edge = edge.lower()

    if edge == "left":
        if not np.allclose(points[:, 0], 0.0):
            raise ValueError("Left boundary points must have x = 0.")

        initial = float(conditions["initial_temperature"])
        hot = float(conditions["hot_boundary_temperature"])
        ramp = float(conditions["heating_ramp_seconds"])

        if ramp <= 0:
            raise ValueError("Heating ramp duration must be positive.")

        fraction = np.clip(points[:, 2] / ramp, 0.0, 1.0)
        targets = initial + (hot - initial) * fraction

    elif edge == "right":
        if not np.allclose(points[:, 0], float(geometry["length"])):
            raise ValueError("Right boundary points must have x = length.")

        cold = float(conditions["cold_boundary_temperature"])
        targets = np.full(len(points), cold)

    else:
        raise ValueError("Dirichlet edge must be 'left' or 'right'.")

    return targets.reshape(-1, 1)


def boundary_normals(edge: str) -> np.ndarray:
    """Return outward unit normals for the four rectangular edges."""
    normals = {
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "top": (0.0, 1.0),
        "bottom": (0.0, -1.0),
    }

    edge = edge.lower()

    if edge not in normals:
        raise ValueError(f"Unknown boundary edge: {edge}")

    return np.asarray(normals[edge], dtype=float)


def insulated_gradient_targets(
    points: np.ndarray,
    edge: str,
) -> np.ndarray:
    """Return zero normal-gradient targets for insulated boundaries."""
    points = _validate_points(points)

    if edge not in ("top", "bottom"):
        raise ValueError("Only top and bottom are insulated in this setup.")

    return np.zeros((len(points), 1), dtype=float)


if __name__ == "__main__":
    from .collocation import sample_collocation

    config = load_config()
    samples = sample_collocation(config)

    print("AeroTwin physical constraint smoke test")

    initial = initial_temperature_targets(samples["initial"], config)
    left = boundary_temperature_targets(samples["left"], "left", config)
    right = boundary_temperature_targets(samples["right"], "right", config)

    print("Initial targets:", initial.shape)
    print("Left targets:", left.shape)
    print("Right targets:", right.shape)

    for edge in ("top", "bottom"):
        normals = boundary_normals(edge)
        gradients = insulated_gradient_targets(samples[edge], edge)
        print(edge, "normal:", normals, "| gradient targets:", gradients.shape)

    print("Constraint smoke test completed.")
