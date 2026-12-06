
"""Physical constraints for AeroTwin 2D heat-transfer PINN.

Uses the shared Module 1 configuration and boundary-condition laws.
Coordinates are ordered [x, y, t] in metres, metres, and seconds.
Temperature targets are returned in Kelvin.
"""

from __future__ import annotations

import numpy as np

from ...shared.config import load_config, validate_config
from ...physical_modelling.boundary_conditions import (
    initial_temperature as shared_initial_temperature,
    left_temperature as shared_left_temperature,
    right_temperature as shared_right_temperature,
)


def _get_config(config: dict | None = None) -> dict:
    """Load or validate the shared physical configuration."""
    if config is None:
        return load_config()

    return validate_config(config)


def _validate_points(points: np.ndarray) -> np.ndarray:
    """Validate coordinate arrays in [x, y, t] order."""
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "Points must have shape (N, 3) in [x, y, t] order."
        )

    if not np.all(np.isfinite(points)):
        raise ValueError("Points must contain only finite values.")

    return points


def initial_temperature_targets(
    points: np.ndarray,
    config: dict | None = None,
) -> np.ndarray:
    """Return shared initial-temperature targets in Kelvin."""
    points = _validate_points(points)
    config = _get_config(config)

    if not np.allclose(points[:, 2], 0.0):
        raise ValueError("Initial-condition points must have t = 0.")

    temperature = shared_initial_temperature(config["conditions"])

    return np.full(
        (len(points), 1),
        temperature,
        dtype=float,
    )


def boundary_temperature_targets(
    points: np.ndarray,
    edge: str,
    config: dict | None = None,
) -> np.ndarray:
    """Return shared time-dependent Dirichlet targets for left or right."""
    points = _validate_points(points)
    config = _get_config(config)

    if not isinstance(edge, str):
        raise ValueError("Boundary edge must be a string.")

    edge = edge.lower()

    conditions = config["conditions"]
    geometry = config["geometry"]

    if edge == "left":
        if not np.allclose(points[:, 0], 0.0):
            raise ValueError(
                "Left boundary points must have x = 0."
            )

        targets = np.asarray(
            [
                shared_left_temperature(float(t), conditions)
                for t in points[:, 2]
            ],
            dtype=float,
        )

    elif edge == "right":
        if not np.allclose(
            points[:, 0],
            float(geometry["length"]),
        ):
            raise ValueError(
                "Right boundary points must have x = length."
            )

        temperature = shared_right_temperature(conditions)

        targets = np.full(
            len(points),
            temperature,
            dtype=float,
        )

    else:
        raise ValueError(
            "Dirichlet edge must be 'left' or 'right'."
        )

    return targets.reshape(-1, 1)


def boundary_normals(edge: str) -> np.ndarray:
    """Return outward unit normals for the four rectangular edges."""
    if not isinstance(edge, str):
        raise ValueError("Boundary edge must be a string.")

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
    config: dict | None = None,
) -> np.ndarray:
    """Return zero normal-gradient targets on insulated top/bottom edges."""
    points = _validate_points(points)
    config = _get_config(config)

    if not isinstance(edge, str):
        raise ValueError("Boundary edge must be a string.")

    edge = edge.lower()

    if edge not in ("top", "bottom"):
        raise ValueError(
            "Only top and bottom are insulated in this setup."
        )

    width = float(config["geometry"]["width"])

    if edge == "top":
        if not np.allclose(points[:, 1], width):
            raise ValueError(
                "Top boundary points must have y = width."
            )

    else:
        if not np.allclose(points[:, 1], 0.0):
            raise ValueError(
                "Bottom boundary points must have y = 0."
            )

    return np.zeros(
        (len(points), 1),
        dtype=float,
    )


if __name__ == "__main__":
    from .collocation import sample_collocation

    config = load_config()
    samples = sample_collocation(config)

    print("AeroTwin physical constraint smoke test")

    initial = initial_temperature_targets(
        samples["initial"], config
    )

    left = boundary_temperature_targets(
        samples["left"], "left", config
    )

    right = boundary_temperature_targets(
        samples["right"], "right", config
    )

    print("Initial targets:", initial.shape)
    print("Left targets:", left.shape)
    print("Right targets:", right.shape)

    for edge in ("top", "bottom"):
        normals = boundary_normals(edge)

        gradients = insulated_gradient_targets(
            samples[edge], edge, config
        )

        print(
            edge,
            "normal:", normals,
            "| gradient targets:", gradients.shape,
        )

    print("Constraint smoke test completed successfully.")
