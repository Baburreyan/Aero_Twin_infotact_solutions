
"""Generate validated PINN collocation points for AeroTwin."""

import math

import numpy as np

from mathematical_modelling.shared.config import (
    load_config,
    validate_config,
)


def _validate_count(value, name):
    """Require a positive integer sample count."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _time_samples(rng, count, duration, ramp):
    """Sample times across the heating ramp and remaining simulation."""
    ramp_end = min(ramp, duration)

    ramp_count = count // 2
    remaining_count = count - ramp_count

    if ramp_end >= duration:
        return rng.uniform(0.0, duration, count)

    ramp_times = rng.uniform(0.0, ramp_end, ramp_count)
    remaining_times = rng.uniform(
        ramp_end, duration, remaining_count
    )

    times = np.concatenate((ramp_times, remaining_times))
    rng.shuffle(times)

    return times


def _heated_boundary_x_samples(rng, count, length):
    """Bias interior samples toward the heated left boundary."""
    near_count = int(0.6 * count)
    uniform_count = count - near_count

    near_samples = (
        rng.beta(2.0, 5.0, near_count) * length
    )

    uniform_samples = rng.uniform(
        0.0, length, uniform_count
    )

    samples = np.concatenate(
        (near_samples, uniform_samples)
    )

    rng.shuffle(samples)

    # Keep all interior points strictly inside the domain.
    epsilon = np.finfo(float).eps * length * 10

    return np.clip(
        samples,
        epsilon,
        length - epsilon,
    )


def _validate_coordinates(
    coordinates, length, width, duration, name
):
    """Validate shape, finite values, and physical domain bounds."""
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            f"{name} coordinates must have shape (N, 3)."
        )

    if not np.all(np.isfinite(coordinates)):
        raise ValueError(
            f"{name} coordinates must contain finite values."
        )

    if np.any(coordinates[:, 0] < 0.0) or np.any(
        coordinates[:, 0] > length
    ):
        raise ValueError(
            f"{name} x-coordinates are outside the domain."
        )

    if np.any(coordinates[:, 1] < 0.0) or np.any(
        coordinates[:, 1] > width
    ):
        raise ValueError(
            f"{name} y-coordinates are outside the domain."
        )

    if np.any(coordinates[:, 2] < 0.0) or np.any(
        coordinates[:, 2] > duration
    ):
        raise ValueError(
            f"{name} time coordinates are outside the simulation."
        )


def sample_collocation(
    config=None,
    n_interior=4000,
    n_initial=500,
    n_per_boundary=500,
    seed=42,
):
    """Generate 2D space-time collocation points.

    Coordinates are ordered [x, y, t] in metres and seconds.

    Returns:
        Dictionary containing interior, initial, left, right,
        top, and bottom coordinate arrays.
    """
    for value, name in (
        (n_interior, "n_interior"),
        (n_initial, "n_initial"),
        (n_per_boundary, "n_per_boundary"),
    ):
        _validate_count(value, name)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer.")

    config = load_config() if config is None else validate_config(config)

    length = float(config["geometry"]["length"])
    width = float(config["geometry"]["width"])
    duration = float(config["simulation"]["duration"])
    ramp = float(config["conditions"]["heating_ramp_seconds"])

    rng = np.random.default_rng(seed)

    # Interior points, biased toward the heated left boundary.
    interior = np.column_stack((
        _heated_boundary_x_samples(
            rng, n_interior, length
        ),
        rng.uniform(0.0, width, n_interior),
        _time_samples(
            rng, n_interior, duration, ramp
        ),
    ))

    # Initial condition points at t = 0.
    initial = np.column_stack((
        rng.uniform(0.0, length, n_initial),
        rng.uniform(0.0, width, n_initial),
        np.zeros(n_initial),
    ))

    boundary_times = _time_samples(
        rng, n_per_boundary, duration, ramp
    )

    # Heated left boundary: x = 0.
    left = np.column_stack((
        np.zeros(n_per_boundary),
        rng.uniform(0.0, width, n_per_boundary),
        boundary_times,
    ))

    # Cold right boundary: x = length.
    right = np.column_stack((
        np.full(n_per_boundary, length),
        rng.uniform(0.0, width, n_per_boundary),
        boundary_times,
    ))

    # Insulated top boundary: y = width.
    top = np.column_stack((
        rng.uniform(0.0, length, n_per_boundary),
        np.full(n_per_boundary, width),
        boundary_times,
    ))

    # Insulated bottom boundary: y = 0.
    bottom = np.column_stack((
        rng.uniform(0.0, length, n_per_boundary),
        np.zeros(n_per_boundary),
        boundary_times,
    ))

    points = {
        "interior": interior,
        "initial": initial,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
    }

    # Validate every generated coordinate set.
    for name, coordinates in points.items():
        _validate_coordinates(
            coordinates, length, width, duration, name
        )

    # Interior points must be strictly inside the plate.
    if np.any(
        (interior[:, 0] <= 0.0)
        | (interior[:, 0] >= length)
        | (interior[:, 1] <= 0.0)
        | (interior[:, 1] >= width)
    ):
        raise ValueError(
            "Interior points must be strictly inside the plate."
        )

    # Verify initial and boundary membership.
    if not np.all(initial[:, 2] == 0.0):
        raise ValueError("Initial points must have t = 0.")

    if not np.all(left[:, 0] == 0.0):
        raise ValueError("Left boundary must have x = 0.")

    if not np.all(right[:, 0] == length):
        raise ValueError(
            "Right boundary must have x = length."
        )

    if not np.all(top[:, 1] == width):
        raise ValueError("Top boundary must have y = width.")

    if not np.all(bottom[:, 1] == 0.0):
        raise ValueError("Bottom boundary must have y = 0.")

    return points


def sample_training_and_audit(config=None):
    """Generate independent, reproducible training and audit datasets."""
    training = sample_collocation(
        config=config,
        seed=42,
    )

    audit = sample_collocation(
        config=config,
        seed=123,
    )

    return training, audit


if __name__ == "__main__":
    print("AeroTwin Module 02 collocation sampling")

    training_points, audit_points = sample_training_and_audit()

    print("\nTraining dataset:")
    for name, coordinates in training_points.items():
        print(f"{name:>8}: {coordinates.shape}")

    print("\nIndependent audit dataset:")
    for name, coordinates in audit_points.items():
        print(f"{name:>8}: {coordinates.shape}")

    print("\nCollocation generation completed successfully.")
