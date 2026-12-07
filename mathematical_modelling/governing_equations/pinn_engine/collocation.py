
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


def _time_samples(rng, count, duration, ramp_duration):
    """Generate time samples with additional coverage during heating."""
    early_count = count // 2
    remaining_count = count - early_count

    early = rng.uniform(
        0.0,
        min(ramp_duration, duration),
        size=early_count,
    )

    later = rng.uniform(
        0.0,
        duration,
        size=remaining_count,
    )

    samples = np.concatenate([early, later])
    rng.shuffle(samples)

    return samples


def _heated_boundary_x_samples(rng, count, length):
    """Concentrate left-boundary-related samples near x = 0."""
    biased_count = int(0.6 * count)
    uniform_count = count - biased_count

    biased = rng.beta(
        2.0,
        5.0,
        size=biased_count,
    ) * length

    uniform = rng.uniform(
        0.0,
        length,
        size=uniform_count,
    )

    samples = np.concatenate([biased, uniform])
    rng.shuffle(samples)

    return np.clip(samples, 0.0, length)


def _heated_left_y_samples(rng, count, width):
    """Concentrate left-boundary training points near the bottom corner."""
    corner_count = int(0.10 * count)
    biased_count = int(0.35 * count)
    uniform_count = count - corner_count - biased_count

    corner = np.zeros(corner_count)

    biased = (
        rng.beta(2.0, 5.0, size=biased_count) * width
    )

    uniform = rng.uniform(
        0.0,
        width,
        size=uniform_count,
    )

    samples = np.concatenate([corner, biased, uniform])
    rng.shuffle(samples)

    return np.clip(samples, 0.0, width)


def _validate_coordinates(
    coordinates,
    length,
    width,
    duration,
    name,
):
    """Validate coordinate shape, finiteness, and domain membership."""
    if not isinstance(coordinates, np.ndarray):
        raise ValueError(f"{name} must be a NumPy array.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            f"{name} must have shape (n, 3)."
        )

    if not np.all(np.isfinite(coordinates)):
        raise ValueError(
            f"{name} contains non-finite coordinates."
        )

    if np.any(coordinates[:, 0] < 0.0) or np.any(
        coordinates[:, 0] > length
    ):
        raise ValueError(
            f"{name} contains x coordinates outside the domain."
        )

    if np.any(coordinates[:, 1] < 0.0) or np.any(
        coordinates[:, 1] > width
    ):
        raise ValueError(
            f"{name} contains y coordinates outside the domain."
        )

    if np.any(coordinates[:, 2] < 0.0) or np.any(
        coordinates[:, 2] > duration
    ):
        raise ValueError(
            f"{name} contains time coordinates outside the domain."
        )


def sample_collocation(
    config=None,
    n_interior=4000,
    n_initial=500,
    n_per_boundary=500,
    seed=42,
    focus_heated_corner=False,
):
    """Generate reproducible PINN collocation points."""
    _validate_count(n_interior, "n_interior")
    _validate_count(n_initial, "n_initial")
    _validate_count(n_per_boundary, "n_per_boundary")

    if config is None:
        config = load_config()

    validate_config(config)

    geometry = config["geometry"]
    conditions = config["conditions"]
    simulation = config["simulation"]

    length = float(geometry["length"])
    width = float(geometry["width"])
    duration = float(simulation["duration"])
    ramp_duration = float(conditions["heating_ramp_seconds"])

    if not all(
        math.isfinite(value) and value > 0.0
        for value in (length, width, duration, ramp_duration)
    ):
        raise ValueError(
            "Geometry and simulation dimensions must be positive and finite."
        )

    rng = np.random.default_rng(seed)

    # Interior points.
    interior_x = rng.beta(
        2.0,
        5.0,
        size=n_interior,
    ) * length

    interior_y = rng.uniform(
        0.0,
        width,
        size=n_interior,
    )

    interior_t = _time_samples(
        rng,
        n_interior,
        duration,
        ramp_duration,
    )

    interior = np.column_stack(
        [interior_x, interior_y, interior_t]
    )

    # Initial condition points.
    initial_x = rng.uniform(
        0.0,
        length,
        size=n_initial,
    )

    initial_y = rng.uniform(
        0.0,
        width,
        size=n_initial,
    )

    initial_t = np.zeros(n_initial)

    initial = np.column_stack(
        [initial_x, initial_y, initial_t]
    )

    # Shared boundary time samples.
    boundary_times = _time_samples(
        rng,
        n_per_boundary,
        duration,
        ramp_duration,
    )

    # Left boundary: heated boundary.
    left_x = np.zeros(n_per_boundary)

    if focus_heated_corner:
        left_y = _heated_left_y_samples(
            rng,
            n_per_boundary,
            width,
        )
    else:
        left_y = rng.uniform(
            0.0,
            width,
            size=n_per_boundary,
        )

    left = np.column_stack(
        [left_x, left_y, boundary_times]
    )

    # Right boundary.
    right_x = np.full(n_per_boundary, length)
    right_y = rng.uniform(
        0.0,
        width,
        size=n_per_boundary,
    )

    right = np.column_stack(
        [right_x, right_y, boundary_times]
    )

    # Top boundary.
    top_x = rng.uniform(
        0.0,
        length,
        size=n_per_boundary,
    )

    top_y = np.full(n_per_boundary, width)

    top = np.column_stack(
        [top_x, top_y, boundary_times]
    )

    # Bottom boundary.
    bottom_x = rng.uniform(
        0.0,
        length,
        size=n_per_boundary,
    )

    bottom_y = np.zeros(n_per_boundary)

    bottom = np.column_stack(
        [bottom_x, bottom_y, boundary_times]
    )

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
            coordinates,
            length,
            width,
            duration,
            name,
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

    # Training receives additional samples near the heated bottom-left corner.
    training = sample_collocation(
        config=config,
        seed=42,
        focus_heated_corner=True,
    )

    # Audit retains uniform left-boundary sampling.
    audit = sample_collocation(
        config=config,
        seed=123,
        focus_heated_corner=False,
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

    print("\nHeated corner-focused training samples:")
    print(
        "Exact corner samples:",
        np.sum(training_points["left"][:, 1] == 0.0),
    )

    print("\nCollocation generation completed successfully.")
