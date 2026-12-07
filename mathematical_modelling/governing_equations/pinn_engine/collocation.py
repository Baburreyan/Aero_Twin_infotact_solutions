"""Reproducible 2D space-time collocation sampling for AeroTwin Module 02."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the shared material and simulation configuration."""
    if config_path is None:
        config_path = (
            Path(__file__).resolve().parents[3]
            / "mathematical_modelling"
            / "shared"
            / "material_config.json"
        )

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required = ("material", "geometry", "conditions", "simulation")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Configuration is missing sections: {missing}")

    return config


def _time_samples(
    rng: np.random.Generator,
    count: int,
    duration: float,
    ramp_duration: float,
) -> np.ndarray:
    """Sample across the full duration while emphasizing the heating ramp."""
    early_count = count // 2
    full_count = count - early_count

    early = rng.uniform(0.0, min(ramp_duration, duration), early_count)
    full = rng.uniform(0.0, duration, full_count)

    times = np.concatenate((early, full))
    rng.shuffle(times)
    return times


def sample_collocation(
    config: dict[str, Any] | None = None,
    seed: int = 42,
    n_interior: int = 4000,
    n_initial: int = 500,
    n_per_boundary: int = 500,
) -> dict[str, np.ndarray]:
    """
    Generate 2D collocation points in [x, y, t] order.

    Returns separate arrays for interior, initial, left, right, top and
    bottom points. Coordinates use metres and seconds.
    """
    if config is None:
        config = load_config()

    counts = (n_interior, n_initial, n_per_boundary)
    if any(not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError("All sampling counts must be positive integers.")

    length = float(config["geometry"]["length"])
    width = float(config["geometry"]["width"])
    duration = float(config["simulation"]["duration"])
    ramp = float(config["conditions"]["heating_ramp_seconds"])

    if min(length, width, duration, ramp) <= 0:
        raise ValueError("Geometry, duration and ramp must be positive.")

    rng = np.random.default_rng(seed)

    # Interior points: strictly inside the spatial domain.
    interior = np.column_stack((
        rng.uniform(0.0, length, n_interior),
        rng.uniform(0.0, width, n_interior),
        _time_samples(rng, n_interior, duration, ramp),
    ))

    # Initial condition: t = 0 across the plate.
    initial = np.column_stack((
        rng.uniform(0.0, length, n_initial),
        rng.uniform(0.0, width, n_initial),
        np.zeros(n_initial),
    ))

    # Left and right Dirichlet boundaries.
    boundary_times = _time_samples(
        rng, n_per_boundary, duration, ramp
    )
    left = np.column_stack((
        np.zeros(n_per_boundary),
        rng.uniform(0.0, width, n_per_boundary),
        boundary_times,
    ))

    right = np.column_stack((
        np.full(n_per_boundary, length),
        rng.uniform(0.0, width, n_per_boundary),
        _time_samples(rng, n_per_boundary, duration, ramp),
    ))

    # Top and bottom insulated boundaries.
    top = np.column_stack((
        rng.uniform(0.0, length, n_per_boundary),
        np.full(n_per_boundary, width),
        _time_samples(rng, n_per_boundary, duration, ramp),
    ))

    bottom = np.column_stack((
        rng.uniform(0.0, length, n_per_boundary),
        np.zeros(n_per_boundary),
        _time_samples(rng, n_per_boundary, duration, ramp),
    ))

    return {
        "interior": interior,
        "initial": initial,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
    }


def sample_training_and_audit(
    config: dict[str, Any] | None = None,
    training_seed: int = 42,
    audit_seed: int = 2026,
    **sampling_counts: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate reproducible training and independently seeded audit sets."""
    if training_seed == audit_seed:
        raise ValueError("Training and audit seeds must be different.")

    training = sample_collocation(
        config=config,
        seed=training_seed,
        **sampling_counts,
    )
    audit = sample_collocation(
        config=config,
        seed=audit_seed,
        **sampling_counts,
    )

    return training, audit


if __name__ == "__main__":
    config = load_config()
    training, audit = sample_training_and_audit(config)

    print("AeroTwin Module 02 collocation sampling")
    for name, points in training.items():
        print(f"{name:>8}: {points.shape}")

    print("\nAudit set:")
    for name, points in audit.items():
        print(f"{name:>8}: {points.shape}")
