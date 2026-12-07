
"""PyTorch training pipeline for the AeroTwin 2D heat-transfer PINN.

Uses the shared Module 1 TemperatureMLP, Module 2 collocation
datasets, shared physical constraints, and the heat-equation residual.

Coordinates: [x, y, t]
Temperature: K
Spatial coordinates: m
Time: s
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mathematical_modelling.shared.config import (
    load_config,
    thermal_diffusivity,
)
from mathematical_modelling.governing_equations.model import TemperatureMLP
from mathematical_modelling.governing_equations.pinn.model import (
    compute_heat_pde_residual,
)
from .collocation import sample_training_and_audit
from .constraints import (
    initial_temperature_targets,
    boundary_temperature_targets,
    boundary_normals,
    insulated_gradient_targets,
)


def _tensor(points, device, dtype, requires_grad=False):
    """Convert NumPy coordinates to a PyTorch tensor."""
    return torch.as_tensor(
        points,
        device=device,
        dtype=dtype,
    ).detach().clone().requires_grad_(requires_grad)


def _select_batch(points, batch_size, rng):
    """Select a reproducible random mini-batch."""
    count = min(batch_size, len(points))
    indices = rng.choice(len(points), size=count, replace=False)
    return points[indices]


def _mse(values):
    return torch.mean(values ** 2)


def calculate_training_losses(
    model,
    batch,
    config,
    alpha,
    device,
    dtype,
):
    """Calculate normalized PDE and physical-constraint losses."""

    conditions = config["conditions"]
    geometry = config["geometry"]
    duration = float(config["simulation"]["duration"])

    temperature_scale = max(
        float(conditions["hot_boundary_temperature"])
        - float(conditions["initial_temperature"]),
        1.0,
    )

    length_scale = min(
        float(geometry["length"]),
        float(geometry["width"]),
    )

    # 1. Interior heat-equation residual.
    interior_coords = _tensor(
        batch["interior"],
        device,
        dtype,
        requires_grad=True,
    )

    interior_temperature = model(interior_coords)

    residual, _ = compute_heat_pde_residual(
        interior_temperature,
        interior_coords,
        alpha=alpha,
        spatial_dim=2,
    )

    pde_scale = temperature_scale / duration
    pde_loss = _mse(residual / pde_scale)

    # 2. Initial-temperature condition.
    initial_points = batch["initial"]
    initial_coords = _tensor(initial_points, device, dtype)

    initial_target = torch.as_tensor(
        initial_temperature_targets(initial_points, config),
        device=device,
        dtype=dtype,
    )

    initial_prediction = model(initial_coords)

    initial_loss = _mse(
        (initial_prediction - initial_target) / temperature_scale
    )

    # 3. Left and right temperature boundary conditions.
    boundary_losses = {}

    for edge in ("left", "right"):
        points = batch[edge]
        coords = _tensor(points, device, dtype)

        targets = torch.as_tensor(
            boundary_temperature_targets(points, edge, config),
            device=device,
            dtype=dtype,
        )

        prediction = model(coords)

        boundary_losses[edge] = _mse(
            (prediction - targets) / temperature_scale
        )

    # 4. Insulated top and bottom normal-gradient conditions.
    insulated_losses = {}

    gradient_scale = temperature_scale / length_scale

    for edge in ("top", "bottom"):
        points = batch[edge]

        coords = _tensor(
            points,
            device,
            dtype,
            requires_grad=True,
        )

        prediction = model(coords)

        coordinate_gradients = torch.autograd.grad(
            outputs=prediction,
            inputs=coords,
            grad_outputs=torch.ones_like(prediction),
            create_graph=True,
            retain_graph=True,
        )[0]

        normal = torch.as_tensor(
            boundary_normals(edge),
            device=device,
            dtype=dtype,
        ).reshape(1, 2)

        normal_gradient = torch.sum(
            coordinate_gradients[:, :2] * normal,
            dim=1,
            keepdim=True,
        )

        targets = torch.as_tensor(
            insulated_gradient_targets(points, edge, config),
            device=device,
            dtype=dtype,
        )

        insulated_losses[edge] = _mse(
            (normal_gradient - targets) / gradient_scale
        )

    losses = {
        "pde": pde_loss,
        "initial": initial_loss,
        "left": boundary_losses["left"],
        "right": boundary_losses["right"],
        "top": insulated_losses["top"],
        "bottom": insulated_losses["bottom"],
    }

    total_loss = sum(losses.values())

    return total_loss, losses


def train_pinn(
    epochs=1000,
    batch_size=512,
    learning_rate=1e-3,
    seed=42,
    output_dir="artifacts/pinn_training",
    log_interval=100,
    device=None,
    initial_checkpoint=None,
):
    """Train the shared AeroTwin model, optionally starting from saved weights."""

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer.")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    if (
        isinstance(log_interval, bool)
        or not isinstance(log_interval, int)
        or log_interval < 1
    ):
        raise ValueError("log_interval must be a positive integer.")

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    dtype = torch.float32

    config = load_config()
    alpha = thermal_diffusivity(config)

    training_points, _ = sample_training_and_audit(config)

    # Reuse the shared Module 1 temperature model.
    model = TemperatureMLP(
        dimension=2,
        config=config,
    ).to(device=device, dtype=dtype)

    starting_checkpoint_epochs = 0

    # Optional loading of previously trained model weights.
    if initial_checkpoint is not None:
        checkpoint_path = Path(initial_checkpoint)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Initial checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format.")

        if checkpoint.get("model_class") != "TemperatureMLP":
            raise ValueError("Incompatible checkpoint model class.")

        if checkpoint.get("model_dimension") != 2:
            raise ValueError("Expected a 2D checkpoint.")

        if checkpoint.get("config") != config:
            raise ValueError(
                "Checkpoint configuration differs from active configuration."
            )

        if checkpoint.get("coordinate_order") != ["x_m", "y_m", "t_s"]:
            raise ValueError("Checkpoint coordinate order is incompatible.")

        if checkpoint.get("temperature_unit") != "K":
            raise ValueError("Checkpoint temperature unit is incompatible.")

        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model weights.")

        model.load_state_dict(checkpoint["model_state_dict"])

        starting_checkpoint_epochs = checkpoint.get("epochs", 0)

        print("\nInitial checkpoint loaded successfully.")
        print("Checkpoint:", checkpoint_path.resolve())
        print("Previous training epochs:", starting_checkpoint_epochs)

    # A fresh optimizer is deliberately created for this experiment.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    rng = np.random.default_rng(seed)

    history = []

    print("\nAeroTwin PINN training")
    print("----------------------")
    print("Device:", device)
    print("Thermal diffusivity:", alpha)
    print("Epochs in this run:", epochs)
    print("Batch size:", batch_size)
    print("Learning rate:", learning_rate)

    print("Training samples:")

    for name, points in training_points.items():
        print(f"  {name:>8}: {points.shape}")

    model.train()

    for epoch in range(1, epochs + 1):
        batch = {
            name: _select_batch(points, batch_size, rng)
            for name, points in training_points.items()
        }

        optimizer.zero_grad(set_to_none=True)

        total_loss, losses = calculate_training_losses(
            model=model,
            batch=batch,
            config=config,
            alpha=alpha,
            device=device,
            dtype=dtype,
        )

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}."
            )

        total_loss.backward()

        # Protect training against unusually large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=100.0,
        )

        optimizer.step()

        row = {
            "epoch": epoch,
            "total": float(total_loss.detach().cpu()),
        }

        for name, value in losses.items():
            row[name] = float(value.detach().cpu())

        history.append(row)

        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:5d}/{epochs} | "
                f"total={row['total']:.6e} | "
                f"PDE={row['pde']:.6e} | "
                f"initial={row['initial']:.6e} | "
                f"left={row['left']:.6e} | "
                f"right={row['right']:.6e} | "
                f"top={row['top']:.6e} | "
                f"bottom={row['bottom']:.6e}"
            )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_path / "temperature_pinn.pt"
    history_path = output_path / "training_history.json"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_class": "TemperatureMLP",
        "model_dimension": 2,
        "config": config,
        "thermal_diffusivity_m2_per_s": alpha,
        "epochs": epochs,
        "starting_checkpoint": (
            str(initial_checkpoint)
            if initial_checkpoint is not None
            else None
        ),
        "starting_checkpoint_epochs": starting_checkpoint_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "coordinate_order": ["x_m", "y_m", "t_s"],
        "temperature_unit": "K",
    }

    torch.save(checkpoint, checkpoint_path)

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    print("\nTraining completed.")
    print("Checkpoint:", checkpoint_path.resolve())
    print("Training history:", history_path.resolve())

    return model, history, checkpoint_path


def main():
    parser = argparse.ArgumentParser(
        description="Train the AeroTwin 2D heat-transfer PINN."
    )

    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="artifacts/pinn_training",
    )
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--device", default=None)
    parser.add_argument("--initial-checkpoint", default=None)

    args = parser.parse_args()

    train_pinn(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        output_dir=args.output_dir,
        log_interval=args.log_interval,
        device=args.device,
        initial_checkpoint=args.initial_checkpoint,
    )


if __name__ == "__main__":
    main()
