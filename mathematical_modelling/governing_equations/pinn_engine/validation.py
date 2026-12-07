
"""Independent validation of the trained AeroTwin 2D PINN.

Validation includes:
1. Independent physics audit using a separate audit dataset.
2. Grid-by-grid comparison against the 2D FTCS numerical solver.
3. MAE, RMSE, maximum absolute error and normalized error metrics.

Coordinates are ordered [x, y, t].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mathematical_modelling.governing_equations.model import TemperatureMLP
from mathematical_modelling.governing_equations.pinn_engine.collocation import (
    sample_training_and_audit,
)
from mathematical_modelling.governing_equations.pinn_engine.physics_audit import (
    run_physics_audit,
)
from mathematical_modelling.numerical_solver.solver_2d import solve_2d


def load_trained_model(checkpoint_path):
    """Load the saved TemperatureMLP checkpoint."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PINN checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if checkpoint.get("model_class") != "TemperatureMLP":
        raise ValueError("Unexpected model architecture in checkpoint.")

    if checkpoint.get("model_dimension") != 2:
        raise ValueError("Expected a 2D TemperatureMLP checkpoint.")

    if checkpoint.get("coordinate_order") != ["x_m", "y_m", "t_s"]:
        raise ValueError("Checkpoint coordinate order is incompatible.")

    if checkpoint.get("temperature_unit") != "K":
        raise ValueError("Checkpoint temperature unit is incompatible.")

    config = checkpoint["config"]

    model = TemperatureMLP(
        dimension=checkpoint["model_dimension"],
        config=config,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, config, checkpoint


def predict_in_batches(model, coordinates, batch_size=8192):
    """Evaluate the PINN without retaining unnecessary computation graphs."""

    parameter = next(model.parameters())
    device = parameter.device
    dtype = parameter.dtype

    predictions = []

    with torch.no_grad():
        for start in range(0, len(coordinates), batch_size):
            batch = torch.as_tensor(
                coordinates[start:start + batch_size],
                device=device,
                dtype=dtype,
            )

            output = model(batch)

            if output.shape != (len(batch), 1):
                raise ValueError(
                    f"Unexpected model output shape: {output.shape}"
                )

            predictions.append(
                output.cpu().numpy().reshape(-1)
            )

    return np.concatenate(predictions)


def compare_with_numerical_solver(
    model,
    config,
    nx=51,
    ny=26,
    requested_dt=0.1,
):
    """Compare PINN predictions against the 2D FTCS numerical solution."""

    x, y, t, numerical_history = solve_2d(
        config,
        nx=nx,
        ny=ny,
        requested_dt=requested_dt,
    )

    # Numerical history order is [time, y, x].
    time_grid, y_grid, x_grid = np.meshgrid(
        t,
        y,
        x,
        indexing="ij",
    )

    coordinates = np.column_stack(
        (
            x_grid.reshape(-1),
            y_grid.reshape(-1),
            time_grid.reshape(-1),
        )
    )

    numerical_values = numerical_history.reshape(-1)

    pinn_values = predict_in_batches(
        model,
        coordinates,
    )

    errors = pinn_values - numerical_values
    absolute_errors = np.abs(errors)

    mae = float(np.mean(absolute_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    maximum_error = float(np.max(absolute_errors))

    worst_index = int(np.argmax(absolute_errors))
    worst_coordinates = coordinates[worst_index]

    worst_error_location = {
        "x_m": float(worst_coordinates[0]),
        "y_m": float(worst_coordinates[1]),
        "time_s": float(worst_coordinates[2]),
        "pinn_temperature_K": float(pinn_values[worst_index]),
        "numerical_temperature_K": float(numerical_values[worst_index]),
        "signed_error_K": float(errors[worst_index]),
        "absolute_error_K": float(absolute_errors[worst_index]),
    }

    reference_range = float(
        np.max(numerical_values) - np.min(numerical_values)
    )

    reference_scale = max(reference_range, 1e-12)

    normalized_mae = mae / reference_scale
    normalized_rmse = rmse / reference_scale

    return {
        "grid": {
            "nx": int(nx),
            "ny": int(ny),
            "number_of_time_steps": int(len(t)),
            "total_comparison_points": int(len(coordinates)),
            "x_range_m": [float(x[0]), float(x[-1])],
            "y_range_m": [float(y[0]), float(y[-1])],
            "time_range_s": [float(t[0]), float(t[-1])],
        },
        "metrics": {
            "mae_K": mae,
            "rmse_K": rmse,
            "maximum_absolute_error_K": maximum_error,
            "numerical_temperature_range_K": reference_range,
            "normalized_mae": float(normalized_mae),
            "normalized_rmse": float(normalized_rmse),
            "normalized_mae_percent": float(normalized_mae * 100),
            "normalized_rmse_percent": float(normalized_rmse * 100),
        },
        "worst_error_location": worst_error_location,
        "prediction_summary": {
            "pinn_minimum_K": float(np.min(pinn_values)),
            "pinn_maximum_K": float(np.max(pinn_values)),
            "numerical_minimum_K": float(np.min(numerical_values)),
            "numerical_maximum_K": float(np.max(numerical_values)),
        },
    }


def validate_pinn(
    checkpoint_path="artifacts/pinn_training/temperature_pinn.pt",
    output_dir="artifacts/pinn_validation",
    nx=51,
    ny=26,
    requested_dt=0.1,
):
    """Run independent physics and numerical validation."""

    print("\nAeroTwin independent PINN validation")
    print("====================================")

    model, config, checkpoint = load_trained_model(checkpoint_path)

    print("\nCheckpoint loaded successfully.")
    print("Model:", checkpoint["model_class"])
    print("Training epochs in this run:", checkpoint["epochs"])
    print(
        "Previous checkpoint epochs:",
        checkpoint.get("starting_checkpoint_epochs", 0),
    )

    # Generate independent audit points.
    _, audit_points = sample_training_and_audit(config)

    print("\nRunning independent physics audit...")

    physics_report = run_physics_audit(
        model,
        audit_points,
        config,
    )

    print("\nPhysics audit completed.")

    for name, metrics in physics_report["errors"].items():
        print(
            f"{name}: "
            f"MAE={metrics['mae']:.6e}, "
            f"RMSE={metrics['rmse']:.6e}, "
            f"MAX={metrics['max_absolute_error']:.6e}"
        )

    print("\nComparing PINN against 2D numerical solver...")

    numerical_report = compare_with_numerical_solver(
        model=model,
        config=config,
        nx=nx,
        ny=ny,
        requested_dt=requested_dt,
    )

    print("\nNumerical comparison completed.")

    for name, value in numerical_report["metrics"].items():
        print(f"{name}: {value:.8e}")

    report = {
        "project": "AeroTwin",
        "validation_type": (
            "Independent PINN physics and numerical validation"
        ),
        "checkpoint": str(Path(checkpoint_path)),
        "training_epochs": int(checkpoint["epochs"]),
        "starting_checkpoint": checkpoint.get("starting_checkpoint"),
        "starting_checkpoint_epochs": int(
            checkpoint.get("starting_checkpoint_epochs", 0)
        ),
        "thermal_diffusivity_m2_per_s": float(
            checkpoint["thermal_diffusivity_m2_per_s"]
        ),
        "audit_dataset": {
            "seed": 123,
            "independent_from_training": True,
            "sample_counts": {
                name: int(len(points))
                for name, points in audit_points.items()
            },
        },
        "physics_audit": physics_report,
        "numerical_solver_comparison": numerical_report,
        "interpretation": (
            "Metrics describe the current prototype model and its "
            "comparison with the configured FTCS numerical reference. "
            "They do not establish experimental accuracy or validate "
            "unconfirmed material and geometry assumptions."
        ),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    report_path = output_path / "validation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\n====================================")
    print("PINN VALIDATION FINISHED")
    print("====================================")
    print("Report saved to:", report_path.resolve())

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Independently validate an AeroTwin PINN checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        default="artifacts/pinn_training/temperature_pinn.pt",
        help="Path to the trained PINN checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/pinn_validation",
        help="Directory for the validation report.",
    )

    parser.add_argument("--nx", type=int, default=51)
    parser.add_argument("--ny", type=int, default=26)
    parser.add_argument("--dt", type=float, default=0.1)

    args = parser.parse_args()

    if args.nx < 2 or args.ny < 2:
        parser.error("--nx and --ny must both be at least 2.")

    if not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt must be positive and finite.")

    validate_pinn(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        nx=args.nx,
        ny=args.ny,
        requested_dt=args.dt,
    )


if __name__ == "__main__":
    main()
