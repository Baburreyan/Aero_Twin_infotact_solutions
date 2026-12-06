"""Independent physics audit for the AeroTwin 2D heat-transfer PINN."""

from __future__ import annotations

import numpy as np
import torch

from mathematical_modelling.governing_equations.pinn.model import (
    compute_heat_pde_residual,
)
from .collocation import load_config


def _device_and_dtype(model):
    """Use the model's device and dtype, with CPU float32 as fallback."""
    try:
        parameter = next(model.parameters())
        return parameter.device, parameter.dtype
    except (AttributeError, StopIteration):
        return torch.device("cpu"), torch.float32


def _metrics(values):
    """Calculate standard error metrics from a tensor or array."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    values = np.asarray(values, dtype=float).reshape(-1)

    if values.size == 0:
        raise ValueError("Cannot calculate metrics for an empty array.")

    absolute = np.abs(values)

    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "max_absolute_error": float(np.max(absolute)),
        "sample_count": int(values.size),
    }


def _predict(model, points, device, dtype):
    """Evaluate model temperature at [x, y, t] coordinates."""
    coords = torch.as_tensor(
        points, device=device, dtype=dtype
    )

    with torch.no_grad():
        temperature = model(coords)

    if temperature.shape != (len(points), 1):
        raise ValueError(
            f"Expected model output {(len(points), 1)}, "
            f"got {tuple(temperature.shape)}."
        )

    return temperature


def _normal_gradient(model, points, edge, device, dtype):
    """Calculate the temperature gradient along an outward edge normal."""
    normals = {
        "top": (0.0, 1.0),
        "bottom": (0.0, -1.0),
    }

    if edge not in normals:
        raise ValueError("Normal-gradient audit supports top and bottom.")

    coords = torch.as_tensor(
        points, device=device, dtype=dtype
    ).clone().detach().requires_grad_(True)

    temperature = model(coords)

    gradients = torch.autograd.grad(
        outputs=temperature,
        inputs=coords,
        grad_outputs=torch.ones_like(temperature),
        create_graph=False,
        retain_graph=False,
    )[0]

    nx, ny = normals[edge]
    normal_derivative = gradients[:, 0:1] * nx + gradients[:, 1:2] * ny

    return normal_derivative


def run_physics_audit(
    model,
    audit_points: dict[str, np.ndarray],
    config: dict | None = None,
) -> dict:
    """
    Evaluate PDE, initial, Dirichlet and insulated-boundary errors.

    audit_points must be a separately generated audit dataset.
    Coordinates use [x, y, t] order in SI units.
    """
    config = config or load_config()

    required = ("interior", "initial", "left", "right", "top", "bottom")
    missing = [key for key in required if key not in audit_points]

    if missing:
        raise ValueError(f"Audit dataset is missing: {missing}")

    material = config["material"]

    conductivity = float(material["thermal_conductivity"])
    density = float(material["density"])
    specific_heat = float(material["specific_heat_capacity"])

    if min(conductivity, density, specific_heat) <= 0:
        raise ValueError("Material properties must be positive.")

    alpha = conductivity / (density * specific_heat)

    device, dtype = _device_and_dtype(model)
    previous_training_state = getattr(model, "training", None)

    if hasattr(model, "eval"):
        model.eval()

    try:
        report = {
            "thermal_diffusivity_m2_per_s": alpha,
            "coordinate_order": ["x_m", "y_m", "t_s"],
            "temperature_unit": "K",
            "errors": {},
        }

        # 1. Interior heat-equation residual.
        coords = torch.as_tensor(
            audit_points["interior"],
            device=device,
            dtype=dtype,
        ).clone().detach().requires_grad_(True)

        with torch.enable_grad():
            temperature = model(coords)

            residual, derivatives = compute_heat_pde_residual(
                temperature,
                coords,
                alpha=alpha,
                spatial_dim=2,
            )

        report["errors"]["pde_residual_K_per_s"] = _metrics(residual)

        report["derivatives"] = {
            "mean_dT_dt": float(
                derivatives["dT_dt"].detach().mean().cpu()
            ),
            "mean_laplacian": float(
                derivatives["laplacian"].detach().mean().cpu()
            ),
        }

        # 2. Initial-condition error.
        initial_prediction = _predict(
            model, audit_points["initial"], device, dtype
        )

        initial_target = float(
            config["conditions"]["initial_temperature"]
        )

        report["errors"]["initial_temperature_K"] = _metrics(
            initial_prediction - initial_target
        )

        # 3. Left and right Dirichlet boundary errors.
        for edge in ("left", "right"):
            points = audit_points[edge]
            prediction = _predict(model, points, device, dtype)

            conditions = config["conditions"]

            if edge == "left":
                start = float(conditions["initial_temperature"])
                hot = float(conditions["hot_boundary_temperature"])
                ramp = float(conditions["heating_ramp_seconds"])

                if ramp <= 0:
                    raise ValueError("Heating ramp must be positive.")

                fraction = np.clip(points[:, 2] / ramp, 0.0, 1.0)
                target = start + (hot - start) * fraction
            else:
                target = np.full(
                    len(points),
                    float(conditions["cold_boundary_temperature"]),
                )

            target_tensor = torch.as_tensor(
                target.reshape(-1, 1),
                device=device,
                dtype=dtype,
            )

            report["errors"][f"{edge}_temperature_K"] = _metrics(
                prediction - target_tensor
            )

        # 4. Insulated top and bottom normal-gradient errors.
        for edge in ("top", "bottom"):
            normal_gradient = _normal_gradient(
                model, audit_points[edge], edge, device, dtype
            )

            report["errors"][f"{edge}_normal_gradient_K_per_m"] = (
                _metrics(normal_gradient)
            )

    finally:
        if previous_training_state is True and hasattr(model, "train"):
            model.train()
        elif previous_training_state is False and hasattr(model, "eval"):
            model.eval()

    return report


if __name__ == "__main__":
    from .collocation import sample_training_and_audit

    class AuditSmokeModel(torch.nn.Module):
        """Simple analytical field used only to test audit integration."""

        def forward(self, coords):
            x = coords[:, 0:1]
            y = coords[:, 1:2]
            t = coords[:, 2:3]
            return 300.0 + 10.0 * t + x ** 2 + y ** 2

    config = load_config()
    _, audit_points = sample_training_and_audit(config)

    smoke_model = AuditSmokeModel()
    report = run_physics_audit(smoke_model, audit_points, config)

    print("AeroTwin physics audit integration smoke test")
    print("Thermal diffusivity:", report["thermal_diffusivity_m2_per_s"])

    for name, values in report["errors"].items():
        print(
            f"{name}: MAE={values['mae']:.8e}, "
            f"RMSE={values['rmse']:.8e}, "
            f"MAX={values['max_absolute_error']:.8e}"
        )

    print("Physics audit integration completed.")
