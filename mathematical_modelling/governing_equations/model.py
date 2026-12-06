"""
AeroTwin — Module 01: PyTorch MLP Scaffold & Autograd Derivative Utilities
Author: Pawan (Governing Equations & Neural Network)
Branch: module1/governing-equations

Module Boundary:
    Establishes the tested neural network scaffold (2D and 3D input conventions,
    smooth Tanh activations, (N, 1) output shape) and autograd PDE residual
    helpers. Full PINN training begins in Module 2.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Dict
import torch
import torch.nn as nn


class HeatEquationMLP(nn.Module):
    """
    Fully-connected Multi-Layer Perceptron (MLP) scaffold for 1D/2D/3D heat conduction.

    Input conventions (agreed for AeroTwin Module 1):
        - 1D mode: input_dim = 2 -> [x, t]
        - 2D mode: input_dim = 3 -> [x, y, t]
        - 3D mode: input_dim = 4 -> [x, y, z, t]

    Output convention:
        - Scalar temperature T with shape (N, 1).

    Default architecture (initial settings per Module 1 work plan):
        - 3 hidden layers of 64 neurons each
        - Smooth Tanh activations (required for non-zero 2nd derivatives)
        - Xavier normal weight initialization
    """

    def __init__(
        self,
        spatial_dim: int = 2,
        hidden_layers: Sequence[int] = (64, 64, 64),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if spatial_dim not in (1, 2, 3):
            raise ValueError(f"spatial_dim must be 1, 2, or 3; got {spatial_dim}.")

        self.spatial_dim = spatial_dim
        self.input_dim = spatial_dim + 1  # spatial coordinates + time t
        self.output_dim = 1

        act_cls = self._get_activation(activation)

        layer_dims = [self.input_dim, *hidden_layers, self.output_dim]
        modules = []
        for idx in range(len(layer_dims) - 1):
            linear = nn.Linear(layer_dims[idx], layer_dims[idx + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.append(linear)
            if idx < len(layer_dims) - 2:
                modules.append(act_cls())

        self.net = nn.Sequential(*modules)

    @staticmethod
    def _get_activation(name: str) -> type[nn.Module]:
        key = name.lower()
        if key == "tanh":
            return nn.Tanh
        if key == "silu":
            return nn.SiLU
        if key == "gelu":
            return nn.GELU
        raise ValueError(
            f"Unsupported smooth activation '{name}'. Use 'tanh', 'silu', or 'gelu' "
            "(avoid ReLU because its second derivative is identically zero)."
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Forward pass mapping space-time coordinates to scalar temperature.

        Args:
            coords: Tensor of shape (N, input_dim) ordered as:
                - 1D: [x, t]
                - 2D: [x, y, t]
                - 3D: [x, y, z, t]

        Returns:
            Temperature tensor T of shape (N, 1).
        """
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected coords of shape (N, {self.input_dim}), "
                f"got {tuple(coords.shape)}."
            )
        return self.net(coords)


def compute_heat_pde_residual(
    T: torch.Tensor,
    coords: torch.Tensor,
    alpha: float,
    spatial_dim: int = 2,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute the transient heat-equation PDE residual via PyTorch autograd:

        residual = dT/dt - alpha * Laplacian(T)

    Works for any differentiable scalar field T(coords) — either a neural network
    output or an analytical expression used for derivative verification.

    Args:
        T: Scalar field tensor of shape (N, 1) computed from `coords`.
        coords: Input tensor of shape (N, spatial_dim + 1) with requires_grad=True.
                Column order: [x, (y), (z), t].
        alpha: Thermal diffusivity in m^2/s (provisional mock: 4.87805e-6).
        spatial_dim: Number of spatial dimensions (1, 2, or 3).

    Returns:
        residual: Tensor of shape (N, 1) representing dT/dt - alpha * nabla^2(T).
        derivs: Dictionary containing 'dT_dt' and 'laplacian' tensors of shape (N, 1).
    """
    if not coords.requires_grad:
        raise ValueError("coords must have requires_grad=True for autograd derivatives.")

    ones = torch.ones_like(T)
    grads = torch.autograd.grad(
        outputs=T,
        inputs=coords,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )[0]

    # Time derivative is always the last column
    dT_dt = grads[:, -1:]

    # Sum of second spatial derivatives (Laplacian)
    laplacian = torch.zeros_like(T)
    for axis in range(spatial_dim):
        dT_dxi = grads[:, axis : axis + 1]
        d2T_dxi2 = torch.autograd.grad(
            outputs=dT_dxi,
            inputs=coords,
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
        )[0][:, axis : axis + 1]
        laplacian = laplacian + d2T_dxi2

    residual = dT_dt - alpha * laplacian
    return residual, {"dT_dt": dT_dt, "laplacian": laplacian}


if __name__ == "__main__":
    # Quick smoke test for 2D and 3D scaffolds
    torch.manual_seed(42)
    for dim in (2, 3):
        model = HeatEquationMLP(spatial_dim=dim, hidden_layers=(64, 64, 64))
        sample = torch.rand((16, dim + 1), requires_grad=True)
        out = model(sample)
        res, _ = compute_heat_pde_residual(out, sample, alpha=4.87805e-6, spatial_dim=dim)
        print(
            f"[Smoke Test] {dim}D MLP | input={tuple(sample.shape)} "
            f"-> output={tuple(out.shape)} | residual={tuple(res.shape)}"
        )
