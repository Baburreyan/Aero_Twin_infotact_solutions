"""
AeroTwin — Module 01: Automated Model & Autograd Verification Tests
Author: Pawan (Governing Equations & Neural Network)
Branch: module1/governing-equations

Run with either:
    python test_model.py
or:
    pytest -v test_model.py
"""

import math
import unittest
import torch
from model import HeatEquationMLP, compute_heat_pde_residual


class TestAeroTwinModule1(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        # Provisional prototype diffusivity (k=20, rho=8200, Cp=500)
        self.alpha_mock = 20.0 / (8200.0 * 500.0)  # ~4.87805e-6 m^2/s

    def test_2d_mlp_forward_shape_and_finite(self) -> None:
        """2D MLP takes (N, 3) [x, y, t] and outputs (N, 1) finite values."""
        model = HeatEquationMLP(spatial_dim=2, hidden_layers=(64, 64, 64))
        coords = torch.rand((32, 3), dtype=torch.float32)
        out = model(coords)
        self.assertEqual(tuple(out.shape), (32, 1))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_3d_mlp_forward_shape_and_finite(self) -> None:
        """3D MLP takes (N, 4) [x, y, z, t] and outputs (N, 1) finite values."""
        model = HeatEquationMLP(spatial_dim=3, hidden_layers=(64, 64, 64))
        coords = torch.rand((25, 4), dtype=torch.float32)
        out = model(coords)
        self.assertEqual(tuple(out.shape), (25, 1))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_invalid_input_shape_raises(self) -> None:
        """Passing wrong coordinate dimensionality raises ValueError."""
        model = HeatEquationMLP(spatial_dim=2)
        wrong_coords = torch.rand((10, 4))
        with self.assertRaises(ValueError):
            _ = model(wrong_coords)

    def test_tanh_has_nonzero_second_derivatives(self) -> None:
        """Verify MLP with Tanh produces non-zero Laplacian for PDE loss."""
        model = HeatEquationMLP(spatial_dim=2, hidden_layers=(64, 64, 64))
        coords = torch.rand((20, 3), requires_grad=True)
        T = model(coords)
        residual, derivs = compute_heat_pde_residual(
            T, coords, alpha=self.alpha_mock, spatial_dim=2
        )
        self.assertEqual(tuple(residual.shape), (20, 1))
        self.assertGreater(derivs["laplacian"].abs().max().item(), 1e-6)

    def test_autograd_exact_derivatives_known_function(self) -> None:
        """
        Verify 1st and 2nd autograd derivatives on f(x, y, t) = x^3 + sin(y) + 2*t^2.
        Exact: df/dt = 4*t, Laplacian(f) = 6*x - sin(y).
        """
        coords = torch.rand((50, 3), dtype=torch.float64, requires_grad=True)
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        t = coords[:, 2:3]

        f = x**3 + torch.sin(y) + 2.0 * (t**2)
        _, derivs = compute_heat_pde_residual(f, coords, alpha=1.0, spatial_dim=2)

        expected_df_dt = 4.0 * t
        expected_laplacian = 6.0 * x - torch.sin(y)

        err_t = (derivs["dT_dt"] - expected_df_dt).abs().max().item()
        err_lap = (derivs["laplacian"] - expected_laplacian).abs().max().item()

        self.assertLess(err_t, 1e-12)
        self.assertLess(err_lap, 1e-12)

    def test_analytical_1d_heat_equation_residual_zero(self) -> None:
        """
        Small Research Experiment (Module 1 Work Plan):
            u(x, t) = sin(pi * x / L) * exp(-alpha * (pi / L)^2 * t)
        Heat-equation residual (du/dt - alpha * d^2u/dx^2) must be near zero
        within numerical precision. (Derivative test, not a trained PINN.)
        """
        L = 0.10  # provisional plate length (m)
        alpha = self.alpha_mock

        x_vals = torch.linspace(0.0, L, 40, dtype=torch.float64)
        t_vals = torch.linspace(0.0, 10.0, 20, dtype=torch.float64)
        X, T_grid = torch.meshgrid(x_vals, t_vals, indexing="ij")
        coords = torch.stack([X.reshape(-1), T_grid.reshape(-1)], dim=1).requires_grad_(True)

        x = coords[:, 0:1]
        t = coords[:, 1:2]
        u = torch.sin(math.pi * x / L) * torch.exp(-alpha * ((math.pi / L) ** 2) * t)

        residual, _ = compute_heat_pde_residual(u, coords, alpha=alpha, spatial_dim=1)
        max_abs_residual = residual.abs().max().item()
        mean_abs_residual = residual.abs().mean().item()

        self.assertLess(max_abs_residual, 1e-12)
        self.assertLess(mean_abs_residual, 1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
