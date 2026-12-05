# Governing equations — Module 01 foundation

Original assigned scope: Fourier's law, energy conservation, 1D–3D governing PDEs, basic PyTorch MLP and derivative tests. Built on the integrated physical/numerical module. No changes to geometry visualization.

## Physical derivation

Fourier's law: q = -k grad(T), with q in W/m². Conservation of energy in a stationary solid with no volumetric heat source: rho Cp T_t = -div(q). For homogeneous isotropic material and constant k, rho and Cp, substitution yields rho Cp T_t = k Laplacian(T), or T_t = alpha Laplacian(T), alpha = k/(rho Cp) in m²/s.

- 1D: T_t = alpha T_xx.
- 2D: T_t = alpha (T_xx + T_yy).
- 3D: T_t = alpha (T_xx + T_yy + T_zz).

All terms have units K/s. No convection, radiation, phase changes, internal heat sources or thermal stress are included. Material properties and rectangular domain remain provisional. Use shared/material_config.json and physical_modelling/boundary_conditions.py as the active physical inputs. The 3D network is a shape/derivative scaffold only and requires explicit depth; no 3D boundary conditions or turbine geometry are established.

## Model and input/output contract

TemperatureMLP accepts (N,d+1) physical coordinates ordered x[,y[,z]],t in metres and seconds; returns (N,1) kelvin. Three hidden layers of width 64 use Tanh. Input normalization maps the domain to [-1,1]; output uses the initial temperature and temperature difference as scale. Autograd differentiates physical inputs, so chain-rule factors are included automatically. Use floating tensors with the model's dtype/device. Network is untrained and not constrained to physical bounds.

## Next module: proposed loss

For collocation points: mean squared PDE residual r = T_t - alpha Laplacian(T).
For t=0: squared deviation from shared initial temperature.
For x boundaries: squared deviation from shared ramp and fixed cold temperatures.
For insulated y boundaries: squared normal temperature-gradient residual.
Optional data loss: squared deviation from independent reference CSV temperatures at matching coordinates and times. Nondimensionalize or weight terms consistently before summing because their units differ. Hold out reference points for independent benchmarking. Full training, point sampling, optimizer and loss balancing are Module 02.

## Run

From the repository root with the Python environment active:

    python -m pip install -r requirements-pinn.txt
    python -m mathematical_modelling.governing_equations.demo
    python -m pytest -v

The demo prints a forward-pass shape, untrained network residual, manufactured exact-solution residual and shared boundary values. A near-zero manufactured residual checks derivative implementation, not the accuracy of the untrained model or real blade simulation.
