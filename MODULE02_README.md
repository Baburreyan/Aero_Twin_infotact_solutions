# AeroTwin Module 02 Handover

**Owner:** Ritika Babaleshwar
**Module:** PINN Architecture, Collocation Points and Physics Audit

## 1. Module Overview

Module 02 develops the collocation sampling, physical constraint targets and physics-audit utilities used by the AeroTwin thermal modelling workflow.

The current prototype uses a simplified 2D rectangular domain and a shared provisional material configuration.

## 2. Implemented Components

- PINN collocation point generation.
- Initial and boundary constraint targets.
- Interior PDE residual evaluation.
- Independent physics-audit utilities.
- Shared physical configuration integration.
- 1D and 2D FTCS numerical reference solver.
- Analytical solution and numerical convergence checks.
- Automated tests for model and numerical behaviour.

## 3. Coordinate Convention

Coordinate order: [x, y, t]

- x: metres
- y: metres
- t: seconds
- Temperature: Kelvin

Current rectangular domain:
- Length: 0.1 m
- Width: 0.05 m
- Simulation duration: 10 seconds

## 4. Collocation Sample Counts

Training:
- Interior: 4,000
- Initial: 500
- Each boundary: 500

Physics audit:
- Interior: 4,000
- Initial: 500
- Each boundary: 500

Training seed: 42
Audit seed: 123

The audit dataset is generated separately from training samples.

## 5. PINN Training and Numerical Comparison

Two 1,000-epoch PINN training experiments are available.

Independent physics audits have been performed using separate audit samples.

The trained PINN predictions have been compared with the configured FTCS numerical reference.

Experiment 01 reported:
- Global comparison MAE: approximately 4.17 K
- Global comparison RMSE: approximately 5.99 K

Experiment 01 performed better than the original checkpoint on the reported global FTCS comparison metrics.

These values represent comparison with the configured numerical prototype. They do not establish experimental accuracy or independently validate the FTCS implementation.

## 6. Automated Testing

Run the complete test suite from the project root:

```powershell
python -m pytest tests -q
```

Latest recorded result:

**59 tests passed.**

Tests cover:
- Configuration validation.
- Collocation sampling and constraints.
- Governing-equation derivatives.
- Manufactured heat-equation solutions.
- Numerical solver behaviour and stability.
- Analytical convergence.
- Insulated-boundary stencil behaviour.
- Numerical error metrics and exports.

## 7. Dependencies

- Python
- NumPy
- PyTorch
- pytest

Install project dependencies using the appropriate requirements file:

```powershell
pip install -r requirements.txt
pip install -r requirements-pinn.txt
```

## 8. Important Physical Assumptions

The active material configuration remains provisional.

- Material properties are illustrative and require team confirmation.
- The rectangular geometry is a simplified prototype, not actual turbine-blade geometry.
- The one-second heating ramp requires confirmation.
- The current heat equation assumes constant, isotropic thermal properties.
- The top and bottom boundaries are treated as insulated.
- The existing FTCS reference is numerical data, not experimental measurements.

CMSX-4 literature references are documented separately. Its properties must not be copied into the active configuration until material selection and operating conditions are confirmed.

## 9. Pending Engineering Work

1. Confirm material properties and authoritative sources.
2. Confirm geometry and boundary conditions with the team.
3. Confirm the provisional one-second heating ramp.
4. Independently verify the FTCS numerical reference implementation.
5. Investigate remaining PINN boundary-gradient errors and maximum pointwise errors.
6. Establish acceptable engineering error tolerances.
7. Obtain actual 3D geometry, face labels and normals.
8. Obtain suitable experimental or trusted reference measurements.
9. Confirm that final evaluation data has not been used for training or tuning.

## 10. Validation Disclaimer

Passing automated tests verifies the tested software behaviour and mathematical implementations.

The current results do not establish experimental accuracy, real turbine-blade validation or engineering qualification.

## 11. Key Documentation and Files

- `docs/physical_assumptions.md`
- `docs/architecture.md`
- `docs/data_contract.md`
- `mathematical_modelling/shared/material_config.json`
- `mathematical_modelling/governing_equations/pinn_engine/`
- `tests/`
- `artifacts/`
