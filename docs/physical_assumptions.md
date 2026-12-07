# AeroTwin Module 02: Physical Assumptions and Validation

## 1. Purpose

This document records the physical assumptions used by the Module 02
collocation sampler, boundary constraints, and physics audit.

The current implementation is a provisional 2D rectangular-plate
heat-transfer model. It is a mathematical prototype and must not be
interpreted as a verified turbine-blade simulation.

## 2. Configuration source

The active configuration is:

`mathematical_modelling/shared/material_config.json`

This JSON file is the single source of truth for the current material,
geometry, boundary conditions, and simulation duration.

Configuration status: PROVISIONAL.

The material properties are illustrative prototype values, not verified
turbine-alloy specifications.


## 3. Material assumptions

The current prototype uses illustrative material properties. These values are

The active prototype values from the shared configuration are:

| Property | Value | Unit |
|---|---:|---|
| Thermal conductivity | 20 | W/(m K) |
| Density | 8200 | kg/m^3 |
| Specific heat capacity | 500 | J/(kg K) |

Thermal diffusivity:

alpha = k / (rho * Cp)

alpha = 20 / (8200 * 500)

alpha = 4.878048780487805e-6 m^2/s

not yet confirmed as the actual turbine blade material properties.

### Candidate material for investigation: CMSX-4

CMSX-4 is a single-crystal nickel-based superalloy used in gas-turbine blade
applications. It is a candidate for further investigation, not a confirmed
material selection for this project.

Published thermophysical data for CMSX-4 show that its properties vary with
temperature. One published source reports the following values at 20 degrees C:

| Property | Value | Unit |
|---|---:|---|
| Thermal conductivity | 8.65 | W/(m K) |
| Density | 8700 | kg/m^3 |
| Specific heat capacity | 397 | J/(kg K) |

### References

1. Dye, D. et al. (2004). "Welding of Single Crystal Superalloy CMSX-4:
   Experiments and Modeling." *Superalloys 2004*, TMS, pp. 485-491.
   https://www.tms.org/Superalloys/10.7449/2004/Superalloys_2004_485_491.pdf

2. Quested, T. E. et al. (2009). "Measurement and estimation of
   thermophysical properties of nickel based superalloys."
   *Materials Science and Technology*.
   https://doi.org/10.1179/174328408X361454

3. Abdul Abas, A., Hayashi, S., and Seetharaman, S. (2007).
   "Thermal Diffusivity Measurements of CMSX-4 Alloy by the Laser-Flash
   Method." *International Journal of Thermophysics*, 28, 109-122.
   https://doi.org/10.1007/s10765-007-0163-5

### Current implementation decision

- The shared configuration remains the single source of truth.
- The existing illustrative material values in `material_config.json`
  are unchanged.
- CMSX-4 properties must not be copied into the active configuration until
  the team confirms the material selection and operating temperature range.
- The current heat-equation prototype assumes constant, isotropic thermal
  properties. This is a simplification and does not fully represent the
  temperature-dependent and potentially direction-dependent properties of
  a single-crystal superalloy.
- Actual material selection and property values require team confirmation.



## 4. Geometry and coordinate convention

The current model uses a 2D rectangular domain:

- Length: 0.1 m
- Width: 0.05 m

Coordinate order:

[x, y, t]

Units:

- x: metres
- y: metres
- t: seconds
- Temperature: Kelvin

The simulation duration is 10 seconds.

The rectangular domain is a simplified prototype geometry. It is not
the actual geometry of a turbine blade.

## 5. Governing equation

The transient heat equation without internal heat generation is:

dT/dt = alpha * (d2T/dx2 + d2T/dy2)

The physics residual is:

R = dT/dt - alpha * Laplacian(T)

The PINN audit evaluates this residual at independently sampled
interior space-time points.

## 6. Initial condition

The initial temperature is:

T(x, y, 0) = 300 K

Initial-condition samples are generated separately from interior
space-time collocation samples.

## 7. Boundary conditions

### Left boundary

At x = 0, the temperature increases linearly from 300 K to 800 K
over the configured one-second ramp.

For 0 <= t <= 1 second:

T_left(t) = 300 + (800 - 300) * t / 1

For t > 1 second:

T_left(t) = 800 K

The implementation reads the actual ramp duration and temperatures
from the shared JSON configuration.

### Right boundary

At x = length:

T_right(t) = 300 K

### Top boundary

At y = width, the boundary is insulated:

n . grad(T) = 0

The outward unit normal is:

n = (0, 1)

### Bottom boundary

At y = 0, the boundary is insulated:

n . grad(T) = 0

The outward unit normal is:

n = (0, -1)

Insulated boundaries impose a zero normal temperature gradient.
They do not prescribe a fixed boundary temperature.

## 8. Collocation sampling

Default training sample counts:

- Interior: 4,000
- Initial: 500
- Left: 500
- Right: 500
- Top: 500
- Bottom: 500

The sampler uses NumPy's random generator with a configurable seed.

Default training seed: 42

Default audit seed: 123

The audit dataset is generated separately from the training dataset.
Exact coordinate overlap is checked by automated tests.

Early-time sampling is emphasized to provide additional points during
the heating ramp.

## 9. Physics audit

The audit reports:

- Interior PDE residual.
- Initial-temperature error.
- Left-boundary temperature error.
- Right-boundary temperature error.
- Top normal-gradient error.
- Bottom normal-gradient error.

Each error report includes:

- Mean absolute error (MAE)
- Root mean square error (RMSE)
- Maximum absolute error
- Number of evaluated samples

The audit module uses PyTorch autograd to calculate spatial and
temporal derivatives.

Smoke-test results from an analytical test model only verify that
the audit pipeline executes. They are not validation results for
a trained AeroTwin PINN.

## 10. Validation status

The following software and mathematical checks have passed:

- Collocation array shapes and spatial/temporal bounds.
- Strictly interior spatial samples and correct boundary membership.
- Fixed-seed reproducibility and no exact training/audit coordinate overlap.
- Initial-temperature and prescribed boundary target generation.
- Outward boundary normals and zero insulated-gradient targets.
- Physics-audit integration smoke test.
- Collocation and constraint tests: 32 passed.
- Governing-equation, derivative, and manufactured-solution tests.
- Numerical solver, stability, analytical convergence, and boundary stencil tests.
- Complete integrated pytest suite: 59 passed.

PINN training and numerical comparison work has also been performed:

- Two 1,000-epoch PINN training experiments are available.
- Independent physics audits have been run using a separate audit dataset.
- Trained PINN predictions have been compared with the configured FTCS reference.
- Experiment 01 currently performs better than the original checkpoint on the reported global FTCS comparison metrics.
- Experiment 01 comparison metrics: MAE approximately 4.17 K and RMSE approximately 5.99 K.

These results describe comparison with the configured numerical prototype. They do not establish experimental accuracy or independently validate the FTCS solver.

## 11. Limitations and pending confirmations

The following items remain open before treating this model as an engineering-validated simulation:

1. Confirm material properties and their authoritative sources.
2. Confirm geometry and boundary conditions with the team.
3. Confirm the provisional one-second heating ramp.
4. Independently verify the FTCS numerical reference implementation.
5. Investigate remaining PINN boundary-gradient errors and maximum pointwise errors.
6. Establish acceptable engineering error tolerances.
7. Obtain actual 3D geometry, face labels, and normals before implementing 3D boundary sampling.
8. Obtain suitable experimental or trusted reference measurements for physical validation.
9. Confirm that any reference data used for final evaluation has not been used for training or tuning.

The existing FTCS reference is a numerical reference dataset, not experimental measurement data.

No experimental validation or real turbine-blade validation is claimed by this module.
## 12. Implementation files

- `mathematical_modelling/governing_equations/pinn_engine/collocation.py`
- `mathematical_modelling/governing_equations/pinn_engine/constraints.py`
- `mathematical_modelling/governing_equations/pinn_engine/physics_audit.py`
- `tests/test_collocation.py`
- `mathematical_modelling/shared/material_config.json`

## 13. Ownership and coordination

Module 02 is responsible for collocation sampling, physical constraint
targets, and independent physics-audit utilities.

Coordinate arrays use [x, y, t] order for the current 2D model.

The sampling and constraint interfaces should be coordinated with
Pawan before integration into the PINN training pipeline.

Three-dimensional geometry and boundary information must be obtained
from Shankar rather than inferred from the rectangular prototype.
