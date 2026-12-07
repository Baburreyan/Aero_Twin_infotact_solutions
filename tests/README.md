# Tests

The automated test suite covers:

- Shared configuration validation and invalid inputs.
- Thermal diffusivity and FTCS stability limits.
- 1D and 2D numerical solver behaviour.
- Prescribed temperature boundary conditions.
- Insulated top and bottom boundary stencil calculations.
- Analytical heat-equation solutions and convergence checks.
- PINN model dimensions and automatic differentiation.
- Manufactured heat-equation solutions.
- Physics residual calculations and shared heating ramp.
- Numerical error metrics and CSV exports.

Run the complete suite from the project root:

```powershell
python -m pytest tests -q
```

The current automated test suite contains 59 passing tests.

Note: Passing automated tests verifies the tested software behaviour and mathematical implementations. It does not establish experimental accuracy or independently validate the numerical solver against real-world measurements. Material properties, geometry and heating conditions remain provisional pending confirmation.
