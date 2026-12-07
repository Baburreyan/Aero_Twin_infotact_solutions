# AeroTwin - Physics-Informed Thermal Modelling

AeroTwin is a team project focused on developing a thermal modelling workflow for turbine-blade applications. The current implementation provides a simplified 2D transient heat-conduction prototype using numerical methods and Physics-Informed Neural Networks (PINNs).

## Team and Ownership

| Member | Folder under `mathematical_modelling/` | Branch |
| --- | --- | --- |
| Pawan | `governing_equations/` | `module1/governing-equations` |
| Ritika | `physical_modelling/` | `module1/physical-modelling` |
| Shankar | `geometry_visualization/` | `module1/geometry-visualization` |
| Babar | `numerical_solver/` | `module1/numerical-solver` |

Shared physical configuration is maintained in `mathematical_modelling/shared/`. Refer to `docs/` for architecture, physical assumptions and data contracts.

## Implemented Workflow

- Transient heat-conduction governing equations.
- Shared material and boundary-condition configuration.
- 1D and 2D FTCS numerical reference solvers.
- PINN model architecture and training workflow.
- Collocation point generation and physical constraint targets.
- Independent physics-audit utilities.
- Analytical solution and numerical convergence tests.
- Automated software and mathematical tests.
- PINN-to-FTCS numerical comparison experiments.

## Current Prototype Scope

The current prototype uses a simplified 2D rectangular domain:

- Length: 0.1 m
- Width: 0.05 m
- Simulation duration: 10 seconds
- Temperature unit: Kelvin

The active material properties, geometry and one-second heating ramp remain provisional and require team confirmation.

## Testing

Run the complete test suite from the project root:

```powershell
python -m pytest tests -q
```

Latest recorded result: **59 tests passed**.

Passing tests verifies the tested software behaviour and mathematical implementations. It does not establish experimental accuracy or engineering qualification.

## Documentation

- `MODULE02_README.md` - Module 02 implementation and handover.
- `docs/architecture.md` - Project architecture.
- `docs/data_contract.md` - Shared data and integration contract.
- `docs/physical_assumptions.md` - Physical assumptions, validation status and limitations.

## Pending Engineering Work

- Confirm material properties and authoritative sources.
- Confirm actual geometry and boundary conditions.
- Confirm the provisional heating ramp.
- Independently verify the FTCS numerical reference.
- Investigate remaining PINN boundary-gradient and maximum pointwise errors.
- Establish engineering error tolerances.
- Obtain actual 3D geometry and boundary-face information.
- Obtain trusted reference or experimental measurements.

## Limitations

The current implementation is a simplified thermal modelling prototype, not a validated 3D turbine-blade simulator.

The FTCS reference is numerical data, not experimental measurement data. No experimental validation or real turbine-blade engineering qualification is claimed.
