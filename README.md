# AeroTwin — Mathematical Modelling

A team project for physics-informed thermal modelling of turbine blades. Module 1 establishes a simplified heat-conduction model, numerical reference solver and a basic neural-network scaffold before full PINN training.

## Team and ownership

| Member | Folder under `mathematical_modelling/` | Branch |
| --- | --- | --- |
| Pawan | `governing_equations/` | `module1/governing-equations` |
| Ritika | `physical_modelling/` | `module1/physical-modelling` |
| Shankar | `geometry_visualization/` | `module1/geometry-visualization` |
| Babar | `numerical_solver/` | `module1/numerical-solver` |

Shared physical configuration is maintained in `mathematical_modelling/shared/`. See `docs/` for integration and data contracts.

## Workflow

Clone the repository, switch to your assigned branch, work in your assigned folder, commit and push changes, then open a pull request into `main`. Coordinate shared configuration changes with the team. Do not commit virtual environments, secrets or large generated datasets.

## Current scope

Start with 1D rod and 2D rectangular plate heat conduction. Material values are provisional until Ritika confirms them. Full PINN training, irregular 3D blade simulation, backend deployment and GPU optimization are later milestones. This repository is a starting scaffold, not a validated turbine simulator.
