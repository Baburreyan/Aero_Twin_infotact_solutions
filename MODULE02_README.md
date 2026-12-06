# AeroTwin Module 02 Handover

Owner: Ritika Babaleshwar

Module: PINN Architecture and Collocation Points

## Contents

- Collocation point generation
- Initial and boundary constraint targets
- Physics audit utilities
- Existing PINN model dependency
- Shared provisional material configuration
- Automated tests
- Physical assumptions documentation
- 12 training and audit CSV datasets
- Compressed NPZ dataset
- Dataset metadata

## Coordinate convention

[x, y, t]

Units: metres, metres, seconds.
Temperature unit: Kelvin.

## Sample counts

Training:
- Interior: 4000
- Initial: 500
- Each boundary: 500

Audit:
- Interior: 4000
- Initial: 500
- Each boundary: 500

Training seed: 42
Audit seed: 2026

## Dependencies

Python, NumPy, PyTorch, and pytest.

## Run tests

From the extracted package root:

python -m pytest tests/test_collocation.py -v

## Generate datasets

From the extracted package root:

python -m mathematical_modelling.governing_equations.pinn_engine.export_collocation

## Important note

The current model uses provisional material properties and a 2D
rectangular plate. It is not a validated 3D turbine-blade simulation.

The FTCS reference is numerical data, not experimental measurements.
