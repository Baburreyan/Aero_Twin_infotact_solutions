# Numerical reference solver — Module 1

Configuration-driven constant-property heat conduction on a rod and a rectangular plate. Explicit forward-time central-space (FTCS) discretization, automatic stability-limited time step, a linear heating ramp at x=0, fixed cold boundary at x=L, insulated y edges. This is a simplified reference solution, not a trained PINN or an aerospace-grade turbine simulation.

## Run from repository root

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m mathematical_modelling.numerical_solver.main
```

Optional flags: `--config PATH --output PATH --nx 51 --ny 26 --dt 0.1`. The solver reduces the requested time step when necessary, and reaches the exact requested final time. The default shared JSON contains provisional material properties. Update it in coordination with Ritika. Currently the solver requires positive parameters, equal initial and cold boundary temperatures, a positive heating ramp, and insulated top/bottom boundaries.

## Outputs

Generated files are ignored by Git under outputs/numerical/: reference_1d.csv (x_m,time_s,temperature_K), reference_2d.csv (x_m,y_m,time_s,temperature_K), metadata.json (physical configuration, grid sizes, actual time steps, analytical-test metrics), temperature_1d.png and temperature_2d.png. Array order: 1D (time,x), 2D (time,y,x). CSV order: time, y (if applicable), x.

## Validation

The separate analytical test cases use a sinusoidal initial condition with fixed-temperature x boundaries and, in 2D, a cosine mode in y satisfying insulated edges. They test the numerical kernels, not the accuracy of an actual turbine model. Grid refinement reduces RMSE. The default plate case is uniform in y because of its boundary conditions.

The automated tests currently assert the provisional baseline configuration; when material parameters are finalized, separate that baseline into a fixed test fixture before changing the shared config. Use a held-out set of coordinates and equivalent physical conditions for future PINN comparisons.

## Next steps

Confirm physical parameters and boundary functions with Ritika and Pawan, review grid and export schema with Shankar, add a genuinely 2D physical case, validate the heating-ramp case with grid refinement, and integrate independent PINN evaluation. Irregular blade geometry, inverse modelling, API serving and deployment are out of scope for this version.
