# Physical modelling — Ritika

Research material properties with sources, compute thermal diffusivity, define geometry and initial/boundary conditions. Update the shared configuration through a reviewed pull request. All quantities use SI units.

## Integration
The active configuration is `../shared/material_config.json`. The original submitted configuration is retained as `submitted_material_config.json` for provenance only. The research document records the initial assumptions. Both FTCS solvers use the shared boundary laws; the notebook reads the active configuration. Material, geometry and the inherited 1-second ramp remain provisional. Tensor helpers require optional PyTorch (`pip install -r requirements-pinn.txt`).
