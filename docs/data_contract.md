# Shared data contract (proposed)

Use metres, seconds, kelvin, W/(m K), kg/m^3, and J/(kg K). Thermal diffusivity is k/(rho Cp) in m^2/s. For 1D CSV: x_m,time_s,temperature_K. For 2D CSV: x_m,y_m,time_s,temperature_K. Keep boundary conditions and grid/time resolution with dataset metadata. Team review required before freezing the contract.

## Integration contract
`mathematical_modelling/shared/material_config.json` is the sole active physical configuration. Keys retain the existing numerical schema; all values use SI units. `physical_modelling/submitted_material_config.json` is historical, not an input to either solver. The current baseline has a 1 s provisional ramp, uniform x-direction heating and insulated y edges. PyTorch wrappers share the same boundary laws as FTCS, but insulation is enforced differently (PINN residual vs reflected ghost nodes). Research and geometry approval remain pending.
