

\# Material Research and Thermal Properties



\*\*Project:\*\* AeroTwin  

\*\*Module:\*\* Physical Modelling  

\*\*Contributor:\*\* Ritika Babaleshwar



\## 1. Introduction



Thermal modelling is used to understand how heat transfers through a solid material over time. The accuracy of a thermal simulation depends on the physical properties of the selected material.



This module defines the material properties required for the AeroTwin thermal simulation.



\## 2. Material Properties



The following illustrative engineering material properties are used for the initial prototype.



| Property | Symbol | Value | SI Unit |

|---|---|---:|---|

| Thermal conductivity | k | 20 | W/(m·K) |

| Density | ρ | 8200 | kg/m³ |

| Specific heat capacity | Cp | 500 | J/(kg·K) |



\*\*Note:\*\* These are provisional prototype values, not verified properties of a specific turbine material. Final material selection requires confirmation from the project team and appropriate material references.



\## 3. Thermal Conductivity



Thermal conductivity represents the ability of a material to conduct heat.



\- Symbol: k

\- Selected value: 20 W/(m·K)



Higher thermal conductivity generally allows heat to travel more easily through a material.



\## 4. Density



Density represents the mass of a material per unit volume.



\- Symbol: ρ

\- Selected value: 8200 kg/m³



Density contributes to the material's ability to store and respond to thermal energy.



\## 5. Specific Heat Capacity



Specific heat capacity is the amount of heat energy required to raise the temperature of one kilogram of a material by one kelvin.



\- Symbol: Cp

\- Selected value: 500 J/(kg·K)



\## 6. Thermal Diffusivity Calculation



Thermal diffusivity describes how quickly temperature changes spread through a material.



It is calculated using:



α = k / (ρ × Cp)



Substituting the selected values:



α = 20 / (8200 × 500)



α = 20 / 4100000



\*\*α = 4.87805 × 10⁻⁶ m²/s\*\*



This value is used as the provisional thermal diffusivity in the AeroTwin material configuration.



\## 7. Geometry Definition



The initial prototype uses a two-dimensional rectangular plate.



| Parameter | Value |

|---|---:|

| Length along X | 0.10 m |

| Length along Y | 0.05 m |

| Simulation duration | 10 seconds |



These dimensions are provisional and must be confirmed with the geometry team.



\## 8. Initial and Boundary Conditions



\- Initial temperature: 300 K.

\- Left boundary: Temperature increases from 300 K towards 800 K.

\- Right boundary: Fixed at 300 K.

\- Top boundary: Insulated.

\- Bottom boundary: Insulated.



The heating ramp duration requires confirmation.



For insulated boundaries, the normal temperature gradient is zero.



\## 9. Governing Heat Equation



For a homogeneous material with constant thermal properties and no internal heat generation, the two-dimensional transient heat equation is:



∂T/∂t = α(∂²T/∂x² + ∂²T/∂y²)



where:



\- T represents temperature.

\- t represents time.

\- α represents thermal diffusivity.

\- x and y represent spatial coordinates.



\## 10. Conclusion



The material properties and provisional geometry provide the initial physical configuration for the AeroTwin thermal simulation.



The calculated thermal diffusivity will be shared with the numerical modelling team for integration into the heat equation solver.



All provisional assumptions must be reviewed and approved before being treated as final engineering parameters.



