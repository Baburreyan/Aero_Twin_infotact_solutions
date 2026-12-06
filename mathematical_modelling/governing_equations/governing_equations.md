# AeroTwin — Module 01: Governing Equations & Mathematical Modelling

**Author:** Pawan (Governing Equations & Neural Network)  
**Branch:** `module1/governing-equations`  
**Status:** Module 1 Foundation (Provisional/Mock physical parameters used pending final sign-off from Ritika & Babar)

> **Module Boundary Note:** This document establishes the heat-conduction governing equations, physical assumptions, and input/output conventions for the PyTorch scaffold. Full PINN training, inverse discovery, and deployment belong to later modules.

---

## 1. Physical Laws & First-Principles Derivation

### 1.1 Fourier's Law of Heat Conduction
Heat flows from regions of higher temperature to regions of lower temperature. Fourier's Law states that the local heat flux vector $\mathbf{q}$ ($\text{W/m}^2$) is proportional to the negative temperature gradient:

$$\mathbf{q} = -k \nabla T$$

where:
- $T(\mathbf{x}, t)$ is the scalar temperature field ($\text{K}$),
- $k$ is the thermal conductivity of the solid ($\text{W/(m}\cdot\text{K)}$),
- $\nabla T = \left(\frac{\partial T}{\partial x}, \frac{\partial T}{\partial y}, \frac{\partial T}{\partial z}\right)$ is the spatial temperature gradient ($\text{K/m}$).

### 1.2 Conservation of Energy (Local Energy Balance)
Applying the first law of thermodynamics to an infinitesimal control volume of a stationary solid with no internal heat generation ($\dot{q}_{\text{gen}} = 0$):

$$\rho C_p \frac{\partial T}{\partial t} = -\nabla \cdot \mathbf{q}$$

where:
- $\rho$ is the material density ($\text{kg/m}^3$),
- $C_p$ is the specific heat capacity at constant pressure ($\text{J/(kg}\cdot\text{K)}$).

### 1.3 Combining Laws to Obtain the Heat Equation
Substituting Fourier's Law into the conservation of energy equation:

$$\rho C_p \frac{\partial T}{\partial t} = -\nabla \cdot (-k \nabla T) = \nabla \cdot (k \nabla T)$$

Assuming $k$ is spatially uniform and constant in time, $k$ factors out of the divergence operator:

$$\rho C_p \frac{\partial T}{\partial t} = k \nabla^2 T$$

Dividing both sides by $\rho C_p$ yields the **transient heat-conduction PDE**:

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T$$

where the **thermal diffusivity** $\alpha$ is defined as:

$$\alpha = \frac{k}{\rho C_p}$$

### 1.4 Dimensional & SI Unit Verification
$$[\alpha] = \frac{[k]}{[\rho][C_p]} = \frac{\text{W} \cdot \text{m}^{-1} \cdot \text{K}^{-1}}{(\text{kg} \cdot \text{m}^{-3})(\text{J} \cdot \text{kg}^{-1} \cdot \text{K}^{-1})} = \frac{\text{J} \cdot \text{s}^{-1} \cdot \text{m}^{-1}}{\text{J} \cdot \text{m}^{-3}} = \frac{\text{m}^2}{\text{s}}$$

Both sides of $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$ therefore have identical SI units: $\text{K/s}$.

---

## 2. Explicit Physical Assumptions

To keep Module 1 mathematically well-posed and aligned with the numerical reference solver, the following assumptions are adopted:

1. **Homogeneous Solid:** Material properties ($k, \rho, C_p$) do not vary with spatial position $(x, y, z)$.
2. **Isotropic Medium:** Thermal conductivity $k$ is identical in all spatial directions ($k_x = k_y = k_z = k$).
3. **Constant Properties:** $k$, $\rho$, and $C_p$ are treated as temperature-independent constants for this baseline model (temperature-dependent alloy properties are deferred to advanced phases).
4. **No Internal Heat Sources:** Volumetric heat generation $\dot{q} = 0$.
5. **Pure Conduction Interior:** Internal convective/radiative transfer inside the solid blade is neglected; thermal loads enter strictly via boundary conditions.

---

## 3. Expanded 1D, 2D, and 3D Governing Equations

| Dimension | Coordinate Input | Governing PDE | Expanded Form |
| :--- | :--- | :--- | :--- |
| **1D (Rod)** | $(x, t)$ | $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$ | $\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}$ |
| **2D (Plate)** | $(x, y, t)$ | $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$ | $\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right)$ |
| **3D (Blade Volume)** | $(x, y, z, t)$ | $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$ | $\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right)$ |

---

## 4. Provisional Physical Parameters & Boundary Setup (Mock Values)

> **Note:** Pending final `material_config.json` from Ritika and reference schema from Babar, the following illustrative prototype values are used in `material_config_mock.json`:

| Parameter | Symbol | Provisional Value | SI Unit |
| :--- | :---: | :---: | :--- |
| Thermal conductivity | $k$ | $20.0$ | $\text{W/(m}\cdot\text{K)}$ |
| Density | $\rho$ | $8200.0$ | $\text{kg/m}^3$ |
| Specific heat capacity | $C_p$ | $500.0$ | $\text{J/(kg}\cdot\text{K)}$ |
| Thermal diffusivity | $\alpha = k/(\rho C_p)$ | $4.87805 \times 10^{-6}$ | $\text{m}^2/\text{s}$ |
| Spatial domain (2D Plate) | $L_x \times W_y$ | $0.10 \times 0.05$ | $\text{m}$ |
| Time interval | $[t_0, t_f]$ | $[0.0, 10.0]$ | $\text{s}$ |

**Provisional Initial & Boundary Conditions (2D Plate):**
- **Initial Condition ($t = 0$):** $T(x, y, 0) = 300\text{ K}$ everywhere.
- **Left Boundary ($x = 0$, Dirichlet Ramp):** Linearly ramps from $300\text{ K}$ to $800\text{ K}$ (exact ramp duration to be finalized with Ritika).
- **Right Boundary ($x = L_x$, Dirichlet):** $T(L_x, y, t) = 300\text{ K}$.
- **Top & Bottom Boundaries ($y = 0, W_y$, Neumann Insulated):** $\left.\frac{\partial T}{\partial y}\right|_{y=0} = 0$ and $\left.\frac{\partial T}{\partial y}\right|_{y=W_y} = 0$.

---

## 5. Agreed Neural Network Input/Output Convention

To ensure seamless handoff with Babar (numerical reference solver) and Shankar (grid & 3D visualization):
- **2D Model Input Tensor:** shape `(N, 3)` with column order `[x, y, t]` in SI units (`m, m, s`) or normalized `[-1, 1]`.
- **3D Model Input Tensor:** shape `(N, 4)` with column order `[x, y, z, t]` in SI units (`m, m, m, s`) or normalized `[-1, 1]`.
- **Model Output Tensor:** shape `(N, 1)` representing scalar temperature `[T]` in Kelvin (`K`) or normalized temperature.
