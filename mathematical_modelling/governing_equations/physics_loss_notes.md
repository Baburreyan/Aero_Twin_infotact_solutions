# AeroTwin — Module 02 Preparation: Physics-Informed Loss Design

**Author:** Pawan (Governing Equations & Neural Network)  
**Branch:** `module1/governing-equations`  
**Scope:** Design specification for Module 2 PINN training. **No trained PINN is claimed in Module 1.**

---

## 1. Composite Physics-Informed Loss Function

In Module 2, the PyTorch MLP $T_\theta(\mathbf{x}, t)$ built in `model.py` will be trained by minimizing a weighted composite loss:

$$\mathcal{L}_{\text{total}}(\theta) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{data}} \mathcal{L}_{\text{data}}$$

Each component enforces a distinct physical or empirical constraint.

---

## 2. Individual Loss Term Formulations

### 2.1 PDE Residual Loss ($\mathcal{L}_{\text{PDE}}$)
Evaluated on $N_f$ interior **collocation points** $(\mathbf{x}_i, t_i)$ sampled across the spatial-temporal domain (no ground-truth labels required):

$$r(\mathbf{x}, t; \theta) = \frac{\partial T_\theta}{\partial t} - \alpha \nabla^2 T_\theta$$

$$\mathcal{L}_{\text{PDE}} = \frac{1}{N_f} \sum_{i=1}^{N_f} \left| r(\mathbf{x}_i, t_i; \theta) \right|^2$$

- **1D Laplacian:** $\nabla^2 T_\theta = \frac{\partial^2 T_\theta}{\partial x^2}$
- **2D Laplacian:** $\nabla^2 T_\theta = \frac{\partial^2 T_\theta}{\partial x^2} + \frac{\partial^2 T_\theta}{\partial y^2}$
- **3D Laplacian:** $\nabla^2 T_\theta = \frac{\partial^2 T_\theta}{\partial x^2} + \frac{\partial^2 T_\theta}{\partial y^2} + \frac{\partial^2 T_\theta}{\partial z^2}$

All partial derivatives are computed exactly via `torch.autograd.grad(..., create_graph=True)` (verified in `model.py` and `test_model.py`). Because second derivatives are required, **smooth activations (`Tanh` / `SiLU`) are mandatory**; piecewise-linear activations like `ReLU` have identically zero second derivatives and cannot represent $\nabla^2 T$.

### 2.2 Boundary Condition Loss ($\mathcal{L}_{\text{BC}}$)
Split into Dirichlet (prescribed temperature) and Neumann (prescribed heat flux / insulated) boundary subsets:

$$\mathcal{L}_{\text{BC}} = \mathcal{L}_{\text{BC,Dirichlet}} + \mathcal{L}_{\text{BC,Neumann}}$$

- **Dirichlet Boundaries** (e.g., left heating ramp $T_{\text{left}}(t)$ and right fixed wall $300\text{ K}$):
  $$\mathcal{L}_{\text{BC,Dirichlet}} = \frac{1}{N_D} \sum_{j=1}^{N_D} \left( T_\theta(\mathbf{x}_j, t_j) - T_{\text{BC}}(\mathbf{x}_j, t_j) \right)^2$$
- **Neumann Insulated Boundaries** (e.g., top & bottom edges where $\frac{\partial T}{\partial n} = 0$):
  $$\mathcal{L}_{\text{BC,Neumann}} = \frac{1}{N_N} \sum_{k=1}^{N_N} \left( \nabla T_\theta(\mathbf{x}_k, t_k) \cdot \mathbf{n}_k \right)^2$$

### 2.3 Initial Condition Loss ($\mathcal{L}_{\text{IC}}$)
Enforces the temperature field at $t = 0$ across $N_0$ spatial points (provisional: $T_0(\mathbf{x}) = 300\text{ K}$):

$$\mathcal{L}_{\text{IC}} = \frac{1}{N_0} \sum_{m=1}^{N_0} \left( T_\theta(\mathbf{x}_m, 0) - T_0(\mathbf{x}_m) \right)^2$$

### 2.4 Data / Sensor Loss ($\mathcal{L}_{\text{data}}$)
Matches predictions against sparse thermocouple readings (or Babar's reference dataset during validation/inverse discovery):

$$\mathcal{L}_{\text{data}} = \frac{1}{N_s} \sum_{p=1}^{N_s} \left( T_\theta(\mathbf{x}_p, t_p) - T_{\text{obs}, p} \right)^2$$

*(For pure Forward PINN physics-only training, $\lambda_{\text{data}} = 0$. For Inverse Discovery in Module 3, $\lambda_{\text{data}} > 0$ and $\alpha$ is promoted to a learnable `nn.Parameter`.)*

---

## 3. Normalization & Numerical Conditioning Plan (For Module 2)

Raw SI values span different orders of magnitude ($x \in [0, 0.1]$, $t \in [0, 10]$, $T \in [300, 800]$, $\alpha \approx 4.88 \times 10^{-6}$). Before training in Module 2, we will coordinate with Babar and Ritika to non-dimensionalize inputs and outputs:

- $\hat{x} = x / L_x \in [0, 1]$, $\hat{y} = y / L_x$, $\hat{t} = t / t_{\max} \in [0, 1]$,
- $\hat{T} = (T - T_{\min}) / (T_{\max} - T_{\min}) \in [0, 1]$.

Under this scaling, the dimensionless PDE becomes:
$$\frac{\partial \hat{T}}{\partial \hat{t}} = \text{Fo} \cdot \hat{\nabla}^2 \hat{T}, \quad \text{where } \text{Fo} = \frac{\alpha t_{\max}}{L_x^2}$$
(the dimensionless **Fourier number**). Using $\text{Fo}$ keeps all gradients $\mathcal{O}(1)$ and prevents vanishing/exploding gradients during Adam + L-BFGS optimization.

---

## 4. Module 2 Handoff Checklist

- [x] `model.py` provides 2D `(x, y, t)` and 3D `(x, y, z, t)` PyTorch MLP scaffolds with `Tanh` activations.
- [x] `compute_heat_pde_residual()` verified via `autograd` on an analytical heat-equation solution (`test_model.py`).
- [ ] Replace `material_config_mock.json` with Ritika's approved `material_config.json`.
- [ ] Align coordinate normalization with Babar's `reference_solution.csv` and Shankar's grid indexing.
- [ ] Integrate DeepXDE / PyTorch training loop (Adam warm-up + L-BFGS polish) in Module 2.
