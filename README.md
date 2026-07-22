# Multi-Objective Bayesian Optimization of Bio-Inspired Rigid & Flexible Nozzles: Data and Code Repository

Source data and analysis code for:

**"Multi-Objective Bayesian Optimization of Bio-Inspired Rigid & Flexible Nozzles for Underwater Propulsion"**
Singh, Karki, Hernandez, Choi, Bhamla & Bose

---

## Figure-to-Data Lookup

Every figure panel from the main text is listed below. `N/A` indicates panels that are schematics or diagrams with no associated source-data file.

### Main-Text Figures

| Figure | Panel | Description <img width=400/> | Source Data | Code |
|--------|-------|-------------|-------------|------|
| **Fig. 1** | -- | Schematic of flexible nozzle expansion and contraction under pulsatile flow | N/A | -- |
| **Fig. 2** | **A** | Computational domain and boundary conditions schematic | N/A | -- |
| | **B** | Unstructured tetrahedral volume mesh (fluid and solid domains) with nozzle surface mesh inset | N/A | -- |
| **Fig. 3** | -- | Graphical representation of FSI coupling between OpenFOAM and CalculiX via preCICE | N/A | -- |
| **Fig. 4** | **A** | Prescribed inlet velocity profile $v/v_\text{jet}$ vs $t/T_\text{acc}$ (experiment + simulation) | N/A | -- |
| | **B** | Non-dimensional wave speed $\hat{c}\_\text{empirical}$ vs $\hat{c}\_\text{theory}$ (experiment + simulation) | N/A | -- |
| | **C** | Non-dimensional hydrodynamic impulse $\hat{I}_h$ vs $\hat{c}$ (experiment + simulation) | N/A | -- |
| **Fig. 5** | **A** | Two-dimensional nozzle geometry with B-spline control points and constraint band | N/A | -- |
| | **B** | Corresponding three-dimensional nozzle configuration | N/A | -- |
| **Fig. 6** | -- | Multi-objective Bayesian optimization framework flowchart | N/A | -- |
| **Fig. 7** | -- | Convergence of normalized hypervolume $\text{HV}/\text{HV}_\text{LHS}$ across BO generations (rigid + flexible) | [07_A.xlsx](rigid_designs.xlsx) & [07_B.xlsx](flexible_designs.xlsx) | [hv_convergence.py](BO_codes/hv_convergence.py) |
| **Fig. 8** | **A** | Pareto front: $E/E_0$ vs $I/I_0$, rigid nozzle (all designs + Pareto front) | [08_A.xlsx](rigid_designs.xlsx) | [rigid_nozzles_IE.py](BO_codes/rigid_nozzles_IE.py) |
| | **B** | Pareto front: $E/E_0$ vs $I/I_0$, flexible nozzle (all designs + Pareto front) | [08_B.xlsx](flexible_designs.xlsx) | [flexible_nozzles_IE.py](BO_codes/flexible_nozzles_IE.py) |
| **Fig. 9** | **A** | Normalized impulse-to-energy ratio, $(I/I_0)/(E/E_0)$, for all evaluated rigid nozzle designs. | N/A | -- |
| | **B** | Normalized impulse-to-energy ratio, $(I/I_0)/(E/E_0)$, for all evaluated flexible nozzle designs. | N/A | -- |
| **Fig. 10** | **A** | Rigid Pareto-optimal nozzle geometries corresponding to designs satisfying $(I/I_0)/(E/E_0) > 1$ | N/A | -- |
| | **B** | Flexible Pareto-optimal nozzle geometries corresponding to designs satisfying $(I/I_0)/(E/E_0) > 1$ | N/A | -- |
| **Fig. 11** | **A** | Evolution of normalized out-of-plane vorticity contours for the baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **B** | Iso-surfaces of Q-criterion colored by the normalized axial velocity | N/A | -- |
| **Fig. 12** | **A** | Temporal evolution of the normalized primary vortex circulation for the baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **B** | Temporal evolution of the axial displacement of the primary vortex core | N/A | -- |
| **Fig. 13** | **A** | Evolution of normalized out-of-plane vorticity contours for the baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **B** | Iso-surfaces of Q-criterion colored by the normalized axial velocity | N/A | -- |
| **Fig. 14** | **A** | Temporal evolution of the normalized primary vortex circulation for the baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **B** | Temporal evolution of the axial displacement of the primary vortex core | N/A | -- |
| **Fig. 15** | **A** | Deflection envelopes of baseline Design 0 during the expansion phase (left) and contraction phase (right) of the pulsed jet cycle | N/A | -- |
| | **B** | Deflection envelopes of Pareto-optimal flexible nozzle Design 21 during the expansion phase (left) and contraction phase (right) of the pulsed jet cycle | N/A | -- |
| | **C** | Deflection envelopes of Pareto-optimal flexible nozzle Design 45 during the expansion phase (left) and contraction phase (right) of the pulsed jet cycle | N/A | -- |
| | **D** | Deflection envelopes of Pareto-optimal flexible nozzle Design 52 during the expansion phase (left) and contraction phase (right) of the pulsed jet cycle | N/A | -- |
| **Fig. 16** | **A** | Temporal history of normalized momentum impulse contribution $\hat{I}_m$ for baseline and Pareto-optimal rigid nozzle designs (Designs 0, 11, 56, 74) | N/A | -- |
| | **B** | Temporal history of normalized pressure impulse contribution $\hat{I}_p$ for baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **C** | Temporal history of normalized total impulse $\hat{I}_{total}$ for baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **D** | Temporal history of normalized kinetic energy contribution $\hat{E}_m$ for baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **E** | Temporal history of normalized pressure energy contribution $\hat{E}_p$ for baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| | **F** | Temporal history of normalized total jet energy input $\hat{E}_{total}$ for baseline and Pareto-optimal rigid nozzle designs | N/A | -- |
| **Fig. 17** | **A** | Temporal history of normalized momentum impulse contribution $\hat{I}_m$ for baseline and Pareto-optimal flexible nozzle designs (Designs 0, 21, 45, 52) | N/A | -- |
| | **B** | Temporal history of normalized pressure impulse contribution $\hat{I}_p$ for baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **C** | Temporal history of normalized total impulse $\hat{I}_{total}$ for baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **D** | Temporal history of normalized kinetic energy contribution $\hat{E}_m$ for baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **E** | Temporal history of normalized pressure energy contribution $\hat{E}_p$ for baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| | **F** | Temporal history of normalized total jet energy input $\hat{E}_{total}$ for baseline and Pareto-optimal flexible nozzle designs | N/A | -- |
| **Fig. 18** | **A** | Validation of the MOBO framework against the standard Schaffer multi-objective benchmark function | N/A | [Validation_Schaffer.py](BO_codes/Validation_Schaffer.py) |
| | **B** | Validation of the MOBO framework against the standard Fonseca multi-objective benchmark function | N/A | [Validation_Fonseca.py](BO_codes/Validation_Fonseca.py) |
| | **C** | Validation of the MOBO framework against the standard Poloni multi-objective benchmark function | N/A | [Validation_Poloni.py](BO_codes/Validation_Poloni.py) |
| | **D** | Validation of the MOBO framework against the standard Tanaka multi-objective benchmark function | N/A | [Validation_Tanaka.py](BO_codes/Validation_Tanaka.py) |

---

## Code Index

The Bayesian optimization framework is written in Python, using BoTorch and GPyTorch. FSI simulations are run using OpenFOAM, CalculiX, and preCICE.

| Code | Purpose | Figures |
|------|---------|---------|
| [LHS.py](BO_codes/LHS.py) | Latin Hypercube Sampling of the six-dimensional design space (x1, x2, x3, y1, y2, y3) with spacing constraints; exports sampled designs to CSV | -- |
| [MOBO_optimization.py](BO_codes/MOBO_optimization.py) | Fits GP surrogate models to simulation data, optimizes qLogEHVI acquisition function to propose next batch of designs, and visualizes GP predictions and current Pareto front | -- |
| [hv_convergence.py](BO_codes/hv_convergence.py) | Computes and plots normalized hypervolume (HV/HV_LHS) across BO generations for rigid and flexible nozzle campaigns | Fig. 7 |
| [rigid_nozzles_IE.py](BO_codes/rigid_nozzles_IE.py) | Loads rigid nozzle simulation data, identifies Pareto-optimal designs, and plots E/E₀ vs I/I₀ Pareto front | Fig. 8A |
| [flexible_nozzles_IE.py](BO_codes/flexible_nozzles_IE.py) | Loads flexible nozzle simulation data, identifies Pareto-optimal designs, and plots E/E₀ vs I/I₀ Pareto front | Fig. 8B |
| [Validation_Schaffer.py](BO_codes/Validation_Schaffer.py) | Produces a validation figure of the paper's MOBO computational framework against the known Schaffer validation benchmark | Fig. 18A |
| [Validation_Fonseca.py](BO_codes/Validation_Fonseca.py) | Produces a validation figure of the paper's MOBO computational framework against the known Fonseca validation benchmark | Fig. 18B |
| [Validation_Poloni.py](BO_codes/Validation_Poloni.py) | Produces a validation figure of the paper's MOBO computational framework against the known Poloni validation benchmark | Fig. 18C |
| [Validation_Tanaka.py](BO_codes/Validation_Tanaka.py) | Produces a validation figure of the paper's MOBO computational framework against the known Tanaka validation benchmark | Fig. 18D |

---

## Fluid-Structure Interaction Simulations

All FSI simulations were performed using:

- **OpenFOAM** (pimpleFoam) — incompressible Navier–Stokes, ALE formulation; PIMPLE pressure–velocity coupling; GAMG + PCG pressure solver; PBiCGStab velocity solver
- **CalculiX** — implicit finite-element structural solver; linear-elastic material (St. Venant–Kirchhoff); geometric nonlinearity enabled
- **preCICE** — partitioned multi-physics coupling; Dirichlet–Neumann coupling strategy; RBF interface mapping; IQN-ILS convergence acceleration

Key parameters: inlet diameter D = 15 mm (R = 7.5 mm), wall thickness h = 1 mm, Young's modulus E = 100 kPa, Poisson's ratio ν_s = 0.4, solid density ρ_s = 1300 kg m⁻³, peak jet velocity v_jet = 0.293 m s⁻¹, Re ≈ 3855, Δt = 5 × 10⁻⁴ s, mesh ~1.0 × 10⁶ cells. Nozzle length L is a design variable ([3–40] mm range via control-point constraints). A representative case template is available from the corresponding authors upon request.

---

## Software Requirements

- **Python** with **BoTorch**, **GPyTorch**, **PyTorch**, **scipy** for the Bayesian optimization framework
- **OpenFOAM** for fluid flow simulations
- **CalculiX** for structural simulations
- **preCICE** for FSI coupling
- **OpenFOAM–preCICE adapter** for solver interfacing
