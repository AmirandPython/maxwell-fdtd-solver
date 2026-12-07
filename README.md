# Maxwell FDTD Solver
A Python scientific-computing portfolio prototype for 2-D TMz electromagnetic cavity modes. Implements the staggered Yee-grid finite-difference time-domain method in SI units, with perfectly conducting walls.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q
python demo.py
```

## Numerical model
The fields are Ez, Hx, and Hy. Faraday and Ampere updates alternate on spatially staggered grids. The time step is `S / (c * sqrt(dx^-2 + dy^-2))`, with S <= 1. PEC walls enforce Ez=0. The initial sinusoidal field excites the rectangular TM11 mode. The analytic frequency is `c/2 * sqrt((m/Lx)^2 + (n/Ly)^2)`. A Hann-windowed FFT and quadratic peak interpolation estimate the simulated frequency. Tests verify wall conditions, bounded amplitude, resonance accuracy, and convergence of the discrete dispersion relation.

![Cavity validation](results/cavity.png)

See [measured numerical results](results/validation.txt). This is simulation-to-analytic verification, not experimental validation.

## Limitations / next steps
Uniform vacuum, rectangular PEC boundaries, no sources or absorbing boundaries, no dispersive materials, no 3-D geometry. Extend with dielectric interfaces, driven excitation and PML only after validating the baseline.

## Advanced extension

`materials.py` implements heterogeneous, isotropic dielectric media and electric conductivity on a staggered Yee grid. The TMz equations are

- μ ∂Hx/∂t = −∂Ez/∂y; μ ∂Hy/∂t = ∂Ez/∂x;
- ε ∂Ez/∂t + σ Ez = ∂Hy/∂x − ∂Hx/∂y − Jz.

The conductivity term uses a centered time discretization, giving coefficients `(1-q)/(1+q)` and `dt/(ε(1+q))`, where `q=σ dt/(2ε)`. The vacuum CFL bound is conservative for εr ≥ 1. PEC walls enforce Ez=0. The discrete lossless Helmholtz operator is assembled using sparse Kronecker sums; the generalized eigenproblem `A u = (ω/c)^2 M u` uses shift-invert Lanczos (`eigsh`). This is a finite-dimensional approximation to a weighted self-adjoint spectral problem. The staggered curl formulation is related to discrete exterior calculus, but this implementation is finite differences, not a general exterior-calculus or FEM package.

Run from repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
python advanced_demo.py
```

![Dielectric cavity validation](results/dielectric_validation.png)

For the included dielectric-loaded cavity, the sparse spatial eigenproblem predicts 560.863669 MHz; the time-domain FFT gives 560.881806 MHz (0.003234% difference). This is cross-validation of two discretizations, not experimental accuracy. Tests also cover homogeneous dielectric scaling, PEC conditions, loss and grid convergence.

### Scope and limitations
2D TMz, isotropic non-dispersive materials, PEC outer boundaries; the optional graded electric-conductivity sponge is not PML and has no calibrated reflection guarantee. No 3D solver, S-parameter extraction, FEM, GPU acceleration or comparison with commercial software is claimed. The dielectric interface is staircased. Results are AI-assisted reference implementations for independent review and extension; no hardware experiment was performed.
