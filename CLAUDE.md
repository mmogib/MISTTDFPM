# MISTTDFPM Implementation

## Overview

This folder contains the Julia implementation of **Algorithm 1 (MISTTDFPM)** from the paper:

> "A modified inertial spectral three-term derivative-free method with inexact projection for nonlinear equations with convex constraints"

**Problem:** Find $x \in \mathcal{C}$ such that $F(x) = 0$

## File Structure

```
jcode/
├── CLAUDE.md           # This documentation
├── src/                # Source code
│   ├── includes.jl             # Entry point - includes files in correct order
│   ├── deps.jl                 # All package dependencies (ADD NEW PACKAGES HERE)
│   ├── conditionalGradient.jl  # Inexact projection via Frank-Wolfe
│   ├── direction.jl            # Inertial step + spectral three-term direction
│   ├── linesearch.jl           # Armijo-type line search
│   ├── MISTTDFPM.jl            # Main algorithm (struct + iterator + solve)
│   ├── exact_projection.jl     # Exact projection (Ball2, Hyperrectangle, FW fallback)
│   ├── IHZIPM.jl               # Reference: improved HZ CG + inexact projection
│   ├── ISTTDFPM.jl             # Reference: STTDFPM (Alg 1) + ISTTDFPM (Alg 2)
│   ├── problems.jl             # Test problems
│   └── benchmark.jl            # Multi-solver benchmarking (runner, LHS, logging)
├── scripts/            # Test and experiment scripts
│   ├── test_projection.jl      # Test conditionalGradient.jl
│   ├── validate_algorithm.jl   # Comprehensive algorithm validation
│   ├── sensitivity_analysis.jl # OAT parameter sensitivity sweeps
│   ├── performance_profiles.jl # Dolan-Moré profiles (MISTTDFPM configs only)
│   ├── parameter_search.jl     # LHS-based parameter search
│   ├── comparison_profiles.jl  # Dolan-Moré profiles (ours vs reference algorithms)
│   └── smoke_test.jl           # Quick verification of all algorithms
└── oldcode/            # Reference code from previous projects
```

## Important Rules

### Dependencies
**ALWAYS** add shared package dependencies to `deps.jl`. Never add `using` statements in other `src/` files.

When adding a new package:
1. If used by core `src/` code: add to `deps.jl`
2. If used only by a specific script (e.g., `Plots`, `BenchmarkProfiles`): add `using` at the top of that script

### Running Scripts
**DO NOT** run scripts automatically. The user will run scripts themselves unless they explicitly ask Claude to run them.

## Usage

```julia
# From jcode/ folder, load the implementation
include("src/includes.jl")

# Define problem
F(x) = exp.(x) .- 1.0                    # Nonlinear mapping
C = Ball2(zeros(5), 1.0)                 # Constraint: unit ball in ℝ⁵

# --- Our algorithm (MISTTDFPM) ---
solver = MISTTDFPM(F, C)                              # default parameters
solver = MISTTDFPM(F, C; preset=:tuned_lhs42)          # tuned (with inertia)
solver = MISTTDFPM(F, C; preset=:tuned_no_inertia)     # tuned (no inertia)

# --- Reference algorithms ---
solver = IHZIPM(F, C)         # improved HZ CG + inexact projection
solver = STTDFPM(F, C)        # spectral three-term + exact projection
solver = ISTTDFPM(F, C)       # inertial STTDFPM + exact projection

# All use the same solve() interface
x, k, converged = solve(solver; maxiter=1000, verbose=true)

# All implement the Julia iterator protocol
for (i, x) in enumerate(Iterators.take(solver, 100))
    println("k=$(i-1), ‖F(x)‖=$(norm(F(x)))")
end
```

### Presets

| Preset | Parameters | Description |
|--------|-----------|-------------|
| `:default` | (none) | Original paper parameters |
| `:tuned_no_inertia` | `η=2.18, ρ=0.63, κ=4.73, λ=0.0, t̄=0.21` | Best LHS parameters, inertia disabled |
| `:tuned_lhs42` | `η=2.18, ρ=0.63, κ=4.73, λ=0.59, t̄=0.21` | Best LHS parameters, with inertia |
| `:low_inertia` | `λ=0.3` | Paper defaults with reduced inertia |

User kwargs always override the preset: `MISTTDFPM(F, C; preset=:tuned_lhs42, λ=0.5)`

## Algorithm Summary

**Algorithm 1 (MISTTDFPM):**

| Step | Description | Implementation |
|------|-------------|----------------|
| 0 | Initialize $x_{-1}, x_0 \in \mathcal{C}$ | `Base.iterate(m::MISTTDFPM)` |
| 1 | Stop if $\|F(x_k)\| < \epsilon$ | Check at start of each iteration |
| 2 | Inertial: $w_k = x_k + \lambda_k(x_k - x_{k-1})$ | `inertial_step()` in `direction.jl` |
| 3 | Direction: $d_k = -\theta_k F(w_k) + \beta_k d_{k-1} + \alpha_k y_{k-1}$ | `compute_direction()` in `direction.jl` |
| 4 | Line search: find $\alpha_k$ satisfying Armijo condition | `armijo_linesearch()` in `linesearch.jl` |
| 5 | Projection: $x_{k+1} = \mathcal{P}_\mathcal{C}[w_k - \zeta_k F(z_k), x_k, \theta_k]$ | `P()` from `conditionalGradient.jl` |

## Parameters

### Constructor: `MISTTDFPM(F, C; kwargs...)`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ε` | `1e-6` | Stopping tolerance |
| `η` | `1.0` | Initial line search step |
| `ρ` | `0.5` | Line search contraction $\in (0,1)$ |
| `σ` | `0.1` | Armijo parameter |
| `ψ₁`, `ψ₂` | `1.0` | Line search bounds |
| `λ` | `0.9` | Inertial parameter bound |
| `τ` | `k -> 1/(k+1)^2` | Inertial sequence (must satisfy $\sum \tau_k < \infty$) |
| `α_min`, `α_max` | `0.1`, `10.0` | Spectral parameter bounds |
| `κ` | `1.0` | Parameter for $\mu_k$ |
| `t̄` | `0.5` | Bound on $t_k \in [0, \bar{t})$ |
| `θ̄` | `0.4` | Inexact projection bound (must be $< 1/2$) |
| `θ` | `k -> 1/(k+2)` | Inexact projection tolerance |

## Key Components

### `conditionalGradient.jl` (from reference)
- `P(C, u, v, γ, it)`: Feasible inexact projection
- `Iterationcounter`: Track Frank-Wolfe iterations
- Uses LazySets.jl for set operations

### `direction.jl`
- `inertial_step(x_prev, x, τ_k, λ)`: Compute $w_k$
- `compute_direction(...)`: Spectral three-term direction $d_k$

### `linesearch.jl`
- `armijo_linesearch(...)`: Find step size $\alpha_k$
- `compute_projection_step(w, z, F_z)`: Compute $\zeta_k$

### `exact_projection.jl`
- `exact_project(C::Ball2, v)`: Analytical projection onto ball
- `exact_project(C::Hyperrectangle, v)`: Component-wise clamping
- `exact_project(C, v, it)`: FW fallback with γ≈0 (for HPolyhedron etc.)

### `IHZIPM.jl` (reference algorithm)
- Improved HZ two-term CG direction + clipping Armijo line search
- Uses **inexact** projection via `P()` (same as MISTTDFPM)
- Paper defaults: ς=0.7, δ=0.2, σ=0.02, μ=0.8, ρ_proj=1.9

### `ISTTDFPM.jl` (reference algorithms — STTDFPM + ISTTDFPM)
- STTDFPM: spectral three-term direction + **exact** projection, no inertia
- ISTTDFPM: same + inertial step uₖ = xₖ + tₖ(xₖ - xₖ₋₁)
- Paper defaults: β_ls=0.5, σ=0.01, γ_proj=1.8, r=0.1, ψ=0.2, t̄=0.11

### `problems.jl`
- Nonlinear functions: `ExponentialI`, `SmoothSine`, `NonsmoothSine`, `PolynomialI`, `Logarithmic`, `ARWHEADGrad`, etc.
- Constraint factories: `unit_ball(n)`, `box_nonnegative(n)`, `triangle_set(n)`, etc.
- Problem constructors: `exponential_ball(n)`, `smooth_sine_box(n)`, `nonsmooth_sine_triangle(n)`, etc.
- `all_problems(n)`: Returns all test problems with dimension n
- `ball_problems(n)`: Returns only ball-constrained problems (faster)

### `benchmark.jl`
- `SolverConfig(name, kwargs, constructor)`: Multi-solver support (defaults to MISTTDFPM)
- `run_single`, `run_benchmark`: Run any solver via the constructor field
- `build_profile_matrices`: Pivot results into Dolan-Moré matrices

## Dependencies

Core dependencies in `src/deps.jl`:
```julia
using LinearAlgebra, Printf, Random, Statistics, Dates
using LazySets
import LazySets: an_element, HalfSpace, Hyperplane, σ, LazySet, HPolyhedron, Hyperrectangle, project, Ball2
using DataFrames, CSV
using ProgressMeter
```

Script-only (added via `using` in each script):
- `Plots` — sensitivity_analysis.jl, performance_profiles.jl, parameter_search.jl
- `BenchmarkProfiles` — performance_profiles.jl

## Running Scripts

From the `jcode/` folder:
```bash
julia --project=. scripts/smoke_test.jl           # Quick check all algorithms
julia --project=. scripts/validate_algorithm.jl    # Comprehensive validation
julia --project=. scripts/sensitivity_analysis.jl  # Parameter sensitivity
julia --project=. scripts/performance_profiles.jl  # MISTTDFPM config profiles
julia --project=. scripts/parameter_search.jl      # LHS parameter search
julia --project=. scripts/comparison_profiles.jl   # Our algorithm vs references
```

## Connection to Paper

- Algorithm: `paper/main.tex` lines 465-502
- Convergence: Theorem 3.1, lines 930-1008
- Key lemmas: Lemma 3.1 (sufficient descent + trust region)
