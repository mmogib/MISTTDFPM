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
│   ├── problems.jl             # Test problems
│   └── benchmark.jl            # Benchmarking utilities (runner, LHS, logging)
├── scripts/            # Test and experiment scripts
│   ├── test_projection.jl      # Test conditionalGradient.jl
│   ├── validate_algorithm.jl   # Comprehensive algorithm validation
│   ├── sensitivity_analysis.jl # OAT parameter sensitivity sweeps
│   ├── performance_profiles.jl # Dolan-Moré performance profiles
│   └── parameter_search.jl     # LHS-based parameter search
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

# Create solver with default parameters
solver = MISTTDFPM(F, C)

# Use tuned parameters (no inertia)
solver = MISTTDFPM(F, C; preset=:tuned_no_inertia)

# Use tuned parameters (with inertia)
solver = MISTTDFPM(F, C; preset=:tuned_lhs42)

# Non-inertial variant (λ=0)
solver = MSTTDFPM(F, C)

# Solve
x, k, converged = solve(solver; maxiter=1000, verbose=true)

# Or use as iterator
for (k, x) in enumerate(Iterators.take(solver, 100))
    println("k=$k, ‖F(x)‖=$(norm(F(x)))")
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

### `problems.jl`
- Nonlinear functions: `ExponentialI`, `SmoothSine`, `NonsmoothSine`, `PolynomialI`, `Logarithmic`, `ARWHEADGrad`, etc.
- Constraint factories: `unit_ball(n)`, `box_nonnegative(n)`, `triangle_set(n)`, etc.
- Problem constructors: `exponential_ball(n)`, `smooth_sine_box(n)`, `nonsmooth_sine_triangle(n)`, etc.
- `all_problems(n)`: Returns all test problems with dimension n
- `ball_problems(n)`: Returns only ball-constrained problems (faster)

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
julia scripts/validate_algorithm.jl
julia scripts/sensitivity_analysis.jl
julia scripts/performance_profiles.jl
julia scripts/parameter_search.jl
```

## Connection to Paper

- Algorithm: `paper/main.tex` lines 465-502
- Convergence: Theorem 3.1, lines 930-1008
- Key lemmas: Lemma 3.1 (sufficient descent + trust region)
