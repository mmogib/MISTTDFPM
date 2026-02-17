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
│   ├── linesearch.jl           # Armijo-type line search (7 variants from JOTA 2026)
│   ├── MISTTDFPM.jl            # Main algorithm (struct + iterator + solve)
│   ├── exact_projection.jl     # Exact projection (Ball2, Hyperrectangle, FW fallback)
│   ├── IHZIPM.jl               # Reference: improved HZ CG + inexact projection
│   ├── ISTTDFPM.jl             # Reference: STTDFPM (Alg 1) + ISTTDFPM (Alg 2)
│   ├── problems.jl             # Test problems + TriangleSet type
│   └── benchmark.jl            # Multi-solver benchmarking (runner, LHS, logging)
├── scripts/            # Test and experiment scripts
│   ├── test_projection.jl      # Test conditionalGradient.jl
│   ├── 01_smoke_test.jl            # Quick verification of all algorithms
│   ├── 02_test_projection.jl       # Test inexact projection
│   ├── 03_validate_algorithm.jl    # Comprehensive algorithm validation
│   ├── 10_sensitivity_analysis.jl  # OAT parameter sensitivity sweeps (numeric + categorical)
│   ├── 20_parameter_search.jl      # Two-phase LHS parameter search (all variants)
│   ├── 30_performance_profiles.jl  # Dolan-Moré profiles (MISTTDFPM configs only)
│   ├── 35_preset_profiles.jl       # Preset comparison profiles
│   ├── 40_comparison_profiles.jl   # Dolan-Moré profiles (ours vs reference algorithms)
│   ├── 50_experiment1.jl           # Experiment 1: large-scale comparison (paper)
│   └── 55_experiment2_general.jl   # Experiment 2: general constraints (BallBox, BoxLinear)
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
solver = MISTTDFPM(F, C)                              # tuned defaults (clipped LS + EMA smoothing)
solver = MISTTDFPM(F, C; preset=:paper)               # original paper defaults (ls_type=:capped)
solver = MISTTDFPM(F, C; preset=:no_inertia)          # tuned, inertia disabled

# --- Direction type variants ---
solver = MISTTDFPM(F, C; dir_type=:AF)               # Amini-Faramarzi (default)
solver = MISTTDFPM(F, C; dir_type=:STT)              # STTDFPM-style direction
solver = MISTTDFPM(F, C; dir_type=:hybrid_spectral)  # STTDFPM spectral + AF three-term
solver = MISTTDFPM(F, C; dir_type=:hybrid_threeterm) # AF spectral + STTDFPM three-term
solver = MISTTDFPM(F, C; dir_type=:AF_reg)           # AF + r-regularization

# --- Override specific parameters ---
solver = MISTTDFPM(F, C; ls_type=:capped)              # override LS type
solver = MISTTDFPM(F, C; β_smooth=1.0)                 # disable EMA smoothing
solver = MISTTDFPM(F, C; ls_type=:blend, τ_blend=0.3)  # blend mode

# --- Reference algorithms ---
solver = IHZIPM(F, C)                        # improved HZ CG + inexact projection
solver = STTDFPM(F, C)                       # spectral three-term + exact projection
solver = STTDFPM(F, C; proj_type=:inexact)   # same + inexact projection
solver = ISTTDFPM(F, C)                      # inertial STTDFPM + exact projection
solver = ISTTDFPM(F, C; proj_type=:inexact)  # same + inexact projection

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
| `:default` | (none) | Best tuned parameters (clipped LS + EMA smoothing) |
| `:no_inertia` | `λ=0.0` | Default with inertia disabled |
| `:paper` | `ls_type=:capped, p_choice=:y, η=1.0, ρ=0.5, κ=1.0, λ=0.9, ξ̄=0.5, α_min=1.0, β_smooth=1.0, ...` | Original conservative paper defaults |
| `:tuned` | (none) | Alias for `:default` |

User kwargs always override the preset: `MISTTDFPM(F, C; preset=:paper, λ=0.5)`

## Algorithm Summary

**Algorithm 1 (MISTTDFPM):**

| Step | Description | Implementation |
|------|-------------|----------------|
| 0 | Initialize $x_0 \in \mathcal{C}$, $w_{-1} = x_0$ | `Base.iterate(m::MISTTDFPM)` |
| 1 | Stop if $\|F(x_k)\| < \epsilon$ | Check at start of each iteration |
| 2 | Inertial: $w_k = (1-\lambda_k) x_k + \lambda_k w_{k-1}$ | `inertial_step()` in `direction.jl` |
| 3 | Direction: $d_k = -\theta_k F(w_k) + \beta_k d_{k-1} + \xi_k p_k$ | `compute_direction()` in `direction.jl` |
| 4 | Line search: find $\alpha_k$ satisfying Armijo condition; stop after 3 consecutive failures | `armijo_linesearch()` in `linesearch.jl` |
| 5 | Projection: $x_{k+1} = \mathcal{P}_\mathcal{C}[w_k - \zeta_k F(z_k), x_k, \theta_k]$ | `P()` from `conditionalGradient.jl` |

## Parameters

### Constructor: `MISTTDFPM(F, C; kwargs...)`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ε` | `1e-6` | Stopping tolerance |
| `η` | `0.556751` | Initial line search step |
| `ρ` | `0.486187` | Line search contraction $\in (0,1)$ |
| `σ` | `0.1` | Armijo parameter |
| `ψ₁`, `ψ₂` | `1.0` | Line search bounds (`:bounded` mode, legacy) |
| `ls_type` | `:clipped` | Line search variant (see table below) |
| `η₁_ls` | `0.066551` | Clipping lower bound (`:clipped`/`:adaptive`) |
| `η₂_ls` | `0.168707` | Clipping upper bound (`:clipped`/`:adaptive`) |
| `τ_blend` | `0.5` | Blending parameter $\tau \in (0,1]$ (`:blend` mode) |
| `Δ_adaptive` | `1.0` | Initial stabilization bound (`:adaptive` mode) |
| `β_smooth` | `0.643268` | EMA smoothing factor for $\gamma_k$; 1.0 = off, $<1$ = smoothed |
| `λ` | `0.050575` | Inertial parameter bound |
| `τ` | `k -> 1/(k+1)^2` | Inertial sequence (must satisfy $\sum \tau_k < \infty$) |
| `α_min`, `α_max` | `3.588054`, `10.0` | Spectral parameter bounds (require $\alpha_{min} > (1+\bar{\xi})^2/4$) |
| `κ` | `6.384228` | Parameter for $\mu_k$ |
| `ξ̄` | `0.102923` | Adaptive parameter bound $\in (0,1)$ |
| `p_choice` | `:y` | Direction $p_k$ choice: `:F_w`, `:F_w_prev`, `:d_prev`, or `:y` |
| `γ_proj` | `1.0` | Projection step scaling $\gamma \in (0, 2]$ |
| `θ̄` | `0.4` | Inexact projection bound (must be $< 1/2$) |
| `θ` | `k -> 1/(k+2)` | Inexact projection tolerance |

### Line Search Types

From Ibrahim, Alshahrani & Al-Homidan, *JOTA* 2026 (unified framework):

| `ls_type` | Paper | $\gamma_k$ formula | Extra params |
|-----------|-------|-------------------|--------------|
| `:constant` | LS I | $1$ | — |
| `:residual` | LS II | $\|F(z_k)\|$ | — |
| `:normalized` | LS III | $\|F(z_k)\| / (1 + \|F(z_k)\|)$ | — |
| `:blend` | LS IV | $\tau + (1-\tau)\|F(z_k)\|$ | `τ_blend` |
| `:capped` | LS V | $\min(1, \|F(z_k)\|)$ | — |
| `:clipped` | LS VI | $\text{clamp}(\|F(z_k)\|, \eta_1, \eta_2)$ | `η₁_ls`, `η₂_ls` |
| `:adaptive` | LS VII | as VI + stabilized initial step | `η₁_ls`, `η₂_ls`, `Δ_adaptive` |
| `:bounded` | — | $\min(\psi_1, \psi_2\|F(z_k)\|)$ | `ψ₁`, `ψ₂` (legacy) |

**LS VII (`:adaptive`)** is based on the stabilized Barzilai-Borwein method (Burdakov, Dai & Huang, 2019). During warmup (first 3 iterations), it tracks $\Delta = \min(\alpha_k, \Delta)$, then uses $\alpha^* = \Delta / \|d_k\|$ to bound the initial step size for subsequent iterations.

**History-smoothed line search** (`β_smooth < 1`): An orthogonal enhancement applicable to any `ls_type`. Computes $\gamma_k = \beta \cdot g(\|F(z_k)\|) + (1-\beta) \cdot \bar{\gamma}_{k-1}$, where $g(\cdot)$ is the base $\gamma$ function and $\bar{\gamma}$ is an exponential moving average. When $g \in [\eta_1, \eta_2]$, smoothing preserves the bounds by convexity, so the same convergence theory applies.

## Key Components

### `conditionalGradient.jl` (from reference)
- `P(C, u, v, γ, it)`: Feasible inexact projection
- `Iterationcounter`: Track Frank-Wolfe iterations
- `LSTracker`: Records per-iteration LS backtracking counts, step sizes, and **consecutive failure count**
  - `record(t, bt, step, success)`: log one LS outcome; resets `consec_fails` on success, increments on failure
  - `ls_failed(t)`: returns `true` when `consec_fails ≥ LS_FAIL_LIMIT` (default 3)
  - All 4 algorithms (MISTTDFPM, IHZIPM, STTDFPM, ISTTDFPM) stop iteration on `ls_failed`
- Uses LazySets.jl for set operations

### `direction.jl`
- `inertial_step(x, w_prev, τ_k, λ)`: Compute $w_k = (1-\lambda_k) x + \lambda_k w_{prev}$
- `compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params, p_prev)`: Spectral three-term direction $d_k$
- `DirectionParams(α_min, α_max, κ, ξ̄, p_choice)`: Parameter struct

### `linesearch.jl`
- `compute_gamma(ls_type, Fz_norm, ψ₁, ψ₂, η₁_ls, η₂_ls, τ_blend)`: Compute $\gamma_k$ for all 7 variants
- `armijo_linesearch(F, w, d, η, ρ, σ, ψ₁, ψ₂; ls_type, ...)`: Find step size $\alpha_k$; returns `(α, z, F_z, i, success)`
- `AdaptiveLSState`: Mutable state for LS VII (stabilized initial step)
- `compute_projection_step(w, z, F_z)`: Compute $\zeta_k$

### `exact_projection.jl`
- `exact_project(C::Ball2, v)`: Analytical projection onto ball
- `exact_project(C::Hyperrectangle, v)`: Component-wise clamping
- `exact_project(C, v, it)`: FW fallback with γ≈0 (for generic sets)

### `IHZIPM.jl` (reference algorithm)
- Improved HZ two-term CG direction + clipping Armijo line search
- Uses **inexact** projection via `P()` (same as MISTTDFPM)
- Paper defaults: ς=0.7, δ=0.2, σ=0.02, μ=0.8, ρ_proj=1.9

### `ISTTDFPM.jl` (reference algorithms — STTDFPM + ISTTDFPM)
- STTDFPM: spectral three-term direction, no inertia
- ISTTDFPM: same + inertial step uₖ = xₖ + tₖ(xₖ - xₖ₋₁)
- Both support `proj_type=:exact` (default) or `proj_type=:inexact`
  - `:exact` — analytical projection (`exact_project`) for Ball2, Hyperrectangle, TriangleSet
  - `:inexact` — Frank-Wolfe feasible inexact projection via `P()`
  - When inexact: `θ̄=0.4`, `θ=k->1/(k+2)` control tolerance sequence
- Paper defaults: β_ls=0.5, σ=0.01, γ_proj=1.8, r=0.1, ψ=0.2, t̄=0.11

### `problems.jl`
- `TriangleSet{T} <: LazySet{T}`: Simplex-like set {x ≥ lower, ∑x ≤ β} with O(n) support, O(n log n) projection
  - `simplex_project(v, C::TriangleSet)`: Michelot's algorithm for exact projection
  - `exact_project(C::TriangleSet, v)`: Dispatch for STTDFPM/ISTTDFPM
- `BallBoxSet{T} <: LazySet{T}`: Ball2 ∩ Hyperrectangle — **no closed-form projection**
  - σ via Lagrange multiplier bisection: O(n × 80) per call
  - Used to demonstrate advantage of FW-based inexact projection
- `BoxLinearSet{T} <: LazySet{T}`: Box + m random halfspaces — **no closed-form projection**
  - σ via Lagrangian dual subgradient: O(n × m × 300) per call
  - Polytope constraint for general convex optimization problems
- Nonlinear functions: `ExponentialI`, `SmoothSine`, `NonsmoothSine`, `PolynomialI`, `Logarithmic`, `ARWHEADGrad`, etc.
- Constraint factories: `unit_ball(n)`, `box_nonnegative(n)`, `triangle_set(n)`, `ball_box_constraint(n)`, `box_linear_constraint(n, m)`, etc.
- Problem constructors: `exponential_ball(n)`, `smooth_sine_box(n)`, `exponential_ballbox(n)`, `exponential_boxlinear(n)`, etc.
- `all_problems(n)`: Returns all 16 standard test problems with dimension n
- `ball_problems(n)`: Returns only ball-constrained problems (faster)
- `general_constraint_problems(n)`: Returns 10 problems with BallBox and BoxLinear constraints (no closed-form projection)
- **Traffic Assignment (Lo & Chen 2000):**
  - `TrafficAssignment_Additive(ν)` / `TrafficAssignment_NonAdditive(ν)`: NCP reformulation F(ν) = ν + G(ν) - g(ν) for UE traffic problem
  - `traffic_additive()`, `traffic_nonadditive()`: Problem constructors (ν ∈ R⁶₊, fixed dimension)
  - `traffic_problems()`: Returns both variants
  - Network: 5 nodes, 5 links, 2 OD pairs, 4 paths; BPR cost function
  - Known solutions from Lo & Chen (2000) for verification
- **Starting points infrastructure:**
  - `starting_points(n; k=5, seed=42)`: Generate k diverse starting points (3 deterministic + random, Xoshiro-seeded)
  - `expand_starting_points(problems; k=5, seed=42)`: Expand problem list by starting points → `Problem("name/sp1_const", ...)`
  - `with_x0(prob, x0, label)`: Create problem variant with different x0
  - `project_feasible(C, v)` / `ensure_feasible(C, v)`: Type-dispatched projection (Ball2, Hyperrectangle, TriangleSet exact; FW fallback)
  - Default 5 starting points: `sp1_const` (0.5,…), `sp2_harmonic` (1/i), `sp3_linear` (i/n), `sp4_rand`, `sp5_rand`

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

From the `jcode/` folder, run in order:
```bash
# Stage 0: Verification
julia --project=. scripts/01_smoke_test.jl            # Quick check all algorithms
julia --project=. scripts/02_test_projection.jl       # Test inexact projection
julia --project=. scripts/03_validate_algorithm.jl    # Comprehensive validation

# Stage 1: Exploration
julia --project=. scripts/10_sensitivity_analysis.jl  # Parameter sensitivity

# Stage 2: Tuning
julia --project=. scripts/20_parameter_search.jl      # Two-phase LHS parameter search

# Stage 3: Internal comparison
julia --project=. scripts/30_performance_profiles.jl  # MISTTDFPM config profiles
julia --project=. scripts/35_preset_profiles.jl       # Preset comparison profiles

# Stage 4: Final comparison
julia --project=. scripts/40_comparison_profiles.jl   # Our algorithm vs references

# Stage 5: Paper experiments
julia --project=. scripts/50_experiment1.jl           # Experiment 1: large-scale comparison
julia --project=. scripts/55_experiment2_general.jl   # Experiment 2: general constraints
```

## Connection to Paper

- Algorithm: `paper/main.tex` Algorithm 1 (line 588)
- Convergence: Theorem 3.1
- Key lemmas: Lemma 3.1 (sufficient descent + trust region)
- Implementation verified line-by-line against paper (2026-02-16); see `notes/plan_to_improve_performance.md` Step 1
