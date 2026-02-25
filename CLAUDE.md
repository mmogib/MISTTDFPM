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
│   ├── 01_smoke_test.jl            # Quick verification of all algorithms
│   ├── 10_sensitivity_analysis.jl  # OAT parameter sensitivity sweeps (numeric + categorical)
│   ├── 15_cs_sensitivity.jl        # OAT sensitivity on compressed sensing problems
│   ├── 20_parameter_search.jl      # Two-phase LHS parameter search (all variants)
│   ├── 25_cs_parameter_search.jl   # LHS parameter search for compressed sensing
│   ├── 50_experiment1.jl           # Experiment 1: large-scale comparison (paper)
│   ├── 55_experiment2_general.jl   # Experiment 2: general constraints (BallBox, BoxLinear)
│   ├── 60_traffic_application.jl   # Traffic assignment application (paper)
│   └── 65_compressed_sensing.jl    # Compressed sensing & image restoration (paper)
└── oldcode/            # Retired scripts and reference code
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
x, k, converged = solve(solver; maxiter=1000, verbose=true,
    rel_change_tol=1e-10)  # optional: stop on relative objective change

# All implement the Julia iterator protocol
for (i, x) in enumerate(Iterators.take(solver, 100))
    println("k=$(i-1), ‖F(x)‖=$(norm(F(x)))")
end
```

### Presets

| Preset | Parameters | Description |
|--------|-----------|-------------|
| `:default` | (none) | Best tuned parameters (LHS_Mid_F_w_26, universal winner) |
| `:no_inertia` | `λ=0.0` | Default with inertia disabled |
| `:paper` | `ls_type=:capped, p_choice=:y, η=1.0, ρ=0.5, κ=1.0, λ=0.9, ξ̄=0.5, α_min=1.0, β_smooth=1.0, ...` | Original conservative paper defaults |
| `:tuned` | (none) | Alias for `:default` |
| `:v2` | `p_choice=:y, η=0.557, ρ=0.486, ...` | Previous defaults (before scale-aware search) |
| `:scale_small` | `p_choice=:F_w, η=1.413, κ=0.373, ...` | Best for n ∈ {1k, 5k, 10k} |
| `:scale_large` | `p_choice=:F_w, η=1.648, ρ=0.794, κ=9.866, ...` | Best for n ∈ {75k, 100k, 120k} |
| `:cs` | `p_choice=:F_w_prev, η=0.5, κ=0.5, α_min=0.5` | CS / image restoration — clipped LS (fast CPU) |
| `:cs_constant` | `p_choice=:F_w_prev, η=0.5, κ=0.5, α_min=0.5, ls_type=:constant` | CS / image restoration — constant LS (fewest iters) |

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
| `η` | `1.418932` | Initial line search step |
| `ρ` | `0.459911` | Line search contraction $\in (0,1)$ |
| `σ` | `0.1` | Armijo parameter |
| `ψ₁`, `ψ₂` | `1.0` | Line search bounds (`:bounded` mode, legacy) |
| `ls_type` | `:clipped` | Line search variant (see table below) |
| `η₁_ls` | `0.085409` | Clipping lower bound (`:clipped`/`:adaptive`) |
| `η₂_ls` | `0.881482` | Clipping upper bound (`:clipped`/`:adaptive`) |
| `τ_blend` | `0.5` | Blending parameter $\tau \in (0,1]$ (`:blend` mode) |
| `Δ_adaptive` | `1.0` | Initial stabilization bound (`:adaptive` mode) |
| `β_smooth` | `0.712332` | EMA smoothing factor for $\gamma_k$; 1.0 = off, $<1$ = smoothed |
| `λ` | `0.200025` | Inertial parameter bound |
| `τ` | `k -> 1/(k+1)^2` | Inertial sequence (must satisfy $\sum \tau_k < \infty$) |
| `α_min`, `α_max` | `0.740454`, `10.0` | Spectral parameter bounds (require $\alpha_{min} > (1+\bar{\xi})^2/4$) |
| `κ` | `6.967435` | Parameter for $\mu_k$ |
| `ξ̄` | `0.392972` | Adaptive parameter bound $\in (0,1)$ |
| `p_choice` | `:F_w` | Direction $p_k$ choice: `:F_w`, `:F_w_prev`, `:d_prev`, or `:y` |
| `γ_proj` | `1.781509` | Projection step scaling; must satisfy $\gamma < 2/(2\bar{\vartheta}+1)$ |
| `θ̄` | `0.04` | Inexact projection bound; must satisfy $0 < \bar{\vartheta} < 1/2$ and $\gamma < 2/(2\bar{\vartheta}+1)$ |
| `θ` | `k -> 0.036` | Inexact projection tolerance; must have $\vartheta_k < \bar{\vartheta}$ for all $k$ |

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
- `all_problems(n)`: Returns all 16 test problems with dimension n (includes ModifiedTridiagonal-Triangle)
- `safe_all_problems(n)`: Returns 15 problems used in experiments (excludes ModifiedTridiagonal-Triangle due to infeasible default x0)
- `ball_problems(n)`: Returns only ball-constrained problems (faster)
- `general_constraint_problems(n)`: Returns 10 problems with BallBox and BoxLinear constraints (no closed-form projection)
- **Traffic Assignment (Lo & Chen 2000):**
  - `TrafficAssignment_Additive(ν)` / `TrafficAssignment_NonAdditive(ν)`: NCP reformulation F(ν) = ν + G(ν) - g(ν) for UE traffic problem
  - `traffic_additive()`, `traffic_nonadditive()`: Problem constructors (ν ∈ R⁶₊, fixed dimension)
  - `traffic_problems()`: Returns both variants
  - Network: 5 nodes, 5 links, 2 OD pairs, 4 paths; BPR cost function
  - Known solutions from Lo & Chen (2000) for verification
- **Grid Traffic Network (parameterized):**
  - `grid_traffic_problem(; m=20, W=50, K=10, seed=42)`: Scalable traffic equilibrium on m×m grid
  - Same NCP/BPR/Fischer-Burmeister math as Lo & Chen, on configurable network
  - Dimension n = W·K + W; links = 2m(m-1); monotone paths via shuffled move sequences
  - Sparse incidence matrix δ (COO → CSC via SparseArrays)
- **Compressed Sensing & Image Restoration (Figueiredo et al. 2007):**
  - GPSR variable splitting: x = u - v, F(z) = min{z, Hz+c} = 0 (min-function NCP)
  - F is proven monotone and Lipschitz (satisfies convergence assumptions)
  - `sparse_signal_problem(; m, n, k_sparse, seed)`: Recover k-sparse signal from m measurements; dim = 2n
  - `sparse_signal_problems()`: Standard R20 sizes (256,1024,32) to (1024,4096,128)
  - `image_restoration_problem(x_true; blur_sigma, bsnr, τ_factor, seed)`: Deblur image; dim = 2k²
  - `image_restoration_problem(; imgsize, ...)`: Convenience method with synthetic test image
  - Helpers: `_gaussian_kernel(σ)`, `_apply_blur(x, k, kernel, krad)` (periodic BC), `_synthetic_test_image(k)`
  - Standard params: Gaussian blur σ=3, 9×9 kernel, BSNR = 40/30/20 dB
- **Scrambled Hadamard Compressed Sensing (Ailon & Chazelle 2006, Xiao et al. 2011):**
  - Measurements: b = R·H·D·x* + η (scrambled Hadamard in spatial domain)
  - Sparsity: c = Wx* (wavelet coefficients), NCP formulated in wavelet domain
  - Effective A = R·H·D·W^T; A^T A has eigenvalues in {0,1} → well-conditioned H matrix
  - O(n log n) per F-evaluation via fast WHT + DWT/IDWT
  - `dwt_cs_problem(x_true; ratio, noise_sigma, τ_factor, wt, L, seed)`: Image CS; dim = 2k²
  - `dwt_cs_problem(; imgsize, ratio, ..., pattern)`: Convenience method with synthetic image
  - `dwt_cs_problems()`: 4 standard test images (cameraman, mandrill, peppers, house) at 128×128, ratio=0.5
  - Helpers: `_dwt_forward`, `_dwt_inverse`, `_fwht!`, `_fwht`
  - Image sizes must be powers of 2 (Wavelets.jl + WHT requirement)
- **Starting points infrastructure:**
  - `starting_points(n; k=5, seed=42)`: Generate k diverse starting points (3 deterministic + random, Xoshiro-seeded)
  - `expand_starting_points(problems; k=5, seed=42)`: Expand problem list by starting points → `Problem("name/sp1_const", ...)`
  - `with_x0(prob, x0, label)`: Create problem variant with different x0
  - `project_feasible(C, v)` / `ensure_feasible(C, v)`: Type-dispatched projection (Ball2, Hyperrectangle, TriangleSet exact; FW fallback)
  - Default 5 starting points: `sp1_const` (0.5,…), `sp2_harmonic` (1/i), `sp3_linear` (i/n), `sp4_rand`, `sp5_rand`

### `benchmark.jl`
- `SolverConfig(name, kwargs, constructor)`: Multi-solver support (defaults to MISTTDFPM)
- `run_single(config, prob; maxiter, stag_window, stag_tol, div_factor, timeout, rel_change_tol)`: Run a single solver
- `run_benchmark(configs, problems_by_dim; maxiter, show_progress, timeout, rel_change_tol)`: Run all configs × problems
- `build_profile_matrices`: Pivot results into Dolan-Moré matrices

### `solve()` Common Kwargs (all 4 solvers)

| Kwarg | Default | Description |
|-------|---------|-------------|
| `maxiter` | `1000` | Maximum iterations |
| `verbose` | `false` | Print iteration log |
| `stag_window` | `0` | Stagnation detection window (0 = off) |
| `stag_tol` | `0.99` | Stagnation ratio threshold |
| `div_factor` | `0.0` | Divergence factor (0 = off) |
| `timeout` | `0.0` | Wall-clock timeout in seconds (0 = off) |
| `rel_change_tol` | `0.0` | Stop when |obj_k - obj_{k-1}|/|obj_{k-1}| < tol (0 = off) |

## Dependencies

Core dependencies in `src/deps.jl`:
```julia
using LinearAlgebra, SparseArrays, Printf, Random, Statistics, Dates
using LazySets
import LazySets: an_element, HalfSpace, Hyperplane, σ, LazySet, HPolyhedron, Hyperrectangle, project, Ball2
using DataFrames, CSV
using ProgressMeter
using Images, TestImages
using Wavelets
```

Script-only (added via `using` in each script):
- `Plots` — sensitivity_analysis.jl, performance_profiles.jl, parameter_search.jl
- `BenchmarkProfiles` — performance_profiles.jl

## Running Scripts

From the `jcode/` folder:
```bash
# Verification
julia --project=. scripts/01_smoke_test.jl            # Quick check all algorithms

# Analysis & tuning (all support modular ARGS dispatch — no args = run all)
julia --project=. scripts/10_sensitivity_analysis.jl           # All sensitivity analysis
julia --project=. scripts/10_sensitivity_analysis.jl oat       # OAT sweeps only
julia --project=. scripts/10_sensitivity_analysis.jl joint     # Joint γ-θ̄ grid only
julia --project=. scripts/10_sensitivity_analysis.jl summary plots

julia --project=. scripts/20_parameter_search.jl               # Full 3-phase search
julia --project=. scripts/20_parameter_search.jl small         # Phase 1 Small tier only
julia --project=. scripts/20_parameter_search.jl mid large     # Phase 1 Mid + Large tiers
julia --project=. scripts/20_parameter_search.jl phase2        # Phase 2 cross-comparison (needs Phase 1)
julia --project=. scripts/20_parameter_search.jl report        # Phase 3 report (needs Phase 1+2)

julia --project=. scripts/25_cs_parameter_search.jl            # Full CS parameter search + report
julia --project=. scripts/25_cs_parameter_search.jl search     # Run LHS search only
julia --project=. scripts/25_cs_parameter_search.jl report     # Report from saved CSV (needs search)

# Paper experiments (all support modular ARGS dispatch — no args = run all)
julia --project=. scripts/50_experiment1.jl              # Experiment 1: large-scale comparison
julia --project=. scripts/50_experiment1.jl small        # dims [1k, 5k, 10k] only
julia --project=. scripts/50_experiment1.jl small mid    # dims [1k–50k]
julia --project=. scripts/50_experiment1.jl large        # dims [80k, 100k, 120k] only
julia --project=. scripts/50_experiment1.jl latex summary # post-process from CSV (no solving)

julia --project=. scripts/55_experiment2_general.jl          # Experiment 2: general constraints
julia --project=. scripts/55_experiment2_general.jl small    # dims [100, 500]
julia --project=. scripts/55_experiment2_general.jl large    # dims [1000, 5000]
julia --project=. scripts/55_experiment2_general.jl latex summary

julia --project=. scripts/60_traffic_application.jl   # Traffic assignment application

julia --project=. scripts/65_compressed_sensing.jl           # Compressed sensing (DWT image recovery)
julia --project=. scripts/65_compressed_sensing.jl partA     # DWT scaling (cameraman 64²/128²/256²)
julia --project=. scripts/65_compressed_sensing.jl partB     # DWT generality (4 images, ratio=0.3 & 0.5)
julia --project=. scripts/65_compressed_sensing.jl partC     # visual comparison (PNGs)
julia --project=. scripts/65_compressed_sensing.jl benchmark # all computation (A+B+C)
julia --project=. scripts/65_compressed_sensing.jl fresh partA  # delete checkpoints, re-run partA
julia --project=. scripts/65_compressed_sensing.jl latex summary
```

### Script ARGS reference

| Script | Valid parts | Tiers/Phases |
|--------|------------|--------------|
| `10_sensitivity_analysis.jl` | `all`, `oat`, `joint`, `benchmark`, `plots`, `summary` | oat=Part 1+2, joint=Part 3 |
| `20_parameter_search.jl` | `all`, `small`, `mid`, `large`, `phase1`, `phase2`, `report` | Phase 1 tiers: Small/Mid/Large |
| `25_cs_parameter_search.jl` | `all`, `search`, `report` | 50 LHS × 8 categorical = 400 candidates × 4 DWT image problems |
| `50_experiment1.jl` | `all`, `small`, `mid`, `large`, `benchmark`, `profiles`, `plots`, `latex`, `summary` | small=[1k,5k,10k], mid=[20k,30k,50k], large=[80k,100k,120k] |
| `55_experiment2_general.jl` | `all`, `small`, `large`, `benchmark`, `profiles`, `plots`, `latex`, `summary` | small=[100,500], large=[1000,5000] |
| `65_compressed_sensing.jl` | `all`, `partA`, `partB`, `partC`, `benchmark`, `latex`, `summary`, `fresh` | partA=scaling, partB=generality, partC=visual; `fresh` deletes checkpoints |

Benchmark parts merge into CSV by dimension; re-running a tier replaces its rows only. Post-processing parts (`latex`, `summary`, `profiles`, `plots`) load from saved CSVs.

## Results & Analysis

| Experiment | Output directory | Analysis notes |
|-----------|-----------------|----------------|
| Experiment 1 (v5, paper) | `results/experiment1/` | `notes/done/experiment1_v5_analysis_20260219.md` |
| Compressed sensing (paper) | `results/compressed_sensing/` | Written into paper Section 6 |
| Parameter search (scale-aware) | `results/search_scale/` | `notes/done/param_search_scale_findings_20260218.md` |
| CS parameter search | `results/cs_search/` | `notes/done/cs_param_search_findings.md` |
| Performance tuning history | — | `notes/done/plan_to_improve_performance.md` (Steps 1–7, γ_proj discovery) |
| Earlier experiment versions | `results/experiment1/` (overwritten) | `notes/done/experiment1_v*_analysis_*.md` |

Code defaults come from LHS parameter search winner `LHS_Mid_F_w_26`. Previous defaults preserved as `preset=:v2`. All scripts use modular ARGS dispatch.

## Connection to Paper

- Algorithm: `paper/main.tex` Algorithm 1 (line 588)
- Convergence: Theorem 3.1
- Key lemmas: Lemma 3.1 (sufficient descent + trust region)
- Implementation verified line-by-line against paper (2026-02-16); see `notes/plan_to_improve_performance.md` Step 1
