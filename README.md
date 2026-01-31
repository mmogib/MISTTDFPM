# MISTTDFPM

Modified Inertial Spectral Three-Term Derivative-Free Projection Method for
solving nonlinear equations with convex constraints.

**Problem:** Find x in C such that F(x) = 0, where C is a closed convex subset
of R^n and F: R^n -> R^n is continuous and monotone.

The method combines inertial extrapolation, a spectral three-term conjugate-gradient-type
search direction (adapted from Amini-Faramarzi), Armijo-type line search, and feasible
inexact projection via the Frank-Wolfe (conditional gradient) method.

## Quick Start

```julia
# Load from jcode/ directory
include("src/includes.jl")

# Define problem
F(x) = exp.(x) .- 1.0
C = Ball2(zeros(5), 1.0)

# Our algorithm
solver = MISTTDFPM(F, C; preset=:tuned_lhs42)
x, k, converged = solve(solver; maxiter=1000)

# Reference algorithms (same interface)
solver = IHZIPM(F, C)
solver = STTDFPM(F, C)
solver = ISTTDFPM(F, C)
x, k, converged = solve(solver)

# Use built-in test problems
probs = all_problems(100)
for p in probs
    s = MISTTDFPM(p.F, p.C; x0=p.x0, preset=:tuned_no_inertia)
    x, k, conv = solve(s)
    println("$(p.name): k=$k, converged=$conv")
end
```

## Constructors

### `MISTTDFPM(F, C; preset=:default, kwargs...)`

Primary constructor. Builds a solver for F(x) = 0 on constraint set C.

- `F` -- nonlinear mapping F: R^n -> R^n
- `C` -- constraint set (any LazySets-compatible set)
- `preset` -- named parameter preset (see [Presets](#presets))
- `kwargs...` -- any parameter override (see [Parameters](#parameters))

Precedence: defaults < preset < user kwargs.

```julia
solver = MISTTDFPM(F, C)
solver = MISTTDFPM(F, C; preset=:tuned_lhs42)
solver = MISTTDFPM(F, C; preset=:tuned_lhs42, lambda=0.5)
```

### `MSTTDFPM(F, C; kwargs...)`

Non-inertial variant. Equivalent to `MISTTDFPM(F, C; lambda=0.0, kwargs...)`.
The inertial extrapolation step is disabled (w_k = x_k for all k). All other
parameters are identical to MISTTDFPM.

```julia
solver = MSTTDFPM(F, C)
solver = MSTTDFPM(F, C; preset=:tuned_no_inertia)
```

## Presets

Named parameter sets accessed via the `preset` keyword. Stored in `MISTTDFPM_PRESETS`.

| Preset | Parameters | Description |
|--------|-----------|-------------|
| `:default` | (none) | Original paper parameters |
| `:tuned_no_inertia` | `eta=2.18, rho=0.63, kappa=4.73, lambda=0.0, t_bar=0.21` | Best LHS parameters, inertia disabled |
| `:tuned_lhs42` | `eta=2.18, rho=0.63, kappa=4.73, lambda=0.59, t_bar=0.21` | Best LHS parameters, with inertia |
| `:low_inertia` | `lambda=0.3` | Paper defaults with reduced inertia |

User kwargs always override the preset:

```julia
# Start from tuned_lhs42 but change lambda
solver = MISTTDFPM(F, C; preset=:tuned_lhs42, lambda=0.5)
```

## Parameters

Full keyword arguments for `MISTTDFPM(F, C; ...)`:

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `x0` | `an_element(C)` | `Vector{Float64}` | Initial point (must be in C) |
| `epsilon` | `1e-6` | `Float64` | Stopping tolerance: stop when norm(F(x)) < epsilon |
| `eta` | `1.0` | `Float64` | Initial line search step size |
| `rho` | `0.5` | `Float64` | Line search contraction factor, in (0,1) |
| `sigma` | `0.1` | `Float64` | Armijo parameter |
| `psi_1` | `1.0` | `Float64` | Line search bound |
| `psi_2` | `1.0` | `Float64` | Line search bound |
| `lambda` | `0.9` | `Float64` | Upper bound on inertial parameter lambda_k |
| `tau` | `k -> 1/(k+1)^2` | `Function` | Inertial sequence (must satisfy sum(tau_k) < inf) |
| `alpha_min` | `0.1` | `Float64` | Spectral parameter lower bound |
| `alpha_max` | `10.0` | `Float64` | Spectral parameter upper bound |
| `kappa` | `1.0` | `Float64` | Parameter for mu_k computation |
| `t_bar` | `0.5` | `Float64` | Bound on t_k, in (0,1) |
| `t` | `k -> 0.5 * t_bar` | `Function` | t(k) -> t_k in [0, t_bar) |
| `theta_bar` | `0.4` | `Float64` | Inexact projection bound, must be < 1/2 |
| `theta` | `k -> 1/(k+2)` | `Function` | Inexact projection tolerance theta(k) -> theta_k |

Note: In the source code, Unicode names are used (`epsilon` is `\varepsilon`, `eta` is `\eta`,
`rho` is `\rho`, `sigma` is `\sigma`, `psi_1`/`psi_2` are `\psi_1`/`\psi_2`, `lambda` is `\lambda`,
`tau` is `\tau`, `alpha_min`/`alpha_max` are `\alpha\_min`/`\alpha\_max`, `kappa` is `\kappa`,
`t_bar` is `t\bar`, `theta_bar` is `\theta\bar`, `theta` is `\theta`).

Actual keyword names in Julia code:

```julia
MISTTDFPM(F, C;
    x0=nothing, ε=1e-6, η=1.0, ρ=0.5, σ=0.1, ψ₁=1.0, ψ₂=1.0,
    λ=0.9, τ=k->1/(k+1)^2, α_min=0.1, α_max=10.0,
    κ=1.0, t̄=0.5, t=nothing, θ̄=0.4, θ=k->1/(k+2)
)
```

## Solving

### `solve(m::MISTTDFPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0)`

Run the solver to convergence or until a stopping condition is met.

**Returns:** `(x, k, converged)` -- solution vector, iteration count, convergence flag.

- `k=0` means the initial point x0 was already a solution.
- `k=N` means N iterations were performed.

**Early termination (disabled by default):**

| Option | Default | Effect |
|--------|---------|--------|
| `stag_window` | `0` (off) | Terminate if residual has not decreased by `stag_tol` over the last `stag_window` iterations |
| `stag_tol` | `0.99` | Stagnation ratio threshold |
| `div_factor` | `0.0` (off) | Terminate if residual exceeds `div_factor` times the initial residual |

```julia
x, k, converged = solve(solver; maxiter=5000, verbose=true)
x, k, converged = solve(solver; maxiter=5000, stag_window=50, div_factor=1e6)
```

### Iterator Interface

MISTTDFPM implements the Julia iterator protocol. Each iteration yields x_k.

```julia
for (i, x) in enumerate(Iterators.take(solver, 100))
    k = i - 1  # k=0 for x0, k=1 for x1, ...
    println("k=$k, ||F(x)|| = $(norm(F(x)))")
end
```

## Test Problems

### `Problem` struct

```julia
struct Problem
    name::String
    F::Function
    C::LazySet
    x0::Vector{Float64}
    x_star::Union{Vector{Float64}, Nothing}
end
```

Accessors: `get_name`, `get_F`, `get_C`, `get_x0`, `get_solution`, `get_dimension`.

### Problem Constructors

Each constructor takes dimension `n` and returns a `Problem`.

| Constructor | F | Constraint | Known solution |
|------------|---|-----------|----------------|
| `exponential_ball(n)` | ExponentialI | unit ball | x* = 0 |
| `exponential_box(n)` | ExponentialI | nonneg. orthant | x* = 0 |
| `exponential_iii_box(n)` | ExponentialIII | nonneg. orthant | -- |
| `smooth_sine_box(n)` | SmoothSine | nonneg. orthant | x* = 0 |
| `nonsmooth_sine_triangle(n)` | NonsmoothSine | triangle | x* = 0 |
| `modified_nonsmooth_sine_triangle(n)` | ModifiedNonsmoothSine | triangle (lower=-1) | -- |
| `modified_nonsmooth_sine2_triangle(n)` | ModifiedNonsmoothSine2 | triangle (lower=-1) | -- |
| `polynomial_i_box(n)` | PolynomialI | nonneg. orthant | -- |
| `logarithmic_box(n)` | Logarithmic | {x >= -1} | -- |
| `nonsmooth_logarithmic_box(n)` | NonsmoothLogarithmic | nonneg. orthant | -- |
| `modified_trig_i_box(n)` | ModifiedTrigI | {x >= -3} | -- |
| `modified_tridiagonal_triangle(n)` | ModifiedTridiagonal | triangle (beta=1) | -- |
| `arwhead_ball(n)` | ARWHEADGrad | unit ball | -- |
| `engval1_ball(n)` | ENGVAL1Grad | unit ball | -- |
| `penalty1_ball(n)` | PENALTY1Grad | unit ball | -- |
| `dixon3dq_ball(n)` | DIXON3DQGrad | unit ball | -- |

### Collection Functions

```julia
all_problems(n)       # All 16 test problems at dimension n
ball_problems(n)      # 5 ball-constrained problems only (faster)
```

### Constraint Factories

```julia
unit_ball(n)                        # {x : ||x|| <= 1}
scaled_ball(n, radius)              # {x : ||x|| <= radius}
box_nonnegative(n)                  # {x : x >= 0}  (bounded approximation)
box_lower_bounded(n, lower)         # {x : x >= lower}  (bounded approximation)
triangle_set(n; lower=0.0, beta=n)  # {x : x >= lower, sum(x) <= beta}
```

## Benchmarking

### `SolverConfig`

Named parameter configuration for benchmark runs. Supports any solver via
the optional `constructor` argument (defaults to `MISTTDFPM`).

```julia
SolverConfig("default", (;))                        # MISTTDFPM with defaults
SolverConfig("tuned", (; preset=:tuned_lhs42))      # MISTTDFPM with preset
SolverConfig("IHZIPM", (;), IHZIPM)                 # IHZIPM with paper defaults
SolverConfig("STTDFPM", (;), STTDFPM)               # STTDFPM with paper defaults
```

### `run_benchmark(configs, problems_by_dim; maxiter=5000, show_progress=true)`

Run all configurations across all problems at all dimensions. Returns a DataFrame
with columns: `config`, `problem`, `dimension`, `iterations`, `converged`,
`residual`, `fw_iters`, `error`, `error_msg`.

```julia
configs = [
    SolverConfig("default", (;)),
    SolverConfig("tuned", (; eta=2.18, rho=0.63, kappa=4.73, lambda=0.0, t_bar=0.21)),
]
dims = [(100, safe_all_problems(100)), (500, safe_all_problems(500))]
df = run_benchmark(configs, dims)
```

### `safe_all_problems(n; skip_triangle_above=500)`

Like `all_problems(n)` but skips problems where x0 is not in C and filters out
HPolyhedron-based (triangle) problems above the given dimension threshold.

### Utilities

- `run_single(config, prob; maxiter, ...)` -- single (config, problem) run
- `latin_hypercube(N, ranges; seed)` -- LHS sampling for parameter search
- `shifted_geometric_mean(values; shift)` -- aggregation metric
- `save_results(df, dir, basename)` -- save DataFrame as CSV
- `validate_params(kwargs)` -- check parameter feasibility
- `setup_logging(name)` / `teardown_logging(...)` -- tee logging to file

### Scripts

| Script | Purpose |
|--------|---------|
| `scripts/smoke_test.jl` | Quick verification of all algorithms |
| `scripts/validate_algorithm.jl` | Comprehensive MISTTDFPM validation |
| `scripts/sensitivity_analysis.jl` | OAT parameter sensitivity sweeps |
| `scripts/performance_profiles.jl` | Dolan-More profiles (MISTTDFPM configs) |
| `scripts/parameter_search.jl` | LHS-based parameter search |
| `scripts/comparison_profiles.jl` | Dolan-More profiles (ours vs references) |
| `scripts/test_projection.jl` | Test Frank-Wolfe inexact projection |

Run from the `jcode/` directory:

```bash
julia --project=. scripts/smoke_test.jl
julia --project=. scripts/comparison_profiles.jl
```

## Algorithm

Algorithm 1 (MISTTDFPM) from the paper:

| Step | Operation | Source |
|------|-----------|--------|
| 0 | Initialize x_{-1} = x_0 in C | `MISTTDFPM.jl` -- `Base.iterate(m)` |
| 1 | Stop if norm(F(x_k)) < epsilon | `MISTTDFPM.jl` -- `Base.iterate(m, state)` |
| 2 | Inertial: w_k = x_k + lambda_k (x_k - x_{k-1}) | `direction.jl` -- `inertial_step()` |
| 3 | Direction: d_k (spectral three-term) | `direction.jl` -- `compute_direction()` |
| 4 | Line search: find alpha_k via Armijo condition | `linesearch.jl` -- `armijo_linesearch()` |
| 5 | Projection: x_{k+1} = P_C[w_k - zeta_k F(z_k), x_k, theta_k] | `conditionalGradient.jl` -- `P()` |

## Project Structure

```
jcode/
├── README.md                          # This file
├── CLAUDE.md                          # Development documentation
├── src/
│   ├── includes.jl                    # Entry point (load order)
│   ├── deps.jl                        # Package dependencies
│   ├── conditionalGradient.jl         # Inexact projection (Frank-Wolfe)
│   ├── direction.jl                   # Inertial step + spectral direction
│   ├── linesearch.jl                  # Armijo-type line search
│   ├── MISTTDFPM.jl                   # Our algorithm (struct, iterator, solve)
│   ├── exact_projection.jl           # Exact projection (Ball2, Hyperrectangle, fallback)
│   ├── IHZIPM.jl                      # Reference: improved HZ CG + inexact projection
│   ├── ISTTDFPM.jl                    # Reference: STTDFPM + ISTTDFPM (exact projection)
│   ├── problems.jl                    # Test problems (16 problems)
│   └── benchmark.jl                   # Multi-solver benchmarking utilities
├── scripts/
│   ├── smoke_test.jl                  # Quick verification of all algorithms
│   ├── validate_algorithm.jl          # MISTTDFPM validation
│   ├── sensitivity_analysis.jl        # Parameter sensitivity sweeps
│   ├── performance_profiles.jl        # Dolan-More profiles (MISTTDFPM configs)
│   ├── parameter_search.jl            # LHS parameter search
│   ├── comparison_profiles.jl         # Dolan-More profiles (ours vs references)
│   └── test_projection.jl             # Projection tests
├── results/                           # Output from scripts
└── oldcode/                           # Reference implementations
```

## Dependencies

Core (loaded via `src/deps.jl`):
- LazySets.jl -- convex set operations
- DataFrames.jl, CSV.jl -- results management
- ProgressMeter.jl -- progress display
- LinearAlgebra, Printf, Random, Statistics, Dates (stdlib)

Script-only:
- Plots.jl -- visualization
- BenchmarkProfiles.jl -- performance profiles
