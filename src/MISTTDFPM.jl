# MISTTDFPM.jl
# Modified Inertial Spectral Three-Term Derivative-Free Projection Method
#
# Algorithm 1 from the paper:
# "A modified inertial spectral three-term derivative-free method
#  with inexact projection for nonlinear equations with convex constraints"
#
# NOTE: Load via includes.jl, not directly

"""
    MISTTDFPM

Modified Inertial Spectral Three-Term Derivative-Free Projection Method.

Solves: Find x ∈ C such that F(x) = 0

where C ⊂ ℝⁿ is a closed convex set and F: ℝⁿ → ℝⁿ is continuous.

# Fields
- `F`: Nonlinear mapping F: ℝⁿ → ℝⁿ
- `C`: Constraint set (LazySets compatible)
- `x0`: Initial point (must be in C)
- `ε`: Stopping tolerance for ‖F(x)‖
- `η`, `ρ`, `σ`: Line search parameters
- `ψ₁`, `ψ₂`: Line search bounds
- `λ`: Upper bound on inertial parameter
- `τ`: Function τ(k) returning τ_k, must satisfy Στ_k < ∞
- `α_min`, `α_max`: Spectral parameter bounds
- `κ`: Parameter for μ_k computation
- `t̄`: Bound on t_k ∈ [0, t̄)
- `t`: Function t(k) returning t_k ∈ [0, t̄)
- `θ̄`: Bound on inexact projection tolerance, must have θ̄ < 1/2
- `θ`: Function θ(k) returning θ_k ∈ [0, θ̄)
- `it`: Iteration counter for Frank-Wolfe projections
- `f_evals`: Counter for F-evaluation calls
"""
struct MISTTDFPM{TF,TC,TX}
    # Problem definition
    F::TF                   # Mapping F: ℝⁿ → ℝⁿ
    C::TC                   # Constraint set
    x0::TX                  # Initial point

    # Stopping criterion
    ε::Float64              # Tolerance: stop when ‖F(x)‖ < ε

    # Line search parameters (Step 4)
    η::Float64              # Initial step size
    ρ::Float64              # Contraction factor ∈ (0,1)
    σ::Float64              # Armijo parameter
    ψ₁::Float64             # Line search bound
    ψ₂::Float64             # Line search bound

    # Inertial parameters (Step 2)
    λ::Float64              # Upper bound on λ_k
    τ::Function             # τ(k) → τ_k

    # Direction parameters (Step 3)
    α_min::Float64          # Spectral parameter lower bound
    α_max::Float64          # Spectral parameter upper bound
    κ::Float64              # Parameter for μ_k
    t̄::Float64              # Bound on t_k
    t::Function              # t(k) → t_k ∈ [0, t̄)

    # Inexact projection parameters (Step 5)
    θ̄::Float64              # Bound: θ_k ∈ [0, θ̄) with θ̄ < 1/2
    θ::Function             # θ(k) → θ_k

    # Iteration counters
    it::Iterationcounter        # FW projection iterations
    f_evals::Iterationcounter   # F-evaluation counter
end

"""
Parameter presets for MISTTDFPM.

Each preset is a NamedTuple of keyword arguments that override the defaults.
User-supplied kwargs always take precedence over the preset.

Available presets:
- `:default`          — original paper parameters (no overrides)
- `:tuned_no_inertia` — best LHS parameters with inertia disabled (η=2.18, ρ=0.63, κ=4.73, λ=0.0, t̄=0.21)
- `:tuned_lhs42`      — best LHS parameters with inertia (η=2.18, ρ=0.63, κ=4.73, λ=0.59, t̄=0.21)
- `:low_inertia`      — paper defaults with reduced inertia (λ=0.3)
"""
const MISTTDFPM_PRESETS = Dict{Symbol,NamedTuple}(
    :default          => (;),
    :tuned_no_inertia => (; η=2.18, ρ=0.63, κ=4.73, λ=0.0, t̄=0.21),
    :tuned_lhs42      => (; η=2.18, ρ=0.63, κ=4.73, λ=0.59, t̄=0.21),
    :low_inertia      => (; λ=0.3),
)

"""
    MISTTDFPM(F, C; preset=:default, kwargs...)

Construct MISTTDFPM solver.

# Arguments
- `F`: Nonlinear mapping
- `C`: Constraint set (LazySets compatible)

# Keyword Arguments
- `preset = :default`: Parameter preset (`:default`, `:tuned_no_inertia`, `:tuned_lhs42`, `:low_inertia`).
  See `MISTTDFPM_PRESETS` for available presets. User kwargs override the preset.
- `x0 = nothing`: Initial point (if nothing, uses an_element(C))
- `ε = 1e-6`: Stopping tolerance
- `η = 1.0`: Initial line search step
- `ρ = 0.5`: Line search contraction
- `σ = 0.1`: Armijo parameter
- `ψ₁ = 1.0`, `ψ₂ = 1.0`: Line search bounds
- `λ = 0.9`: Inertial parameter bound
- `τ = k -> 1/(k+1)^2`: Inertial sequence (ensures Στ_k < ∞)
- `α_min = 0.1`, `α_max = 10.0`: Spectral bounds
- `κ = 1.0`: μ_k parameter
- `t̄ = 0.5`: t_k bound
- `t = nothing`: Function t(k) → t_k ∈ [0, t̄). Defaults to k -> 0.5 * t̄
- `θ̄ = 0.4`: Inexact projection bound (< 1/2)
- `θ = k -> 1/(k+2)`: Inexact projection tolerance

# Examples
```julia
# Default parameters
solver = MISTTDFPM(F, C)

# Tuned parameters (no inertia)
solver = MISTTDFPM(F, C; preset=:tuned_no_inertia)

# Tuned parameters (with inertia)
solver = MISTTDFPM(F, C; preset=:tuned_lhs42)

# Tuned preset but override λ
solver = MISTTDFPM(F, C; preset=:tuned_lhs42, λ=0.5)
```
"""
function MISTTDFPM(F, C; preset=:default, kwargs...)
    @assert haskey(MISTTDFPM_PRESETS, preset) "Unknown preset :$preset. Available: $(keys(MISTTDFPM_PRESETS))"

    # Merge: defaults ← preset ← user kwargs (rightmost wins)
    merged = merge(MISTTDFPM_PRESETS[preset], NamedTuple(kwargs))

    _MISTTDFPM_inner(F, C; merged...)
end

# Inner constructor with explicit defaults — called after preset merging
function _MISTTDFPM_inner(F, C;
    x0=nothing,
    ε=1e-6,
    η=1.0,
    ρ=0.5,
    σ=0.1,
    ψ₁=1.0,
    ψ₂=1.0,
    λ=0.9,
    τ=k -> 1 / (k + 1)^2,
    α_min=0.1,
    α_max=10.0,
    κ=1.0,
    t̄=0.5,
    t=nothing,
    θ̄=0.4,
    θ=k -> 1 / (k + 2)
)
    @assert 0 < θ̄ < 0.5 "θ̄ must be in (0, 1/2)"
    @assert 0 < ρ < 1 "ρ must be in (0, 1)"
    @assert 0 < t̄ < 1 "t̄ must be in (0, 1)"

    # Default t(k) = 0.5 * t̄ (constant)
    t_actual = t === nothing ? (k -> 0.5 * t̄) : t

    # Use provided x0 or get default from constraint set
    x0_actual = x0 === nothing ? an_element(C) : x0
    @assert x0_actual ∈ C "Initial point x0 must be in C"

    # Wrap F in a counting closure so every call is tracked automatically
    f_counter = Iterationcounter()
    F_counted = x -> (increment(f_counter); F(x))

    MISTTDFPM(F_counted, C, x0_actual, ε, η, ρ, σ, ψ₁, ψ₂, λ, τ, α_min, α_max, κ, t̄, t_actual, θ̄, θ, Iterationcounter(), f_counter)
end

"""
    MSTTDFPM(F, C; kwargs...)

Modified Spectral Three-Term Derivative-Free Projection Method (without inertia).

Equivalent to `MISTTDFPM(F, C; λ=0.0, kwargs...)`. The inertial extrapolation
step is disabled: w_k = x_k for all k.

All other parameters (direction, line search, projection) are identical to MISTTDFPM.
See [`MISTTDFPM`](@ref) for full keyword argument documentation.
"""
MSTTDFPM(F, C; kwargs...) = MISTTDFPM(F, C; λ=0.0, kwargs...)

# Helper struct for direction parameters
struct DirectionParams
    α_min::Float64
    α_max::Float64
    κ::Float64
    t̄::Float64
    t::Function
end

DirectionParams(m::MISTTDFPM) = DirectionParams(m.α_min, m.α_max, m.κ, m.t̄, m.t)

# =============================================================================
# Julia Iterator Interface
# =============================================================================

# State: (x_prev, x, w_prev, d_prev, F_w_prev, k)
# where k is the iteration counter (0-indexed)

"""
First iteration (k=0): Return initial point x₀.
The actual computation starts on the next iteration.
"""
function Base.iterate(m::MISTTDFPM)
    reset(m.it)
    reset(m.f_evals)

    # Initialize x₋₁ = x₀ ∈ C
    x = copy(m.x0)
    x_prev = copy(x)

    # Step 2: w₀ = x₀ (no inertia on first iteration)
    w = copy(x)
    F_w = m.F(w)

    # Return x₀ first; stopping criterion checked on next iteration
    # State: (x_prev, x_current, w, d_prev, F_w_prev, k, first_iteration_flag)
    # d_prev and F_w_prev are placeholders for first iteration
    state = (x_prev, x, w, zeros(length(x)), F_w, 0, true)
    return x, state
end

"""
Subsequent iterations (k ≥ 0).
"""
function Base.iterate(m::MISTTDFPM, state)
    x_prev, x, w_prev, d_prev, F_w_prev, k, is_first = state

    F_x = m.F(x)

    # Step 1: Stopping criterion
    if norm(F_x) < m.ε
        return nothing
    end

    if is_first
        # First actual computation (k=0): no inertia, d₀ = -F(w₀)
        w = copy(x)
        F_w = F_x

        # Step 3: d₀ = -F(w₀)
        d, θ_k = compute_direction(w, w, zeros(length(x)), F_w, F_w, 0, DirectionParams(m))
    else
        # Step 2: Inertial extrapolation (k ≥ 1)
        τ_k = m.τ(k)
        w, λ_k = inertial_step(x_prev, x, τ_k, m.λ)
        F_w = m.F(w)

        # Check if w is a solution
        if norm(F_w) < m.ε && w ∈ m.C
            return nothing
        end

        # Step 3: Compute direction
        d, θ_k = compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, DirectionParams(m))
    end

    # Check if direction is zero
    if norm(d) < 1e-14
        return nothing
    end

    # Step 4: Line search
    α_k, z_k, F_z, _ = armijo_linesearch(m.F, w, d, m.η, m.ρ, m.σ, m.ψ₁, m.ψ₂)

    # Step 5: Inexact projection
    ζ_k = compute_projection_step(w, z_k, F_z)
    v = w - ζ_k * F_z
    θ_k_proj = m.θ(k)

    # x_{k+1} = P_C[w_k - ζ_k F(z_k), x_k, θ_k]
    x_next = P(m.C, x, v, θ_k_proj, m.it)

    # Return: current iterate and state for next iteration
    state_next = (x, x_next, w, d, F_w, k + 1, false)
    return x_next, state_next
end

# Iterator traits
Base.IteratorSize(::Type{<:MISTTDFPM}) = Base.SizeUnknown()
Base.eltype(::Type{<:MISTTDFPM}) = Vector{Float64}

# =============================================================================
# Convenience functions
# =============================================================================

"""
    solve(m::MISTTDFPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99)

Run MISTTDFPM until convergence or maximum iterations.

Returns: (x, k, converged) - solution, iteration count, convergence flag

Note: k=0 means initial point x₀ was returned (possibly already a solution).
      k=1 means one iteration was performed, etc.

# Early termination (disabled by default)
If `stag_window > 0`, the solver terminates early when the residual has not
decreased by a factor of `stag_tol` over the last `stag_window` iterations.

If `div_factor > 0`, the solver terminates early when the residual exceeds
`div_factor` times the initial residual (divergence detection).
"""
function solve(m::MISTTDFPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0)
    x = nothing
    k = -1  # Will be 0 after first iterate (x₀)
    residual_history = stag_window > 0 ? Float64[] : nothing
    initial_res = NaN

    for (i, xi) in enumerate(Iterators.take(m, maxiter))
        x = xi
        k = i - 1  # k=0 for x₀, k=1 for x₁, etc.

        res = (stag_window > 0 || div_factor > 0 || verbose) ? norm(m.F(x)) : NaN

        if verbose && (k % 100 == 0 || k <= 10)
            println("Iteration $k: ‖F(x)‖ = $res")
        end

        # Track initial residual
        if k == 0 && !isnan(res)
            initial_res = res
        end

        # Divergence check
        if div_factor > 0 && !isnan(res) && !isnan(initial_res) && initial_res > 0
            if res > div_factor * initial_res
                verbose && println("Diverged at iteration $k: ‖F(x)‖ = $res > $(div_factor) × $initial_res")
                break
            end
        end

        # Stagnation check
        if stag_window > 0
            push!(residual_history, res)
            if length(residual_history) > stag_window
                old_res = residual_history[end - stag_window]
                if old_res > 0 && res / old_res > stag_tol
                    verbose && println("Stagnated at iteration $k")
                    break
                end
            end
        end
    end

    converged = (x !== nothing) && (norm(m.F(x)) < m.ε)

    if verbose
        if converged
            println("Converged after $k iterations")
        else
            println("Did not converge after $k iterations")
        end
    end

    return x, k, converged
end
