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
- `ψ₁`, `ψ₂`: Line search bounds (`:bounded` mode, legacy)
- `ls_type`: Line search variant (see `LS_TYPES` in linesearch.jl)
- `η₁_ls`, `η₂_ls`: Clipping bounds (`:clipped`/`:adaptive`)
- `τ_blend`: Blending parameter for `:blend` mode
- `Δ_adaptive`: Initial stabilization bound for `:adaptive` mode
- `β_smooth`: EMA smoothing factor for γ_k (1.0 = no smoothing)
- `λ`: Upper bound on inertial parameter
- `τ`: Function τ(k) returning τ_k, must satisfy Στ_k < ∞
- `α_min`, `α_max`: Spectral parameter bounds
- `κ`: Parameter for μ_k computation
- `ξ̄`: Bound on ξ_k ∈ [0, ξ̄]
- `p_choice`: Symbol selecting p_k vector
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
    ψ₁::Float64             # Line search bound (bounded mode, legacy)
    ψ₂::Float64             # Line search bound (bounded mode, legacy)
    ls_type::Symbol         # Line search variant (see LS_TYPES)
    η₁_ls::Float64          # Clipping lower bound (:clipped/:adaptive)
    η₂_ls::Float64          # Clipping upper bound (:clipped/:adaptive)
    τ_blend::Float64        # Blending parameter (:blend mode), τ ∈ (0,1]
    Δ_adaptive::Float64     # Initial stabilization bound (:adaptive mode)
    β_smooth::Float64       # EMA smoothing factor for γ_k (1.0 = off)

    # Inertial parameters (Step 2)
    λ::Float64              # Upper bound on λ_k
    τ::Function             # τ(k) → τ_k

    # Direction parameters (Step 3)
    dir_type::Symbol        # Direction variant: :AF, :STT, :hybrid_spectral, :hybrid_threeterm, :AF_reg
    α_min::Float64          # Spectral parameter lower bound
    α_max::Float64          # Spectral parameter upper bound
    κ::Float64              # Parameter for μ_k / v_k denominator
    ξ̄::Float64              # Bound on ξ_k (AF variants only)
    p_choice::Symbol        # p_k selection: :F_w, :F_w_prev, :d_prev, :y (AF variants only)
    r::Float64              # Regularization: s += r·y (:STT, :hybrid_spectral, :AF_reg)

    # Projection step parameters (Step 5)
    γ_proj::Float64         # Projection step scaling ∈ (0,2]; 1.0 = paper default

    # Inexact projection parameters (Step 5)
    θ̄::Float64              # Bound: θ_k ∈ [0, θ̄) with θ̄ < 1/2
    θ::Function             # θ(k) → θ_k

    # Iteration counters and trackers
    it::Iterationcounter        # FW projection iterations
    f_evals::Iterationcounter   # F-evaluation counter
    ls_tracker::LSTracker       # Line search backtracking tracker
    adaptive_ls::AdaptiveLSState  # Adaptive LS state (LS VII)
    smoothed_ls::SmoothedLSState  # Smoothed LS state (EMA of γ_k)
end

"""
Parameter presets for MISTTDFPM.

Each preset is a NamedTuple of keyword arguments that override the defaults.
User-supplied kwargs always take precedence over the preset.

Available presets:
- `:default`      — Best tuned parameters (LHS_Mid_F_w_26, universal winner across all scales)
- `:no_inertia`   — Default with inertia disabled (λ=0)
- `:paper`        — Original paper defaults (ls_type=:capped, conservative parameters)
- `:tuned`        — Alias for :default
- `:v2`           — Previous defaults (v2 params + γ_proj=1.5, before scale-aware search)
- `:scale_small`  — Best for n ∈ {1000, 5000, 10000} (LHS_Small_F_w_49)
- `:scale_large`  — Best for n ∈ {75000, 100000, 120000} (LHS_Large_F_w_20)
- `:cs`           — CS / image restoration with clipped LS (fast CPU)
- `:cs_constant`  — CS / image restoration with constant LS (fewest iterations)
"""
const MISTTDFPM_PRESETS = Dict{Symbol,NamedTuple}(
    :default => (;),
    :no_inertia => (; λ=0.0),
    :paper => (; dir_type=:AF, ls_type=:capped, p_choice=:y, η=1.0, ρ=0.5, σ=0.1, κ=1.0, λ=0.9, ξ̄=0.5, α_min=1.0, β_smooth=1.0, η₁_ls=0.001, η₂_ls=0.6, γ_proj=1.0, θ̄=0.4, θ=k->1/(k+2)),
    :tuned => (;),
    # Previous defaults (v2 + γ_proj=1.5) — before scale-aware LHS search
    :v2 => (; p_choice=:y, η=0.556751, ρ=0.486187, κ=6.384228, λ=0.050575,
        α_min=3.588054, β_smooth=0.643268, γ_proj=1.5, ξ̄=0.102923,
        η₁_ls=0.066551, η₂_ls=0.168707, θ̄=0.15, θ=k->1/7),
    # Small-scale optimized (LHS_Small_F_w_49, SGM=38.1 on n∈{1k,5k,10k})
    :scale_small => (; p_choice=:F_w, η=1.413262, ρ=0.514548, κ=0.373254, λ=0.312864,
        α_min=1.213929, β_smooth=0.740836, γ_proj=1.753502, ξ̄=0.165875,
        η₁_ls=0.036542, η₂_ls=0.214406),
    # Large-scale optimized (LHS_Large_F_w_20, SGM=39.1 on n∈{75k,100k,120k})
    :scale_large => (; p_choice=:F_w, η=1.648214, ρ=0.793871, κ=9.865735, λ=0.488924,
        α_min=0.558285, β_smooth=0.344243, γ_proj=1.375370, ξ̄=0.362685,
        η₁_ls=0.061930, η₂_ls=0.476958),
    # STTDFPM's direction + line search inside MISTTDFPM's framework (inertia + inexact projection)
    :sttdfpm_like => (; dir_type=:STT, α_min=1e-10, α_max=1e30, κ=0.2, r=0.1,
        ls_type=:clipped, η=1.0, ρ=0.5, σ=0.01,
        η₁_ls=0.001, η₂_ls=0.6, β_smooth=1.0, γ_proj=1.8, θ̄=0.05, θ=k->0.04),
    # CS / image restoration — clipped LS (fast CPU, rank 4 iters: 88 iters, 0.97s)
    :cs => (; p_choice=:F_w_prev, η=0.5, κ=0.5, α_min=0.5),
    # CS / image restoration — constant LS (fewest iters: 74, but 15.7s CPU due to FW projection)
    :cs_constant => (; p_choice=:F_w_prev, η=0.5, κ=0.5, α_min=0.5, ls_type=:constant),
)

"""
    MISTTDFPM(F, C; preset=:default, kwargs...)

Construct MISTTDFPM solver (Algorithm 1).

Default parameters are the best-tuned values from scale-aware LHS parameter search
(LHS_Mid_F_w_26, universal winner across n=5000..100000). Use `preset=:paper` for
original conservative paper defaults, or `preset=:v2` for previous defaults.

# Arguments
- `F`: Nonlinear mapping
- `C`: Constraint set (LazySets compatible)

# Keyword Arguments
- `preset = :default`: Parameter preset. See `MISTTDFPM_PRESETS`.
- `x0 = nothing`: Initial point (if nothing, uses an_element(C))
- `ε = 1e-6`: Stopping tolerance
- `η = 1.418932`: Initial line search step
- `ρ = 0.459911`: Line search contraction
- `σ = 0.1`: Armijo parameter
- `ψ₁ = 1.0`, `ψ₂ = 1.0`: Line search bounds (`:bounded` mode, legacy)
- `ls_type = :clipped`: Line search variant (see `LS_TYPES` in linesearch.jl)
- `η₁_ls = 0.085409`, `η₂_ls = 0.881482`: Clipping bounds (`:clipped`/`:adaptive`)
- `τ_blend = 0.5`: Blending parameter τ ∈ (0,1] (`:blend` mode)
- `Δ_adaptive = 1.0`: Initial stabilization bound (`:adaptive` mode)
- `β_smooth = 0.712332`: EMA smoothing factor for γ_k (1.0 = no smoothing, <1 = smoothed)
- `λ = 0.200025`: Inertial parameter bound
- `τ = k -> 1/(k+1)^2`: Inertial sequence (ensures Στ_k < ∞)
- `dir_type = :AF`: Direction variant: `:AF`, `:STT`, `:hybrid_spectral`, `:hybrid_threeterm`, `:AF_reg`
- `α_min = 0.740454`, `α_max = 10.0`: Spectral bounds (must satisfy α_min > (1+ξ̄)²/4 for AF variants)
- `κ = 6.967435`: μ_k / v_k denominator parameter
- `ξ̄ = 0.392972`: ξ_k bound (AF variants only)
- `p_choice = :F_w`: p_k selection: `:F_w`, `:F_w_prev`, `:d_prev`, `:y` (AF variants only)
- `r = 0.1`: Regularization s += r·y (`:STT`, `:hybrid_spectral`, `:AF_reg`)
- `γ_proj = 1.781509`: Projection step scaling γ ∈ (0, 2/(2θ̄+1))
- `θ̄ = 0.04`: Inexact projection bound; must satisfy 0 < θ̄ < 1/2 and γ_proj < 2/(2θ̄+1)
- `θ = k -> 0.036`: Inexact projection tolerance; must have θ(k) < θ̄ for all k

# Examples
```julia
solver = MISTTDFPM(F, C)                                    # tuned defaults
solver = MISTTDFPM(F, C; preset=:paper)                     # original paper defaults
solver = MISTTDFPM(F, C; preset=:no_inertia)                # tuned, no inertia
solver = MISTTDFPM(F, C; ls_type=:clipped, β_smooth=0.8)   # override specific params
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
    η=1.418932,
    ρ=0.459911,
    σ=0.1,
    ψ₁=1.0,
    ψ₂=1.0,
    ls_type=:clipped,
    η₁_ls=0.085409,
    η₂_ls=0.881482,
    τ_blend=0.5,
    Δ_adaptive=1.0,
    β_smooth=0.712332,
    λ=0.200025,
    τ=k -> 1 / (k + 1)^2,
    dir_type=:AF,
    α_min=0.740454,
    α_max=10.0,
    κ=6.967435,
    ξ̄=0.392972,
    p_choice=:F_w,
    r=0.1,
    γ_proj=1.781509,
    θ̄=0.04,
    θ=k -> 0.036
)
    @assert 0 < γ_proj < 2 / (2θ̄ + 1) "γ_proj must satisfy γ < 2/(2θ̄+1) (got γ_proj=$γ_proj, θ̄=$θ̄, bound=$(2/(2θ̄+1)))"
    @assert 0 < θ̄ < 0.5 "θ̄ must be in (0, 1/2)"
    @assert 0 < ρ < 1 "ρ must be in (0, 1)"
    @assert dir_type ∈ DIR_TYPES "dir_type must be one of $DIR_TYPES (got :$dir_type)"
    if dir_type ∈ (:AF, :hybrid_spectral, :AF_reg)
        @assert 0 < ξ̄ < 1 "ξ̄ must be in (0, 1)"
        @assert α_min - (1 + ξ̄)^2 / 4 > 0 "Requires α_min - (1+ξ̄)²/4 > 0 (got α_min=$α_min, ξ̄=$ξ̄)"
    end
    @assert p_choice ∈ (:F_w, :F_w_prev, :d_prev, :y) "p_choice must be :F_w, :F_w_prev, :d_prev, or :y"
    @assert ls_type ∈ LS_TYPES "ls_type must be one of $LS_TYPES (got :$ls_type)"
    @assert 0 < τ_blend <= 1 "τ_blend must be in (0, 1]"
    @assert Δ_adaptive > 0 "Δ_adaptive must be > 0"
    @assert 0 < β_smooth <= 1 "β_smooth must be in (0, 1]"

    # Use provided x0 or get default from constraint set
    x0_actual = x0 === nothing ? an_element(C) : x0
    @assert x0_actual ∈ C "Initial point x0 must be in C"

    # Wrap F in a counting closure so every call is tracked automatically
    f_counter = Iterationcounter()
    F_counted = x -> (increment(f_counter); F(x))

    MISTTDFPM(F_counted, C, x0_actual, ε, η, ρ, σ, ψ₁, ψ₂, ls_type, η₁_ls, η₂_ls,
        τ_blend, Δ_adaptive, β_smooth,
        λ, τ, dir_type, α_min, α_max, κ, ξ̄, p_choice, r, γ_proj, θ̄, θ,
        Iterationcounter(), f_counter, LSTracker(),
        AdaptiveLSState(Δ_adaptive), SmoothedLSState())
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

# Helper to extract direction parameters
DirectionParams(m::MISTTDFPM) = DirectionParams(m.α_min, m.α_max, m.κ, m.ξ̄, m.p_choice, m.dir_type, m.r)

# =============================================================================
# Julia Iterator Interface
# =============================================================================

# State: (x_prev, x, w_prev, d_prev, F_w_prev, k, is_first, p_prev)
# where k is the iteration counter (0-indexed)

"""
First iteration (k=0): Return initial point x₀.
The actual computation starts on the next iteration.
"""
function Base.iterate(m::MISTTDFPM)
    reset(m.it)
    reset(m.f_evals)
    reset(m.ls_tracker)
    reset(m.adaptive_ls)
    reset(m.smoothed_ls)

    # Initialize x₀ ∈ C
    x = copy(m.x0)
    x_prev = copy(x)
    n = length(x)

    # Step 2: w₀ = x₀ (no inertia on first iteration)
    w = copy(x)
    F_w = m.F(w)

    # Return x₀ first; stopping criterion checked on next iteration
    # State: (x_prev, x_current, w, d_prev, F_w_prev, k, first_iteration_flag, p_prev)
    state = (x_prev, x, w, zeros(n), F_w, 0, true, zeros(n))
    return x, state
end

"""
Subsequent iterations (k ≥ 0).
"""
function Base.iterate(m::MISTTDFPM, state)
    x_prev, x, w_prev, d_prev, F_w_prev, k, is_first, p_prev = state
    n = length(x)

    F_x = m.F(x)

    # Step 1: Stopping criterion
    if norm(F_x) < m.ε
        return nothing
    end

    if is_first
        # First actual computation (k=0): no inertia, d₀ = -F(w₀)
        w = copy(x)
        F_w = F_x

        d, θ_k, p_k = compute_direction(w, w, zeros(n), F_w, F_w, 0, DirectionParams(m), zeros(n))
    else
        τ_k = m.τ(k)

        # Step 2: w_k = (1-λ_k)x_k + λ_k w_{k-1}
        w, λ_k = inertial_step(x, w_prev, τ_k, m.λ)

        F_w = m.F(w)

        # Check if w is a solution
        if norm(F_w) < m.ε && w ∈ m.C
            return nothing
        end

        # Step 3: Compute direction
        d, θ_k, p_k = compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, DirectionParams(m), p_prev)
    end

    # Check if direction is zero
    if norm(d) < 1e-14
        return nothing
    end

    # Step 4: Line search
    # For :adaptive mode, compute effective initial step from stabilization state
    d_norm = norm(d)
    η_eff = m.ls_type === :adaptive ?
            adaptive_effective_η(m.adaptive_ls, m.η, d_norm) : m.η

    α_k, z_k, F_z, ls_iters, ls_ok = armijo_linesearch(m.F, w, d, η_eff, m.ρ, m.σ, m.ψ₁, m.ψ₂;
        ls_type=m.ls_type, η₁_ls=m.η₁_ls, η₂_ls=m.η₂_ls,
        τ_blend=m.τ_blend,
        β_smooth=m.β_smooth, smoothed_state=m.smoothed_ls)
    record(m.ls_tracker, ls_iters, α_k, ls_ok)
    if ls_failed(m.ls_tracker)
        return nothing
    end

    # Update adaptive LS state (track Δ for stabilization)
    if m.ls_type === :adaptive
        adaptive_update!(m.adaptive_ls, α_k, d_norm)
    end

    # Step 5: Inexact projection
    ζ_k = compute_projection_step(w, z_k, F_z)
    v = w - m.γ_proj * ζ_k * F_z
    θ_k_proj = m.θ(k)

    # x_{k+1} = P_C[w_k - ζ_k F(z_k), w_k, θ_k]
    x_next = P(m.C, w, v, θ_k_proj, m.it)

    # Return: current iterate and state for next iteration
    state_next = (x, x_next, w, d, F_w, k + 1, false, p_k)
    return x_next, state_next
end

# Iterator traits
Base.IteratorSize(::Type{<:MISTTDFPM}) = Base.SizeUnknown()
Base.eltype(::Type{<:MISTTDFPM}) = Vector{Float64}

# =============================================================================
# Convenience functions
# =============================================================================

"""
    solve(m::MISTTDFPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, track_residuals=false)

Run MISTTDFPM until convergence or maximum iterations.

Returns: (x, k, converged, tracked_residuals) - solution, iteration count,
convergence flag, and per-iteration residual history (nothing when track_residuals=false).

Note: k=0 means initial point x₀ was returned (possibly already a solution).
      k=1 means one iteration was performed, etc.

# Early termination (disabled by default)
If `stag_window > 0`, the solver terminates early when the residual has not
decreased by a factor of `stag_tol` over the last `stag_window` iterations.

If `div_factor > 0`, the solver terminates early when the residual exceeds
`div_factor` times the initial residual (divergence detection).
"""
function solve(m::MISTTDFPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0, timeout=0.0, rel_change_tol=0.0, track_residuals=false)
    x = nothing
    k = -1  # Will be 0 after first iterate (x₀)
    residual_history = stag_window > 0 ? Float64[] : nothing
    tracked_residuals = track_residuals ? Float64[] : nothing
    initial_res = NaN
    prev_obj = NaN
    t_start = timeout > 0 ? time() : 0.0

    for (i, xi) in enumerate(Iterators.take(m, maxiter))
        x = xi
        k = i - 1  # k=0 for x₀, k=1 for x₁, etc.

        res = (stag_window > 0 || div_factor > 0 || rel_change_tol > 0 || verbose || track_residuals) ? norm(m.F(x)) : NaN

        if track_residuals
            push!(tracked_residuals, res)
        end

        if verbose && (k % 100 == 0 || k <= 10)
            println("Iteration $k: ‖F(x)‖ = $res")
        end

        # Track initial residual
        if k == 0 && !isnan(res)
            initial_res = res
        end

        # Timeout check (every 10 iterations to minimize overhead)
        if timeout > 0 && k % 10 == 0 && (time() - t_start) > timeout
            verbose && println("Timeout at iteration $k ($(timeout)s)")
            break
        end

        # Divergence check
        if div_factor > 0 && !isnan(res) && !isnan(initial_res) && initial_res > 0
            if res > div_factor * initial_res
                verbose && println("Diverged at iteration $k: ‖F(x)‖ = $res > $(div_factor) × $initial_res")
                break
            end
        end

        # Relative objective change check: |f_k - f_{k-1}| / |f_{k-1}| < tol
        if rel_change_tol > 0 && !isnan(res)
            obj = 0.5 * res^2
            if !isnan(prev_obj) && prev_obj > 0 && abs(obj - prev_obj) / prev_obj < rel_change_tol
                verbose && println("Relative objective change < $rel_change_tol at iteration $k")
                break
            end
            prev_obj = obj
        end

        # Stagnation check
        if stag_window > 0
            push!(residual_history, res)
            if length(residual_history) > stag_window
                old_res = residual_history[end-stag_window]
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

    return x, k, converged, tracked_residuals
end
