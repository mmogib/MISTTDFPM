# IHZIPM.jl
# Improved HZ Conjugate Gradient with Inexact Projection Method
#
# Algorithm 1 from:
# "An improved Hager-Zhang conjugate gradient method with an inexact
#  line search on Riemannian manifolds" (IHZIPM paper)
#
# Two-term CG direction with clipping-based Armijo line search
# and feasible inexact projection (same P() as MISTTDFPM).
#
# NOTE: Load via includes.jl, not directly.

"""
    IHZIPM

Improved HZ Conjugate Gradient with Inexact Projection Method.

Solves: Find x ∈ C such that F(x) = 0

# Fields
- `F`: Nonlinear mapping F: ℝⁿ → ℝⁿ
- `C`: Constraint set (LazySets compatible)
- `x0`: Initial point (must be in C)
- `ε`: Stopping tolerance for ‖F(x)‖
- `ς`: Initial step size
- `δ`: Step contraction factor ∈ (0,1)
- `σ`: Armijo parameter
- `μ`: Denominator parameter for wₖ
- `λ_ls`: Line search clipping lower bound
- `ν_ls`: Line search clipping upper bound
- `ρ_proj`: Projection scaling ∈ (0,2)
- `γ̄`: Inexact projection tolerance bound
- `it`: Iteration counter for Frank-Wolfe projections
- `f_evals`: Counter for F-evaluation calls
"""
struct IHZIPM{TF,TC,TX}
    # Problem definition
    F::TF                   # Mapping F: ℝⁿ → ℝⁿ
    C::TC                   # Constraint set
    x0::TX                  # Initial point

    # Stopping criterion
    ε::Float64              # Tolerance: stop when ‖F(x)‖ < ε

    # Line search parameters
    ς::Float64              # Initial step size
    δ::Float64              # Contraction factor ∈ (0,1)
    σ::Float64              # Armijo parameter
    μ::Float64              # Denominator parameter for wₖ

    # Clipping bounds for P[λ,ν](t)
    λ_ls::Float64           # Line search clipping lower bound
    ν_ls::Float64           # Line search clipping upper bound

    # Projection parameters
    ρ_proj::Float64         # Projection scaling ∈ (0,2)
    γ̄::Float64              # Inexact projection tolerance (constant γₖ = γ̄)

    # Iteration counters and trackers
    it::Iterationcounter        # FW projection iterations
    f_evals::Iterationcounter   # F-evaluation counter
    ls_tracker::LSTracker       # Line search backtracking tracker
end

"""
    IHZIPM(F, C; kwargs...)

Construct IHZIPM solver with paper-reported default parameters (Section 5.1).

# Keyword Arguments
- `x0 = nothing`: Initial point (if nothing, uses an_element(C))
- `ε = 1e-6`: Stopping tolerance
- `ς = 0.7`: Initial step size
- `δ = 0.2`: Step contraction factor
- `σ = 0.02`: Armijo parameter
- `μ = 0.8`: Denominator parameter for wₖ
- `λ_ls = 0.001`: Clipping lower bound (not explicit in paper; matches η₁ from ISTTDFPM)
- `ν_ls = 0.6`: Clipping upper bound (not explicit in paper; matches η₂ from ISTTDFPM)
- `ρ_proj = 1.9`: Projection scaling ∈ (0,2)
- `γ̄ = nothing`: Inexact projection tolerance. Default: 0.99 × (2 - √(4-ρ)ρ) / (2-ρ)
"""
function IHZIPM(F, C;
    x0=nothing,
    ε=1e-6,
    ς=0.7,
    δ=0.2,
    σ=0.02,
    μ=0.8,
    λ_ls=0.001,
    ν_ls=0.6,
    ρ_proj=1.9,
    γ̄=nothing
)
    @assert 0 < δ < 1 "δ must be in (0, 1)"
    @assert 0 < ρ_proj < 2 "ρ_proj must be in (0, 2)"

    # Default γ̄ from ρ_proj: 0.99 × (2 - √(4-ρ)ρ) / (2-ρ)
    ρ = ρ_proj
    γ̄_max = (2 - sqrt(4 - ρ) * sqrt(ρ)) / (2 - ρ)
    γ̄_actual = γ̄ === nothing ? 0.99 * γ̄_max : γ̄
    @assert 0 < γ̄_actual < γ̄_max "γ̄ must be in (0, $(γ̄_max))"

    # Use provided x0 or get default from constraint set
    x0_actual = x0 === nothing ? an_element(C) : x0
    @assert x0_actual ∈ C "Initial point x0 must be in C"

    # Wrap F in a counting closure
    f_counter = Iterationcounter()
    F_counted = x -> (increment(f_counter); F(x))

    IHZIPM(F_counted, C, x0_actual, ε, ς, δ, σ, μ, λ_ls, ν_ls, ρ_proj, γ̄_actual,
           Iterationcounter(), f_counter, LSTracker())
end

# =============================================================================
# Julia Iterator Interface
# =============================================================================

# State: (x_prev, x, d_prev, F_prev, k, is_first)

function Base.iterate(m::IHZIPM)
    reset(m.it)
    reset(m.f_evals)
    reset(m.ls_tracker)

    x = copy(m.x0)
    x_prev = copy(x)

    F_x = m.F(x)

    # State: (x_prev, x, d_prev, F_prev, k, is_first)
    state = (x_prev, x, zeros(length(x)), F_x, 0, true)
    return x, state
end

function Base.iterate(m::IHZIPM, state)
    x_prev, x, d_prev, F_prev, k, is_first = state

    F_x = m.F(x)

    # Step 1: Stopping criterion
    if norm(F_x) < m.ε
        return nothing
    end

    if is_first
        # k=0: d₀ = -F(x₀)
        d = -F_x
    else
        # Improved HZ direction: dₖ = -Fₖ + βₖ dₖ₋₁
        y = F_x - F_prev                       # yₖ₋₁ = Fₖ - Fₖ₋₁
        y_norm_sq = dot(y, y)
        d_prev_norm = norm(d_prev)
        y_norm = norm(y)
        F_x_norm_sq = dot(F_x, F_x)

        # wₖ = max(μ‖dₖ₋₁‖‖yₖ₋₁‖, dₖ₋₁ᵀyₖ₋₁, ‖Fₖ‖²)
        w_k = max(m.μ * d_prev_norm * y_norm, dot(d_prev, y), F_x_norm_sq)

        if w_k < 1e-14
            d = -F_x
        else
            # βₖ = max(Fₖᵀyₖ₋₁/wₖ, 0) - 2‖yₖ₋₁‖²(Fₖᵀdₖ₋₁)/wₖ²
            β_k = max(dot(F_x, y) / w_k, 0.0) - 2.0 * y_norm_sq * dot(F_x, d_prev) / (w_k^2)
            d = -F_x + β_k * d_prev
        end
    end

    # Check if direction is zero
    if norm(d) < 1e-14
        return nothing
    end

    # Line search: αₖ = ς·δⁱ where i satisfies clipping Armijo condition
    # -F(xₖ + αdₖ)ᵀdₖ ≥ σ·α·P[λ,ν](‖F(xₖ + αdₖ)‖)·‖dₖ‖²
    d_norm_sq = dot(d, d)
    ls_maxiter = 100
    ls_ok = false
    ls_bt = 0
    α_k = m.ς
    z_k = x + α_k * d
    F_z = m.F(z_k)

    for i in 0:ls_maxiter-1
        α_k = m.ς * m.δ^i
        z_k = x + α_k * d
        F_z = m.F(z_k)

        # P[λ,ν](t) = clamp(t, λ, ν)
        clip_val = clamp(norm(F_z), m.λ_ls, m.ν_ls)
        lhs = -dot(F_z, d)
        rhs = m.σ * α_k * clip_val * d_norm_sq

        if lhs >= rhs
            ls_bt = i
            ls_ok = true
            break
        end
        ls_bt = i
    end
    record(m.ls_tracker, ls_bt, α_k, ls_ok)
    if ls_failed(m.ls_tracker)
        return nothing
    end

    # Projection update
    # ξₖ = ⟨F(zₖ), xₖ - zₖ⟩ / ‖F(zₖ)‖²
    F_z_norm_sq = dot(F_z, F_z)
    if F_z_norm_sq < 1e-14
        return nothing
    end

    ξ_k = dot(F_z, x - z_k) / F_z_norm_sq

    # xₖ₊₁ = P^γ_C(xₖ, xₖ - ρ·ξₖ·F(zₖ))
    v = x - m.ρ_proj * ξ_k * F_z
    x_next = P(m.C, x, v, m.γ̄, m.it)

    state_next = (x, x_next, d, F_x, k + 1, false)
    return x_next, state_next
end

# Iterator traits
Base.IteratorSize(::Type{<:IHZIPM}) = Base.SizeUnknown()
Base.eltype(::Type{<:IHZIPM}) = Vector{Float64}

# =============================================================================
# solve()
# =============================================================================

"""
    solve(m::IHZIPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0)

Run IHZIPM until convergence or maximum iterations.

Returns: (x, k, converged)
"""
function solve(m::IHZIPM; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0, timeout=0.0, rel_change_tol=0.0, track_residuals=false)
    x = nothing
    k = -1
    residual_history = stag_window > 0 ? Float64[] : nothing
    tracked_residuals = track_residuals ? Float64[] : nothing
    initial_res = NaN
    prev_obj = NaN
    t_start = timeout > 0 ? time() : 0.0

    for (i, xi) in enumerate(Iterators.take(m, maxiter))
        x = xi
        k = i - 1

        res = (stag_window > 0 || div_factor > 0 || rel_change_tol > 0 || verbose || track_residuals) ? norm(m.F(x)) : NaN

        if track_residuals
            push!(tracked_residuals, res)
        end

        if verbose && (k % 100 == 0 || k <= 10)
            println("Iteration $k: ‖F(x)‖ = $res")
        end

        if k == 0 && !isnan(res)
            initial_res = res
        end

        if timeout > 0 && k % 10 == 0 && (time() - t_start) > timeout
            verbose && println("Timeout at iteration $k ($(timeout)s)")
            break
        end

        if div_factor > 0 && !isnan(res) && !isnan(initial_res) && initial_res > 0
            if res > div_factor * initial_res
                verbose && println("Diverged at iteration $k: ‖F(x)‖ = $res > $(div_factor) × $initial_res")
                break
            end
        end

        # Relative objective change check
        if rel_change_tol > 0 && !isnan(res)
            obj = 0.5 * res^2
            if !isnan(prev_obj) && prev_obj > 0 && abs(obj - prev_obj) / prev_obj < rel_change_tol
                verbose && println("Relative objective change < $rel_change_tol at iteration $k")
                break
            end
            prev_obj = obj
        end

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

    return x, k, converged, tracked_residuals
end
