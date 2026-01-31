# ISTTDFPM.jl
# Spectral Three-Term Derivative-Free Projection Methods
#
# Implements both algorithms from the ISTTDFPM paper:
#   Algorithm 1 (STTDFPM): Non-inertial spectral three-term method
#   Algorithm 2 (ISTTDFPM): Inertial variant
#
# Both use exact projection and share direction/line search code.
# They differ only in whether an inertial extrapolation step is applied.
#
# NOTE: Load via includes.jl, not directly.
#       Requires exact_project() from exact_projection.jl.

# =============================================================================
# STTDFPM (Algorithm 1 — no inertia)
# =============================================================================

"""
    STTDFPM

Spectral Three-Term Derivative-Free Projection Method (non-inertial).

Algorithm 1 from the ISTTDFPM paper. Uses exact projection.

# Fields
- `F`: Nonlinear mapping F: ℝⁿ → ℝⁿ
- `C`: Constraint set (LazySets compatible)
- `x0`: Initial point (must be in C)
- `ε`: Stopping tolerance for ‖F(x)‖
- `β_ls`: Line search contraction factor ∈ (0,1)
- `σ`: Armijo parameter
- `γ_proj`: Projection step scaling ∈ (0,2)
- `α_min`, `α_max`: Spectral parameter bounds
- `r`: Modified difference parameter for sₖ₋₁
- `ψ`: Denominator parameter for vₖ
- `η₁`, `η₂`: Clipping bounds for P[η₁,η₂](t)
- `it`: Iteration counter for FW projections (fallback exact projection)
- `f_evals`: Counter for F-evaluation calls
"""
struct STTDFPM{TF,TC,TX}
    # Problem definition
    F::TF                   # Mapping F: ℝⁿ → ℝⁿ
    C::TC                   # Constraint set
    x0::TX                  # Initial point

    # Stopping criterion
    ε::Float64              # Tolerance: stop when ‖F(x)‖ < ε

    # Line search parameters
    β_ls::Float64           # Contraction factor ∈ (0,1)
    σ::Float64              # Armijo parameter

    # Projection parameters
    γ_proj::Float64         # Projection step scaling ∈ (0,2)

    # Direction parameters
    α_min::Float64          # Spectral parameter lower bound
    α_max::Float64          # Spectral parameter upper bound
    r::Float64              # Modified difference: sₖ₋₁ = (xₖ - xₖ₋₁) + r·yₖ₋₁
    ψ::Float64              # Denominator parameter for vₖ

    # Clipping bounds
    η₁::Float64             # Clipping lower bound
    η₂::Float64             # Clipping upper bound

    # Iteration counters
    it::Iterationcounter        # FW projection iterations (for fallback)
    f_evals::Iterationcounter   # F-evaluation counter
end

"""
    STTDFPM(F, C; kwargs...)

Construct STTDFPM solver with paper-reported default parameters (Section 4).

# Keyword Arguments
- `x0 = nothing`: Initial point (if nothing, uses an_element(C))
- `ε = 1e-6`: Stopping tolerance
- `β_ls = 0.5`: Line search contraction
- `σ = 0.01`: Armijo parameter
- `γ_proj = 1.8`: Projection step scaling ∈ (0,2)
- `α_min = 1e-10`: Spectral parameter lower bound
- `α_max = 1e30`: Spectral parameter upper bound
- `r = 0.1`: Modified difference parameter
- `ψ = 0.2`: Denominator parameter
- `η₁ = 0.001`: Clipping lower bound
- `η₂ = 0.6`: Clipping upper bound
"""
function STTDFPM(F, C;
    x0=nothing,
    ε=1e-6,
    β_ls=0.5,
    σ=0.01,
    γ_proj=1.8,
    α_min=1e-10,
    α_max=1e30,
    r=0.1,
    ψ=0.2,
    η₁=0.001,
    η₂=0.6
)
    @assert 0 < β_ls < 1 "β_ls must be in (0, 1)"
    @assert 0 < γ_proj < 2 "γ_proj must be in (0, 2)"

    x0_actual = x0 === nothing ? an_element(C) : x0
    @assert x0_actual ∈ C "Initial point x0 must be in C"

    f_counter = Iterationcounter()
    F_counted = x -> (increment(f_counter); F(x))

    STTDFPM(F_counted, C, x0_actual, ε, β_ls, σ, γ_proj, α_min, α_max, r, ψ, η₁, η₂,
            Iterationcounter(), f_counter)
end

# =============================================================================
# ISTTDFPM (Algorithm 2 — with inertia)
# =============================================================================

"""
    ISTTDFPM

Inertial Spectral Three-Term Derivative-Free Projection Method.

Algorithm 2 from the ISTTDFPM paper. Adds inertial extrapolation on top of STTDFPM.

Same fields as STTDFPM plus:
- `t̄`: Inertial parameter bound
"""
struct ISTTDFPM{TF,TC,TX}
    # Problem definition
    F::TF
    C::TC
    x0::TX

    # Stopping criterion
    ε::Float64

    # Line search parameters
    β_ls::Float64
    σ::Float64

    # Projection parameters
    γ_proj::Float64

    # Direction parameters
    α_min::Float64
    α_max::Float64
    r::Float64
    ψ::Float64

    # Clipping bounds
    η₁::Float64
    η₂::Float64

    # Inertial parameter
    t̄::Float64              # Inertial parameter bound

    # Iteration counters
    it::Iterationcounter
    f_evals::Iterationcounter
end

"""
    ISTTDFPM(F, C; kwargs...)

Construct ISTTDFPM solver with paper-reported default parameters (Section 4).

All keyword arguments are the same as STTDFPM, plus:
- `t̄ = 0.11`: Inertial parameter bound
"""
function ISTTDFPM(F, C;
    x0=nothing,
    ε=1e-6,
    β_ls=0.5,
    σ=0.01,
    γ_proj=1.8,
    α_min=1e-10,
    α_max=1e30,
    r=0.1,
    ψ=0.2,
    η₁=0.001,
    η₂=0.6,
    t̄=0.11
)
    @assert 0 < β_ls < 1 "β_ls must be in (0, 1)"
    @assert 0 < γ_proj < 2 "γ_proj must be in (0, 2)"

    x0_actual = x0 === nothing ? an_element(C) : x0
    @assert x0_actual ∈ C "Initial point x0 must be in C"

    f_counter = Iterationcounter()
    F_counted = x -> (increment(f_counter); F(x))

    ISTTDFPM(F_counted, C, x0_actual, ε, β_ls, σ, γ_proj, α_min, α_max, r, ψ, η₁, η₂, t̄,
             Iterationcounter(), f_counter)
end

# =============================================================================
# Shared direction computation
# =============================================================================

"""
    _sttdfpm_direction(x, x_prev, d_prev, F_x, F_prev, k, m)

Shared spectral three-term direction for STTDFPM/ISTTDFPM.

For k = 0: d₀ = -F(x₀)
For k ≥ 1:
    dₖ = -αᴵₖ F(xₖ) + βₖ dₖ₋₁ - αᴵᴵₖ yₖ₋₁

where yₖ₋₁ = F(xₖ) - F(xₖ₋₁), sₖ₋₁ = (xₖ - xₖ₋₁) + r·yₖ₋₁,
and αᴵ, β, αᴵᴵ are computed from the spectral three-term formula.

Works with both STTDFPM and ISTTDFPM structs (duck-typed on field names).
"""
function _sttdfpm_direction(x, x_prev, d_prev, F_x, F_prev, k, m)
    if k == 0
        return -F_x
    end

    y = F_x - F_prev                          # yₖ₋₁ = F(xₖ) - F(xₖ₋₁)
    s = (x - x_prev) + m.r * y                # sₖ₋₁ = (xₖ - xₖ₋₁) + r·yₖ₋₁

    y_norm_sq = dot(y, y)
    F_prev_norm_sq = dot(F_prev, F_prev)

    # vₖ = max(ψ‖dₖ₋₁‖‖yₖ₋₁‖, ‖F(xₖ₋₁)‖²)
    v_k = max(m.ψ * norm(d_prev) * norm(y), F_prev_norm_sq)

    if v_k < 1e-14 || y_norm_sq < 1e-14
        return -F_x
    end

    # αᴵₖ = clamp(sᵀₖ₋₁ yₖ₋₁ / yᵀₖ₋₁ yₖ₋₁, α_min, α_max)
    α_I = clamp(dot(s, y) / y_norm_sq, m.α_min, m.α_max)

    # βₖ = Fₖᵀyₖ₋₁ / vₖ
    β_k = dot(F_x, y) / v_k

    # αᴵᴵₖ = Fₖᵀdₖ₋₁ / vₖ
    α_II = dot(F_x, d_prev) / v_k

    # dₖ = -αᴵₖ F(xₖ) + βₖ dₖ₋₁ - αᴵᴵₖ yₖ₋₁
    d = -α_I * F_x + β_k * d_prev - α_II * y

    return d
end

# =============================================================================
# Shared line search
# =============================================================================

"""
    _sttdfpm_linesearch(F, x, d, β_ls, σ, η₁, η₂; maxiter=100)

Shared clipping-based Armijo line search for STTDFPM/ISTTDFPM.

Find smallest i such that τₖ = β^i satisfies:
    -F(xₖ + τdₖ)ᵀdₖ ≥ σ·τ·clamp(‖F(xₖ + τdₖ)‖, η₁, η₂)·‖dₖ‖²
"""
function _sttdfpm_linesearch(F, x, d, β_ls, σ, η₁, η₂; maxiter=100)
    d_norm_sq = dot(d, d)
    τ = 1.0
    z = x + τ * d
    F_z = F(z)

    for i in 0:maxiter-1
        τ = β_ls^i
        z = x + τ * d
        F_z = F(z)

        clip_val = clamp(norm(F_z), η₁, η₂)
        lhs = -dot(F_z, d)
        rhs = σ * τ * clip_val * d_norm_sq

        if lhs >= rhs
            return τ, z, F_z
        end
    end

    # Fallback
    @warn "STTDFPM line search did not converge within $maxiter iterations"
    return τ, z, F_z
end

# =============================================================================
# Shared projection update
# =============================================================================

"""
    _sttdfpm_project(C, x, z, F_z, γ_proj, it)

Shared exact projection update for STTDFPM/ISTTDFPM.

Computes μₖ = ⟨F(zₖ), xₖ - zₖ⟩ / ‖F(zₖ)‖² and projects:
    xₖ₊₁ = exact_project(C, xₖ - γ·μₖ·F(zₖ))
"""
function _sttdfpm_project(C, x, z, F_z, γ_proj, it)
    F_z_norm_sq = dot(F_z, F_z)
    if F_z_norm_sq < 1e-14
        return nothing
    end

    μ_k = dot(F_z, x - z) / F_z_norm_sq
    v = x - γ_proj * μ_k * F_z

    # Use exact projection (dispatch on C type)
    if C isa Ball2 || C isa Hyperrectangle
        return exact_project(C, v)
    else
        return exact_project(C, v, it)
    end
end

# =============================================================================
# STTDFPM Iterator Interface
# =============================================================================

# State: (x_prev, x, d_prev, F_prev, k, is_first)

function Base.iterate(m::STTDFPM)
    reset(m.it)
    reset(m.f_evals)

    x = copy(m.x0)
    x_prev = copy(x)
    F_x = m.F(x)

    state = (x_prev, x, zeros(length(x)), F_x, 0, true)
    return x, state
end

function Base.iterate(m::STTDFPM, state)
    x_prev, x, d_prev, F_prev, k, is_first = state

    F_x = m.F(x)

    # Stopping criterion
    if norm(F_x) < m.ε
        return nothing
    end

    # Direction (uses x directly, no inertial step)
    if is_first
        d = _sttdfpm_direction(x, x, zeros(length(x)), F_x, F_x, 0, m)
    else
        d = _sttdfpm_direction(x, x_prev, d_prev, F_x, F_prev, k, m)
    end

    if norm(d) < 1e-14
        return nothing
    end

    # Line search
    τ, z, F_z = _sttdfpm_linesearch(m.F, x, d, m.β_ls, m.σ, m.η₁, m.η₂)

    # Projection update: xₖ₊₁ = exact_project(C, xₖ - γ·μₖ·F(zₖ))
    x_next = _sttdfpm_project(m.C, x, z, F_z, m.γ_proj, m.it)

    if x_next === nothing
        return nothing
    end

    state_next = (x, x_next, d, F_x, k + 1, false)
    return x_next, state_next
end

Base.IteratorSize(::Type{<:STTDFPM}) = Base.SizeUnknown()
Base.eltype(::Type{<:STTDFPM}) = Vector{Float64}

# =============================================================================
# ISTTDFPM Iterator Interface
# =============================================================================

# State: (x_prev, x, u_prev, d_prev, F_u_prev, k, is_first)

function Base.iterate(m::ISTTDFPM)
    reset(m.it)
    reset(m.f_evals)

    x = copy(m.x0)
    x_prev = copy(x)

    # u₀ = x₀ (no inertia on first iteration)
    u = copy(x)
    F_u = m.F(u)

    # State: (x_prev, x, u_prev, d_prev, F_u_prev, k, is_first)
    state = (x_prev, x, u, zeros(length(x)), F_u, 0, true)
    return x, state
end

function Base.iterate(m::ISTTDFPM, state)
    x_prev, x, u_prev, d_prev, F_u_prev, k, is_first = state

    # Inertial step: uₖ = xₖ + tₖ(xₖ - xₖ₋₁)
    diff = x - x_prev
    diff_norm = norm(diff)
    if is_first
        u = copy(x)
    else
        t_k = diff_norm > 0 ? min(m.t̄, 1.0 / (k^2 * diff_norm)) : m.t̄
        u = x + t_k * diff
    end

    F_u = m.F(u)

    # Stopping criterion
    if norm(F_u) < m.ε
        return nothing
    end

    # Direction (uses u instead of x)
    if is_first
        d = _sttdfpm_direction(u, u, zeros(length(x)), F_u, F_u, 0, m)
    else
        d = _sttdfpm_direction(u, u_prev, d_prev, F_u, F_u_prev, k, m)
    end

    if norm(d) < 1e-14
        return nothing
    end

    # Line search (uses u as base point)
    τ, z, F_z = _sttdfpm_linesearch(m.F, u, d, m.β_ls, m.σ, m.η₁, m.η₂)

    # Projection update: xₖ₊₁ = exact_project(C, uₖ - γ·μₖ·F(zₖ))
    x_next = _sttdfpm_project(m.C, u, z, F_z, m.γ_proj, m.it)

    if x_next === nothing
        return nothing
    end

    state_next = (x, x_next, u, d, F_u, k + 1, false)
    return x_next, state_next
end

Base.IteratorSize(::Type{<:ISTTDFPM}) = Base.SizeUnknown()
Base.eltype(::Type{<:ISTTDFPM}) = Vector{Float64}

# =============================================================================
# solve() — shared pattern for both STTDFPM and ISTTDFPM
# =============================================================================

const STTDFPMTypes = Union{STTDFPM, ISTTDFPM}

"""
    solve(m::Union{STTDFPM,ISTTDFPM}; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0)

Run STTDFPM or ISTTDFPM until convergence or maximum iterations.

Returns: (x, k, converged)
"""
function solve(m::STTDFPMTypes; maxiter=1000, verbose=false, stag_window=0, stag_tol=0.99, div_factor=0.0)
    x = nothing
    k = -1
    residual_history = stag_window > 0 ? Float64[] : nothing
    initial_res = NaN

    for (i, xi) in enumerate(Iterators.take(m, maxiter))
        x = xi
        k = i - 1

        res = (stag_window > 0 || div_factor > 0 || verbose) ? norm(m.F(x)) : NaN

        if verbose && (k % 100 == 0 || k <= 10)
            println("Iteration $k: ‖F(x)‖ = $res")
        end

        if k == 0 && !isnan(res)
            initial_res = res
        end

        if div_factor > 0 && !isnan(res) && !isnan(initial_res) && initial_res > 0
            if res > div_factor * initial_res
                verbose && println("Diverged at iteration $k: ‖F(x)‖ = $res > $(div_factor) × $initial_res")
                break
            end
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

    return x, k, converged
end
