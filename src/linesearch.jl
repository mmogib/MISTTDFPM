# linesearch.jl
# Line search for MISTTDFPM Algorithm 1
#
# Seven Armijo-type variants from the unified framework
# (Ibrahim, Alshahrani & Al-Homidan, JOTA 2026):
#
#   :constant   (LS I)   — γ_k = 1
#   :residual   (LS II)  — γ_k = ‖F(z)‖
#   :normalized (LS III) — γ_k = ‖F(z)‖ / (1 + ‖F(z)‖)
#   :blend      (LS IV)  — γ_k = τ + (1-τ)‖F(z)‖
#   :capped     (LS V)   — γ_k = min(1, ‖F(z)‖)
#   :clipped    (LS VI)  — γ_k = clamp(‖F(z)‖, η₁, η₂)
#   :adaptive   (LS VII) — γ_k as LS VI + stabilized initial step
#
# Legacy:
#   :bounded             — γ_k = min(ψ₁, ψ₂·‖F(z)‖) (backward compat)

# All valid ls_type symbols
const LS_TYPES = (:constant, :residual, :normalized, :blend, :capped,
                  :clipped, :adaptive, :bounded)

"""
    AdaptiveLSState

Mutable state for the adaptive line search (LS VII).

Tracks a stabilization parameter Δ from accepted step sizes during warmup
iterations, then uses it to bound the initial step size for subsequent
iterations (inspired by the stabilized Barzilai-Borwein method of
Burdakov, Dai & Huang, 2019).

# Fields
- `Δ::Float64`:          Running minimum of accepted step sizes (warmup)
- `α_star::Float64`:     Stabilized initial step = Δ/‖d_k‖
- `warmup_count::Int`:   Number of warmup iterations completed
- `warmup_iters::Int`:   Total warmup iterations before stabilization kicks in
"""
mutable struct AdaptiveLSState
    Δ::Float64
    α_star::Float64
    warmup_count::Int
    warmup_iters::Int
end

AdaptiveLSState(Δ_init::Float64=1.0; warmup_iters::Int=3) =
    AdaptiveLSState(Δ_init, Δ_init, 0, warmup_iters)

function reset(s::AdaptiveLSState)
    s.α_star = s.Δ
    s.warmup_count = 0
end

"""
    adaptive_initial_step(state::AdaptiveLSState, η, d_norm, α_accepted)

Update the adaptive LS state after an accepted step and return the effective
initial step η for the NEXT iteration.

During warmup (first `warmup_iters` iterations):
  - Δ ← min(Δ, α_accepted)
  - α* ← Δ / ‖d‖

After warmup:
  - η_eff ← min(α*, η) / 4
"""
function adaptive_update!(state::AdaptiveLSState, α_accepted::Float64, d_norm::Float64)
    if state.warmup_count < state.warmup_iters
        state.Δ = min(state.Δ, α_accepted)
        state.warmup_count += 1
        if d_norm > 1e-14
            state.α_star = state.Δ / d_norm
        end
    end
end

function adaptive_effective_η(state::AdaptiveLSState, η::Float64, d_norm::Float64)
    if state.warmup_count < state.warmup_iters
        return η  # use normal η during warmup
    else
        if d_norm > 1e-14
            α_star_k = state.Δ / d_norm
        else
            α_star_k = state.α_star
        end
        return min(α_star_k, η) / 4.0
    end
end

"""
    SmoothedLSState

Mutable state for history-smoothed line search (LS VIII).

Maintains an exponential moving average (EMA) of the γ_k scaling factor
across iterations. This stabilizes the line search by preventing erratic
γ_k swings when ‖F(z_k)‖ oscillates.

The smoothed γ is computed as:
    γ_k = β · g(‖F(z_k)‖) + (1 - β) · γ̄_{k-1}

where g(·) is any base γ function (from LS I–VII) and β ∈ (0, 1] is
the smoothing factor. When β = 1, this reduces to the base type.

# Fields
- `γ_bar::Float64`: Running EMA of γ values
"""
mutable struct SmoothedLSState
    γ_bar::Float64
end

SmoothedLSState() = SmoothedLSState(1.0)

function reset(s::SmoothedLSState)
    s.γ_bar = 1.0
end

"""
    compute_gamma(ls_type, Fz_norm, ψ₁, ψ₂, η₁_ls, η₂_ls, τ_blend)

Compute the scaling factor γ_k for the Armijo condition based on `ls_type`.

# Line search variants (Ibrahim, Alshahrani & Al-Homidan, JOTA 2026)
- `:constant`   (LS I):   γ_k = 1
- `:residual`   (LS II):  γ_k = ‖F(z)‖
- `:normalized` (LS III): γ_k = ‖F(z)‖ / (1 + ‖F(z)‖)
- `:blend`      (LS IV):  γ_k = τ + (1-τ)‖F(z)‖, where τ = τ_blend ∈ (0,1]
- `:capped`     (LS V):   γ_k = min(1, ‖F(z)‖)
- `:clipped`    (LS VI):  γ_k = clamp(‖F(z)‖, η₁_ls, η₂_ls)
- `:adaptive`   (LS VII): γ_k as LS VI (initial step handled externally)
- `:bounded`    (legacy): γ_k = min(ψ₁, ψ₂·‖F(z)‖)
"""
@inline function compute_gamma(ls_type::Symbol, Fz_norm::Float64,
                               ψ₁::Float64, ψ₂::Float64,
                               η₁_ls::Float64, η₂_ls::Float64,
                               τ_blend::Float64)
    if ls_type === :constant
        return 1.0
    elseif ls_type === :residual
        return Fz_norm
    elseif ls_type === :normalized
        return Fz_norm / (1.0 + Fz_norm)
    elseif ls_type === :blend
        return τ_blend + (1.0 - τ_blend) * Fz_norm
    elseif ls_type === :capped
        return min(1.0, Fz_norm)
    elseif ls_type === :clipped || ls_type === :adaptive
        return clamp(Fz_norm, η₁_ls, η₂_ls)
    elseif ls_type === :bounded
        return min(ψ₁, ψ₂ * Fz_norm)
    else
        error("Unknown ls_type: $ls_type. Valid: $LS_TYPES")
    end
end

"""
    armijo_linesearch(F, w, d, η, ρ, σ, ψ₁, ψ₂; kwargs...)

Step 4: Armijo-type line search.

Find the smallest nonnegative integer i such that α_k = η ρⁱ satisfies:

    -F(w_k + α_k d_k)ᵀ d_k ≥ σ α_k γ_k ‖d_k‖²

where the scaling γ_k depends on `ls_type`. See [`compute_gamma`](@ref)
for all variants.

# Keyword arguments
- `ls_type = :capped`: Line search variant (see `LS_TYPES`)
- `η₁_ls = 0.001`: Lower clipping bound (`:clipped`/`:adaptive`)
- `η₂_ls = 0.6`: Upper clipping bound (`:clipped`/`:adaptive`)
- `τ_blend = 0.5`: Blending parameter τ ∈ (0,1] (`:blend`)
- `β_smooth = 1.0`: EMA smoothing factor (1.0 = no smoothing)
- `smoothed_state = nothing`: `SmoothedLSState` for history-smoothed γ_k
- `maxiter = 100`: Maximum backtracking iterations

Returns: `(α_k, z_k, F_z_k, i, success)` - step size, trial point, F at trial point,
backtrack count, whether Armijo condition was satisfied
"""
function armijo_linesearch(F, w, d, η, ρ, σ, ψ₁, ψ₂;
                           ls_type::Symbol=:capped,
                           η₁_ls=0.001, η₂_ls=0.6,
                           τ_blend=0.5,
                           β_smooth=1.0,
                           smoothed_state=nothing,
                           maxiter=100)
    d_norm_sq = dot(d, d)
    use_smooth = β_smooth < 1.0 && smoothed_state !== nothing

    for i in 0:maxiter-1
        α = η * ρ^i
        z = w + α * d
        F_z = F(z)

        Fz_norm = norm(F_z)
        γ_k = compute_gamma(ls_type, Fz_norm, ψ₁, ψ₂, η₁_ls, η₂_ls, τ_blend)

        # Apply EMA smoothing: γ_k = β·g(‖F‖) + (1-β)·γ̄_{k-1}
        if use_smooth
            γ_k = β_smooth * γ_k + (1.0 - β_smooth) * smoothed_state.γ_bar
        end

        # Check Armijo condition: -F(z)ᵀd ≥ σ α γ_k ‖d‖²
        lhs = -dot(F_z, d)
        rhs = σ * α * γ_k * d_norm_sq

        if lhs >= rhs
            # Update smoothed state with accepted γ
            if use_smooth
                smoothed_state.γ_bar = γ_k
            end
            return α, z, F_z, i, true
        end
    end

    # Fallback: return last computed values
    α = η * ρ^(maxiter-1)
    z = w + α * d
    F_z = F(z)
    if use_smooth
        Fz_norm = norm(F_z)
        γ_k = compute_gamma(ls_type, Fz_norm, ψ₁, ψ₂, η₁_ls, η₂_ls, τ_blend)
        smoothed_state.γ_bar = β_smooth * γ_k + (1.0 - β_smooth) * smoothed_state.γ_bar
    end
    return α, z, F_z, maxiter-1, false
end

"""
    compute_projection_step(w, z, F_z)

Compute the projection step size ζ_k for Step 5.

    ζ_k = ⟨F(z_k), w_k - z_k⟩ / ‖F(z_k)‖²

Returns: ζ_k
"""
function compute_projection_step(w, z, F_z)
    F_z_norm_sq = dot(F_z, F_z)

    if F_z_norm_sq < 1e-14
        return 0.0
    end

    ζ_k = dot(F_z, w - z) / F_z_norm_sq
    return ζ_k
end
