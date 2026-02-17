# direction.jl
# Search direction computation for MISTTDFPM (Algorithm 1)
#
# Direction types:
#   :AF              — Amini-Faramarzi (paper formula)
#   :STT             — STTDFPM-style direction on w_k
#   :hybrid_spectral — STTDFPM spectral + AF three-term
#   :hybrid_threeterm — AF spectral + STTDFPM three-term
#   :AF_reg          — AF + r-regularization in s

const DIR_TYPES = (:AF, :STT, :hybrid_spectral, :hybrid_threeterm, :AF_reg)

"""
    DirectionParams

Parameters for search direction computation.
"""
struct DirectionParams
    α_min::Float64
    α_max::Float64
    κ::Float64
    ξ̄::Float64
    p_choice::Symbol
    dir_type::Symbol
    r::Float64         # Regularization: s += r·y (used by :STT, :hybrid_spectral, :AF_reg)
end

"""
    _select_p(choice, F_w, F_w_prev, d_prev, y)

Select the p_k vector based on the `choice` symbol.

Valid choices: `:F_w`, `:F_w_prev`, `:d_prev`, `:y`
"""
function _select_p(choice::Symbol, F_w, F_w_prev, d_prev, y)
    if choice === :F_w
        return copy(F_w)
    elseif choice === :F_w_prev
        return copy(F_w_prev)
    elseif choice === :d_prev
        return copy(d_prev)
    elseif choice === :y
        return copy(y)
    else
        error("Unknown p_choice :$choice. Valid: :F_w, :F_w_prev, :d_prev, :y")
    end
end

"""
    inertial_step(x, w_prev, τ_k, λ)

Step 2: Compute inertial extrapolation point.

    w_k = (1 - λ_k) x_k + λ_k w_{k-1}

where λ_k ∈ [0, λ̄_k] and λ̄_k = min(τ_k/‖x_k - w_{k-1}‖, λ).
"""
function inertial_step(x, w_prev, τ_k, λ)
    diff = x - w_prev
    diff_norm = norm(diff)

    if diff_norm > 0
        λ̄_k = min(τ_k / diff_norm, λ)
    else
        λ̄_k = λ
    end

    λ_k = λ̄_k
    w = (1 - λ_k) * x + λ_k * w_prev

    return w, λ_k
end

# =============================================================================
# Spectral coefficient computations
# =============================================================================

"""
    _spectral_AF(y, s, d_prev, α_min, α_max)

Amini-Faramarzi spectral coefficient.
v = y + γ·d_{k-1}, θ = clamp(vᵀs / vᵀv, α_min, α_max)
"""
function _spectral_AF(y, s, d_prev, α_min, α_max)
    d_prev_norm_sq = dot(d_prev, d_prev)
    γ = d_prev_norm_sq > 0 ? 1.0 + max(0.0, -dot(y, d_prev) / d_prev_norm_sq) : 1.0

    # v = y + γ * s
    v = y + γ * d_prev

    v_norm_sq = dot(v, v)
    if v_norm_sq > 0
        return clamp(dot(v, s) / v_norm_sq, α_min, α_max)
    else
        return (α_min + α_max) / 2
    end
end

"""
    _spectral_STT(y, s, α_min, α_max)

STTDFPM spectral coefficient (standard Barzilai-Borwein type).
θ = clamp(sᵀy / yᵀy, α_min, α_max)
"""
function _spectral_STT(y, s, α_min, α_max)
    y_norm_sq = dot(y, y)
    if y_norm_sq > 0
        return clamp(dot(s, y) / y_norm_sq, α_min, α_max)
    else
        return (α_min + α_max) / 2
    end
end

# =============================================================================
# Three-term structure computations
# =============================================================================

"""
    _threeterm_AF(F_w, F_w_prev, d_prev, p_prev, y, s, κ, ξ̄, p_choice, θ_k)

Amini-Faramarzi three-term structure.
d = -θ_k F(w) + β_k d_{k-1} + ξ_k·(Fᵀd/μ)·p_k
Returns (d, p_k).
"""
function _threeterm_AF(F_w, F_w_prev, d_prev, p_prev, y, s, κ, ξ̄, p_choice, θ_k)
    F_w_prev_norm_sq = dot(F_w_prev, F_w_prev)
    μ_k = max(κ * norm(d_prev) * norm(p_prev), F_w_prev_norm_sq)

    p_k = _select_p(p_choice, F_w, F_w_prev, d_prev, y)

    if μ_k < 1e-14
        return -θ_k * F_w, p_k
    end

    # Adaptive ξ_k
    p_k_norm_sq = dot(p_k, p_k)
    ξ_k = p_k_norm_sq > 0 ? min(ξ̄, max(0.0, dot(p_k, y - s) / p_k_norm_sq)) : 0.0

    # β_k and third-term coefficient
    Fd = dot(F_w, d_prev)
    Fp = dot(F_w, p_prev)
    p_prev_norm_sq = dot(p_prev, p_prev)

    β_k = Fp / μ_k - p_prev_norm_sq * Fd / (μ_k^2)
    coeff_third = ξ_k * Fd / μ_k

    d = -θ_k * F_w + β_k * d_prev + coeff_third * p_k
    return d, p_k
end

"""
    _threeterm_STT(F_w, F_w_prev, d_prev, y, κ, α_min, α_max, θ_k)

STTDFPM three-term structure.
d = -θ_k F(w) + β_k d_{k-1} - α_II·y
Returns (d, y) where y serves as p_k for state tracking.
"""
function _threeterm_STT(F_w, F_w_prev, d_prev, y, κ, θ_k)
    F_w_prev_norm_sq = dot(F_w_prev, F_w_prev)
    v_k = max(κ * norm(d_prev) * norm(y), F_w_prev_norm_sq)

    if v_k < 1e-14
        return -θ_k * F_w, copy(y)
    end

    β_k = dot(F_w, y) / v_k
    α_II = dot(F_w, d_prev) / v_k

    d = -θ_k * F_w + β_k * d_prev - α_II * y
    return d, copy(y)
end

# =============================================================================
# Main dispatch
# =============================================================================

"""
    compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params, p_prev)

Step 3: Compute the spectral three-term search direction.

For k = 0: d_0 = -F(w_0)

For k ≥ 1, the direction depends on `params.dir_type`:

| dir_type           | Spectral θ_k          | Three-term structure           |
|--------------------|-----------------------|--------------------------------|
| `:AF`              | v-based (AF paper)    | AF: β_k, ξ_k·p_k              |
| `:STT`             | y-based + r·y reg     | Simple: β_k·d - α_II·y        |
| `:hybrid_spectral` | y-based + r·y reg     | AF: β_k, ξ_k·p_k              |
| `:hybrid_threeterm`| v-based (AF paper)    | Simple: β_k·d - α_II·y        |
| `:AF_reg`          | v-based (AF paper)    | AF: β_k, ξ_k·p_k (s += r·y)  |

Returns: (d, θ_k, p_k)
"""
function compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params, p_prev)
    if k == 0
        return -F_w, 1.0, copy(F_w)  # p_0 = F(w_0) to activate three-term structure at k=1
    end

    y = F_w - F_w_prev                    # y_{k-1}
    s = w - w_prev                        # s_{k-1} (base, no regularization)

    dt = params.dir_type

    # --- Regularize s where needed ---
    s_reg = (dt === :STT || dt === :hybrid_spectral) ? s + params.r * y : s
    s_AF = (dt === :AF_reg) ? s + params.r * y : s

    # --- Spectral coefficient ---
    if dt === :AF || dt === :hybrid_threeterm || dt === :AF_reg
        θ_k = _spectral_AF(y, dt === :AF_reg ? s_AF : s, d_prev, params.α_min, params.α_max)
    else  # :STT, :hybrid_spectral
        θ_k = _spectral_STT(y, s_reg, params.α_min, params.α_max)
    end

    # --- Three-term structure ---
    if dt === :AF || dt === :hybrid_spectral || dt === :AF_reg
        s_for_xi = dt === :AF_reg ? s_AF : s
        d, p_k = _threeterm_AF(F_w, F_w_prev, d_prev, p_prev, y, s_for_xi,
            params.κ, params.ξ̄, params.p_choice, θ_k)
    else  # :STT, :hybrid_threeterm
        d, p_k = _threeterm_STT(F_w, F_w_prev, d_prev, y, params.κ, θ_k)
    end

    return d, θ_k, p_k
end
