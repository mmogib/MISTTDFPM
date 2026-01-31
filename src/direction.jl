# direction.jl
# Search direction computation for MISTTDFPM Algorithm 1

"""
    inertial_step(x_prev, x, τ_k, λ)

Step 2: Compute inertial extrapolation point.

    w_k = x_k + λ_k(x_k - x_{k-1})

where λ_k ∈ [0, λ̄_k] and λ̄_k = min(τ_k/‖x_k - x_{k-1}‖, λ).
"""
function inertial_step(x_prev, x, τ_k, λ)
    diff = x - x_prev
    diff_norm = norm(diff)

    if diff_norm > 0
        λ̄_k = min(τ_k / diff_norm, λ)
    else
        λ̄_k = λ
    end

    # Use λ_k = λ̄_k (could also randomize in [0, λ̄_k])
    λ_k = λ̄_k
    w = x + λ_k * diff

    return w, λ_k
end

"""
    compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params)

Step 3: Compute the spectral three-term search direction.

For k = 0:
    d_0 = -F(w_0)

For k ≥ 1:
    d_k = -θ_k F(w_k) + β_k d_{k-1} + α_k y_{k-1}

Parameters in `params`:
- α_min, α_max: spectral parameter bounds
- κ: denominator parameter for μ_k
- t̄: bound on t_k
- t: function t(k) → t_k ∈ [0, t̄)

Returns: (d, θ_k) - the direction and spectral parameter
"""
function compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params)
    # First iteration: simple negative gradient direction
    if k == 0
        return -F_w, 1.0
    end

    α_min = params.α_min
    α_max = params.α_max
    κ = params.κ
    t̄ = params.t̄

    # Compute ingredients
    y = F_w - F_w_prev                    # y_{k-1} = F(w_k) - F(w_{k-1})
    s = w - w_prev                        # s_{k-1} = w_k - w_{k-1}

    # γ_{k-1} = 1 + max(0, -⟨y_{k-1}, d_{k-1}⟩ / ‖F(w_{k-1})‖²)
    F_w_prev_norm_sq = dot(F_w_prev, F_w_prev)
    if F_w_prev_norm_sq > 0
        γ = 1.0 + max(0.0, -dot(y, d_prev) / F_w_prev_norm_sq)
    else
        γ = 1.0
    end

    # v_{k-1} = y_{k-1} + γ_{k-1} d_{k-1}
    v = y + γ * d_prev

    # Spectral parameter θ_k = P_{[α_min, α_max]}(v_{k-1}ᵀs_{k-1} / v_{k-1}ᵀv_{k-1})
    v_norm_sq = dot(v, v)
    if v_norm_sq > 0
        θ_k = clamp(dot(v, s) / v_norm_sq, α_min, α_max)
    else
        θ_k = (α_min + α_max) / 2  # Default to midpoint
    end

    # μ_k = max(κ‖d_{k-1}‖‖y_{k-1}‖, ‖F(w_{k-1})‖²)
    μ_k = max(κ * norm(d_prev) * norm(y), F_w_prev_norm_sq)

    # Safeguard against division by zero
    if μ_k < 1e-14
        return -θ_k * F_w, θ_k
    end

    # t_k ∈ [0, t̄), evaluated from params.t(k) and clamped
    t_k = clamp(params.t(k), 0.0, params.t̄)

    # Compute β_k and α_k 
    Fd = dot(F_w, d_prev)
    Fy = dot(F_w, y)
    y_norm_sq = dot(y, y)

    # β_k = θ_k * ⟨F(w_k), y_{k-1}⟩/μ_k - ‖y_{k-1}‖² * ⟨F(w_k), d_{k-1}⟩/μ_k²
    β_k = θ_k * Fy / μ_k - y_norm_sq * Fd / (μ_k^2)

    # α_k = t_k * θ_k * ⟨F(w_k), d_{k-1}⟩/μ_k
    α_k = t_k * θ_k * Fd / μ_k

    # d_k = -θ_k F(w_k) + β_k d_{k-1} + α_k y_{k-1}
    d = -θ_k * F_w + β_k * d_prev + α_k * y

    return d, θ_k
end
