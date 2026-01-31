# linesearch.jl
# Line search for MISTTDFPM Algorithm 1

"""
    armijo_linesearch(F, w, d, η, ρ, σ, ψ₁, ψ₂; maxiter=100)

Step 4: Armijo-type line search.

Find the smallest nonnegative integer i such that α_k = η ρⁱ satisfies:

    -F(w_k + α_k d_k)ᵀ d_k ≥ σ α_k ψ_k ‖d_k‖²

where ψ_k = min(ψ₁, ψ₂‖F(w_k + α_k d_k)‖).

Returns: (α_k, z_k, F_z_k, i) - step size, trial point, F at trial point, iteration count
"""
function armijo_linesearch(F, w, d, η, ρ, σ, ψ₁, ψ₂; maxiter=100)
    d_norm_sq = dot(d, d)

    for i in 0:maxiter-1
        α = η * ρ^i
        z = w + α * d
        F_z = F(z)

        # ψ_k = min(ψ₁, ψ₂‖F(z_k)‖)
        ψ_k = min(ψ₁, ψ₂ * norm(F_z))

        # Check Armijo condition: -F(z)ᵀd ≥ σ α ψ_k ‖d‖²
        lhs = -dot(F_z, d)
        rhs = σ * α * ψ_k * d_norm_sq

        if lhs >= rhs
            return α, z, F_z, i
        end
    end

    # Fallback: return last computed values with warning
    α = η * ρ^(maxiter-1)
    z = w + α * d
    F_z = F(z)
    @warn "Line search did not converge within $maxiter iterations"
    return α, z, F_z, maxiter-1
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
