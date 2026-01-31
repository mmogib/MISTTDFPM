# exact_projection.jl
# Exact projection onto convex sets for STTDFPM/ISTTDFPM
#
# Uses multiple dispatch on LazySets types:
# - Ball2: analytical projection
# - Hyperrectangle: component-wise clamping
# - Fallback: Frank-Wolfe with very small γ (near-exact)
#
# NOTE: Load via includes.jl, not directly.
#       Requires P() and Iterationcounter from conditionalGradient.jl.

"""
    exact_project(C::Ball2, v)

Exact projection of `v` onto the Euclidean ball `C`.
If `v ∈ C`, returns a copy of `v`; otherwise projects onto the boundary.
"""
function exact_project(C::Ball2, v)
    c = LazySets.center(C)
    r = C.radius
    d = v - c
    n = norm(d)
    return n <= r ? copy(v) : c + r * d / n
end

"""
    exact_project(C::Hyperrectangle, v)

Exact projection of `v` onto the hyperrectangle `C` via component-wise clamping.
"""
function exact_project(C::Hyperrectangle, v)
    return clamp.(v, low(C), high(C))
end

"""
    exact_project(C, v, it::Iterationcounter)

Fallback exact projection via Frank-Wolfe with very small tolerance γ ≈ 0.
Uses the inexact projection P() from conditionalGradient.jl with γ = 1e-10.

This is slow but correct for arbitrary convex sets (e.g., HPolyhedron).
"""
function exact_project(C, v, it::Iterationcounter)
    u = an_element(C)
    return P(C, u, v, 1e-10, it)
end
