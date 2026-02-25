# problems.jl
# Test problems for MISTTDFPM Algorithm 1
#
# Each problem defines:
#   - F: the nonlinear mapping F: ℝⁿ → ℝⁿ
#   - C: the constraint set (LazySets compatible)
#   - x0: default initial point
#   - x_star (optional): known solution for verification
#
# NOTE: Dependencies loaded via deps.jl

# =============================================================================
# Nonlinear Functions F: ℝⁿ → ℝⁿ
# =============================================================================

"""
    ExponentialI(x)

F_i(x) = exp(x_i) - 1

Solution: x* = 0
Properties: monotone, smooth, separable
Constraint: ℝⁿ₊ or ‖x‖ ≤ 1 (unit ball)

Source: Problem 5.2 in
Zhou, Weijun, and Donghui Li, "Limited memory BFGS method for nonlinear
monotone equations", Journal of Computational Mathematics, 25(1), 2007, 89–96.

See also: Example 4.1 in
Wang, C., Wang, Y. & Xu, C., "A projection method for a system of nonlinear
monotone equations with convex constraints",
Mathematical Methods of Operations Research, 66, 2007, 33–46.
https://doi.org/10.1007/s00186-006-0140-y
"""
ExponentialI(x) = exp.(x) .- 1.0

"""
    ExponentialIII(x)

F_i(x) = (i/10)(1 - x_i² - exp(-x_i²))  for i = 1,…,n-1
F_n(x) = (n/10)(1 - exp(-x_n²))

Solution: Unknown
Properties: monotone, smooth, coupled (last component)
Constraint: ℝⁿ₊

Source: Problem 3 in Appendix,
La Cruz, William & Raydan, Marcos, "Nonmonotone Spectral Methods for
Large-Scale Nonlinear Systems", Optimization Methods and Software, 18(5),
2003, 583–599.
https://doi.org/10.1080/10556780310001610493
"""
function ExponentialIII(x)
    n = length(x)
    X2 = x .^ 2
    Ii = [i / 10 for i in 1:n]
    Y = vcat(
        X2[1:end-1] .+ exp.(-X2[1:end-1]),
        exp(-X2[end])
    )
    Ii .* (1.0 .- Y)
end

"""
    SmoothSine(x)

F_i(x) = 2x_i - sin(x_i)

Solution: x* = 0
Properties: monotone, smooth, separable
Constraint: ℝⁿ₊ or {x ≥ -2}

Source: Problem 2 in
Zhou, Weijun, and Donghui Li, "Limited memory BFGS method for nonlinear
monotone equations", Journal of Computational Mathematics, 25(1), 2007, 89–96.

See also: Modified Problem 1 in
Zhou, W.J. & Li, D.H., "A globally convergent BFGS method for nonlinear
monotone equations without any merit functions",
Mathematics of Computation, 77(264), 2008, 2231–2240.
(projected on {x ≥ -2})
"""
SmoothSine(x) = 2.0 .* x .- sin.(x)

"""
    NonsmoothSine(x)

F_i(x) = 2x_i - sin(|x_i|)

Solution: x* = 0
Properties: monotone, nonsmooth (at x = 0), separable
Constraint: ℝⁿ₊

Source: Problem 1 in
Zhou, Weijun, and Donghui Li, "Limited memory BFGS method for nonlinear
monotone equations", Journal of Computational Mathematics, 25(1), 2007, 89–96.

See also:
Zhang, Li & Zhou, Weijun, "Spectral gradient projection method for solving
nonlinear monotone equations", Journal of Computational and Applied
Mathematics, 196(2), 2006, 478–484.
https://doi.org/10.1016/j.cam.2005.10.002
"""
NonsmoothSine(x) = 2.0 .* x .- sin.(abs.(x))

"""
    ModifiedNonsmoothSine(x)

F_i(x) = x_i - sin(|x_i - 1|)

Solution: Unknown
Properties: monotone, nonsmooth (at x = 1), separable
Constraint: C = {x ∈ ℝⁿ | ∑x_i ≤ n, x_i ≥ -1}

Source: Problem 2 in
Yu, Zhensheng, Lin, Ji, Sun, Jing, Xiao, Yunhai, Liu, Liying & Li, Zhanhui,
"Spectral gradient projection method for monotone nonlinear equations with
convex constraints", Applied Numerical Mathematics, 59(10), 2009, 2416–2423.
https://doi.org/10.1016/j.apnum.2009.04.004

Modified from Problem 1 in
Zhang, Li & Zhou, Weijun, "Spectral gradient projection method for solving
nonlinear monotone equations", Journal of Computational and Applied
Mathematics, 196(2), 2006, 478–484.
https://doi.org/10.1016/j.cam.2005.10.002

See also: [`ModifiedNonsmoothSine2`](@ref)
"""
ModifiedNonsmoothSine(x) = x .- sin.(abs.(x .- 1.0))

"""
    ModifiedNonsmoothSine2(x)

F_i(x) = x_i - sin(|x_i| - 1)

Solution: Unknown
Properties: monotone, nonsmooth (at x = 0), separable
Constraint: C = {x ∈ ℝⁿ | ∑x_i ≤ n, x_i ≥ -1}

Source: Problem 2 in
Gao, P. & He, C., "An efficient three-term conjugate gradient method for
nonlinear monotone equations with convex constraints",
Calcolo, 55, 53, 2018.
https://doi.org/10.1007/s10092-018-0291-2

Modified from Problem 1 in
Zhang, Li & Zhou, Weijun, "Spectral gradient projection method for solving
nonlinear monotone equations", Journal of Computational and Applied
Mathematics, 196(2), 2006, 478–484.
https://doi.org/10.1016/j.cam.2005.10.002

See also: [`ModifiedNonsmoothSine`](@ref)
"""
ModifiedNonsmoothSine2(x) = x .- sin.(abs.(x) .- 1.0)

"""
    PolynomialI(x)

F_i(x) = 4x_i + (x_{i+1} - 2x_i) - x_{i+1}²/3   for i = 1,…,n-1
F_n(x) = 4x_n + (x_{n-1} - 2x_n) - x_{n-1}²/3

Solution: Unknown
Properties: monotone, smooth, coupled (tridiagonal)
Constraint: ℝⁿ₊

Source: Problem 9 in
Sabi'u, J., Shah, A., Waziri, M.Y. & Dauda, M.K., "A new hybrid approach
for solving large-scale monotone nonlinear equations",
Journal of Mathematical and Fundamental Sciences, 52(1), 2020, 17–26.
https://doi.org/10.5614/j.math.fund.sci.2020.52.1.2
"""
function PolynomialI(x)
    n = length(x)
    vcat(
        4.0 .* x[1:end-1] .+ (x[2:end] .- 2.0 .* x[1:end-1]) .- ((x[2:end] .^ 2) ./ 3.0),
        4.0 * x[end] + (x[end-1] - 2.0 * x[end]) - x[end-1]^2 / 3.0
    )
end

"""
    PolynomialSineCosine(x)

F_i(x) = x_i cos(x_i - 1/n)(sin(x_i) - 1 - (x_i - 1)² - (1/n)∑x_j)

Solution: Unknown
Properties: monotone, smooth, coupled (via ∑x_j term)
Constraint: [0, ∞) or [-1, ∞)

Source: Problem 4.6 in
Sabi'u, Jamilu, Shah, Abdullah, Stanimirović, Predrag S., Ivanov, Branislav
& Waziri, Mohammed Yusuf, "Modified optimal Perry conjugate gradient method
for solving system of monotone equations with applications",
Applied Numerical Mathematics, 184, 2023, 431–445.
https://doi.org/10.1016/j.apnum.2022.10.016
"""
function PolynomialSineCosine(x)
    n = length(x)
    N = 1.0 / n
    s = N * sum(x)
    x .* cos.(x .- N) .* (sin.(x) .- 1.0 .- (x .- 1.0) .^ 2 .- s)
end

"""
    ExponentialSineCosine(x)

F_i(x) = exp(x_i)² + 3sin(x_i)cos(x_i) - 1

Solution: Unknown
Properties: monotone, smooth, separable
Constraint: ℝⁿ₊

Source: Problem 1 in
Gao, P. & He, C., "An efficient three-term conjugate gradient method for
nonlinear monotone equations with convex constraints",
Calcolo, 55, 53, 2018.
https://doi.org/10.1007/s10092-018-0291-2
"""
ExponentialSineCosine(x) = (exp.(x)) .^ 2 .+ 3.0 .* sin.(x) .* cos.(x) .- 1.0

"""
    ModifiedTrigI(x)

F_1(x) = x_1 + sin(x_1) - 1
F_i(x) = -x_{i-1} + 2x_i + sin(x_i) - 1   for i = 2,…,n-1
F_n(x) = x_n + sin(x_n) - 1

Solution: Unknown
Properties: monotone, smooth, coupled (tridiagonal)
Constraint: {x ≥ -3}

Source: Problem 4.2 in
Zheng, Li, Yang, Lei & Liang, Yong, "A conjugate gradient projection method
for solving equations with convex constraints",
Journal of Computational and Applied Mathematics, 375, 2020, 112781.
https://doi.org/10.1016/j.cam.2020.112781

Modified from Problem 3 in
Zhou, Weijun, and Donghui Li, "Limited memory BFGS method for nonlinear
monotone equations", Journal of Computational Mathematics, 25(1), 2007, 89–96.

See also: [`ModifiedTrigII`](@ref)
"""
function ModifiedTrigI(x)
    n = length(x)
    vcat(
        x[1] + sin(x[1]) - 1.0,
        -x[1:end-2] .+ 2.0 .* x[2:end-1] .+ sin.(x[2:end-1]) .- 1.0,
        x[end] + sin(x[end]) - 1.0
    )
end

"""
    ModifiedTrigII(x)

F_1(x) = x_1 + sin(x_1) - 1
F_i(x) = -x_{i-1} + 2x_i + sin(x_i) - 1   for i = 2,…,n-1
F_n(x) = x_n + sin(x_n) - 1

Note: Currently identical to [`ModifiedTrigI`](@ref). Placeholder for a
variant with different coefficients or structure.

Solution: Unknown
Properties: monotone, smooth, coupled (tridiagonal)
Constraint: {x ≥ -3}

See also: [`ModifiedTrigI`](@ref)
"""
function ModifiedTrigII(x)
    n = length(x)
    vcat(
        x[1] + sin(x[1]) - 1.0,
        -x[1:end-2] .+ 2.0 .* x[2:end-1] .+ sin.(x[2:end-1]) .- 1.0,
        x[end] + sin(x[end]) - 1.0
    )
end

"""
    ModifiedTridiagonal(x)

F_1(x) = x_1 - exp(cos((x_1 + x_2)/(n+1)))
F_i(x) = -x_i - exp(cos((x_{i-1} + x_i + x_{i+1})/(n+1)))   for i = 2,…,n-1
F_n(x) = x_n - exp(cos((x_{n-1} + x_n)/(n+1)))

Solution: Unknown
Properties: monotone, smooth, coupled (tridiagonal)
Constraint: C = {x ∈ ℝⁿ | ∑x_i ≤ n, x_i ≥ 0}

Source: Problem 4.4 in
Zheng, Li, Yang, Lei & Liang, Yong, "A conjugate gradient projection method
for solving equations with convex constraints",
Journal of Computational and Applied Mathematics, 375, 2020, 112781.
https://doi.org/10.1016/j.cam.2020.112781

Modified from Problem 10 in
Bing, Y. & Lin, G., "An efficient implementation of Merrill's method for
sparse or partially separable systems of nonlinear equations",
SIAM Journal on Optimization, 1(2), 1991, 206–221.
"""
function ModifiedTridiagonal(x)
    n = length(x)
    vcat(
        x[1] - exp(cos((x[1] + x[2]) / (n + 1))),
        -x[2:end-1] .- exp.(cos.((x[1:end-2] .+ x[2:end-1] .+ x[3:end]) ./ (n + 1))),
        x[end] - exp(cos((x[end-1] + x[end]) / (n + 1)))
    )
end

"""
    Logarithmic(x)

F_i(x) = log(x_i + 1) - x_i/n

Solution: Unknown
Properties: monotone, smooth, separable
Constraint: {x ≥ -1} (requires x > -1 for log)

Source: Problem 10 in Appendix,
La Cruz, William & Raydan, Marcos, "Nonmonotone Spectral Methods for
Large-Scale Nonlinear Systems", Optimization Methods and Software, 18(5),
2003, 583–599.
https://doi.org/10.1080/10556780310001610493

See also: Problem 4.5 in
Zheng, Li, Yang, Lei & Liang, Yong, "A conjugate gradient projection method
for solving equations with convex constraints",
Journal of Computational and Applied Mathematics, 375, 2020, 112781.
https://doi.org/10.1016/j.cam.2020.112781

See also: [`NonsmoothLogarithmic`](@ref)
"""
Logarithmic(x) = log.(x .+ 1.0) .- (x ./ length(x))

"""
    NonsmoothLogarithmic(x)

F_i(x) = log(|x_i| + 1) - x_i/n

Solution: Unknown
Properties: monotone, nonsmooth (at x = 0), separable
Constraint: [0, ∞) or [-1, ∞)

Source: Modified Problem 4.2 in
Sabi'u, Jamilu, Shah, Abdullah, Stanimirović, Predrag S., Ivanov, Branislav
& Waziri, Mohammed Yusuf, "Modified optimal Perry conjugate gradient method
for solving system of monotone equations with applications",
Applied Numerical Mathematics, 184, 2023, 431–445.
https://doi.org/10.1016/j.apnum.2022.10.016

Origin: Problem 10 in Appendix,
La Cruz, William & Raydan, Marcos, "Nonmonotone Spectral Methods for
Large-Scale Nonlinear Systems", Optimization Methods and Software, 18(5),
2003, 583–599.
https://doi.org/10.1080/10556780310001610493

See also: [`Logarithmic`](@ref)
"""
NonsmoothLogarithmic(x) = log.(abs.(x) .+ 1.0) .- (x ./ length(x))

"""
    ARWHEADGrad(x)

Gradient of the ARWHEAD objective function:
  f(x) = ∑_{i=1}^{n-1} (-4x_i + 3) + ∑_{i=1}^{n-1} (x_i² + x_n²)²

∇f_i(x) = -4 + 4x_i(x_i² + x_n²)         for i = 1,…,n-1
∇f_n(x) = 4x_n ∑_{i=1}^{n-1} (x_i² + x_n²)

Solution: x* = (1, 1, …, 1, 0) with f(x*) = 0
Properties: smooth, coupled (arrowhead sparsity pattern)
Constraint: ‖x‖ ≤ 1 (unit ball) or unconstrained

Source: CUTEst test set, classification OUR2-AN-V-0.
SIF: https://bitbucket.org/optrove/sif/raw/HEAD/ARWHEAD.SIF
"""
function ARWHEADGrad(x)
    n = length(x)
    vcat(
        -4.0 .+ 4.0 .* x[1:end-1] .* (x[1:end-1] .^ 2 .+ x[end]^2),
        4.0 * x[end] * sum(x[1:end-1] .^ 2 .+ x[end]^2)
    )
end

"""
    ENGVAL1Grad(x)

Gradient of the ENGVAL1 objective function:
  f(x) = ∑_{i=1}^{n-1} (x_i² + x_{i+1}²)² + ∑_{i=1}^{n-1} (-4x_i + 3)

∇f_1(x)   = 4(x_1(x_1² + x_2²) - 1)
∇f_i(x)   = 4(x_i(x_{i-1}² + 2x_i² + x_{i+1}²) - 1)   for i = 2,…,n-1
∇f_n(x)   = 4x_n(x_{n-1}² + x_n²)

Solution: Unknown
Properties: smooth, coupled (tridiagonal sparsity)
Constraint: ‖x‖ ≤ 1 (unit ball) or unconstrained

Source: CUTEst test set, classification OUR2-AN-V-0.
SIF: https://bitbucket.org/optrove/sif/raw/HEAD/ENGVAL1.SIF
"""
function ENGVAL1Grad(x)
    X2 = x .^ 2
    n = length(x)
    vcat(
        4.0 * (x[1] * (X2[1] + X2[2]) - 1.0),
        4.0 .* (x[2:end-1] .* (X2[1:end-2] .+ 2.0 .* X2[2:end-1] .+ X2[3:end]) .- 1.0),
        4.0 * x[end] * (X2[end-1] + X2[end])
    )
end

"""
    PENALTY1Grad(x)

Gradient of the PENALTY1 objective function:
  f(x) = ∑_{i=1}^n a(x_i - 1)² + (∑_{i=1}^n x_i² - 1/4)²   where a = 10⁻⁵

∇f_i(x) = 2a(x_i - 1) + 4(∑x_j² - 1/4)x_i

Solution: Unknown (sum-of-squares problem)
Properties: smooth, coupled (via ∑x_j² term), dense Hessian
Constraint: ‖x‖ ≤ 1 (unit ball) or unconstrained

Source: CUTEst test set, classification SUR2-AN-V-0.
SIF: https://bitbucket.org/optrove/sif/raw/HEAD/PENALTY1.SIF
"""
function PENALTY1Grad(x)
    t = sum(x .^ 2)
    c = 1e-5
    2.0 .* c .* (x .- 1.0) .+ 4.0 .* (t - 0.25) .* x
end

"""
    DIXON3DQGrad(x)

Gradient of the DIXON3DQ objective function:
  f(x) = (x_1 - 1)² + ∑_{i=2}^{n-1} (x_i - x_{i+1})² + (x_n - 1)²

∇f_1(x) = 2(x_1 - 1)
∇f_2(x) = 2(x_2 - x_3)
∇f_i(x) = 2(2x_i - x_{i-1} - x_{i+1})   for i = 3,…,n-1
∇f_n(x) = 2(2x_n - x_{n-1} - 1)

Solution: x* = (1, 1, …, 1) with f(x*) = 0
Properties: quadratic, smooth, coupled (tridiagonal)
Constraint: ‖x‖ ≤ 1 (unit ball) or unconstrained

Source: CUTEst test set, classification QUR2-AN-V-0.
SIF: https://bitbucket.org/optrove/sif/raw/HEAD/DIXON3DQ.SIF
"""
function DIXON3DQGrad(x)
    n = length(x)
    vcat(
        2.0 * (x[1] - 1.0),
        2.0 * (x[2] - x[3]),
        2.0 .* (2.0 .* x[3:n-1] .- x[2:n-2] .- x[4:n]),
        2.0 * (2.0 * x[n] - x[n-1] - 1.0)
    )
end


# =============================================================================
# TriangleSet: Lightweight simplex-like constraint set
# =============================================================================

"""
    TriangleSet{T} <: LazySet{T}

Simplex-like set: C = {x ∈ ℝⁿ : xᵢ ≥ lower ∀i, ∑xᵢ ≤ β}.

Replaces `HPolyhedron` for triangle/simplex constraints, providing:
- O(n) support vector (`σ`)
- O(n) membership test (`∈`)
- O(n log n) exact projection via Michelot's algorithm

Requires `n * lower ≤ β` for the set to be nonempty.
"""
struct TriangleSet{T<:Real} <: LazySet{T}
    n::Int
    lower::T
    β::T

    function TriangleSet(n::Int, lower::T, β::T) where {T<:Real}
        @assert n * lower ≤ β "TriangleSet is empty: n*lower = $(n*lower) > β = $β"
        new{T}(n, lower, β)
    end
end

TriangleSet(n::Int, lower::Real, β::Real) = TriangleSet(n, Float64(lower), Float64(β))

function LazySets.dim(C::TriangleSet)
    return C.n
end

"""
    Base.in(x::AbstractVector, C::TriangleSet)

Membership test: x ∈ C iff all xᵢ ≥ lower and ∑xᵢ ≤ β.
"""
function Base.in(x::AbstractVector, C::TriangleSet)
    length(x) == C.n || return false
    all(xi >= C.lower for xi in x) && sum(x) ≤ C.β + eps(C.β)
end

"""
    LazySets.an_element(C::TriangleSet)

Return a feasible point in the set. Uses x = (lower, lower, …, lower).
"""
function LazySets.an_element(C::TriangleSet)
    fill(C.lower, C.n)
end

"""
    LazySets.σ(d::AbstractVector, C::TriangleSet)

Support vector: argmax{d⋅x : x ∈ C}.

Analytical O(n) computation:
- Start with x = (lower, …, lower)
- Allocate remaining budget β - n*lower to the component with largest dᵢ (if dᵢ > 0)
"""
function LazySets.σ(d::AbstractVector, C::TriangleSet)
    n = C.n
    budget = C.β - n * C.lower
    s = fill(C.lower, n)
    j = argmax(d)
    if d[j] > 0
        s[j] += budget
    end
    return s
end

"""
    simplex_project(v::AbstractVector, C::TriangleSet)

Exact projection of `v` onto `C = {x : x ≥ lower, ∑x ≤ β}` using
Michelot's O(n log n) algorithm.

Reference: Duchi et al. (2008), "Efficient projections onto the ℓ₁-ball
for learning in high dimensions", ICML.
Also: Michelot, C. (1986), "A finite algorithm for finding the projection
of a point onto the canonical simplex of ℝⁿ", JOTA.
"""
function simplex_project(v::AbstractVector, C::TriangleSet)
    n = C.n
    lower = C.lower
    β = C.β
    B = β - n * lower

    # Shift to standard form: y = v - lower, project onto {y ≥ 0, ∑y ≤ B}
    y = v .- lower

    # Clamp negatives
    y_plus = max.(y, 0.0)

    # If already feasible, just clamp and return
    if sum(y_plus) ≤ B
        return y_plus .+ lower
    end

    # Need to project onto {y ≥ 0, ∑y = B} (sum constraint is active)
    # Michelot/Duchi algorithm: sort, find threshold, soft-threshold
    sorted = sort(y, rev=true)
    cumsum_sorted = cumsum(sorted)

    ρ = 0
    for j in 1:n
        if sorted[j] - (cumsum_sorted[j] - B) / j > 0
            ρ = j
        end
    end

    τ = (cumsum_sorted[ρ] - B) / ρ
    result = max.(y .- τ, 0.0)

    return result .+ lower
end

"""
    exact_project(C::TriangleSet, v)

Exact projection onto TriangleSet via Michelot's O(n log n) algorithm.
"""
function exact_project(C::TriangleSet, v)
    simplex_project(v, C)
end

"""
    exact_project(C::TriangleSet, v, it::Iterationcounter)

Exact projection onto TriangleSet (ignores iteration counter).
"""
function exact_project(C::TriangleSet, v, it::Iterationcounter)
    simplex_project(v, C)
end

# =============================================================================
# Constraint Set Factories
# =============================================================================

"""
    box_nonnegative(n; radius=1e6)

Create a bounded approximation of the nonnegative orthant {x : x ≥ 0}.
Uses a large hyperrectangle [0, radius]ⁿ.
"""
function box_nonnegative(n; radius=1e6)
    Hyperrectangle(fill(radius / 2, n), fill(radius / 2, n))
end

"""
    box_lower_bounded(n, lower; radius=1e6)

Create a bounded approximation of {x : x ≥ lower}.
Uses a hyperrectangle [lower, lower + radius]ⁿ.
"""
function box_lower_bounded(n, lower; radius=1e6)
    center = fill(lower + radius / 2, n)
    rad = fill(radius / 2, n)
    Hyperrectangle(center, rad)
end

"""
    unit_ball(n)

Create the unit Euclidean ball {x : ‖x‖ ≤ 1}.
"""
unit_ball(n) = Ball2(zeros(n), 1.0)

"""
    scaled_ball(n, radius)

Create a Euclidean ball {x : ‖x‖ ≤ radius}.
"""
scaled_ball(n, radius) = Ball2(zeros(n), radius)

"""
    triangle_set(n; lower=0.0, β=nothing)

Create the triangle/simplex-like set {x : x ≥ lower, ∑x ≤ β}.
If β is nothing, uses β = n.

Returns a `TriangleSet` with O(n log n) projection and O(n) support vector.
"""
function triangle_set(n; lower=0.0, β=nothing)
    β_val = β === nothing ? Float64(n) : Float64(β)
    TriangleSet(n, Float64(lower), β_val)
end


# =============================================================================
# Test Problem Definitions
# =============================================================================

"""
Simple container for test problems.
"""
struct Problem
    name::String
    F::Function
    C::LazySet
    x0::Vector{Float64}
    x_star::Union{Vector{Float64},Nothing}
end

Problem(name, F, C, x0) = Problem(name, F, C, x0, nothing)

# Accessor functions
get_name(p::Problem) = p.name
get_F(p::Problem) = p.F
get_C(p::Problem) = p.C
get_x0(p::Problem) = p.x0
get_solution(p::Problem) = p.x_star
get_dimension(p::Problem) = length(p.x0)


# =============================================================================
# Problem Constructors
# =============================================================================

"""
    exponential_ball(n)

[`ExponentialI`](@ref) on the unit ball: F(x) = exp(x) - 1, C = {x : ‖x‖ ≤ 1}.
x₀ = 0.5·1/√n (on the ball boundary, away from origin).
Solution: x* = 0.
"""
function exponential_ball(n)
    Problem(
        "Exponential-Ball",
        ExponentialI,
        unit_ball(n),
        0.5 * ones(n) / sqrt(n),  # On the ball, away from origin
        zeros(n)
    )
end

"""
    exponential_box(n)

[`ExponentialI`](@ref) on the nonnegative orthant: F(x) = exp(x) - 1, C = {x ≥ 0}.
x₀ = (1,…,1).
Solution: x* = 0.
"""
function exponential_box(n)
    Problem(
        "Exponential-Box",
        ExponentialI,
        box_nonnegative(n),
        ones(n),
        zeros(n)
    )
end

"""
    exponential_iii_box(n)

[`ExponentialIII`](@ref) on the nonnegative orthant: C = {x ≥ 0}.
x₀ = (1,…,1).
"""
function exponential_iii_box(n)
    Problem(
        "ExponentialIII-Box",
        ExponentialIII,
        box_nonnegative(n),
        ones(n),
        nothing
    )
end

"""
    smooth_sine_box(n)

[`SmoothSine`](@ref) on the nonnegative orthant: F(x) = 2x - sin(x), C = {x ≥ 0}.
x₀ = (1,…,1).
Solution: x* = 0.
"""
function smooth_sine_box(n)
    Problem(
        "SmoothSine-Box",
        SmoothSine,
        box_nonnegative(n),
        ones(n),
        zeros(n)
    )
end

"""
    nonsmooth_sine_triangle(n)

[`NonsmoothSine`](@ref) on triangle set: F(x) = 2x - sin(|x|), C = {x ≥ 0, ∑x ≤ n}.
x₀ = (1,…,1).
Solution: x* = 0.
"""
function nonsmooth_sine_triangle(n)
    Problem(
        "NonsmoothSine-Triangle",
        NonsmoothSine,
        triangle_set(n; lower=0.0),
        ones(n),
        zeros(n)
    )
end

"""
    modified_nonsmooth_sine_triangle(n)

[`ModifiedNonsmoothSine`](@ref) on triangle set: F(x) = x - sin(|x-1|),
C = {x ∈ ℝⁿ | x ≥ -1, ∑x ≤ n}.
x₀ = (1,…,1).
"""
function modified_nonsmooth_sine_triangle(n)
    Problem(
        "ModifiedNonsmoothSine-Triangle",
        ModifiedNonsmoothSine,
        triangle_set(n; lower=-1.0),
        ones(n),
        nothing
    )
end

"""
    polynomial_i_box(n)

[`PolynomialI`](@ref) on the nonnegative orthant: C = {x ≥ 0}.
x₀ = (1,…,1).
"""
function polynomial_i_box(n)
    Problem(
        "PolynomialI-Box",
        PolynomialI,
        box_nonnegative(n),
        ones(n),
        nothing
    )
end

"""
    logarithmic_box(n)

[`Logarithmic`](@ref) on {x ≥ -1}: F(x) = log(x+1) - x/n, C = {x ≥ -1 + 10⁻⁶}.
Lower bound shifted slightly above -1 to avoid log(0).
x₀ = (1,…,1).
"""
function logarithmic_box(n)
    Problem(
        "Logarithmic-Box",
        Logarithmic,
        box_lower_bounded(n, -1.0 + 1e-6),  # Slightly above -1 to avoid log(0)
        ones(n),
        nothing
    )
end

"""
    modified_trig_i_box(n)

[`ModifiedTrigI`](@ref) on lower-bounded box: C = {x ≥ -3}.
x₀ = (1,…,1).
"""
function modified_trig_i_box(n)
    Problem(
        "ModifiedTrigI-Box",
        ModifiedTrigI,
        box_lower_bounded(n, -3.0),
        ones(n),
        nothing
    )
end

"""
    modified_tridiagonal_triangle(n)

[`ModifiedTridiagonal`](@ref) on triangle set: C = {x ∈ ℝⁿ | x ≥ 0, ∑x ≤ 1}.
x₀ = (1,…,1).
"""
function modified_tridiagonal_triangle(n)
    Problem(
        "ModifiedTridiagonal-Triangle",
        ModifiedTridiagonal,
        triangle_set(n; lower=0.0, β=1.0),
        ones(n),
        nothing
    )
end

"""
    arwhead_ball(n)

[`ARWHEADGrad`](@ref) on the unit ball: C = {x : ‖x‖ ≤ 1}.
x₀ = 0.5·1/√n (on the ball boundary).
"""
function arwhead_ball(n)
    Problem(
        "ARWHEAD-Ball",
        ARWHEADGrad,
        unit_ball(n),
        0.5 * ones(n) / sqrt(n),
        nothing
    )
end

"""
    modified_nonsmooth_sine2_triangle(n)

[`ModifiedNonsmoothSine2`](@ref) on triangle set: F(x) = x - sin(|x| - 1),
C = {x ∈ ℝⁿ | x ≥ -1, ∑x ≤ n}.
x₀ = (1,…,1).
"""
function modified_nonsmooth_sine2_triangle(n)
    Problem(
        "ModifiedNonsmoothSine2-Triangle",
        ModifiedNonsmoothSine2,
        triangle_set(n; lower=-1.0),
        ones(n),
        nothing
    )
end

"""
    nonsmooth_logarithmic_box(n)

[`NonsmoothLogarithmic`](@ref) on the nonnegative orthant: F(x) = log(|x|+1) - x/n, C = {x ≥ 0}.
x₀ = (1,…,1).
"""
function nonsmooth_logarithmic_box(n)
    Problem(
        "NonsmoothLogarithmic-Box",
        NonsmoothLogarithmic,
        box_nonnegative(n),
        ones(n),
        nothing
    )
end

"""
    engval1_ball(n)

[`ENGVAL1Grad`](@ref) on the unit ball: C = {x : ‖x‖ ≤ 1}.
x₀ = 0.5·1/√n (on the ball boundary).
"""
function engval1_ball(n)
    Problem(
        "ENGVAL1-Ball",
        ENGVAL1Grad,
        unit_ball(n),
        0.5 * ones(n) / sqrt(n),
        nothing
    )
end

"""
    penalty1_ball(n)

[`PENALTY1Grad`](@ref) on the unit ball: C = {x : ‖x‖ ≤ 1}.
x₀ = 0.5·1/√n (on the ball boundary).
"""
function penalty1_ball(n)
    Problem(
        "PENALTY1-Ball",
        PENALTY1Grad,
        unit_ball(n),
        0.5 * ones(n) / sqrt(n),
        nothing
    )
end

"""
    dixon3dq_ball(n)

[`DIXON3DQGrad`](@ref) on the unit ball: C = {x : ‖x‖ ≤ 1}.
x₀ = 0.5·1/√n (on the ball boundary).
Note: x* = (1,…,1) is outside the unit ball for n > 1.
"""
function dixon3dq_ball(n)
    Problem(
        "DIXON3DQ-Ball",
        DIXON3DQGrad,
        unit_ball(n),
        0.5 * ones(n) / sqrt(n),
        nothing
    )
end


# =============================================================================
# Convenience: Get all problems
# =============================================================================

"""
    all_problems(n)

Return a vector of all test problems with dimension n.
"""
function all_problems(n)
    [
        exponential_ball(n),
        exponential_box(n),
        exponential_iii_box(n),
        smooth_sine_box(n),
        nonsmooth_sine_triangle(n),
        modified_nonsmooth_sine_triangle(n),
        modified_nonsmooth_sine2_triangle(n),
        polynomial_i_box(n),
        logarithmic_box(n),
        nonsmooth_logarithmic_box(n),
        modified_trig_i_box(n),
        modified_tridiagonal_triangle(n),
        arwhead_ball(n),
        engval1_ball(n),
        penalty1_ball(n),
        dixon3dq_ball(n),
    ]
end

"""
    ball_problems(n)

Return only problems with ball constraints (faster for testing).
"""
function ball_problems(n)
    [
        exponential_ball(n),
        arwhead_ball(n),
        engval1_ball(n),
        penalty1_ball(n),
        dixon3dq_ball(n),
    ]
end


# =============================================================================
# BallBoxSet: Ball2 ∩ Hyperrectangle (no closed-form projection)
# =============================================================================

"""
    BallBoxSet{T} <: LazySet{T}

Intersection of a Euclidean ball and a hyperrectangle (box):
    C = {x : ‖x − c‖ ≤ r} ∩ {x : lo ≤ x ≤ hi}

Neither set contains the other when the box is tight relative to the ball.
Projection onto C requires solving a QP (no closed form), while the support
function σ(d, C) is computed in O(n log(1/ε)) via bisection on the Lagrange
multiplier for the ball constraint.

This is the key constraint type for demonstrating the advantage of inexact
(Frank-Wolfe) projection over exact projection methods.
"""
struct BallBoxSet{T<:Real} <: LazySet{T}
    ball::Ball2{T, Vector{T}}
    box::Hyperrectangle{T, Vector{T}, Vector{T}}

    function BallBoxSet(ball::Ball2{T, Vector{T}}, box::Hyperrectangle{T, Vector{T}, Vector{T}}) where {T}
        @assert LazySets.dim(ball) == LazySets.dim(box) "Ball and box must have same dimension"
        new{T}(ball, box)
    end
end

LazySets.dim(C::BallBoxSet) = LazySets.dim(C.ball)

function Base.in(x::AbstractVector, C::BallBoxSet)
    x ∈ C.ball && x ∈ C.box
end

function LazySets.an_element(C::BallBoxSet)
    c = LazySets.center(C.ball)
    lo = low(C.box)
    hi = high(C.box)
    x = clamp.(c, lo, hi)
    if norm(x - c) ≤ C.ball.radius
        return x
    end
    # Scale toward center until in ball
    d = x - c
    return c + C.ball.radius / norm(d) * d
end

"""
    σ(d, C::BallBoxSet)

Support function of Ball ∩ Box via bisection on the Lagrange multiplier.

Solves:  max d'x  s.t.  ‖x − c‖ ≤ r,  lo ≤ x ≤ hi

Algorithm:
1. If the box support vector is in the ball → ball is inactive, return it.
2. If the ball support vector is in the box → box is inactive, return it.
3. Otherwise, bisect on μ > 0 (ball multiplier):
   x_i(μ) = clamp(c_i + d_i/μ, lo_i, hi_i) and solve ‖x(μ) − c‖² = r².
   As μ increases, x(μ) moves toward c, so ‖x(μ)−c‖ decreases monotonically.
"""
function LazySets.σ(d::AbstractVector, C::BallBoxSet)
    c = LazySets.center(C.ball)
    r = C.ball.radius
    lo = low(C.box)
    hi = high(C.box)
    n = length(d)

    # Case 1: box σ is in ball
    x_box = similar(d)
    @inbounds for i in 1:n
        x_box[i] = d[i] > 0 ? hi[i] : lo[i]
    end
    if norm(x_box - c) ≤ r
        return x_box
    end

    # Case 2: ball σ is in box
    nd = norm(d)
    if nd < 1e-15
        return clamp.(c, lo, hi)
    end
    x_ball = c + r * d / nd
    if all(lo[i] ≤ x_ball[i] ≤ hi[i] for i in 1:n)
        return x_ball
    end

    # Case 3: both constraints active — bisect on μ
    # x_i(μ) = clamp(c_i + d_i/μ, lo_i, hi_i)
    # ||x(μ) - c||² is decreasing in μ
    μ_lo = 1e-12
    μ_hi = 1e12
    x_μ = similar(d)

    for _ in 1:80
        μ = sqrt(μ_lo * μ_hi)   # geometric mean for log-scale bisection
        dist2 = 0.0
        @inbounds for i in 1:n
            xi = clamp(c[i] + d[i] / μ, lo[i], hi[i])
            x_μ[i] = xi
            dist2 += (xi - c[i])^2
        end
        if dist2 > r^2
            μ_lo = μ
        else
            μ_hi = μ
        end
    end

    return x_μ
end


# =============================================================================
# BoxLinearSet: Box + m linear inequality constraints (no closed-form projection)
# =============================================================================

"""
    BoxLinearSet{T} <: LazySet{T}

Intersection of a hyperrectangle (box) with m linear inequality constraints:
    C = {x : lo ≤ x ≤ hi,  A x ≤ b}

where A is m×n and b is m-dimensional.  Projection requires solving a QP
with box + linear constraints (no closed form).  The support function
σ(d, C) is computed via Lagrangian dual subgradient descent on the m-dimensional
dual (cheap when m is small, e.g. m ≤ 50).

A known feasible point `x_feas` must be provided at construction time
(used by `an_element`).
"""
struct BoxLinearSet{T<:Real} <: LazySet{T}
    lo::Vector{T}
    hi::Vector{T}
    A::Matrix{T}       # m × n
    b::Vector{T}       # m
    x_feas::Vector{T}  # known feasible point

    function BoxLinearSet(lo::Vector{T}, hi::Vector{T}, A::Matrix{T}, b::Vector{T}, x_feas::Vector{T}) where {T}
        n = length(lo)
        m = length(b)
        @assert length(hi) == n
        @assert size(A) == (m, n)
        @assert length(x_feas) == n
        @assert all(lo .<= x_feas .<= hi) "x_feas must be in box"
        @assert all(A * x_feas .<= b .+ 1e-10) "x_feas must satisfy Ax ≤ b"
        new{T}(lo, hi, A, b, x_feas)
    end
end

LazySets.dim(C::BoxLinearSet) = length(C.lo)

function Base.in(x::AbstractVector, C::BoxLinearSet)
    all(C.lo[i] ≤ x[i] ≤ C.hi[i] for i in eachindex(x)) &&
    all(C.A * x .≤ C.b .+ 1e-10)
end

LazySets.an_element(C::BoxLinearSet) = copy(C.x_feas)

"""
    σ(d, C::BoxLinearSet)

Support function via Lagrangian dual subgradient method.

Solves:  max d'x  s.t.  lo ≤ x ≤ hi,  A x ≤ b

The Lagrangian dual is  min_{λ≥0} g(λ)  where
    g(λ) = max_{lo≤x≤hi} (d − A'λ)'x + λ'b

Each evaluation of g(λ) is O(n) (box support of the reduced cost d − A'λ).
The dual has only m variables, so subgradient descent converges quickly.

Returns the best feasible primal solution found during the search,
with a cleanup projection step for approximate feasibility.
"""
function LazySets.σ(d::AbstractVector, C::BoxLinearSet)
    lo = C.lo
    hi = C.hi
    A = C.A
    b = C.b
    n = length(lo)
    m = length(b)

    # Quick check: box σ already feasible?
    x_box = similar(d)
    @inbounds for i in 1:n
        x_box[i] = d[i] > 0 ? hi[i] : lo[i]
    end
    Ax_box = A * x_box
    if all(Ax_box[j] ≤ b[j] + 1e-10 for j in 1:m)
        return x_box
    end

    # Lagrangian dual subgradient
    λ = zeros(m)
    best_obj = -Inf
    best_x = copy(C.x_feas)
    x_k = similar(d)
    α₀ = 1.0

    for k in 1:300
        # Reduced cost: c = d − A'λ
        c = d - A' * λ

        # Primal recovery: x*(λ) = box support of c
        @inbounds for i in 1:n
            x_k[i] = c[i] > 0 ? hi[i] : lo[i]
        end

        # Check feasibility, track best
        Ax_k = A * x_k
        max_viol = maximum(Ax_k[j] - b[j] for j in 1:m)
        if max_viol ≤ 1e-8
            obj = dot(d, x_k)
            if obj > best_obj
                best_obj = obj
                copy!(best_x, x_k)
            end
        end

        # Subgradient: ∂g/∂λ = b − A*x*(λ)
        sg = b - Ax_k

        # Diminishing step size
        α = α₀ / sqrt(k)

        # Dual update (minimize g): λ ← max(λ − α*∂g, 0)
        @inbounds for j in 1:m
            λ[j] = max(λ[j] - α * sg[j], 0.0)
        end
    end

    # If no feasible vertex found, cleanup: project onto violated halfspaces
    if best_obj == -Inf
        copy!(best_x, x_k)
        for pass in 1:10
            Ax = A * best_x
            feasible = true
            for j in 1:m
                viol = Ax[j] - b[j]
                if viol > 1e-10
                    feasible = false
                    # Project onto halfspace j: x ← x − (a'x−b)/‖a‖² · a
                    a_j = @view A[j, :]
                    best_x .-= (viol / dot(a_j, a_j)) .* a_j
                    best_x .= clamp.(best_x, lo, hi)
                end
            end
            feasible && break
        end
    end

    return best_x
end


# =============================================================================
# Constraint Factories for New Types
# =============================================================================

"""
    ball_box_constraint(n; radius=1.0, box_half=0.5)

Create Ball(0, radius) ∩ [−box_half, box_half]ⁿ.
The box is tight relative to the ball, making projection non-trivial.
"""
function ball_box_constraint(n; radius=1.0, box_half=0.5)
    ball = Ball2(zeros(n), Float64(radius))
    box = Hyperrectangle(zeros(n), fill(Float64(box_half), n))
    BallBoxSet(ball, box)
end

"""
    ball_box_nonneg_constraint(n; radius=1.0, box_hi=0.8)

Create Ball(0, radius) ∩ [0, box_hi]ⁿ.
Nonnegative variant for problems requiring x ≥ 0.
"""
function ball_box_nonneg_constraint(n; radius=1.0, box_hi=0.8)
    ball = Ball2(zeros(n), Float64(radius))
    center = fill(Float64(box_hi) / 2, n)
    rad = fill(Float64(box_hi) / 2, n)
    box = Hyperrectangle(center, rad)
    BallBoxSet(ball, box)
end

"""
    box_linear_constraint(n, m; seed=42, box_lo=0.0, box_hi=10.0, margin=0.3)

Create box [box_lo, box_hi]ⁿ with m random halfspace constraints.

Halfspaces are generated so that both the box center and the origin are
feasible (with margin).  The constraint normals are drawn from N(0, 1/n)
and normalized, then the RHS is set to provide the specified margin around
the box center.
"""
function box_linear_constraint(n, m; seed=42, box_lo=0.0, box_hi=10.0, margin=0.3)
    rng = Random.Xoshiro(seed)
    lo = fill(Float64(box_lo), n)
    hi = fill(Float64(box_hi), n)
    x_center = fill((Float64(box_lo) + Float64(box_hi)) / 2, n)

    A = randn(rng, m, n)
    # Normalize rows
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end

    # Set RHS so center has margin, and origin is also feasible
    Ax_center = A * x_center
    Ax_origin = A * zeros(n)
    b = similar(Ax_center)
    for j in 1:m
        b[j] = max(Ax_center[j], Ax_origin[j]) + margin * sqrt(n)
    end

    BoxLinearSet(lo, hi, A, b, x_center)
end

"""
    box_linear_nonneg_constraint(n, m; seed=42, box_hi=10.0, margin=0.3)

Create box [0, box_hi]ⁿ with m random halfspace constraints.
Ensures both ones(n) and zeros(n) are feasible.
"""
function box_linear_nonneg_constraint(n, m; seed=42, box_hi=10.0, margin=0.3)
    rng = Random.Xoshiro(seed)
    lo = zeros(n)
    hi = fill(Float64(box_hi), n)
    x_feas = ones(n)  # standard initial point for box problems

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end

    # RHS: ensure both x_feas=ones(n) and origin are feasible
    Ax_feas = A * x_feas
    Ax_origin = A * zeros(n)
    b = similar(Ax_feas)
    for j in 1:m
        b[j] = max(Ax_feas[j], Ax_origin[j]) + margin * sqrt(n)
    end

    BoxLinearSet(lo, hi, A, b, x_feas)
end


# =============================================================================
# Problem Constructors: BallBoxSet
# =============================================================================

"""
    exponential_ballbox(n)

ExponentialI on Ball(0,1) ∩ [−0.5, 0.5]ⁿ. Solution x*=0 is feasible.
"""
function exponential_ballbox(n)
    Problem(
        "Exponential-BallBox",
        ExponentialI,
        ball_box_constraint(n; radius=1.0, box_half=0.5),
        0.3 * ones(n) / sqrt(n),
        zeros(n)
    )
end

"""
    smooth_sine_ballbox(n)

SmoothSine on Ball(0,1) ∩ [0, 0.8]ⁿ. Solution x*=0 is feasible.
"""
function smooth_sine_ballbox(n)
    Problem(
        "SmoothSine-BallBox",
        SmoothSine,
        ball_box_nonneg_constraint(n; radius=1.0, box_hi=0.8),
        0.3 * ones(n) / sqrt(n),
        zeros(n)
    )
end

"""
    nonsmooth_sine_ballbox(n)

NonsmoothSine on Ball(0,1) ∩ [−0.5, 0.5]ⁿ. Solution x*=0 is feasible.
"""
function nonsmooth_sine_ballbox(n)
    Problem(
        "NonsmoothSine-BallBox",
        NonsmoothSine,
        ball_box_constraint(n; radius=1.0, box_half=0.5),
        0.3 * ones(n) / sqrt(n),
        zeros(n)
    )
end

"""
    logarithmic_ballbox(n)

Logarithmic on Ball(0,2) ∩ [−0.9, 5]ⁿ. Needs x > −1 for log.
"""
function logarithmic_ballbox(n)
    ball = Ball2(zeros(n), 2.0)
    center = fill(2.05, n)
    rad = fill(2.95, n)
    box = Hyperrectangle(center, rad)  # [−0.9, 5.0]
    Problem(
        "Logarithmic-BallBox",
        Logarithmic,
        BallBoxSet(ball, box),
        0.5 * ones(n) / sqrt(n),
        nothing
    )
end

"""
    penalty1_ballbox(n)

PENALTY1Grad on Ball(0,1) ∩ [−0.5, 0.5]ⁿ.
"""
function penalty1_ballbox(n)
    Problem(
        "PENALTY1-BallBox",
        PENALTY1Grad,
        ball_box_constraint(n; radius=1.0, box_half=0.5),
        0.3 * ones(n) / sqrt(n),
        nothing
    )
end


# =============================================================================
# Problem Constructors: BoxLinearSet
# =============================================================================

"""
    exponential_boxlinear(n; m=20, seed=42)

ExponentialI on [0, 10]ⁿ ∩ {m random halfspaces}. Solution x*=0 is feasible.
"""
function exponential_boxlinear(n; m=20, seed=42)
    Problem(
        "Exponential-Polytope",
        ExponentialI,
        box_linear_nonneg_constraint(n, m; seed=seed, box_hi=10.0),
        ones(n),
        zeros(n)
    )
end

"""
    smooth_sine_boxlinear(n; m=20, seed=43)

SmoothSine on [0, 10]ⁿ ∩ {m random halfspaces}. Solution x*=0 is feasible.
"""
function smooth_sine_boxlinear(n; m=20, seed=43)
    Problem(
        "SmoothSine-Polytope",
        SmoothSine,
        box_linear_nonneg_constraint(n, m; seed=seed, box_hi=10.0),
        ones(n),
        zeros(n)
    )
end

"""
    polynomial_i_boxlinear(n; m=20, seed=44)

PolynomialI on [0, 10]ⁿ ∩ {m random halfspaces}.
"""
function polynomial_i_boxlinear(n; m=20, seed=44)
    Problem(
        "PolynomialI-Polytope",
        PolynomialI,
        box_linear_nonneg_constraint(n, m; seed=seed, box_hi=10.0),
        ones(n),
        nothing
    )
end

"""
    modified_trig_i_boxlinear(n; m=20, seed=45)

ModifiedTrigI on [−3, 10]ⁿ ∩ {m random halfspaces}.
"""
function modified_trig_i_boxlinear(n; m=20, seed=45)
    rng = Random.Xoshiro(seed)
    lo = fill(-3.0, n)
    hi = fill(10.0, n)
    x_feas = ones(n)

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end
    Ax_feas = A * x_feas
    Ax_origin = A * zeros(n)
    b = [max(Ax_feas[j], Ax_origin[j]) + 0.3 * sqrt(n) for j in 1:m]

    Problem(
        "ModifiedTrigI-Polytope",
        ModifiedTrigI,
        BoxLinearSet(lo, hi, A, b, x_feas),
        ones(n),
        nothing
    )
end

"""
    logarithmic_boxlinear(n; m=20, seed=46)

Logarithmic on [−0.9, 10]ⁿ ∩ {m random halfspaces}. Needs x > −1.
"""
function logarithmic_boxlinear(n; m=20, seed=46)
    rng = Random.Xoshiro(seed)
    lo = fill(-0.9, n)
    hi = fill(10.0, n)
    x_feas = ones(n)

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end
    Ax_feas = A * x_feas
    Ax_origin = A * zeros(n)
    b = [max(Ax_feas[j], Ax_origin[j]) + 0.3 * sqrt(n) for j in 1:m]

    Problem(
        "Logarithmic-Polytope",
        Logarithmic,
        BoxLinearSet(lo, hi, A, b, x_feas),
        ones(n),
        nothing
    )
end


# =============================================================================
# Convenience: General constraint problems
# =============================================================================

"""
    general_constraint_problems(n; m_halfspaces=20, seed=42)

Return test problems with general convex constraints (no closed-form projection).
Includes BallBox and BoxLinear (polytope) problems.
"""
function general_constraint_problems(n; m_halfspaces=20, seed=42)
    [
        # Ball ∩ Box problems
        exponential_ballbox(n),
        smooth_sine_ballbox(n),
        nonsmooth_sine_ballbox(n),
        logarithmic_ballbox(n),
        penalty1_ballbox(n),
        # Box + halfspaces (polytope) problems
        exponential_boxlinear(n; m=m_halfspaces, seed=seed),
        smooth_sine_boxlinear(n; m=m_halfspaces, seed=seed+1),
        polynomial_i_boxlinear(n; m=m_halfspaces, seed=seed+2),
        modified_trig_i_boxlinear(n; m=m_halfspaces, seed=seed+3),
        logarithmic_boxlinear(n; m=m_halfspaces, seed=seed+4),
    ]
end


# =============================================================================
# Boundary Constraint Constructors (x* on ∂C)
# =============================================================================

"""
    shifted_ballbox_constraint(n; radius=1.0, box_half=0.6)

Ball ∩ Box where x* = 0 is on the **boundary** of the ball.

Ball center is at `(radius, 0, …, 0)`, so `‖0 - center‖ = radius` and x* = 0 ∈ ∂Ball.
Box is `[-box_half, box_half]ⁿ`, centered at origin. The intersection is nonempty
because the ball extends from `0` to `2·radius` along the first axis.
"""
function shifted_ballbox_constraint(n; radius=1.0, box_half=0.6)
    center = zeros(n)
    center[1] = radius  # ball center at (r, 0, ..., 0)
    ball = Ball2(center, Float64(radius))
    box = Hyperrectangle(zeros(n), fill(Float64(box_half), n))
    BallBoxSet(ball, box)
end

"""
    shifted_ballbox_nonneg_constraint(n; radius=1.0, box_hi=0.8)

Ball ∩ [0, box_hi]ⁿ where x* = 0 is on the boundary of the ball.
Ball center at `(radius, 0, …, 0)`. Origin is on the ball boundary and at the
corner of the box.
"""
function shifted_ballbox_nonneg_constraint(n; radius=1.0, box_hi=0.8)
    center = zeros(n)
    center[1] = radius
    ball = Ball2(center, Float64(radius))
    box_center = fill(Float64(box_hi) / 2, n)
    box_rad = fill(Float64(box_hi) / 2, n)
    box = Hyperrectangle(box_center, box_rad)
    BallBoxSet(ball, box)
end

"""
    boundary_boxlinear_constraint(n, m; seed=42, box_lo=-3.0, box_hi=3.0, tight_margin=0.01)

Box + m halfspaces where x* = 0 is on the **boundary** of a halfspace.

The first halfspace passes exactly through the origin: `a₁ᵀx ≤ 0`.
The remaining m-1 halfspaces have tight margins around the origin, making
iterates likely to leave C and require non-trivial projections.
"""
function boundary_boxlinear_constraint(n, m; seed=42, box_lo=-3.0, box_hi=3.0, tight_margin=0.01)
    rng = Random.Xoshiro(seed)
    lo = fill(Float64(box_lo), n)
    hi = fill(Float64(box_hi), n)

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end

    b = similar(A[:, 1])
    # First halfspace: a₁ᵀx ≤ 0 (passes through origin exactly)
    b[1] = 0.0

    # Remaining halfspaces: tight margins around origin
    for j in 2:m
        # b_j = a_j^T * 0 + tight_margin = tight_margin
        b[j] = tight_margin * sqrt(n)
    end

    # Feasible point: origin is on the boundary of halfspace 1,
    # feasible for all others (a_j^T * 0 = 0 ≤ tight_margin * sqrt(n))
    x_feas = zeros(n)
    BoxLinearSet(lo, hi, A, b, x_feas)
end

"""
    boundary_boxlinear_nonneg_constraint(n, m; seed=42, box_hi=5.0, tight_margin=0.01)

Nonneg box [0, box_hi]ⁿ + m halfspaces, x* = 0 on boundary of first halfspace.
"""
function boundary_boxlinear_nonneg_constraint(n, m; seed=42, box_hi=5.0, tight_margin=0.01)
    rng = Random.Xoshiro(seed)
    lo = zeros(n)
    hi = fill(Float64(box_hi), n)

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end

    b = similar(A[:, 1])
    b[1] = 0.0  # boundary through origin
    for j in 2:m
        b[j] = tight_margin * sqrt(n)
    end

    x_feas = zeros(n)
    BoxLinearSet(lo, hi, A, b, x_feas)
end

"""
    dense_polytope_constraint(n, m; seed=42, box_lo=-2.0, box_hi=2.0, tight_margin=0.005)

Box + m dense halfspaces, all passing **near** x* = 0 with very tight margins.

This creates a polytope where x* = 0 is near many facets simultaneously,
maximizing the chance that iterates leave C and require expensive projections.
The σ computation scales as O(n × m × max_dual_iters) per call.
"""
function dense_polytope_constraint(n, m; seed=42, box_lo=-2.0, box_hi=2.0, tight_margin=0.005)
    rng = Random.Xoshiro(seed)
    lo = fill(Float64(box_lo), n)
    hi = fill(Float64(box_hi), n)

    A = randn(rng, m, n)
    for j in 1:m
        A[j, :] ./= norm(@view A[j, :])
    end

    # All halfspaces have tight margins: a_j^T x ≤ tight_margin * sqrt(n)
    # Origin: a_j^T * 0 = 0 ≤ tight_margin * sqrt(n), so feasible
    b = fill(tight_margin * sqrt(n), m)

    x_feas = zeros(n)
    BoxLinearSet(lo, hi, A, b, x_feas)
end


# =============================================================================
# Problem Constructors: Boundary Constraints (x* on ∂C)
# =============================================================================

# --- Helpers for feasible starting points ---

"""Feasible interior x0 for shifted BallBox: use an_element (clamps ball center to box)."""
_shifted_bb_x0(C::BallBoxSet) = an_element(C)

"""Feasible interior x0 for boundary BoxLinear: step inside first halfspace."""
function _boundary_bl_x0(C::BoxLinearSet)
    a1 = C.A[1, :]
    # Move along -a₁ to get strictly inside the first halfspace (a₁ᵀx ≤ 0)
    x0 = -0.05 * a1
    clamp.(x0, C.lo, C.hi)
end

# --- Family 1: Shifted BallBox (x* on ball boundary) ---

function exponential_shifted_ballbox(n)
    C = shifted_ballbox_constraint(n; radius=1.0, box_half=0.6)
    Problem("Exponential-ShiftedBB", ExponentialI, C, _shifted_bb_x0(C), zeros(n))
end

function smooth_sine_shifted_ballbox(n)
    C = shifted_ballbox_nonneg_constraint(n; radius=1.0, box_hi=0.8)
    Problem("SmoothSine-ShiftedBB", SmoothSine, C, _shifted_bb_x0(C), zeros(n))
end

function nonsmooth_sine_shifted_ballbox(n)
    C = shifted_ballbox_constraint(n; radius=1.0, box_half=0.6)
    Problem("NonsmoothSine-ShiftedBB", NonsmoothSine, C, _shifted_bb_x0(C), zeros(n))
end

function polynomial_i_shifted_ballbox(n)
    C = shifted_ballbox_nonneg_constraint(n; radius=1.0, box_hi=0.8)
    Problem("PolynomialI-ShiftedBB", PolynomialI, C, _shifted_bb_x0(C), nothing)
end

function penalty1_shifted_ballbox(n)
    C = shifted_ballbox_constraint(n; radius=1.0, box_half=0.6)
    Problem("PENALTY1-ShiftedBB", PENALTY1Grad, C, _shifted_bb_x0(C), nothing)
end

# --- Family 2: Boundary BoxLinear (x* on halfspace boundary, m=50) ---

function exponential_boundary_polytope(n; m=50, seed=100)
    C = boundary_boxlinear_nonneg_constraint(n, m; seed=seed)
    Problem("Exponential-BdryPoly", ExponentialI, C, _boundary_bl_x0(C), zeros(n))
end

function smooth_sine_boundary_polytope(n; m=50, seed=101)
    C = boundary_boxlinear_nonneg_constraint(n, m; seed=seed)
    Problem("SmoothSine-BdryPoly", SmoothSine, C, _boundary_bl_x0(C), zeros(n))
end

function polynomial_i_boundary_polytope(n; m=50, seed=102)
    C = boundary_boxlinear_nonneg_constraint(n, m; seed=seed)
    Problem("PolynomialI-BdryPoly", PolynomialI, C, _boundary_bl_x0(C), nothing)
end

function modified_trig_i_boundary_polytope(n; m=50, seed=103)
    C = boundary_boxlinear_constraint(n, m; seed=seed)
    Problem("ModifiedTrigI-BdryPoly", ModifiedTrigI, C, _boundary_bl_x0(C), nothing)
end

function logarithmic_boundary_polytope(n; m=50, seed=104)
    C = boundary_boxlinear_nonneg_constraint(n, m; seed=seed, box_hi=5.0)
    Problem("Logarithmic-BdryPoly", Logarithmic, C, _boundary_bl_x0(C), nothing)
end

# --- Family 3: Dense Polytope (many tight halfspaces, m=100) ---

function exponential_dense_polytope(n; m=100, seed=200)
    C = dense_polytope_constraint(n, m; seed=seed)
    Problem("Exponential-DensePoly", ExponentialI, C, _boundary_bl_x0(C), zeros(n))
end

function smooth_sine_dense_polytope(n; m=100, seed=201)
    C = dense_polytope_constraint(n, m; seed=seed)
    Problem("SmoothSine-DensePoly", SmoothSine, C, _boundary_bl_x0(C), zeros(n))
end

function polynomial_i_dense_polytope(n; m=100, seed=202)
    C = dense_polytope_constraint(n, m; seed=seed)
    Problem("PolynomialI-DensePoly", PolynomialI, C, _boundary_bl_x0(C), nothing)
end

function nonsmooth_sine_dense_polytope(n; m=100, seed=203)
    C = dense_polytope_constraint(n, m; seed=seed)
    Problem("NonsmoothSine-DensePoly", NonsmoothSine, C, _boundary_bl_x0(C), zeros(n))
end

function modified_trig_i_dense_polytope(n; m=100, seed=204)
    C = dense_polytope_constraint(n, m; seed=seed)
    Problem("ModifiedTrigI-DensePoly", ModifiedTrigI, C, _boundary_bl_x0(C), nothing)
end

# --- Convenience: all boundary constraint problems ---

"""
    boundary_constraint_problems(n; m_boundary=50, m_dense=100)

Return test problems where x* = 0 is on the **boundary** of C.
Three families: shifted BallBox, boundary polytope, dense polytope.
"""
function boundary_constraint_problems(n; m_boundary=50, m_dense=100)
    [
        # Shifted BallBox (x* on ball boundary)
        exponential_shifted_ballbox(n),
        smooth_sine_shifted_ballbox(n),
        nonsmooth_sine_shifted_ballbox(n),
        polynomial_i_shifted_ballbox(n),
        penalty1_shifted_ballbox(n),
        # Boundary polytope (x* on halfspace boundary, m=50)
        exponential_boundary_polytope(n; m=m_boundary),
        smooth_sine_boundary_polytope(n; m=m_boundary),
        polynomial_i_boundary_polytope(n; m=m_boundary),
        modified_trig_i_boundary_polytope(n; m=m_boundary),
        logarithmic_boundary_polytope(n; m=m_boundary),
        # Dense polytope (many tight halfspaces, m=100)
        exponential_dense_polytope(n; m=m_dense),
        smooth_sine_dense_polytope(n; m=m_dense),
        polynomial_i_dense_polytope(n; m=m_dense),
        nonsmooth_sine_dense_polytope(n; m=m_dense),
        modified_trig_i_dense_polytope(n; m=m_dense),
    ]
end


# =============================================================================
# Traffic Assignment Problem (Lo & Chen 2000)
# =============================================================================
#
# User-equilibrium (UE) on a 5-node, 5-link network with 2 OD pairs.
# Reformulated as F(ν) = 0 via the NCP approach of Aashtiani.
#
# Network topology:
#   Nodes: 1,2,3,4,5
#   Links: 1(1→3), 2(2→3), 3(3→4 upper), 4(3→4 lower), 5(4→5)
#
# OD pairs: (1,5) demand=15, (2,5) demand=18.75
#
# Paths:
#   Path 1: links {1,4,5}  OD(1,5)
#   Path 2: links {1,3,5}  OD(1,5)
#   Path 3: links {2,4,5}  OD(2,5)
#   Path 4: links {2,3,5}  OD(2,5)
#
# Link-path incidence matrix δ[a,p]:
#        P1  P2  P3  P4
# Link1:  1   1   0   0
# Link2:  0   0   1   1
# Link3:  0   1   0   1
# Link4:  1   0   1   0
# Link5:  1   1   1   1
#
# Decision variable: ν = (f₁, f₂, f₃, f₄, π¹, π²) ∈ R⁶
# Constraint: C = R⁶₊
#
# Reference:
#   Lo, H.K. & Chen, A. (2000). Traffic equilibrium problem with
#   route-specific costs: formulation and algorithms.
#   Transportation Research Part B, 34(6), 493–513.

# Link-path incidence matrix (5 links × 4 paths)
const TA_DELTA = [
    1  1  0  0;   # Link 1
    0  0  1  1;   # Link 2
    0  1  0  1;   # Link 3
    1  0  1  0;   # Link 4
    1  1  1  1    # Link 5
]

# Link parameters: [free-flow time, capacity]
const TA_LINKS = [
    15.0  10.0;   # Link 1: 1→3
    10.0  20.0;   # Link 2: 2→3
    10.0  20.0;   # Link 3: 3→4 (upper)
    15.0  15.0;   # Link 4: 3→4 (lower)
    10.0  30.0    # Link 5: 4→5
]

# Path-link incidence (transposed for path cost computation): δ[a,p]'
# Path costs: μ_p = Σ_a δ[a,p] * t_a
const TA_DELTA_T = TA_DELTA'  # 4 paths × 5 links

# OD demands
const TA_DEMANDS = [15.0, 18.75]

"""
    _ta_bpr(flow, free, cap)

BPR (Bureau of Public Roads) link cost function:
    Cost_a = Free_a × (1 + 0.15 × (Flow_a / Cap_a)⁴)
"""
@inline _ta_bpr(flow, free, cap) = free * (1.0 + 0.15 * (flow / cap)^4)

"""
    _ta_F!(result, ν, extra_cost)

Compute F(ν) = ν + G(ν) - g(ν) for the traffic NCP reformulation.

`extra_cost` is a 4-vector of path-specific additional costs (zero for additive scenario,
[0,0,0,5] for the non-additive scenario with 5-unit penalty on Path 4).
"""
function _ta_F!(result, ν, extra_cost)
    # Extract path flows and minimum OD costs
    f = @view ν[1:4]
    π1, π2 = ν[5], ν[6]

    # Link flows: v_a = Σ_p δ[a,p] * f_p
    link_flows = TA_DELTA * f

    # BPR link costs
    t = similar(link_flows)
    for a in 1:5
        t[a] = _ta_bpr(link_flows[a], TA_LINKS[a, 1], TA_LINKS[a, 2])
    end

    # Path costs: μ_p = Σ_a δ[a,p] * t_a + extra_cost_p
    μ = TA_DELTA_T * t .+ extra_cost

    # G(ν) components
    G1 = μ[1] - π1       # Path 1 cost gap
    G2 = μ[2] - π1       # Path 2 cost gap
    G3 = μ[3] - π2       # Path 3 cost gap
    G4 = μ[4] - π2       # Path 4 cost gap
    G5 = f[1] + f[2] - TA_DEMANDS[1]   # OD(1,5) demand conservation
    G6 = f[3] + f[4] - TA_DEMANDS[2]   # OD(2,5) demand conservation

    # F(ν) = ν + G(ν) - g(ν), where g_i = √(ν_i² + G_i²)
    G = (G1, G2, G3, G4, G5, G6)
    for i in 1:6
        gi = sqrt(ν[i]^2 + G[i]^2)
        result[i] = ν[i] + G[i] - gi
    end

    return result
end

"""
    TrafficAssignment_Additive(ν)

NCP reformulation F(ν) for the traffic assignment problem (additive costs).
Network: Lo & Chen (2000), 5 nodes, 5 links, 2 OD pairs.
"""
function TrafficAssignment_Additive(ν)
    result = similar(ν)
    _ta_F!(result, ν, zeros(4))
end

"""
    TrafficAssignment_NonAdditive(ν)

NCP reformulation F(ν) for the traffic assignment problem with non-additive
route-specific cost: 5-unit extra on Path 4 (links 2-3-5).
Network: Lo & Chen (2000), 5 nodes, 5 links, 2 OD pairs.
"""
function TrafficAssignment_NonAdditive(ν)
    result = similar(ν)
    _ta_F!(result, ν, [0.0, 0.0, 0.0, 5.0])
end

"""
    traffic_additive()

Traffic Assignment Problem — Scenario 1 (additive path costs).
Lo & Chen (2000) 5-node network. ν ∈ R⁶₊.

Known solution: ν* ≈ (2.52, 12.48, 4.09, 14.66, 53.87, 38.65)
"""
function traffic_additive()
    Problem(
        "Traffic-Additive",
        TrafficAssignment_Additive,
        box_nonnegative(6),
        [7.5, 7.5, 9.375, 9.375, 45.0, 35.0],  # equal OD split + cost estimate
        [2.52, 12.48, 4.09, 14.66, 53.87, 38.65]
    )
end

"""
    traffic_nonadditive()

Traffic Assignment Problem — Scenario 2 (non-additive, 5-unit extra on Path 4).
Lo & Chen (2000) 5-node network. ν ∈ R⁶₊.

Known solution: ν* ≈ (0.00, 15.00, 13.63, 5.12, 50.33, 40.10)
"""
function traffic_nonadditive()
    Problem(
        "Traffic-NonAdditive",
        TrafficAssignment_NonAdditive,
        box_nonnegative(6),
        [7.5, 7.5, 9.375, 9.375, 45.0, 35.0],  # equal OD split + cost estimate
        [0.00, 15.00, 13.63, 5.12, 50.33, 40.10]
    )
end

"""
    traffic_problems()

Return both traffic assignment problem variants (additive and non-additive).
"""
traffic_problems() = [traffic_additive(), traffic_nonadditive()]


# =============================================================================
# Parameterized Grid Traffic Network
# =============================================================================
#
# Scalable traffic equilibrium on an m×m grid with directed links (right + down).
# Same NCP / BPR math as Lo & Chen (2000) but on a configurable network.
#
# Decision variable: ν = (f₁,...,f_P, π₁,...,π_W) ∈ R^n₊,  n = W·K + W
#   f_p  = flow on path p
#   π_w  = minimum cost for OD pair w
#
# NCP reformulation via Fischer-Burmeister:
#   F_i(ν) = ν_i + G_i(ν) - √(ν_i² + G_i²)

"""
    _grid_right_link(i, j, m)

Link index for the right-directed edge from node (i,j) to (i,j+1) on an m×m grid.
Right links are numbered 1 to m(m-1), row-major.
"""
@inline _grid_right_link(i, j, m) = (i - 1) * (m - 1) + j

"""
    _grid_down_link(i, j, m)

Link index for the down-directed edge from node (i,j) to (i+1,j) on an m×m grid.
Down links are numbered m(m-1)+1 to 2m(m-1), row-major.
"""
@inline _grid_down_link(i, j, m) = m * (m - 1) + (i - 1) * m + j

"""
    grid_traffic_problem(; m=20, W=50, K=10, seed=42)

Generate a traffic equilibrium problem on an m×m grid network.

# Network
- Nodes: m² (grid positions (i,j) for i,j ∈ 1:m)
- Links: A = 2m(m-1) directed edges (right + down)
- BPR cost: t_a = t⁰_a × (1 + 0.15 × (x_a/c_a)⁴)
  - Free-flow times t⁰ ∈ [5, 20], capacities c ∈ [10, 50]

# OD pairs & paths
- W origin-destination pairs with r₂>r₁, c₂>c₁ (south-east direction)
- K distinct monotone (right + down) paths per OD pair
- Demands d_w ∈ [5, 50]

# Decision variable
- ν = (f₁,...,f_P, π₁,...,π_W) ∈ R^n₊, where P = W·K, n = P + W

# Returns
A `Problem` with name "GridTraffic-{m}x{m}-W{W}-K{K}", dimension n = W·K + W,
constraint C = R^n₊, and no known solution.
"""
function grid_traffic_problem(; m::Int=20, W::Int=50, K::Int=10, seed::Int=42)
    @assert m >= 3 "Grid must be at least 3×3"
    @assert W >= 1 "Need at least 1 OD pair"
    @assert K >= 1 "Need at least 1 path per OD pair"

    rng = Random.Xoshiro(seed)
    A = 2 * m * (m - 1)  # total links

    # ─── Link parameters ───
    free_flow = 5.0 .+ 15.0 .* rand(rng, A)   # t⁰ ∈ [5, 20]
    capacity  = 10.0 .+ 40.0 .* rand(rng, A)   # c  ∈ [10, 50]

    # ─── OD pair selection ───
    # Need pairs (r₁,c₁) → (r₂,c₂) with r₂>r₁, c₂>c₁ and enough
    # Manhattan distance so that at least 2K monotone paths exist.
    # Number of monotone paths from (r₁,c₁)→(r₂,c₂) = C(Δr+Δc, Δr).
    min_paths = 2 * K
    od_pairs = Vector{NTuple{4,Int}}()

    # Enumerate all valid OD pairs
    candidates = NTuple{4,Int}[]
    for r1 in 1:m, c1 in 1:m, r2 in (r1+1):m, c2 in (c1+1):m
        Δr = r2 - r1
        Δc = c2 - c1
        n_paths = binomial(Δr + Δc, Δr)
        if n_paths >= min_paths
            push!(candidates, (r1, c1, r2, c2))
        end
    end
    @assert length(candidates) >= W "Grid too small for $W OD pairs with $K paths each (only $(length(candidates)) candidates). Increase m or decrease W/K."

    # Randomly select W distinct OD pairs
    selected_idx = randperm(rng, length(candidates))[1:W]
    od_pairs = candidates[selected_idx]

    # ─── Demands ───
    demands = 5.0 .+ 45.0 .* rand(rng, W)  # d_w ∈ [5, 50]

    # ─── Path generation ───
    # For each OD pair, generate K distinct monotone paths by shuffling
    # a sequence of Δr down-moves and Δc right-moves.
    P = W * K  # total paths
    od_of_path = Vector{Int}(undef, P)  # which OD pair each path belongs to

    # Build paths and incidence data (COO format for sparse matrix)
    row_idx = Int[]    # link indices
    col_idx = Int[]    # path indices

    for (w, (r1, c1, r2, c2)) in enumerate(od_pairs)
        Δr = r2 - r1
        Δc = c2 - c1
        moves = vcat(fill(:down, Δr), fill(:right, Δc))
        n_moves = Δr + Δc

        path_hashes = Set{UInt64}()
        paths_found = 0
        max_attempts = 50 * K  # generous attempt budget

        for _ in 1:max_attempts
            paths_found >= K && break

            # Shuffle moves
            shuffle!(rng, moves)

            # Hash the move sequence for dedup
            h = hash(Tuple(moves))
            h in path_hashes && continue
            push!(path_hashes, h)

            paths_found += 1
            p = (w - 1) * K + paths_found  # global path index
            od_of_path[p] = w

            # Trace the path and record which links it uses
            ri, ci = r1, c1
            for mv in moves
                if mv === :down
                    link = _grid_down_link(ri, ci, m)
                    push!(row_idx, link)
                    push!(col_idx, p)
                    ri += 1
                else  # :right
                    link = _grid_right_link(ri, ci, m)
                    push!(row_idx, link)
                    push!(col_idx, p)
                    ci += 1
                end
            end
        end

        @assert paths_found == K "Could not find $K distinct paths for OD pair $w: ($r1,$c1)→($r2,$c2). Found $paths_found."
    end

    # ─── Sparse incidence matrix ───
    vals = ones(Float64, length(row_idx))
    δ = sparse(row_idx, col_idx, vals, A, P)   # A links × P paths
    δT = sparse(δ')                              # P paths × A links

    # ─── Pre-allocate work arrays for F closure ───
    n = P + W

    # ─── F(ν) closure ───
    function F_grid_traffic(ν)
        result = similar(ν)
        f = @view ν[1:P]

        # Link flows: x_a = Σ_p δ[a,p] * f_p
        link_flows = δ * f

        # BPR link costs
        t = similar(link_flows)
        @inbounds for a in 1:A
            t[a] = free_flow[a] * (1.0 + 0.15 * (link_flows[a] / capacity[a])^4)
        end

        # Path costs: μ_p = Σ_a δ[a,p] * t_a
        μ = δT * t

        # Fischer-Burmeister NCP
        @inbounds for p in 1:P
            w = od_of_path[p]
            Gp = μ[p] - ν[P + w]       # path cost gap
            result[p] = ν[p] + Gp - sqrt(ν[p]^2 + Gp^2)
        end

        @inbounds for w in 1:W
            # Demand conservation: Σ_{p ∈ OD(w)} f_p - d_w
            flow_sum = 0.0
            for k in 1:K
                flow_sum += f[(w - 1) * K + k]
            end
            Gw = flow_sum - demands[w]
            idx = P + w
            result[idx] = ν[idx] + Gw - sqrt(ν[idx]^2 + Gw^2)
        end

        return result
    end

    # ─── Starting point: equal OD split, free-flow cost estimates ───
    x0 = zeros(n)
    for w in 1:W
        for k in 1:K
            x0[(w - 1) * K + k] = demands[w] / K
        end
    end

    # Initialize π_w with minimum free-flow path cost for each OD pair
    # (same approach as Lo & Chen 2000 — avoids huge FB residuals from π=0)
    for w in 1:W
        min_cost = Inf
        for k in 1:K
            p = (w - 1) * K + k
            # Free-flow path cost: μ_p(0) = Σ_a δ[a,p] * t⁰_a
            cost = dot(δT[p, :], free_flow)
            min_cost = min(min_cost, cost)
        end
        x0[P + w] = min_cost
    end

    name = "GridTraffic-$(m)x$(m)-W$(W)-K$(K)"
    return Problem(name, F_grid_traffic, box_nonnegative(n), x0)
end


# =============================================================================
# Compressed Sensing & Image Restoration (Figueiredo et al. 2007)
# =============================================================================
#
# L1-regularized recovery:  min_x (1/2)||Ax - b||² + τ||x||₁
#
# GPSR variable splitting: x = u - v, u ≥ 0, v ≥ 0
#   → bound-constrained QP: min (1/2)zᵀHz + cᵀz, z ≥ 0
#   where z = (u; v), H = [AᵀA -AᵀA; -AᵀA AᵀA], c = [τe - Aᵀb; τe + Aᵀb]
#
# KKT → min-function NCP:  F(z) = min{z, Hz + c} = 0  (component-wise)
# F is monotone and Lipschitz (Facchinei & Pang, Lemma 2.2).
#
# References:
#   Figueiredo, Nowak & Wright (2007), IEEE J. Sel. Top. Signal Process.
#   Ma, Jin, Jian et al. (2023), Numer. Algorithms [R20]
#   Ibrahim et al. (2020), IEEE Access [R9]

# ─── Helpers ─────────────────────────────────────────────────────────────────

"""
    _gaussian_kernel(σ; radius=nothing)

Construct a normalized 2D Gaussian kernel with standard deviation `σ`.
Kernel radius defaults to ceil(3σ) (captures >99% of mass).
Returns `(kernel, radius)` where `kernel` is a `(2r+1)×(2r+1)` matrix.
"""
function _gaussian_kernel(σ::Real; radius::Union{Int,Nothing}=nothing)
    r = radius === nothing ? ceil(Int, 3σ) : radius
    sz = 2r + 1
    kernel = zeros(sz, sz)
    for j in -r:r, i in -r:r
        kernel[i+r+1, j+r+1] = exp(-(i^2 + j^2) / (2σ^2))
    end
    kernel ./= sum(kernel)
    return kernel, r
end

"""
    _apply_blur(x_vec, imgsize, kernel, krad)

Apply 2D convolution to a vectorized `imgsize×imgsize` image using
periodic (circular) boundary conditions.

For a symmetric kernel, this is self-adjoint: Aᵀ = A.
"""
function _apply_blur(x_vec::AbstractVector, imgsize::Int, kernel::Matrix{Float64}, krad::Int)
    result = zeros(length(x_vec))
    @inbounds for col in 1:imgsize, row in 1:imgsize
        val = 0.0
        for kj in -krad:krad, ki in -krad:krad
            # Periodic boundary: wrap around
            sr = mod1(row + ki, imgsize)
            sc = mod1(col + kj, imgsize)
            val += kernel[ki+krad+1, kj+krad+1] * x_vec[(sc-1)*imgsize + sr]
        end
        result[(col-1)*imgsize + row] = val
    end
    return result
end

"""
    _synthetic_test_image(k; seed=42, pattern=:blocks)

Generate a synthetic k×k test image (Float64 matrix in [0,1]) for smoke tests.
Patterns: `:blocks` (random rectangles), `:smooth` (sum of Gaussians).
"""
function _synthetic_test_image(k::Int; seed::Int=42, pattern::Symbol=:blocks)
    rng = Random.Xoshiro(seed)
    img = zeros(k, k)

    if pattern === :blocks
        # Piecewise-constant: random rectangles on a gray background
        fill!(img, 0.3)
        for _ in 1:max(3, k ÷ 5)
            r1, r2 = minmax(rand(rng, 1:k), rand(rng, 1:k))
            c1, c2 = minmax(rand(rng, 1:k), rand(rng, 1:k))
            intensity = rand(rng) * 0.7 + 0.15  # [0.15, 0.85]
            img[r1:r2, c1:c2] .= intensity
        end
    elseif pattern === :smooth
        # Sum of Gaussians with random centers/widths
        for _ in 1:5
            cx, cy = rand(rng) * k, rand(rng) * k
            w = rand(rng) * k / 4 + k / 8
            amp = rand(rng) * 0.3 + 0.1
            for j in 1:k, i in 1:k
                img[i, j] += amp * exp(-((i - cx)^2 + (j - cy)^2) / (2w^2))
            end
        end
        # Normalize to [0, 1]
        mn, mx = extrema(img)
        if mx > mn
            img .= (img .- mn) ./ (mx - mn)
        end
    else
        error("Unknown pattern: $pattern. Use :blocks or :smooth.")
    end

    return img
end

# ─── Sparse Signal Recovery ──────────────────────────────────────────────────

"""
    sparse_signal_problem(; m=256, n=1024, k_sparse=32, seed=42)

Compressed sensing: recover a k-sparse signal of length n from m (≪ n)
noisy measurements via L1-regularized least squares (GPSR formulation).

Decision variable: z = (u; v) ∈ R₊^{2n}, where x = u - v.
F(z) = min{z, Hz + c} = 0 (component-wise min-function NCP).

Returns a `Problem` with dimension 2n and constraint C = R₊^{2n}.
"""
function sparse_signal_problem(; m::Int=256, n::Int=1024, k_sparse::Int=32, seed::Int=42)
    @assert m < n "Need m < n for compressed sensing"
    @assert k_sparse <= m "Sparsity k must be ≤ m for identifiability"

    rng = Random.Xoshiro(seed)

    # Ground truth: k-sparse signal
    x_true = zeros(n)
    nonzero_idx = randperm(rng, n)[1:k_sparse]
    x_true[nonzero_idx] = randn(rng, k_sparse)

    # Measurement matrix (column-normalized for conditioning) and noisy observation
    A = randn(rng, m, n)
    for j in 1:n
        A[:, j] ./= norm(@view A[:, j])
    end
    noise = 0.1 .* randn(rng, m)
    b = A * x_true + noise

    # GPSR constants (matrix-free: store A, not AᵀA)
    Atb = A' * b
    τ = 0.01 * norm(Atb, Inf)
    c_u = τ .- Atb       # τe - Aᵀb
    c_v = τ .+ Atb       # τe + Aᵀb

    # F(z) = min{z, Hz + c}, computed matrix-free via Aᵀ(A·d)
    function F_sparse(z)
        u = @view z[1:n]
        v = @view z[n+1:2n]
        d = u - v
        Ad = A * d
        AtAd = A' * Ad              # AᵀA·d in O(mn)
        grad_u =  AtAd .+ c_u      # (Hz+c) for u-block
        grad_v = .-AtAd .+ c_v     # (Hz+c) for v-block
        return min.(z, vcat(grad_u, grad_v))
    end

    # Starting point: z₀ = (max(Aᵀb, 0); max(-Aᵀb, 0))
    z0 = vcat(max.(Atb, 0.0), max.(.-Atb, 0.0))
    dim = 2 * n

    Problem("SparseSig-m$(m)-n$(n)-k$(k_sparse)", F_sparse, box_nonnegative(dim), z0)
end

"""
    sparse_signal_problems()

Return sparse signal recovery problems at standard sizes from R20
(Ma et al., Numer. Algorithms 2023): (m,n,k) = (256i, 1024i, 32i) for i=1..4.
"""
function sparse_signal_problems()
    sizes = [(256, 1024, 32), (512, 2048, 64), (768, 3072, 96), (1024, 4096, 128)]
    [sparse_signal_problem(; m=m, n=n, k_sparse=k, seed=42) for (m, n, k) in sizes]
end

# ─── Image Restoration ───────────────────────────────────────────────────────

"""
    image_restoration_problem(x_true::Matrix{Float64};
        blur_sigma=3.0, bsnr=40.0, τ_factor=0.001, seed=42)

Image restoration via L1-regularized deblurring (GPSR formulation).

Applies Gaussian blur (σ=`blur_sigma`, 9×9 kernel, periodic BC) and adds
Gaussian noise calibrated to the target BSNR (blurred signal-to-noise ratio
in dB). Standard levels: BSNR = 40 (low noise), 30 (medium), 20 (high).

`x_true` must be a square Float64 matrix with values in [0, 1].

Decision variable: z = (u; v) ∈ R₊^{2n}, where n = k² (image pixels).
F(z) = min{z, Hz + c} = 0 (component-wise min-function NCP).

Returns a `Problem` with dimension 2n and constraint C = R₊^{2n}.
"""
function image_restoration_problem(x_true::Matrix{Float64};
        blur_sigma::Real=3.0, bsnr::Real=40.0, τ_factor::Real=0.001, seed::Int=42)
    k = size(x_true, 1)
    @assert size(x_true) == (k, k) "Image must be square (got $(size(x_true)))"
    rng = Random.Xoshiro(seed)
    n = k * k

    # Gaussian blur kernel (truncated at 3σ, capped to reasonable radius)
    kernel, krad = _gaussian_kernel(blur_sigma)

    # Blur the clean image: Ax*
    x_vec = vec(x_true)
    Ax = _apply_blur(x_vec, k, kernel, krad)

    # Compute noise σ from BSNR: BSNR = 10·log₁₀(Var(Ax) / σ²_noise)
    Ax_var = var(Ax)
    noise_sigma = sqrt(Ax_var / 10^(bsnr / 10))

    # Noisy blurred observation
    b = Ax .+ noise_sigma .* randn(rng, n)

    # Aᵀb = A·b (Aᵀ = A for symmetric kernel + periodic BC)
    Atb = _apply_blur(b, k, kernel, krad)
    τ = τ_factor * norm(Atb, Inf)
    c_u = τ .- Atb
    c_v = τ .+ Atb

    # F(z) = min{z, Hz + c}, where AᵀA·d = A(A(d)) via stencil convolution
    function F_image(z)
        u = @view z[1:n]
        v = @view z[n+1:2n]
        d = u - v
        Ad = _apply_blur(d, k, kernel, krad)
        AtAd = _apply_blur(Ad, k, kernel, krad)    # AᵀA·d = A(A(d))
        grad_u =  AtAd .+ c_u
        grad_v = .-AtAd .+ c_v
        return min.(z, vcat(grad_u, grad_v))
    end

    # Starting point: z₀ = (max(Aᵀb, 0); max(-Aᵀb, 0))
    z0 = vcat(max.(Atb, 0.0), max.(.-Atb, 0.0))
    dim = 2 * n

    Problem("ImageRestore-$(k)x$(k)-BSNR$(Int(bsnr))", F_image, box_nonnegative(dim), z0)
end

"""
    image_restoration_problem(; imgsize=64, blur_sigma=3.0, bsnr=40.0,
        τ_factor=0.001, seed=42, pattern=:blocks)

Convenience method using a synthetic test image. For smoke tests and quick
verification without external image dependencies.
"""
function image_restoration_problem(; imgsize::Int=64, blur_sigma::Real=3.0,
        bsnr::Real=40.0, τ_factor::Real=0.001, seed::Int=42, pattern::Symbol=:blocks)
    x_true = _synthetic_test_image(imgsize; seed=seed, pattern=pattern)
    image_restoration_problem(x_true; blur_sigma=blur_sigma, bsnr=bsnr,
        τ_factor=τ_factor, seed=seed)
end

# ─── Scrambled Hadamard Compressed Sensing ────────────────────────────────────
#
# Image CS with scrambled Hadamard measurements and wavelet-domain sparsity.
#
# Measurements: b = R·H·D·x* + η  (spatial domain, scrambled Hadamard)
# Sparsity:     c = W·x*            (wavelet coefficients are sparse)
# Effective A:  A_eff = R·H·D·W^T   (maps wavelet coefficients → measurements)
#
# D = random ±1 diagonal, H = Walsh-Hadamard transform, R = row selection.
# Key property: A_eff^T A_eff has eigenvalues in {0,1} (unitary conjugation
# of the projection R^T R), so the NCP matrix H is well-conditioned.
# O(n log n) per F-evaluation via fast WHT + DWT/IDWT.
#
# References:
#   Ailon & Chazelle (2006), STOC  [scrambled Hadamard]
#   Xiao, Wang & Hu (2011), Nonlinear Analysis
#   Figueiredo, Nowak & Wright (2007), IEEE J. Sel. Top. Signal Process.

"""
    _dwt_forward(x_vec, imgsize, wt, L)

Apply 2D DWT to a vectorized `imgsize×imgsize` image.
Returns the DWT coefficient vector (same length as input).
"""
function _dwt_forward(x_vec::AbstractVector, imgsize::Int, wt, L::Int)
    img = reshape(x_vec, imgsize, imgsize)
    coeffs = dwt(img, wt, L)
    return vec(coeffs)
end

"""
    _dwt_inverse(coeffs_vec, imgsize, wt, L)

Apply 2D inverse DWT to a coefficient vector.
Returns the reconstructed image as a vector.
"""
function _dwt_inverse(coeffs_vec::AbstractVector, imgsize::Int, wt, L::Int)
    coeffs = reshape(coeffs_vec, imgsize, imgsize)
    img = idwt(coeffs, wt, L)
    return vec(img)
end

"""
    _fwht!(x::Vector{Float64})

In-place normalized Walsh-Hadamard Transform.  O(n log n).
Requires `length(x)` to be a power of 2.
The normalized WHT is self-inverse: applying `_fwht!` twice returns the
original vector (up to floating-point rounding).
"""
function _fwht!(x::Vector{Float64})
    n = length(x)
    h = 1
    while h < n
        @inbounds for i in 1:2h:n
            for j in 0:(h-1)
                a = x[i+j]
                b = x[i+j+h]
                x[i+j]   = a + b
                x[i+j+h] = a - b
            end
        end
        h <<= 1
    end
    x ./= sqrt(n)
    return x
end

"""Non-mutating Walsh-Hadamard Transform."""
_fwht(x::AbstractVector) = _fwht!(Vector{Float64}(x))

"""
    dwt_cs_problem(x_true::Matrix{Float64}; ratio=0.5, noise_sigma=0.01,
        τ_factor=0.001, wt=wavelet(WT.db4), L=nothing, seed=42)

Compressed sensing image recovery using scrambled Hadamard measurements
with wavelet-domain sparsity.

**Measurement model:** `b = R·H·D·vec(x*) + η`, where `D` is a random ±1
diagonal, `H` is the Walsh-Hadamard transform, and `R` selects `m` of `n`
measurements (`m = round(ratio * n)`).

**Sparsity:** Natural images are sparse in the wavelet domain.  The NCP is
formulated in the wavelet coefficient domain: the decision variable
`z = (u; v) ∈ R₊^{2n}` represents wavelet coefficients `c = u - v`.
The effective measurement operator is `A = R·H·D·W^T` (wavelet coefficients
→ subsampled scrambled Hadamard measurements).

`A^T A = W·D·H·R^T R·H·D·W^T` has eigenvalues in {0,1} and is computed
matrix-free in O(n log n) via DWT/IDWT + fast WHT.

After solving, the image is reconstructed via `x̂ = W^{-1} ĉ`.

Returns a `Problem` with dimension 2n and constraint C = R₊^{2n}.
"""
function dwt_cs_problem(x_true::Matrix{Float64}; ratio::Real=0.5,
        noise_sigma::Real=0.01, τ_factor::Real=0.001,
        wt=wavelet(WT.db4), L::Union{Int,Nothing}=nothing, seed::Int=42)
    k = size(x_true, 1)
    @assert size(x_true) == (k, k) "Image must be square (got $(size(x_true)))"
    @assert ispow2(k) "Image size must be a power of 2 (got $k)"
    rng = Random.Xoshiro(seed)
    n = k * k

    # DWT decomposition level: default = max level for this size
    dwt_L = L === nothing ? maxtransformlevels(k) : L

    # Random ±1 signs for scrambling (D matrix diagonal)
    signs = 2.0 .* Float64.(rand(rng, n) .> 0.5) .- 1.0

    # Select m random measurement indices (subsampling R in Hadamard domain)
    m = round(Int, ratio * n)
    indices = sort(randperm(rng, n)[1:m])
    mask = zeros(n)
    mask[indices] .= 1.0

    # Ground-truth wavelet coefficients
    c_true = _dwt_forward(vec(x_true), k, wt, dwt_L)

    # Measurements: b = R·H·D·W^T·c_true + noise
    x_spatial = _dwt_inverse(c_true, k, wt, dwt_L)  # W^T c = spatial image
    x_spatial .*= signs                                # D
    _fwht!(x_spatial)                                  # H
    b = x_spatial[indices] .+ noise_sigma .* randn(rng, m)  # R + noise

    # A^T b = W·D·H·R^T·b
    Rt_b = zeros(n)
    Rt_b[indices] = b
    _fwht!(Rt_b)          # H · R^T b
    Rt_b .*= signs        # D · H · R^T b
    Atb = _dwt_forward(Rt_b, k, wt, dwt_L)  # W · D · H · R^T b

    τ = τ_factor * norm(Atb, Inf)
    c_u = τ .- Atb
    c_v = τ .+ Atb

    # F(z) = min{z, Hz + c}
    # A^T A d = W·D·H·R^T R·H·D·W^T·d   [O(n log n) via fast WHT + DWT/IDWT]
    function F_cs(z)
        u = @view z[1:n]
        v = @view z[n+1:2n]
        d = u .- v
        # W^T d  (IDWT: wavelet coefficients → spatial)
        s = _dwt_inverse(d, k, wt, dwt_L)
        s .*= signs      # D
        _fwht!(s)         # H
        s .*= mask        # R^T R
        _fwht!(s)         # H  (self-inverse)
        s .*= signs       # D
        # W s  (DWT: spatial → wavelet coefficients)
        AtAd = _dwt_forward(s, k, wt, dwt_L)
        grad_u =  AtAd .+ c_u
        grad_v = .-AtAd .+ c_v
        return min.(z, vcat(grad_u, grad_v))
    end

    # Starting point: z₀ = (max(A^T b, 0); max(-A^T b, 0))
    z0 = vcat(max.(Atb, 0.0), max.(.-Atb, 0.0))
    dim = 2 * n

    Problem("CS-$(k)x$(k)-r$(Int(round(ratio*100)))", F_cs, box_nonnegative(dim), z0)
end

"""
    dwt_cs_problem(; imgsize=64, ratio=0.5, noise_sigma=0.01,
        τ_factor=0.001, wt=wavelet(WT.db4), L=nothing, seed=42, pattern=:blocks)

Convenience constructor using a synthetic test image.
"""
function dwt_cs_problem(; imgsize::Int=64, ratio::Real=0.5,
        noise_sigma::Real=0.01, τ_factor::Real=0.001,
        wt=wavelet(WT.db4), L::Union{Int,Nothing}=nothing,
        seed::Int=42, pattern::Symbol=:blocks)
    x_true = _synthetic_test_image(imgsize; seed=seed, pattern=pattern)
    dwt_cs_problem(x_true; ratio=ratio, noise_sigma=noise_sigma,
        τ_factor=τ_factor, wt=wt, L=L, seed=seed)
end

"""
    dwt_cs_problems(; imgsize=128, images=["cameraman", "mandrill", "peppers", "house"])

Return standard CS problems for parameter search at `imgsize×imgsize`, ratio=0.5.
Uses scrambled Hadamard measurements with wavelet-domain sparsity.
Use fewer images (e.g. `["cameraman", "mandrill"]`) for faster search.
"""
function dwt_cs_problems(; imgsize::Int=128, images::Vector{String}=["cameraman", "mandrill", "peppers", "house"])
    names = images
    problems = Problem[]
    for imgname in names
        img = testimage(imgname)
        img_gray = Gray.(img)
        img_resized = imresize(img_gray, (imgsize, imgsize))
        x_true = Float64.(img_resized)
        prob = dwt_cs_problem(x_true; ratio=0.5, seed=42)
        # Override name to include image name
        push!(problems, Problem("CS-$(imgname)-$(imgsize)x$(imgsize)-r50",
            prob.F, prob.C, prob.x0, prob.x_star))
    end
    return problems
end

# =============================================================================
# Starting Points
# =============================================================================

"""
    project_feasible(C, v)

Project `v` onto constraint set `C`. Uses exact projection where available,
Frank-Wolfe fallback for general sets.
"""
project_feasible(C::Ball2, v) = exact_project(C, v)
project_feasible(C::Hyperrectangle, v) = exact_project(C, v)
project_feasible(C::TriangleSet, v) = simplex_project(v, C)
project_feasible(C, v) = aproject(C, v)  # FW fallback

"""
    ensure_feasible(C, v)

Return `v` if it is in `C`, otherwise project it onto `C`.
"""
ensure_feasible(C, v) = v ∈ C ? v : project_feasible(C, v)

"""
    starting_points(n; k=5, seed=42)

Generate `k` diverse starting point generators for dimension `n`.

Returns a vector of `(label, x0_raw)` pairs. The raw point may need projection
onto the constraint set — use [`expand_starting_points`](@ref) which handles this.

Starting points (inspired by the ISTTDFPM reference paper):
1. Constant `(0.5, …, 0.5)` — moderate uniform
2. Harmonic `(1, 1/2, 1/3, …, 1/n)` — structured, decaying
3. Linear  `(1/n, 2/n, …, 1)` — structured, increasing
4–k. Random `randn` — seeded for reproducibility
"""
function starting_points(n; k=10, seed=42)
    points = Tuple{String, Vector{Float64}}[]

    # 8 deterministic starting points (diverse magnitudes and directions)
    # Constant-magnitude family (vary magnitude for box/triangle constraints)
    push!(points, ("sp01_const01",     0.1 * ones(n)))                      # near origin
    push!(points, ("sp02_const05",     0.5 * ones(n)))                      # moderate
    push!(points, ("sp03_const1",      1.0 * ones(n)))                      # unit
    push!(points, ("sp04_const2",      2.0 * ones(n)))                      # far from origin
    # Structured-direction family (vary direction for ball constraints)
    push!(points, ("sp05_harmonic",    [1.0 / i for i in 1:n]))             # 1/i decay
    push!(points, ("sp06_linear",      [Float64(i) / n for i in 1:n]))      # i/n growth
    push!(points, ("sp07_inv_sqrt",    [1.0 / sqrt(i) for i in 1:n]))       # 1/√i slow decay
    push!(points, ("sp08_alternating", [(-1.0)^(i+1) for i in 1:n]))        # ±1 oscillation

    # Random starting points (fill remaining slots)
    rng = Random.Xoshiro(seed)
    n_rand = max(0, k - 8)
    for j in 1:n_rand
        push!(points, ("sp$(lpad(8+j, 2, '0'))_rand", randn(rng, n)))
    end

    return points[1:min(k, length(points))]
end

"""
    with_x0(prob::Problem, x0::Vector{Float64}, label::String)

Create a copy of `prob` with a different starting point `x0`.
The label is appended to the problem name as `"ProbName/label"`.
"""
function with_x0(prob::Problem, x0::Vector{Float64}, label::String)
    Problem("$(prob.name)/$(label)", prob.F, prob.C, x0, prob.x_star)
end

"""
    expand_starting_points(problems; k=5, seed=42)

Expand a list of problems by generating `k` starting points per problem.
Each starting point is projected onto the constraint set to ensure feasibility.

Returns a vector of Problem objects with names like `"Exponential-Ball/sp1_const"`.
"""
function expand_starting_points(problems; k=5, seed=42)
    expanded = Problem[]
    for prob in problems
        n = get_dimension(prob)
        C = get_C(prob)
        for (label, x0_raw) in starting_points(n; k=k, seed=seed)
            x0 = ensure_feasible(C, x0_raw)
            push!(expanded, with_x0(prob, x0, label))
        end
    end
    return expanded
end
