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

Note: This creates an HPolyhedron which may be slower for high dimensions.
"""
function triangle_set(n; lower=0.0, β=nothing)
    β_val = β === nothing ? Float64(n) : Float64(β)

    # Constraints: x_i ≥ lower for all i, and ∑x_i ≤ β
    constraints = Vector{HalfSpace{Float64,Vector{Float64}}}()

    # x_i ≥ lower  ⟺  -x_i ≤ -lower
    for i in 1:n
        a = zeros(n)
        a[i] = -1.0
        push!(constraints, HalfSpace(a, -lower))
    end

    # ∑x_i ≤ β
    push!(constraints, HalfSpace(ones(n), β_val))

    HPolyhedron(constraints)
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
