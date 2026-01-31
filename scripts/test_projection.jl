# test_projection.jl
# Test script to understand and verify conditionalGradient.jl
#
# Run from jcode folder:
#   julia scripts/test_projection.jl

# Load dependencies only
include("../src/deps.jl")
include("../src/conditionalGradient.jl")

println("="^60)
println("Testing conditionalGradient.jl")
println("="^60)

# =============================================================================
# Test 1: Exact projection onto unit ball
# Project a point outside the ball onto the ball
# =============================================================================

println("\nTest 1: Exact projection onto unit ball")
println("-"^40)

n = 3
C = Ball2(zeros(n), 1.0)  # Unit ball centered at origin

# Point outside the ball
y = [2.0, 0.0, 0.0]
println("Point to project: y = $y")
println("y ∈ C? $(y ∈ C)")

# Exact projection (should be [1, 0, 0])
y_proj_exact = y / norm(y)
println("Expected exact projection: $y_proj_exact")

# Test aproject (approximate projection)
it = Iterationcounter()
y_proj = aproject(C, y; it=it)
println("aproject result: $y_proj")
println("FW iterations: $(value(it))")
println("Error: $(norm(y_proj - y_proj_exact))")

# =============================================================================
# Test 2: Inexact projection P(C, u, v, γ, it)
# This is the key function used in MISTTDFPM
# =============================================================================

println("\n")
println("="^60)
println("Test 2: Inexact projection P(C, u, v, γ, it)")
println("-"^40)

# Reference point u (current iterate, must be in C)
u = [0.5, 0.0, 0.0]
println("Reference point u = $u")
println("u ∈ C? $(u ∈ C)")

# Point to project v (can be outside C)
v = [3.0, 1.0, 0.0]
println("Point to project v = $v")

# Error tolerance γ
γ = 0.1
println("Error tolerance γ = $γ")

# Compute inexact projection
it2 = Iterationcounter()
w = P(C, u, v, γ, it2)
println("\nInexact projection result: w = $w")
println("w ∈ C? $(w ∈ C)")
println("FW iterations: $(value(it2))")
println("‖w‖ = $(norm(w))")

# Compare with exact projection
v_exact = v / norm(v)
println("\nExact projection of v: $(v_exact)")
println("Difference from exact: $(norm(w - v_exact))")

# =============================================================================
# Test 3: Projection when point is already inside
# =============================================================================

println("\n")
println("="^60)
println("Test 3: Point already inside the set")
println("-"^40)

y_inside = [0.3, 0.2, 0.1]
println("Point y = $y_inside")
println("y ∈ C? $(y_inside ∈ C)")

it3 = Iterationcounter()
y_proj_inside = aproject(C, y_inside; it=it3)
println("aproject result: $y_proj_inside")
println("FW iterations: $(value(it3))")
println("Same as input? $(y_proj_inside ≈ y_inside)")

# =============================================================================
# Test 4: Different γ values
# =============================================================================

println("\n")
println("="^60)
println("Test 4: Effect of γ on inexact projection")
println("-"^40)

u = [0.5, 0.0, 0.0]
v = [3.0, 1.0, 0.0]

for γ in [0.5, 0.1, 0.01, 0.001]
    it_test = Iterationcounter()
    w = P(C, u, v, γ, it_test)
    v_exact = v / norm(v)
    println("γ = $γ: w = $(round.(w, digits=4)), FW iters = $(value(it_test)), error = $(round(norm(w - v_exact), digits=6))")
end

# =============================================================================
# Test 5: Conditional Gradient for optimization
# =============================================================================

println("\n")
println("="^60)
println("Test 5: ConditionalGradient for min ‖x‖² on unit ball")
println("-"^40)

# Minimize f(x) = 0.5*‖x‖² on unit ball
# Solution: x* = 0
f(x) = 0.5 * dot(x, x)
∇f(x) = x

x0 = [0.8, 0.5, 0.3]
println("Starting point: x0 = $x0")

it5 = Iterationcounter()
cg = ConditionalGradient(f, x0, linearOptimiser(C), ∇f, (x,s,i) -> 2/(i+1), it5)

println("\nIterating ConditionalGradient:")
x_final = x0
for (i, x) in enumerate(Iterators.take(cg, 20))
    x_final = x
    if i <= 5 || i % 5 == 0
        println("  k=$i: x = $(round.(x, digits=4)), f(x) = $(round(f(x), digits=6))")
    end
end
println("Final: x = $(round.(x_final, digits=6)), f(x) = $(round(f(x_final), digits=8))")

println("\n")
println("="^60)
println("Tests completed")
println("="^60)
