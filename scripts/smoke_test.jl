# smoke_test.jl
# Quick verification that all algorithms load and solve correctly.
#
# Run from jcode/:
#   julia --project=. scripts/smoke_test.jl

include("../src/includes.jl")

passed = 0
failed = 0

function check(label, condition)
    global passed, failed
    if condition
        passed += 1
        println("  ✓ $label")
    else
        failed += 1
        println("  ✗ $label")
    end
end

const ALGS = [MISTTDFPM, IHZIPM, STTDFPM, ISTTDFPM]

# ─────────────────────────────────────────────────────────────────────────────
# Test 1: Trivial problem (x0 is already the solution)
# ─────────────────────────────────────────────────────────────────────────────
println("=== Test 1: Trivial (x0 = solution) ===")
# an_element(Ball2(0,1)) = zeros(5), and F(0) = exp(0)-1 = 0
F_triv(x) = exp.(x) .- 1.0
C_triv = Ball2(zeros(5), 1.0)

for Alg in ALGS
    solver = Alg(F_triv, C_triv)
    x, k, conv = solve(solver; maxiter=100)
    check("$(nameof(typeof(solver))): conv=$conv, k=$k", conv && k == 0)
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Ball2 problems from problems.jl (n=10)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 2: Ball problems (n=10) ===")
# Ball problems use x0 = 0.5·1/√n which is on the unit ball boundary
for prob in ball_problems(10)
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    println("  Problem: $pname  (‖x0‖=$(@sprintf("%.3f", norm(x0p))))")
    for Alg in ALGS
        try
            solver = Alg(Fp, Cp; x0=x0p)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Hyperrectangle (box) problems from problems.jl (n=10)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 3: Box problems (n=10) ===")
# Box problems use x0 = ones(n), which is in [0, 1e6]^n or [-bound, 1e6+bound]^n
box_probs = [
    exponential_box(10),
    smooth_sine_box(10),
    polynomial_i_box(10),
    logarithmic_box(10),
]
for prob in box_probs
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    println("  Problem: $pname")
    for Alg in ALGS
        try
            solver = Alg(Fp, Cp; x0=x0p)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 4: Higher dimension (n=100)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 4: Higher dimension (n=100) ===")
for prob in [exponential_ball(100), smooth_sine_box(100), arwhead_ball(100)]
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    println("  Problem: $pname")
    for Alg in ALGS
        try
            solver = Alg(Fp, Cp; x0=x0p)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 5: SolverConfig backward compatibility
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 5: SolverConfig backward compatibility ===")
c_old = SolverConfig("old-style", (; λ=0.3))
c_new = SolverConfig("new-style", (;), IHZIPM)
check("2-arg SolverConfig defaults to MISTTDFPM", c_old.constructor === MISTTDFPM)
check("3-arg SolverConfig uses given constructor",  c_new.constructor === IHZIPM)

# ─────────────────────────────────────────────────────────────────────────────
# Test 6: run_single with each algorithm via SolverConfig
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 6: run_single with each algorithm ===")
test_prob = exponential_ball(10)
for (name, Alg) in [("MISTTDFPM", MISTTDFPM), ("IHZIPM", IHZIPM),
                     ("STTDFPM", STTDFPM), ("ISTTDFPM", ISTTDFPM)]
    config = SolverConfig(name, (;), Alg)
    result = run_single(config, test_prob; maxiter=500)
    check("run_single($name): conv=$(result.converged), error=$(result.error)", !result.error)
end

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
println("\n" * "="^50)
total = passed + failed
println("Results: $passed/$total passed, $failed failed")
failed > 0 && println("⚠  Some tests failed — review output above.")
failed == 0 && println("All tests passed.")
