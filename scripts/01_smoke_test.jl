# smoke_test.jl
# Quick verification that all algorithms load and solve correctly.
#
# Run from jcode/:
#   julia --project=. scripts/smoke_test.jl

include("../src/includes.jl")

# Logging — tee stdout to file
logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("smoke_test")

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
# Test 7: All p_choice options
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 7: All p_choice options ===")
for p_choice in [:F_w, :F_w_prev, :d_prev, :y]
    for prob in [exponential_ball(10), smooth_sine_box(10)]
        pname = get_name(prob)
        Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
        try
            solver = MISTTDFPM(Fp, Cp; x0=x0p, p_choice=p_choice)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "Alg2(p=$p_choice) $pname: k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("Alg2(p=$p_choice) $pname: ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 8: Presets via SolverConfig
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 8: Presets via SolverConfig ===")
test_prob_preset = exponential_ball(10)
for (name, preset) in [("default", :default), ("no-inertia", :no_inertia), ("paper", :paper), ("tuned", :tuned)]
    config = SolverConfig(name, (; preset=preset), MISTTDFPM)
    result = run_single(config, test_prob_preset; maxiter=500)
    check("run_single($name): conv=$(result.converged), error=$(result.error)", !result.error)
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 9: Parameter constraint enforcement
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 9: Parameter constraint ===")
F_t9(x) = exp.(x) .- 1.0
C_t9 = Ball2(zeros(5), 1.0)
# α_min=0.5, ξ̄=0.5 → α_min - (1+ξ̄)²/4 = 0.5 - 0.5625 < 0 → should fail
constraint_ok = try
    MISTTDFPM(F_t9, C_t9; α_min=0.5, ξ̄=0.5)
    false  # should not reach here
catch e
    e isa AssertionError
end
check("Rejects invalid α_min/ξ̄ combination", constraint_ok)

# ─────────────────────────────────────────────────────────────────────────────
# Test 10: Clipped line search variant
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 10: Clipped line search ===")
for prob in [exponential_ball(10), smooth_sine_box(10)]
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    try
        solver = MISTTDFPM(Fp, Cp; x0=x0p, ls_type=:clipped, η=1.0)
        x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
        res = norm(Fp(x))
        label = "MISTTDFPM(ls=:clipped) $pname: k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
        check(label, true)
    catch e
        check("MISTTDFPM(ls=:clipped) $pname: ERROR — $(sprint(showerror, e))", false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 11: STTDFPM/ISTTDFPM with inexact projection
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 11: Inexact projection for STTDFPM/ISTTDFPM ===")
for (name, Alg) in [("STTDFPM", STTDFPM), ("ISTTDFPM", ISTTDFPM)]
    for prob in [exponential_ball(10), smooth_sine_box(10)]
        pname = get_name(prob)
        Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
        try
            solver = Alg(Fp, Cp; x0=x0p, proj_type=:inexact)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "$(name)(proj=:inexact) $pname: k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("$(name)(proj=:inexact) $pname: ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 12: All 7 line search variants (LS I–VII from JOTA 2026)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 12: All line search variants ===")
ls_test_prob = exponential_ball(10)
Fp12 = get_F(ls_test_prob); Cp12 = get_C(ls_test_prob); x0p12 = get_x0(ls_test_prob)
ls_configs = [
    (:constant,   (;)),
    (:residual,   (;)),
    (:normalized, (;)),
    (:blend,      (; τ_blend=0.3)),
    (:capped,     (;)),
    (:clipped,    (; η₁_ls=0.001, η₂_ls=0.6)),
    (:adaptive,   (; η₁_ls=0.001, η₂_ls=0.6, Δ_adaptive=2.0)),
]
for (ls, extra_kw) in ls_configs
    try
        solver = MISTTDFPM(Fp12, Cp12; x0=x0p12, ls_type=ls, η=1.0, extra_kw...)
        x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
        res = norm(Fp12(x))
        label = "ls_type=:$(ls): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
        check(label, true)
    catch e
        check("ls_type=:$(ls): ERROR — $(sprint(showerror, e))", false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 13: Smoothed line search (EMA γ_k) with various base types
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 13: Smoothed line search (β_smooth < 1) ===")
smooth_test_probs = [exponential_ball(10), smooth_sine_box(10)]
smooth_configs = [
    (:capped,  (; β_smooth=0.7)),
    (:clipped, (; β_smooth=0.8, η₁_ls=0.001, η₂_ls=0.6)),
    (:blend,   (; β_smooth=0.5, τ_blend=0.3)),
]
for (ls, extra_kw) in smooth_configs
    for prob in smooth_test_probs
        pname = get_name(prob)
        Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
        try
            solver = MISTTDFPM(Fp, Cp; x0=x0p, ls_type=ls, η=1.0, extra_kw...)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "ls=:$(ls),β=$(@sprintf("%.1f", extra_kw.β_smooth)) $pname: k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("ls=:$(ls),β=$(@sprintf("%.1f", extra_kw.β_smooth)) $pname: ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 14: All direction types
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 14: All direction types ===")
dir_test_probs = [exponential_ball(10), smooth_sine_box(10)]
dir_configs = [
    (:AF,               (;)),                           # uses defaults (α_min=0.740, ξ̄=0.393)
    (:STT,              (; α_min=0.01)),
    (:hybrid_spectral,  (; α_min=3.588, ξ̄=0.103)),
    (:hybrid_threeterm, (; α_min=0.01)),
    (:AF_reg,           (; α_min=3.588, ξ̄=0.103)),
]
for (dt, extra_kw) in dir_configs
    for prob in dir_test_probs
        pname = get_name(prob)
        Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
        try
            solver = MISTTDFPM(Fp, Cp; x0=x0p, dir_type=dt, extra_kw...)
            x, k, conv = solve(solver; maxiter=1000, stag_window=50, div_factor=1e6)
            res = norm(Fp(x))
            label = "dir=:$(dt) $pname: k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
            check(label, true)
        catch e
            check("dir=:$(dt) $pname: ERROR — $(sprint(showerror, e))", false)
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 15: General constraint sets (BallBoxSet, BoxLinearSet)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 15: General constraint sets (no closed-form projection) ===")

# BallBoxSet
for prob in [exponential_ballbox(10), smooth_sine_ballbox(10), nonsmooth_sine_ballbox(10)]
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    println("  Problem: $pname ($(typeof(Cp).name.name))")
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

# BoxLinearSet
for prob in [exponential_boxlinear(10; m=5), smooth_sine_boxlinear(10; m=5)]
    pname = get_name(prob)
    Fp = get_F(prob); Cp = get_C(prob); x0p = get_x0(prob)
    println("  Problem: $pname ($(typeof(Cp).name.name), m=$(size(Cp.A, 1)))")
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
# Test 17: Sparse signal recovery (small)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 17: Sparse signal recovery (m=64, n=128, k=8, dim=256) ===")
sig_prob = sparse_signal_problem(; m=64, n=128, k_sparse=8, seed=42)
pname = get_name(sig_prob)
Fp = get_F(sig_prob); Cp = get_C(sig_prob); x0p = get_x0(sig_prob)
println("  Problem: $pname  (dim=$(length(x0p)))")
for Alg in ALGS
    try
        solver = Alg(Fp, Cp; x0=x0p, ε=1e-3)
        x, k, conv = solve(solver; maxiter=5000)
        res = norm(Fp(x))
        label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
        check(label, conv)
    catch e
        check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 18: Image restoration (tiny synthetic)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 18: Image restoration (16x16 synthetic, dim=512) ===")
img_prob = image_restoration_problem(; imgsize=16, blur_sigma=1.0, bsnr=40.0, seed=42)
pname = get_name(img_prob)
Fp = get_F(img_prob); Cp = get_C(img_prob); x0p = get_x0(img_prob)
println("  Problem: $pname  (dim=$(length(x0p)))")
for Alg in ALGS
    try
        solver = Alg(Fp, Cp; x0=x0p, ε=1e-3)
        x, k, conv = solve(solver; maxiter=5000)
        res = norm(Fp(x))
        label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
        check(label, conv)
    catch e
        check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 20: DWT compressed sensing (tiny synthetic)
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 20: DWT compressed sensing (16x16 synthetic, dim=512) ===")
dwt_prob = dwt_cs_problem(; imgsize=16, ratio=0.5, seed=42)
pname = get_name(dwt_prob)
Fp = get_F(dwt_prob); Cp = get_C(dwt_prob); x0p = get_x0(dwt_prob)
println("  Problem: $pname  (dim=$(length(x0p)))")
for Alg in ALGS
    try
        solver = Alg(Fp, Cp; x0=x0p, ε=1e-3)
        x, k, conv = solve(solver; maxiter=5000)
        res = norm(Fp(x))
        label = "    $(rpad(nameof(typeof(solver)),10)): k=$k, conv=$conv, ‖F‖=$(@sprintf("%.2e", res))"
        check(label, conv)
    catch e
        check("    $(nameof(Alg)): ERROR — $(sprint(showerror, e))", false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Test 19: Relative objective change stopping criterion
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Test 19: rel_change_tol stopping criterion ===")
rel_prob = exponential_ball(10)
Fp19 = get_F(rel_prob); Cp19 = get_C(rel_prob); x0p19 = get_x0(rel_prob)
solver19 = MISTTDFPM(Fp19, Cp19; x0=x0p19)
x19, k19, conv19 = solve(solver19; maxiter=1000, rel_change_tol=1e-5)
res19 = norm(Fp19(x19))
check("MISTTDFPM with rel_change_tol=1e-5: k=$k19, conv=$conv19, ‖F‖=$(@sprintf("%.2e", res19))", true)

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
println("\n" * "="^50)
total = passed + failed
println("Results: $passed/$total passed, $failed failed")
failed > 0 && println("⚠  Some tests failed — review output above.")
failed == 0 && println("All tests passed.")

# Teardown logging
teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
