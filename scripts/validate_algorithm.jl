# validate_algorithm.jl
# Comprehensive validation of MISTTDFPM Algorithm 1
#
# Run from jcode/:
#   julia scripts/validate_algorithm.jl

include("../src/includes.jl")


# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("validate_algorithm")

# =============================================================================
# Test infrastructure
# =============================================================================

const _npassed = Ref(0)
const _nfailed = Ref(0)
const tol = 1e-12       # Tolerance for exact/hand-computed checks
const bound_tol = 1e-8  # Tolerance for theoretical inequality checks

function check(cond::Bool, name::String)
    if cond
        _npassed[] += 1
        println("  PASS: $name")
    else
        _nfailed[] += 1
        println("  FAIL: $name")
    end
end

# Known-solution problems (x* = 0) that use fast constraint sets
function known_solution_problems_fast(n)
    [exponential_ball(n), exponential_box(n), smooth_sine_box(n)]
end

# Known-solution problems including triangle
function known_solution_problems(n)
    [exponential_ball(n), exponential_box(n), smooth_sine_box(n), nonsmooth_sine_triangle(n)]
end

# #############################################################################
#
#  PART 1: Component Verification
#
# #############################################################################

println("="^70)
println("PART 1: Component Verification")
println("="^70)

# =============================================================================
# 1.1 inertial_step
# =============================================================================

println("\n--- 1.1 inertial_step ---")

# Case A: Normal -- tau/||diff|| < lambda, so tau binds
let
    w, lk = inertial_step([0.0, 0.0], [1.0, 0.0], 0.5, 0.9)
    check(isapprox(lk, 0.5; atol=tol), "1.1a: lambda_k = 0.5 (tau binding)")
    check(isapprox(w, [1.5, 0.0]; atol=tol), "1.1a: w = [1.5, 0]")
end

# Case B: lambda binding -- tau/||diff|| > lambda
let
    w, lk = inertial_step([0.0, 0.0], [1.0, 0.0], 2.0, 0.9)
    check(isapprox(lk, 0.9; atol=tol), "1.1b: lambda_k = 0.9 (lambda binding)")
    check(isapprox(w, [1.9, 0.0]; atol=tol), "1.1b: w = [1.9, 0]")
end

# Case C: x_prev == x (zero diff, lambda_k = lambda)
let
    w, lk = inertial_step([1.0, 1.0], [1.0, 1.0], 0.5, 0.9)
    check(isapprox(lk, 0.9; atol=tol), "1.1c: lambda_k = lambda when x_prev == x")
    check(isapprox(w, [1.0, 1.0]; atol=tol), "1.1c: w = x when x_prev == x")
end

# Case D: 3D vector
let
    w, lk = inertial_step([1.0, 2.0, 3.0], [2.0, 2.0, 3.0], 0.3, 0.8)
    # diff = [1,0,0], ||diff|| = 1, lambda_bar = min(0.3/1, 0.8) = 0.3
    check(isapprox(lk, 0.3; atol=tol), "1.1d: lambda_k = 0.3 in 3D")
    check(isapprox(w, [2.3, 2.0, 3.0]; atol=tol), "1.1d: w = [2.3, 2, 3]")
end


# =============================================================================
# 1.2 compute_direction at k=0
# =============================================================================

println("\n--- 1.2 compute_direction (k=0) ---")

let
    F_w = [0.7, -0.3, 0.5]
    params = DirectionParams(0.1, 10.0, 1.0, 0.5, k -> 0.25)
    d, theta_k = compute_direction(zeros(3), zeros(3), zeros(3), F_w, zeros(3), 0, params)
    check(isapprox(d, -F_w; atol=tol), "1.2: d_0 = -F(w_0)")
    check(isapprox(theta_k, 1.0; atol=tol), "1.2: theta_k = 1.0 at k=0")
end

# Extra: different F_w
let
    F_w = [1.0, 2.0, 3.0, 4.0, 5.0]
    params = DirectionParams(0.1, 10.0, 1.0, 0.5, k -> 0.25)
    d, theta_k = compute_direction(ones(5), ones(5), zeros(5), F_w, F_w, 0, params)
    check(isapprox(d, -F_w; atol=tol), "1.2: d_0 = -F(w_0) (5D)")
    check(isapprox(theta_k, 1.0; atol=tol), "1.2: theta_k = 1.0 at k=0 (5D)")
end


# =============================================================================
# 1.3 compute_direction at k >= 1
# =============================================================================

println("\n--- 1.3 compute_direction (k>=1) ---")

let
    # Set up specific inputs
    w = [1.0, 2.0, 3.0]
    w_prev = [0.5, 1.5, 2.5]
    d_prev = [-0.5, -0.3, -0.1]
    F_w = [0.7, 0.4, 0.2]
    F_w_prev = [1.0, 0.8, 0.5]
    k = 1
    a_min, a_max, kappa, tbar = 0.1, 10.0, 1.0, 0.5
    t_val = 0.25
    params = DirectionParams(a_min, a_max, kappa, tbar, k -> t_val)

    # Recompute all intermediates in the test (same formulas as direction.jl)
    y = F_w - F_w_prev
    s = w - w_prev
    Fp_nsq = dot(F_w_prev, F_w_prev)
    gamma = 1.0 + max(0.0, -dot(y, d_prev) / Fp_nsq)
    v = y + gamma * d_prev
    v_nsq = dot(v, v)
    theta_exp = clamp(dot(v, s) / v_nsq, a_min, a_max)
    mu = max(kappa * norm(d_prev) * norm(y), Fp_nsq)
    t_k = clamp(t_val, 0.0, tbar)
    Fd = dot(F_w, d_prev)
    Fy = dot(F_w, y)
    y_nsq = dot(y, y)
    beta = theta_exp * Fy / mu - y_nsq * Fd / mu^2
    alpha_dir = t_k * theta_exp * Fd / mu
    d_exp = -theta_exp * F_w + beta * d_prev + alpha_dir * y

    # Call the function
    d, theta_k = compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params)

    check(isapprox(theta_k, theta_exp; atol=tol), "1.3: theta_k matches formula")
    check(isapprox(d, d_exp; atol=tol), "1.3: d matches full formula")
    check(gamma >= 1.0, "1.3: gamma >= 1")
    check(theta_k >= a_min - tol && theta_k <= a_max + tol, "1.3: theta_k in [a_min, a_max]")
end

# Second test case with different values where gamma > 1
let
    w = [2.0, 1.0]
    w_prev = [1.0, 0.5]
    d_prev = [-1.0, -0.5]
    F_w = [0.5, 0.3]
    F_w_prev = [0.8, 0.6]
    k = 2
    a_min, a_max, kappa, tbar = 0.1, 10.0, 1.0, 0.5
    t_val = 0.25
    params = DirectionParams(a_min, a_max, kappa, tbar, k -> t_val)

    y = F_w - F_w_prev
    s = w - w_prev
    Fp_nsq = dot(F_w_prev, F_w_prev)

    # Check if -dot(y, d_prev) > 0 to get gamma > 1
    neg_yd = -dot(y, d_prev)
    gamma = 1.0 + max(0.0, neg_yd / Fp_nsq)
    v = y + gamma * d_prev
    v_nsq = dot(v, v)
    theta_exp = v_nsq > 0 ? clamp(dot(v, s) / v_nsq, a_min, a_max) : (a_min + a_max) / 2
    mu = max(kappa * norm(d_prev) * norm(y), Fp_nsq)
    t_k = clamp(t_val, 0.0, tbar)
    Fd = dot(F_w, d_prev)
    Fy = dot(F_w, y)
    y_nsq = dot(y, y)
    beta = theta_exp * Fy / mu - y_nsq * Fd / mu^2
    alpha_dir = t_k * theta_exp * Fd / mu
    d_exp = -theta_exp * F_w + beta * d_prev + alpha_dir * y

    d, theta_k = compute_direction(w, w_prev, d_prev, F_w, F_w_prev, k, params)

    check(isapprox(d, d_exp; atol=tol), "1.3: d matches formula (case 2)")
    check(isapprox(theta_k, theta_exp; atol=tol), "1.3: theta_k matches (case 2)")
end


# =============================================================================
# 1.4 Sufficient descent (Lemma 3.2)
# 1.5 Trust region (Lemma 3.2)
#
# F(w_k)^T d_k <= -m1 ||F(w_k)||^2   (sufficient descent)
# m1 ||F(w_k)|| <= ||d_k|| <= m2 ||F(w_k)||   (trust region)
#
# m1 = alpha_min * (1 - (1 + tbar)^2 / 4)
# m2 = alpha_max + (tbar + 1) * alpha_max / kappa + 1 / kappa^2
# =============================================================================

println("\n--- 1.4 Sufficient descent + 1.5 Trust region (Lemma 3.2) ---")

for (pname, prob) in [("exponential_ball(10)", exponential_ball(10)),
    ("smooth_sine_box(10)", smooth_sine_box(10))]
    println("  Problem: $pname")
    F = get_F(prob)
    C = get_C(prob)
    x0 = get_x0(prob)

    solver = MISTTDFPM(F, C; x0=x0)
    params = DirectionParams(solver)
    it = Iterationcounter()

    m1 = solver.α_min * (1.0 - (1.0 + solver.t̄)^2 / 4.0)
    m2 = solver.α_max + (solver.t̄ + 1.0) * solver.α_max / solver.κ + 1.0 / solver.κ^2

    # Manual iteration loop
    x_prev = copy(x0)
    x = copy(x0)
    w_prev = copy(x0)
    d_prev = zeros(length(x0))
    F_w_prev = F(x0)

    descent_ok = true
    trust_ok = true
    n_iters = 0

    for k in 0:9
        # Compute w, F_w, d
        if k == 0
            w_cur = copy(x)
            F_w_cur = F(w_cur)
            d_cur, _ = compute_direction(w_cur, w_cur, zeros(length(x)), F_w_cur, F_w_cur, 0, params)
        else
            tau_k = solver.τ(k)
            w_cur, _ = inertial_step(x_prev, x, tau_k, solver.λ)
            F_w_cur = F(w_cur)
            d_cur, _ = compute_direction(w_cur, w_prev, d_prev, F_w_cur, F_w_prev, k, params)
        end

        if norm(d_cur) < 1e-14
            break
        end

        Fw_nsq = dot(F_w_cur, F_w_cur)
        Fw_norm = sqrt(Fw_nsq)
        d_norm = norm(d_cur)
        descent = dot(F_w_cur, d_cur)

        # 1.4: Sufficient descent
        if descent > -m1 * Fw_nsq + bound_tol
            descent_ok = false
            println("    descent FAIL at k=$k: F^T d = $descent, bound = $(-m1 * Fw_nsq)")
        end

        # 1.5: Trust region
        if d_norm < m1 * Fw_norm - bound_tol
            trust_ok = false
            println("    trust lower FAIL at k=$k: ||d|| = $d_norm < m1*||F|| = $(m1 * Fw_norm)")
        end
        if d_norm > m2 * Fw_norm + bound_tol
            trust_ok = false
            println("    trust upper FAIL at k=$k: ||d|| = $d_norm > m2*||F|| = $(m2 * Fw_norm)")
        end

        # Advance state
        alpha_k, z_k, F_z, _ = armijo_linesearch(F, w_cur, d_cur, solver.η, solver.ρ, solver.σ, solver.ψ₁, solver.ψ₂)
        zeta_k = compute_projection_step(w_cur, z_k, F_z)
        v = w_cur - zeta_k * F_z
        theta_proj = solver.θ(k)
        x_next = P(C, x, v, theta_proj, it)

        x_prev = copy(x)
        x = x_next
        w_prev = copy(w_cur)
        d_prev = copy(d_cur)
        F_w_prev = copy(F_w_cur)
        n_iters = k
    end

    check(descent_ok, "1.4 $pname: sufficient descent for $(n_iters+1) iterations")
    check(trust_ok, "1.5 $pname: trust region for $(n_iters+1) iterations")
end


# =============================================================================
# 1.6 armijo_linesearch
# =============================================================================

println("\n--- 1.6 armijo_linesearch ---")

for (pname, prob) in [("exponential_ball(5)", exponential_ball(5)),
    ("smooth_sine_box(5)", smooth_sine_box(5))]
    F = get_F(prob)
    x0 = get_x0(prob)
    w = copy(x0)
    F_w = F(w)
    d = -F_w   # k=0 direction

    eta, rho, sigma, psi1, psi2 = 1.0, 0.5, 0.1, 1.0, 1.0
    alpha, z, F_z, i = armijo_linesearch(F, w, d, eta, rho, sigma, psi1, psi2)

    check(alpha > 0.0, "1.6 $pname: alpha > 0")
    check(isapprox(z, w + alpha * d; atol=tol), "1.6 $pname: z = w + alpha*d")

    # Verify Armijo condition: -F(z)^T d >= sigma * alpha * psi_k * ||d||^2
    psi_k = min(psi1, psi2 * norm(F_z))
    lhs = -dot(F_z, d)
    rhs = sigma * alpha * psi_k * dot(d, d)
    check(lhs >= rhs - bound_tol, "1.6 $pname: Armijo condition holds")
end


# =============================================================================
# 1.7 compute_projection_step
# =============================================================================

println("\n--- 1.7 compute_projection_step ---")

# Case A: zeta = 0.5
let
    w = [2.0, 0.0]
    z = [1.0, 0.0]
    F_z = [1.0, 1.0]
    # zeta = <F_z, w-z> / ||F_z||^2 = <[1,1],[1,0]> / 2 = 1/2 = 0.5
    zeta = compute_projection_step(w, z, F_z)
    check(isapprox(zeta, 0.5; atol=tol), "1.7a: zeta = 0.5")
end

# Case B: zeta = 0 when ||F_z|| ~ 0 (safeguard)
let
    w = [1.0, 0.0]
    z = [0.5, 0.0]
    F_z = [1e-15, 1e-15]
    zeta = compute_projection_step(w, z, F_z)
    check(isapprox(zeta, 0.0; atol=tol), "1.7b: zeta = 0 (safeguard)")
end

# Case C: zeta = 1.0
let
    w = [2.0, 0.0]
    z = [1.0, 0.0]
    F_z = [1.0, 0.0]
    # zeta = <[1,0],[1,0]> / 1 = 1.0
    zeta = compute_projection_step(w, z, F_z)
    check(isapprox(zeta, 1.0; atol=tol), "1.7c: zeta = 1.0")
end

# Case D: negative zeta (when F_z and w-z point in opposite directions)
let
    w = [0.0, 0.0]
    z = [1.0, 0.0]
    F_z = [1.0, 0.0]
    # zeta = <[1,0],[-1,0]> / 1 = -1.0
    zeta = compute_projection_step(w, z, F_z)
    check(isapprox(zeta, -1.0; atol=tol), "1.7d: zeta = -1.0 (negative)")
end

# Case E: general 3D
let
    w = [3.0, 1.0, 2.0]
    z = [1.0, 0.0, 1.0]
    F_z = [2.0, 1.0, 0.5]
    # w - z = [2, 1, 1]
    # <F_z, w-z> = 4 + 1 + 0.5 = 5.5
    # ||F_z||^2 = 4 + 1 + 0.25 = 5.25
    zeta = compute_projection_step(w, z, F_z)
    check(isapprox(zeta, 5.5 / 5.25; atol=tol), "1.7e: zeta = 5.5/5.25 (3D)")
end


# =============================================================================
# 1.8 P() feasibility -- projection result in C
# =============================================================================

println("\n--- 1.8 P() feasibility ---")

let it = Iterationcounter()

    # Ball2
    C_ball = Ball2(zeros(3), 1.0)
    v_outside = [2.0, 0.0, 0.0]   # outside the ball
    u = [0.5, 0.0, 0.0]           # reference point in C
    x_proj = P(C_ball, u, v_outside, 0.3, it)
    check(x_proj in C_ball, "1.8: Ball2 projection is in C")
    check(norm(x_proj) <= 1.0 + bound_tol, "1.8: Ball2 projection ||x|| <= 1")

    # Ball2 -- point already inside
    v_inside = [0.1, 0.2, 0.1]
    x_proj_in = P(C_ball, u, v_inside, 0.3, it)
    check(isapprox(x_proj_in, v_inside; atol=1e-6), "1.8: Ball2 interior point stays")

    # Hyperrectangle (box)
    C_box = Hyperrectangle([0.5, 0.5], [0.5, 0.5])   # [0,1]^2
    v_out_box = [2.0, 2.0]
    u_box = [0.5, 0.5]
    x_proj_box = P(C_box, u_box, v_out_box, 0.3, it)
    check(x_proj_box in C_box, "1.8: Box projection is in C")

    # Box -- point inside
    v_in_box = [0.3, 0.7]
    x_proj_box_in = P(C_box, u_box, v_in_box, 0.3, it)
    check(isapprox(x_proj_box_in, v_in_box; atol=1e-6), "1.8: Box interior point stays")

    # HPolyhedron (triangle set) -- small dimension
    C_tri = triangle_set(3; lower=0.0, β=3.0)   # {x >= 0, sum(x) <= 3}
    v_out_tri = [3.0, 3.0, 3.0]                  # sum = 9 > 3
    u_tri = [0.5, 0.5, 0.5]
    x_proj_tri = P(C_tri, u_tri, v_out_tri, 0.3, it)
    check(x_proj_tri in C_tri, "1.8: Triangle projection is in C")
    check(all(x_proj_tri .>= -bound_tol), "1.8: Triangle projection x >= 0")
    check(sum(x_proj_tri) <= 3.0 + bound_tol, "1.8: Triangle projection sum(x) <= beta")

    # Triangle -- point inside
    v_in_tri = [0.3, 0.3, 0.3]
    x_proj_tri_in = P(C_tri, u_tri, v_in_tri, 0.3, it)
    check(isapprox(x_proj_tri_in, v_in_tri; atol=1e-6), "1.8: Triangle interior point stays")
end


# #############################################################################
#
#  PART 2: Convergence Validation
#
# #############################################################################

println("\n\n" * "="^70)
println("PART 2: Convergence Validation")
println("="^70)

# =============================================================================
# 2.1 Known-solution problems -- verify ||x - x*|| < tol at n=10,100,1000
# =============================================================================

println("\n--- 2.1 Known-solution convergence ---")

for n in [10, 100, 1000]
    println("  n = $n")
    probs = n >= 1000 ? known_solution_problems_fast(n) : known_solution_problems(n)

    for prob in probs
        pname = get_name(prob)
        F = get_F(prob)
        C = get_C(prob)
        x0 = get_x0(prob)
        x_star = get_solution(prob)

        solver = MISTTDFPM(F, C; x0=x0)
        x, k, converged = solve(solver; maxiter=2000)

        check(converged, "2.1 $pname n=$n: converged")
        if converged && x !== nothing
            check(norm(F(x)) < solver.ε, "2.1 $pname n=$n: ||F(x)|| < eps")
            check(norm(x - x_star) < 1e-4, "2.1 $pname n=$n: ||x - x*|| < 1e-4")
        else
            # Register additional failures so count stays consistent
            _nfailed[] += 2
            println("  FAIL: 2.1 $pname n=$n: ||F(x)|| < eps (did not converge)")
            println("  FAIL: 2.1 $pname n=$n: ||x - x*|| < 1e-4 (did not converge)")
        end
    end
end


# =============================================================================
# 2.2 Convergence history -- residual decreasing
# =============================================================================

println("\n--- 2.2 Convergence history ---")

for (pname, prob) in [("exponential_ball(50)", exponential_ball(50)),
    ("smooth_sine_box(50)", smooth_sine_box(50))]
    F = get_F(prob)
    C = get_C(prob)
    x0 = get_x0(prob)

    solver = MISTTDFPM(F, C; x0=x0)
    residuals = Float64[]
    for x in Iterators.take(solver, 500)
        push!(residuals, norm(F(x)))
    end

    nres = length(residuals)
    check(nres >= 2, "2.2 $pname: produced iterations")

    if nres >= 2
        check(residuals[end] < 0.01 * residuals[1],
            "2.2 $pname: final residual < 1% of initial")
        check(residuals[end] < solver.ε,
            "2.2 $pname: final residual < tolerance")

        # Check overall decreasing trend: final < initial, and fewer than 30%
        # of iterations have increasing residual
        n_increases = count(i -> residuals[i] > residuals[i-1] + 1e-14, 2:nres)
        frac_inc = n_increases / (nres - 1)
        check(frac_inc < 0.3, "2.2 $pname: <30% iterations with residual increase (got $(round(frac_inc*100,digits=1))%)")
    end
end


# =============================================================================
# 2.3 Multi-dimensional scaling -- all problems at n=10, 100, 1000
# =============================================================================

println("\n--- 2.3 Multi-dimensional scaling ---")

for n in [10, 100, 1000]
    println("  n = $n")
    probs = n >= 1000 ? safe_all_problems(n) : all_problems(n)

    println("  ", rpad("Problem", 35), rpad("Iters", 8), rpad("Conv", 6), "||F(x)||")
    println("  ", "-"^60)

    for prob in probs
        pname = get_name(prob)
        F = get_F(prob)
        C = get_C(prob)
        x0 = get_x0(prob)

        try
            solver = MISTTDFPM(F, C; x0=x0)
            x, k, converged = solve(solver; maxiter=50)

            fnorm = (x !== nothing) ? norm(F(x)) : NaN
            status = converged ? "Yes" : "No"
            println("  ", rpad(pname, 35), rpad(string(k), 8), rpad(status, 6), @sprintf("%.2e", fnorm))

            # Hard convergence check only for known-solution problems;
            # informational for others (some problems may not converge)
            x_star = get_solution(prob)
            if x_star !== nothing
                check(converged, "2.3 $pname n=$n: converged")
                if converged && x !== nothing
                    check(norm(x - x_star) < 1e-4, "2.3 $pname n=$n: ||x - x*|| < 1e-4")
                end
            else
                if !converged
                    println("  INFO: $pname n=$n did not converge (no known solution)")
                end
            end
        catch e
            println("  ", rpad(pname, 35), "ERROR: ", sprint(showerror, e))
        end
    end
    println()
end


# #############################################################################
#
#  PART 3: Cross-Validation
#
# #############################################################################

println("\n" * "="^70)
println("PART 3: Cross-Validation")
println("="^70)

# =============================================================================
# 3.1 Distance monotonicity (when x* is known)
#
# From convergence proof: ||x_{k+1} - x*||^2 <= ||w_k - x*||^2 (up to
# summable error tau_k). Track ||x_k - x*|| and verify approximately
# non-increasing.
# =============================================================================

println("\n--- 3.1 Distance monotonicity ---")

for (pname, prob) in [("exponential_ball(10)", exponential_ball(10)),
    ("smooth_sine_box(10)", smooth_sine_box(10))]
    F = get_F(prob)
    C = get_C(prob)
    x0 = get_x0(prob)
    x_star = get_solution(prob)

    solver = MISTTDFPM(F, C; x0=x0)
    distances = Float64[]
    for x in Iterators.take(solver, 500)
        push!(distances, norm(x - x_star))
    end

    nd = length(distances)
    check(nd >= 2, "3.1 $pname: produced iterations (got $nd)")

    if nd >= 2
        # Final distance < 10% of initial
        check(distances[end] < 0.1 * distances[1],
            "3.1 $pname: final dist < 10% of initial")

        # Count increases -- allow small transient increases (summable error)
        n_inc = count(i -> distances[i] > distances[i-1] + 1e-10, 2:nd)
        frac_inc = n_inc / (nd - 1)
        check(frac_inc < 0.3,
            "3.1 $pname: <30% iterations with dist increase (got $(round(frac_inc*100,digits=1))%)")

        # Overall monotone trend: max distance in second half < max in first half
        half = nd ÷ 2
        if half >= 1
            max_first = maximum(distances[1:half])
            max_second = maximum(distances[half+1:end])
            check(max_second < max_first + 1e-6,
                "3.1 $pname: second half max dist < first half max dist")
        end
    end
end


# =============================================================================
# 3.2 Exact projection comparison
#
# Run with near-exact projection (theta_k = 0.001) vs default inexact
# and confirm both converge to the same solution.
#
# NOTE: theta = k -> 0.0 would cause FW to loop forever (stopping criterion
# FW_gap < 0 is never satisfied). We use a small positive theta instead.
# =============================================================================

println("\n--- 3.2 Exact projection comparison ---")

for (pname, prob) in [("exponential_ball(10)", exponential_ball(10)),
    ("smooth_sine_box(10)", smooth_sine_box(10))]
    F = get_F(prob)
    C = get_C(prob)
    x0 = get_x0(prob)

    # Inexact: default theta
    solver_inexact = MISTTDFPM(F, C; x0=x0)
    x_inex, k_inex, conv_inex = solve(solver_inexact; maxiter=2000)

    # Near-exact: very small theta
    solver_exact = MISTTDFPM(F, C; x0=x0, θ=k -> 0.001)
    x_exact, k_exact, conv_exact = solve(solver_exact; maxiter=2000)

    check(conv_inex, "3.2 $pname: inexact converged")
    check(conv_exact, "3.2 $pname: near-exact converged")

    if conv_inex && conv_exact && x_inex !== nothing && x_exact !== nothing
        dist = norm(x_inex - x_exact)
        check(dist < 1e-3,
            "3.2 $pname: ||x_inexact - x_exact|| = $(round(dist, sigdigits=3)) < 1e-3")

        # Both should be close to x* = 0
        x_star = get_solution(prob)
        if x_star !== nothing
            check(norm(x_inex - x_star) < 1e-4,
                "3.2 $pname: inexact near x*")
            check(norm(x_exact - x_star) < 1e-4,
                "3.2 $pname: near-exact near x*")
        end
    end
end


# =============================================================================
# 3.3 MSTTDFPM (non-inertial variant)
#
# Verify that MSTTDFPM(F, C; ...) == MISTTDFPM(F, C; λ=0.0, ...) converges
# on known-solution problems and agrees with the inertial version.
# =============================================================================

println("\n--- 3.3 MSTTDFPM (non-inertial variant) ---")

for n in [10, 100]
    println("  n = $n")
    for prob in known_solution_problems_fast(n)
        pname = get_name(prob)
        F = get_F(prob)
        C = get_C(prob)
        x0 = get_x0(prob)
        x_star = get_solution(prob)

        # Run non-inertial variant
        solver_ni = MSTTDFPM(F, C; x0=x0)
        x_ni, k_ni, conv_ni = solve(solver_ni; maxiter=2000)

        check(conv_ni, "3.3 $pname n=$n: MSTTDFPM converged")
        if conv_ni && x_ni !== nothing
            check(norm(F(x_ni)) < solver_ni.ε,
                "3.3 $pname n=$n: MSTTDFPM ||F(x)|| < eps")
            check(norm(x_ni - x_star) < 1e-4,
                "3.3 $pname n=$n: MSTTDFPM ||x - x*|| < 1e-4")

            # Compare with inertial variant
            solver_i = MISTTDFPM(F, C; x0=x0)
            x_i, _, conv_i = solve(solver_i; maxiter=2000)

            if conv_i && x_i !== nothing
                check(norm(x_ni - x_i) < 1e-3,
                    "3.3 $pname n=$n: MSTTDFPM ≈ MISTTDFPM solution (dist=$(round(norm(x_ni - x_i), sigdigits=3)))")
            end
        else
            _nfailed[] += 2
            println("  FAIL: 3.3 $pname n=$n: MSTTDFPM ||F(x)|| < eps (did not converge)")
            println("  FAIL: 3.3 $pname n=$n: MSTTDFPM ||x - x*|| < 1e-4 (did not converge)")
        end
    end
end


# #############################################################################
#
#  Summary
#
# #############################################################################

println("\n\n" * "="^70)
total = _npassed[] + _nfailed[]
println("VALIDATION SUMMARY: $(_npassed[])/$total passed, $(_nfailed[])/$total failed")
if _nfailed[] == 0
    println("ALL TESTS PASSED")
else
    println("SOME TESTS FAILED")
end
println("="^70)

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
