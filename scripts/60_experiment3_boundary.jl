# 60_experiment3_boundary.jl
# Experiment 3: Boundary constraint problems — x* on ∂C
#
# Motivation:
#   Experiments 1–2 showed that iterates stayed inside C, making projections
#   trivially cheap and favoring STTDFPM/ISTTDFPM. This experiment uses
#   problems where x* lies on the BOUNDARY of C, forcing iterates to cross
#   ∂C and triggering non-trivial (expensive) projections.
#
#   MISTTDFPM/IHZIPM use Frank-Wolfe inexact projection (only needs σ),
#   while STTDFPM/ISTTDFPM must fall back to FW with γ≈0 (very expensive).
#
# Solvers:
#   1. MISTTDFPM           — our algorithm (tuned defaults, FW projection)
#   2. IHZIPM              — improved HZ CG + inexact projection (FW projection)
#   3. STTDFPM             — spectral three-term + exact projection (FW fallback)
#   4. ISTTDFPM            — inertial STTDFPM + exact projection (FW fallback)
#   5. STTDFPM-inexact     — STTDFPM + inexact projection (FW projection)
#   6. ISTTDFPM-inexact    — ISTTDFPM + inexact projection (FW projection)
#
# Problem families (15 total):
#   Family 1 — Shifted BallBox (5): Ball2 shifted so x*=0 is on ball boundary
#   Family 2 — Boundary polytope (5): BoxLinear with halfspace through x*=0, m=50
#   Family 3 — Dense polytope (5): BoxLinear with m=100 tight halfspaces near x*=0
#
# Dimensions: n ∈ {100, 500, 1000, 5000}
# Timeout: 120s per solve
#
# Output:
#   - Raw benchmark CSV
#   - Performance profile matrices
#   - Dolan-Moré profile plots (iterations, FW projections, F-evals, CPU time)
#   - Per-family analysis
#   - LaTeX summary tables
#
# Run from jcode/:
#   julia --project=. scripts/60_experiment3_boundary.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles
using Colors

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("experiment3_boundary")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [100, 500, 1_000, 5_000]
const MAXITER = 5000
const TIMEOUT = 120.0   # seconds per solve
const M_BOUNDARY = 50   # halfspaces for boundary polytope family
const M_DENSE = 100     # halfspaces for dense polytope family
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "experiment3")

# Solver configurations (6 solvers)
const CONFIGS = [
    # Our algorithm (tuned defaults)
    SolverConfig("MISTTDFPM", (;), MISTTDFPM),

    # Reference algorithms
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
]

# =============================================================================
# Style: colors and line styles per algorithm (order matches CONFIGS)
# =============================================================================

const STYLE_COLORS = [
    RGB(0.0, 0.45, 0.70),   # MISTTDFPM           — blue
    RGB(0.0, 0.62, 0.45),   # IHZIPM              — green
    RGB(0.58, 0.40, 0.74),  # STTDFPM             — purple
    RGB(0.58, 0.40, 0.74),  # ISTTDFPM            — purple (dashed)
    RGB(0.80, 0.47, 0.65),  # STTDFPM-inexact     — pink
    RGB(0.80, 0.47, 0.65),  # ISTTDFPM-inexact    — pink (dashed)
]
const STYLE_LS = [:solid, :solid, :solid, :dash, :solid, :dash]
const STYLE_LW = [2.5, 1.8, 1.8, 1.5, 1.8, 1.5]

# Inexact-projection solvers (for FW profile)
const INEXACT_IDX = [1, 2, 5, 6]   # MISTTDFPM, IHZIPM, STTDFPM-inexact, ISTTDFPM-inexact

# Family name patterns for filtering
const FAMILIES = [
    ("ShiftedBB", "ShiftedBB"),
    ("BdryPoly", "BdryPoly"),
    ("DensePoly", "DensePoly"),
]

# =============================================================================
# Build problem sets per dimension
# =============================================================================

println("="^70)
println("EXPERIMENT 3: BOUNDARY CONSTRAINT PROBLEMS")
println("="^70)
println()
println("Problem families:")
println("  Family 1: Shifted BallBox — Ball2 shifted so x*=0 is on ball boundary")
println("  Family 2: Boundary polytope — BoxLinear with halfspace through x*=0, m=$M_BOUNDARY")
println("  Family 3: Dense polytope — BoxLinear with m=$M_DENSE tight halfspaces near x*=0")
println("Timeout per solve: $(TIMEOUT)s")
println()

problems_by_dim = [(n, boundary_constraint_problems(n; m_boundary=M_BOUNDARY, m_dense=M_DENSE)) for n in DIMENSIONS]
print_config_summary(CONFIGS, problems_by_dim)

total_runs = sum(length(CONFIGS) * length(probs) for (_, probs) in problems_by_dim)
println("Total benchmark runs: $total_runs")
println()

# =============================================================================
# Feasibility check at smallest dimension
# =============================================================================

println("--- Feasibility check at n=$(DIMENSIONS[1]) ---")
n_min = DIMENSIONS[1]
probs_min = boundary_constraint_problems(n_min; m_boundary=M_BOUNDARY, m_dense=M_DENSE)
println("  Problems at n=$n_min: $(length(probs_min))")

for (i, prob) in enumerate(probs_min)
    pname = get_name(prob)
    C = get_C(prob)
    ctype = typeof(C).name.name
    print("  [$i] $pname ($ctype): ")

    # Verify x0 membership
    x0 = get_x0(prob)
    if !(x0 ∈ C)
        println("SKIP — x0 not in C")
        continue
    end

    # Quick solve test
    test_config = SolverConfig("feasibility_check", (;), MISTTDFPM)
    result = run_single(test_config, prob; maxiter=50, timeout=30.0)
    if result.error
        println("ERR — $(result.error_msg)")
    else
        println("$(result.iterations) iters, ‖F‖=$(round(result.final_residual, sigdigits=3)), cpu=$(round(result.cpu_time, digits=3))s")
    end
end
println()

# =============================================================================
# Run benchmark
# =============================================================================

println("Running benchmark with timeout=$(TIMEOUT)s per solve...")
df = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER, timeout=TIMEOUT)
save_results(df, RESULTS_DIR, "experiment3_raw")

# =============================================================================
# Summary
# =============================================================================

print_benchmark_summary(df)

# =============================================================================
# Timeout/error analysis
# =============================================================================

println("\n--- Timeout / Error Analysis ---")
for c in [cfg.name for cfg in CONFIGS]
    df_c = filter(r -> r.config == c, df)
    n_total = nrow(df_c)
    n_conv = sum(df_c.converged .& .!df_c.error)
    n_nc = sum(.!df_c.converged .& .!df_c.error)
    n_err = sum(df_c.error)
    n_timeout = sum((.!df_c.converged .& .!df_c.error .& (df_c.cpu_time .> TIMEOUT * 0.9)))
    println("  $(rpad(c, 22)) conv=$n_conv  NC=$n_nc  err=$n_err  likely_timeout=$n_timeout  / $n_total")
end

# =============================================================================
# Per-family analysis
# =============================================================================

println("\n--- Per Family ---")
for (family_name, pattern) in FAMILIES
    df_fam = filter(r -> occursin(pattern, r.problem), df)

    if nrow(df_fam) == 0
        println("  $family_name: no matching problems")
        continue
    end

    println("  $family_name problems:")
    for c in [cfg.name for cfg in CONFIGS]
        df_cc = filter(r -> r.config == c && !r.error, df_fam)
        if nrow(df_cc) > 0
            conv_rate = mean(df_cc.converged)
            conv_rows = filter(r -> r.converged, df_cc)
            mean_iter = nrow(conv_rows) > 0 ? mean(conv_rows.iterations) : NaN
            mean_fw = nrow(conv_rows) > 0 ? mean(conv_rows.fw_iters) : NaN
            mean_cpu = nrow(conv_rows) > 0 ? mean(conv_rows.cpu_time) : NaN
            @printf("    %-22s conv=%.2f  iter=%.1f  FW=%.1f  cpu=%.3fs\n",
                c, conv_rate, mean_iter, mean_fw, mean_cpu)
        else
            @printf("    %-22s (all errors)\n", c)
        end
    end
end

# =============================================================================
# Performance profile matrices
# =============================================================================

T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
    build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
save_results(T_df, RESULTS_DIR, "experiment3_matrix")

# =============================================================================
# Generate performance profile plots
# =============================================================================

println("\nGenerating performance profile plots...")
mkpath(RESULTS_DIR)

function styled_profile(T, names, colors, ls, lw; title="")
    p = performance_profile(
        PlotsBackend(), T, names;
        title=title,
        xlabel="τ",
        ylabel="P(r_{p,s} ≤ τ)",
        logscale=true,
        legend=:bottomright,
        linestyles=ls,
    )
    for (i, s) in enumerate(p.series_list)
        s[:linecolor] = colors[i]
        s[:linewidth] = lw[i]
    end
    return p
end

# Iteration count profile
p_iters = styled_profile(T_iters, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
    title="Performance Profile — Iterations (Boundary Constraints)")
savefig(p_iters, joinpath(RESULTS_DIR, "exp3_iterations.pdf"))
println("  Saved: exp3_iterations.pdf")

# F-evaluations profile
p_feval = styled_profile(T_feval, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
    title="Performance Profile — F-evaluations (Boundary Constraints)")
savefig(p_feval, joinpath(RESULTS_DIR, "exp3_fevals.pdf"))
println("  Saved: exp3_fevals.pdf")

# CPU time profile
p_cpu = styled_profile(T_cpu, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
    title="Performance Profile — CPU Time (Boundary Constraints)")
savefig(p_cpu, joinpath(RESULTS_DIR, "exp3_cpu_time.pdf"))
println("  Saved: exp3_cpu_time.pdf")

# FW projections profile — inexact-projection solvers only
T_fw_inexact = T_fw[:, INEXACT_IDX]
fw_names = config_names[INEXACT_IDX]
fw_colors = STYLE_COLORS[INEXACT_IDX]
fw_ls = STYLE_LS[INEXACT_IDX]
fw_lw = STYLE_LW[INEXACT_IDX]
p_fw = styled_profile(T_fw_inexact, fw_names, fw_colors, fw_ls, fw_lw;
    title="Performance Profile — FW Projections (Boundary Constraints)")
savefig(p_fw, joinpath(RESULTS_DIR, "exp3_fw_iterations.pdf"))
println("  Saved: exp3_fw_iterations.pdf")

# =============================================================================
# LaTeX tables
# =============================================================================

println("\nGenerating LaTeX tables...")

function generate_latex_table(df, dim; maxiter=5000)
    df_dim = filter(r -> r.dimension == dim, df)
    problems = unique(df_dim.problem)
    configs = unique(df_dim.config)

    lines = String[]
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Numerical results for boundary constraint problems, \$n = $(dim)\$.}")
    push!(lines, "\\label{tab:exp3_n$(dim)}")
    push!(lines, "\\footnotesize")

    ncols = 1 + length(configs)
    col_spec = "l" * repeat("r", length(configs))
    push!(lines, "\\begin{tabular}{$col_spec}")
    push!(lines, "\\toprule")

    # Header row: solver names
    header = "Problem"
    for c in configs
        header *= " & $c"
    end
    header *= " \\\\"
    push!(lines, header)

    # Sub-header
    push!(lines, "\\midrule")
    push!(lines, "\\multicolumn{$(ncols)}{l}{\\textit{Iterations (F-evaluations) [CPU time in s]}} \\\\")
    push!(lines, "\\midrule")

    for prob in problems
        row = replace(prob, "_" => "\\_")
        for c in configs
            r = filter(r -> r.problem == prob && r.config == c, df_dim)
            if nrow(r) == 1
                r1 = first(eachrow(r))
                if r1.error
                    row *= " & ERR"
                elseif !r1.converged
                    row *= @sprintf(" & NC [%.1f]", r1.cpu_time)
                else
                    row *= @sprintf(" & %d (%d) [%.2f]", r1.iterations, r1.f_evals, r1.cpu_time)
                end
            else
                row *= " & ---"
            end
        end
        row *= " \\\\"
        push!(lines, row)
    end

    push!(lines, "\\midrule")

    # Summary: convergence rate
    conv_row = "Conv. rate"
    for c in configs
        df_c = filter(r -> r.config == c && !r.error, df_dim)
        rate = nrow(df_c) > 0 ? mean(df_c.converged) : 0.0
        conv_row *= @sprintf(" & %.2f", rate)
    end
    conv_row *= " \\\\"
    push!(lines, conv_row)

    # Summary: mean iterations (converged only)
    mean_row = "Mean iter."
    for c in configs
        df_c = filter(r -> r.config == c && r.converged && !r.error, df_dim)
        if nrow(df_c) > 0
            mean_row *= @sprintf(" & %.1f", mean(df_c.iterations))
        else
            mean_row *= " & ---"
        end
    end
    mean_row *= " \\\\"
    push!(lines, mean_row)

    # Summary: mean CPU time (converged only)
    cpu_row = "Mean CPU (s)"
    for c in configs
        df_c = filter(r -> r.config == c && r.converged && !r.error, df_dim)
        if nrow(df_c) > 0
            cpu_row *= @sprintf(" & %.3f", mean(df_c.cpu_time))
        else
            cpu_row *= " & ---"
        end
    end
    cpu_row *= " \\\\"
    push!(lines, cpu_row)

    push!(lines, "\\bottomrule")
    push!(lines, "\\end{tabular}")
    push!(lines, "\\end{table}")

    return join(lines, "\n")
end

# Generate tables per dimension
latex_path = joinpath(RESULTS_DIR, "experiment3_tables.tex")
open(latex_path, "w") do io
    println(io, "% Auto-generated LaTeX tables for Experiment 3 (Boundary Constraints)")
    println(io, "% Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
    println(io, "% Families: ShiftedBB (Ball2 shifted), BdryPoly (BoxLinear m=$M_BOUNDARY), DensePoly (BoxLinear m=$M_DENSE)")
    println(io, "% Timeout: $(TIMEOUT)s per solve")
    println(io)
    for (n, _) in problems_by_dim
        println(io, generate_latex_table(df, n; maxiter=MAXITER))
        println(io)
    end
end
println("  Saved: experiment3_tables.tex")

# =============================================================================
# Final summary
# =============================================================================

println("\n" * "="^70)
println("EXPERIMENT 3 SUMMARY")
println("="^70)

# Per-solver summary across all dimensions
summary = combine(
    groupby(filter(:error => !, df), :config),
    :converged => mean => :conv_rate,
    :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
    :f_evals => (x -> mean(Float64.(x[x.>=0]))) => :mean_fevals,
    :fw_iters => (x -> mean(Float64.(x[x.>=0]))) => :mean_fw,
    :cpu_time => (x -> mean(Float64.(x[x.>=0]))) => :mean_cpu,
)
sort!(summary, :mean_iters)

println("\nOverall performance (all dimensions):")
println("  ", rpad("Solver", 22), rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFev", 10), rpad("MeanFW", 10), "MeanCPU(s)")
println("  ", "-"^72)
for row in eachrow(summary)
    println("  ",
        rpad(row.config, 22),
        rpad(@sprintf("%.2f", row.conv_rate), 10),
        rpad(@sprintf("%.1f", row.mean_iters), 10),
        rpad(@sprintf("%.1f", row.mean_fevals), 10),
        rpad(@sprintf("%.1f", row.mean_fw), 10),
        @sprintf("%.4f", row.mean_cpu))
end

# Per-dimension convergence rates
println("\nConvergence rates by dimension:")
print("  ", rpad("Solver", 22))
for (n, _) in problems_by_dim
    print(rpad("n=$n", 12))
end
println()
print("  ", "-"^(22 + 12 * length(DIMENSIONS)))
println()
for c in [cfg.name for cfg in CONFIGS]
    print("  ", rpad(c, 22))
    for (n, _) in problems_by_dim
        df_cn = filter(r -> r.config == c && r.dimension == n && !r.error, df)
        rate = nrow(df_cn) > 0 ? mean(df_cn.converged) : 0.0
        print(rpad(@sprintf("%.2f", rate), 12))
    end
    println()
end

# Key comparison: exact vs inexact projection cost per family
println("\n--- Key comparison: projection cost per family ---")
for (family_name, pattern) in FAMILIES
    df_fam = filter(r -> occursin(pattern, r.problem) && r.converged && !r.error, df)
    if nrow(df_fam) == 0
        println("  $family_name: no converged solves")
        continue
    end

    println("  $family_name (converged solves):")
    for c in [cfg.name for cfg in CONFIGS]
        df_cc = filter(r -> r.config == c, df_fam)
        if nrow(df_cc) > 0
            @printf("    %-22s mean_FW=%8.1f  mean_cpu=%8.3fs  mean_iter=%6.1f\n",
                c, mean(df_cc.fw_iters), mean(df_cc.cpu_time), mean(df_cc.iterations))
        end
    end
end

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
