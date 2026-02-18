# 50_experiment1.jl
# Experiment 1: Large-scale comparison — MISTTDFPM vs reference algorithms
#
# Solvers:
#   1. MISTTDFPM           — our algorithm (tuned defaults)
#   2. IHZIPM              — improved HZ CG + inexact projection
#   3. STTDFPM             — spectral three-term + exact projection
#   4. ISTTDFPM            — inertial STTDFPM + exact projection
#   5. STTDFPM-inexact     — STTDFPM + inexact projection
#   6. ISTTDFPM-inexact    — ISTTDFPM + inexact projection
#
# Dimensions: n ∈ {10³, 10⁴, 5×10⁴, 10⁵}
# Problems: all test problems (filtered by safe_all_problems)
#
# Output:
#   - Raw benchmark CSV
#   - Performance profile matrices
#   - Dolan-Moré profile plots (iterations, FW projections, F-evals, CPU time)
#   - LaTeX summary tables
#
# Run from jcode/:
#   julia --project=. scripts/50_experiment1.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles
using Colors

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("experiment1")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [1_000, 10_000]
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "experiment1")

# Solver configurations (6 solvers)
const CONFIGS = [
    # Our algorithm (tuned defaults, γ_proj=1.5)
    SolverConfig("MISTTDFPM1", (;), MISTTDFPM),
    SolverConfig("MISTTDFPM2", (; γ_proj=1.8, θ̄=0.05, θ=k->0.04), MISTTDFPM),
    SolverConfig("MISTTDFPM3", (; γ_proj=1.3, θ̄=0.25, θ=k->0.2), MISTTDFPM),

    # Reference algorithms
    # SolverConfig("IHZIPM", (;), IHZIPM),
    # SolverConfig("STTDFPM", (;), STTDFPM),
    # SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    # SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    # SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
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

# =============================================================================
# Build problem sets per dimension
# =============================================================================

println("="^70)
println("EXPERIMENT 1: LARGE-SCALE COMPARISON")
println("="^70)
println()

const N_STARTING_POINTS = 5
problems_by_dim = [(n, expand_starting_points(safe_all_problems(n); k=N_STARTING_POINTS)) for n in DIMENSIONS]
print_config_summary(CONFIGS, problems_by_dim)

total_runs = sum(length(CONFIGS) * length(probs) for (_, probs) in problems_by_dim)
println("Total benchmark runs: $total_runs")
println()

# =============================================================================
# Feasibility check at largest dimension
# =============================================================================

println("--- Feasibility check at n=$(DIMENSIONS[end]) ---")
n_max = DIMENSIONS[end]
probs_max = expand_starting_points(safe_all_problems(n_max); k=N_STARTING_POINTS)
println("  Problems at n=$n_max: $(length(probs_max))")

if length(probs_max) > 0
    test_prob = first(probs_max)
    println("  Quick test: $(get_name(test_prob)) with MISTTDFPM...")
    test_config = SolverConfig("feasibility_check", (;), MISTTDFPM)
    result = run_single(test_config, test_prob; maxiter=100)
    if result.error
        println("  ⚠  Error at n=$n_max: $(result.error_msg)")
        println("  Consider reducing max dimension.")
    else
        println("  ✓  n=$n_max feasible: $(result.iterations) iters, cpu=$(round(result.cpu_time, digits=3))s")
    end
end
println()

# =============================================================================
# Run benchmark
# =============================================================================

df = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER, timeout=120.0)
save_results(df, RESULTS_DIR, "experiment1_raw")

# =============================================================================
# Summary
# =============================================================================

print_benchmark_summary(df)

# =============================================================================
# Performance profile matrices
# =============================================================================

T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
    build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
save_results(T_df, RESULTS_DIR, "experiment1_matrix")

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
    title="Performance Profile (Iterations)")
savefig(p_iters, joinpath(RESULTS_DIR, "exp1_iterations.pdf"))
println("  Saved: exp1_iterations.pdf")

# F-evaluations profile
p_feval = styled_profile(T_feval, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
    title="Performance Profile (F-evaluations)")
savefig(p_feval, joinpath(RESULTS_DIR, "exp1_fevals.pdf"))
println("  Saved: exp1_fevals.pdf")

# CPU time profile
p_cpu = styled_profile(T_cpu, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
    title="Performance Profile (CPU Time)")
savefig(p_cpu, joinpath(RESULTS_DIR, "exp1_cpu_time.pdf"))
println("  Saved: exp1_cpu_time.pdf")

# FW projections profile — inexact-projection solvers only
T_fw_inexact = T_fw[:, INEXACT_IDX]
fw_names = config_names[INEXACT_IDX]
fw_colors = STYLE_COLORS[INEXACT_IDX]
fw_ls = STYLE_LS[INEXACT_IDX]
fw_lw = STYLE_LW[INEXACT_IDX]
p_fw = styled_profile(T_fw_inexact, fw_names, fw_colors, fw_ls, fw_lw;
    title="Performance Profile (FW Projections — inexact only)")
savefig(p_fw, joinpath(RESULTS_DIR, "exp1_fw_iterations.pdf"))
println("  Saved: exp1_fw_iterations.pdf")

# =============================================================================
# LaTeX tables
# =============================================================================

println("\nGenerating LaTeX tables...")

"""
    generate_latex_table(df, dim; maxiter=5000)

Generate a LaTeX table for a single dimension showing iterations, F-evals,
FW projections, and CPU time for each (problem, solver) pair.
Non-converged entries are marked with †.
"""
function generate_latex_table(df, dim; maxiter=5000)
    df_dim = filter(r -> r.dimension == dim, df)
    problems = unique(df_dim.problem)
    configs = unique(df_dim.config)

    lines = String[]
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Numerical results for \$n = $(dim)\$.}")
    push!(lines, "\\label{tab:exp1_n$(dim)}")
    push!(lines, "\\footnotesize")

    # Column spec: problem name + 4 columns per solver (iter, fev, fw, cpu)
    ncols = 1 + length(configs)
    col_spec = "l" * repeat("r", length(configs))
    push!(lines, "\\begin{tabular}{$col_spec}")
    push!(lines, "\\toprule")

    # Header row 1: solver names
    header = "Problem"
    for c in configs
        header *= " & $c"
    end
    header *= " \\\\"
    push!(lines, header)

    # Sub-header: metric labels
    push!(lines, "\\midrule")
    push!(lines, "\\multicolumn{$(ncols)}{l}{\\textit{Iterations (F-evaluations)}} \\\\")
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
                    row *= " & NC"
                else
                    row *= @sprintf(" & %d (%d)", r1.iterations, r1.f_evals)
                end
            else
                row *= " & ---"
            end
        end
        row *= " \\\\"
        push!(lines, row)
    end

    push!(lines, "\\midrule")

    # Summary row: convergence rate
    conv_row = "Conv. rate"
    for c in configs
        df_c = filter(r -> r.config == c && !r.error, df_dim)
        rate = nrow(df_c) > 0 ? mean(df_c.converged) : 0.0
        conv_row *= @sprintf(" & %.2f", rate)
    end
    conv_row *= " \\\\"
    push!(lines, conv_row)

    # Summary row: mean iterations (converged only)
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

    push!(lines, "\\bottomrule")
    push!(lines, "\\end{tabular}")
    push!(lines, "\\end{table}")

    return join(lines, "\n")
end

# Generate tables per dimension
latex_path = joinpath(RESULTS_DIR, "experiment1_tables.tex")
open(latex_path, "w") do io
    println(io, "% Auto-generated LaTeX tables for Experiment 1")
    println(io, "% Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
    println(io)
    for (n, _) in problems_by_dim
        println(io, generate_latex_table(df, n; maxiter=MAXITER))
        println(io)
    end
end
println("  Saved: experiment1_tables.tex")

# =============================================================================
# Final summary
# =============================================================================

println("\n" * "="^70)
println("EXPERIMENT 1 SUMMARY")
println("="^70)

# Per-solver summary across all dimensions
summary = combine(
    groupby(filter(:error => !, df), :config),
    :converged => mean => :conv_rate,
    :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
    :f_evals => (x -> mean(Float64.(x[x.>=0]))) => :mean_fevals,
    :cpu_time => (x -> mean(Float64.(x[x.>=0]))) => :mean_cpu,
)
sort!(summary, :mean_iters)

println("\nOverall performance (all dimensions):")
println("  ", rpad("Solver", 22), rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFev", 10), "MeanCPU(s)")
println("  ", "-"^62)
for row in eachrow(summary)
    println("  ",
        rpad(row.config, 22),
        rpad(@sprintf("%.2f", row.conv_rate), 10),
        rpad(@sprintf("%.1f", row.mean_iters), 10),
        rpad(@sprintf("%.1f", row.mean_fevals), 10),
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

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
