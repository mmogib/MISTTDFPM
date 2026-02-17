# 40_comparison_profiles.jl
# Dolan-Moré performance profiles: our algorithms vs three reference algorithms
#
# Solvers compared:
#   Our algorithm configurations:
#     1. MISTTDFPM-default  — paper defaults
#     2. MISTTDFPM-tuned    — best LHS parameters
#     3. MISTTDFPM-noI      — no inertia
#   Reference algorithms:
#     4. IHZIPM             — improved HZ CG + inexact projection
#     5. STTDFPM            — spectral three-term + exact projection
#     6. ISTTDFPM           — inertial STTDFPM + exact projection
#
# Run from jcode/:
#   julia --project=. scripts/40_comparison_profiles.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles
using Colors

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("comparison")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [1000, 5000, 10_000, 15_000]
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "comparison")

# Solver configurations to compare
const CONFIGS = [
    # Our algorithm
    SolverConfig("MISTTDFPM", (;), MISTTDFPM),
    SolverConfig("MISTTDFPM-tuned", (; preset=:tuned), MISTTDFPM),
    SolverConfig("MISTTDFPM-noI", (; preset=:no_inertia), MISTTDFPM),

    # Reference algorithms (paper-reported default parameters)
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
]

# =============================================================================
# Build problem sets per dimension
# =============================================================================

problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]

print_config_summary(CONFIGS, problems_by_dim)

# =============================================================================
# Run benchmark
# =============================================================================

println("="^70)
println("COMPARISON PERFORMANCE PROFILES")
println("="^70)
println()

df = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER)
save_results(df, RESULTS_DIR, "comparison_raw")

# =============================================================================
# Summary & performance profile matrix
# =============================================================================

print_benchmark_summary(df)

T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
    build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
save_results(T_df, RESULTS_DIR, "comparison_matrix")

# =============================================================================
# Generate performance profiles
# =============================================================================

println("\nGenerating performance profile plots...")
mkpath(RESULTS_DIR)

# -------------------------------------------------------------------------
# Consistent style: colors and line styles per algorithm (order matches CONFIGS)
#   1. Alg1      — blue,   solid       (our best Alg1)
#   2. Alg1-I    — blue,   dashed      (Alg1 with inertia)
#   3. Alg2-A    — red,    solid       (our best Alg2)
#   4. Alg2-B    — red,    dashed      (Alg2 runner-up)
#   5. Alg2-C    — red,    dotted      (Alg2 third)
#   6. IHZIPM    — green,  solid       (reference)
#   7. STTDFPM   — purple, solid       (reference)
#   8. ISTTDFPM  — purple, dashed      (reference)
#
# Note: BenchmarkProfiles only supports per-series `linestyles` natively.
# Colors and linewidths are applied post-hoc via p.series_list.
# -------------------------------------------------------------------------
const STYLE_COLORS = [
    RGB(0.0, 0.45, 0.70),   # Alg1      — blue
    RGB(0.0, 0.45, 0.70),   # Alg1-I    — blue
    RGB(0.84, 0.37, 0.0),   # Alg2-A    — red-orange
    RGB(0.84, 0.37, 0.0),   # Alg2-B    — red-orange
    RGB(0.84, 0.37, 0.0),   # Alg2-C    — red-orange
    RGB(0.0, 0.62, 0.45),   # IHZIPM    — green
    RGB(0.58, 0.40, 0.74),  # STTDFPM   — purple
    RGB(0.58, 0.40, 0.74),  # ISTTDFPM  — purple
]
const STYLE_LS = [:solid, :dash, :solid, :dash, :dot, :solid, :solid, :dash]
const STYLE_LW = [2.5, 2.0, 2.5, 2.0, 2.0, 1.5, 1.5, 1.5]

# Helper to generate a profile with consistent styling
function styled_profile(T, names; title="")
    p = performance_profile(
        PlotsBackend(), T, names;
        title=title,
        xlabel="τ",
        ylabel="P(r_{p,s} ≤ τ)",
        logscale=true,
        legend=:bottomright,
        linestyles=STYLE_LS,
    )
    for (i, s) in enumerate(p.series_list)
        s[:linecolor] = STYLE_COLORS[i]
        s[:linewidth] = STYLE_LW[i]
    end
    return p
end

# Iteration count profile
p_iters = styled_profile(T_iters, config_names; title="Performance Profile (Iterations)")
savefig(p_iters, joinpath(RESULTS_DIR, "comparison_iterations.pdf"))
println("  Saved: comparison_iterations.pdf")

# FW iteration count profile
p_fw = styled_profile(T_fw, config_names; title="Performance Profile (FW Projections)")
savefig(p_fw, joinpath(RESULTS_DIR, "comparison_fw_iterations.pdf"))
println("  Saved: comparison_fw_iterations.pdf")

# F-evaluations profile
p_feval = styled_profile(T_feval, config_names; title="Performance Profile (F-evaluations)")
savefig(p_feval, joinpath(RESULTS_DIR, "comparison_fevals.pdf"))
println("  Saved: comparison_fevals.pdf")

# CPU time profile
p_cpu = styled_profile(T_cpu, config_names; title="Performance Profile (CPU Time)")
savefig(p_cpu, joinpath(RESULTS_DIR, "comparison_cpu_time.pdf"))
println("  Saved: comparison_cpu_time.pdf")

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
