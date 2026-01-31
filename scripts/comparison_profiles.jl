# comparison_profiles.jl
# Dolan-Moré performance profiles: our algorithm vs three reference algorithms
#
# Solvers compared:
#   1. MISTTDFPM          — our Algorithm 1 (tuned, with inertia)
#   2. MISTTDFPM(λ=0)     — our Algorithm 1 (tuned, inertia disabled)
#   3. IHZIPM             — improved HZ CG + inexact projection (ref. paper)
#   4. STTDFPM            — spectral three-term + exact projection (ref. paper)
#   5. ISTTDFPM           — inertial STTDFPM + exact projection (ref. paper)
#
# Run from jcode/:
#   julia --project=. scripts/comparison_profiles.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles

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
    # Our Algorithm 1 (tuned parameters from LHS search)
    SolverConfig("MISTTDFPM", (; preset=:tuned_lhs42), MISTTDFPM),
    SolverConfig("MISTTDFPM(λ=0)", (; preset=:tuned_no_inertia), MISTTDFPM),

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

# Iteration count profile
p_iters = performance_profile(
    PlotsBackend(),
    T_iters,
    config_names;
    title="Performance Profile (Iterations)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_iters, joinpath(RESULTS_DIR, "comparison_iterations.pdf"))
println("  Saved: comparison_iterations.pdf")

# FW iteration count profile
p_fw = performance_profile(
    PlotsBackend(),
    T_fw,
    config_names;
    title="Performance Profile (FW Projections)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_fw, joinpath(RESULTS_DIR, "comparison_fw_iterations.pdf"))
println("  Saved: comparison_fw_iterations.pdf")

# F-evaluations profile
p_feval = performance_profile(
    PlotsBackend(),
    T_feval,
    config_names;
    title="Performance Profile (F-evaluations)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_feval, joinpath(RESULTS_DIR, "comparison_fevals.pdf"))
println("  Saved: comparison_fevals.pdf")

# CPU time profile
p_cpu = performance_profile(
    PlotsBackend(),
    T_cpu,
    config_names;
    title="Performance Profile (CPU Time)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_cpu, joinpath(RESULTS_DIR, "comparison_cpu_time.pdf"))
println("  Saved: comparison_cpu_time.pdf")

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
