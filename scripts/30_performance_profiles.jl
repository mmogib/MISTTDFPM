# performance_profiles.jl
# Dolan-More performance profiles for comparing MISTTDFPM configurations
#
# Compares several solver configurations across all test problems and
# dimensions using BenchmarkProfiles.jl.
#
# Run from jcode/:
#   julia scripts/performance_profiles.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles


# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("profiles")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [10, 100, 1000, 5000, 10000]
const MAXITER = 10000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "profiles")

# Solver configurations to compare
const CONFIGS = [
    SolverConfig("MISTTDFPM-default", (;)),
    SolverConfig("MSTTDFPM-default", (; λ=0.0)),
    SolverConfig("low-inertia", (; λ=0.3)),
    SolverConfig("high-inertia", (; λ=0.99)),
    SolverConfig("conservative-ls", (; ρ=0.3, σ=0.2)),
    SolverConfig("aggressive-ls", (; ρ=0.7, σ=0.01)),
    SolverConfig("narrow-spectral", (; α_min=0.5, α_max=2.0)),
    SolverConfig("wide-spectral", (; α_min=0.01, α_max=100.0)),
    SolverConfig("tuned-LHS42", (; η=2.18, ρ=0.63, κ=4.73, λ=0.59, t̄=0.21)),
    SolverConfig("tuned-no-inertia", (; η=2.18, ρ=0.63, κ=4.73, λ=0.0, t̄=0.21)),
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
println("PERFORMANCE PROFILES")
println("="^70)
println()

df = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER)
save_results(df, RESULTS_DIR, "profiles_raw")

# =============================================================================
# Summary & performance profile matrix
# =============================================================================

print_benchmark_summary(df)

T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
    build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
save_results(T_df, RESULTS_DIR, "profiles_matrix")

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
savefig(p_iters, joinpath(RESULTS_DIR, "profile_iterations.pdf"))
println("  Saved: profile_iterations.pdf")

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
savefig(p_fw, joinpath(RESULTS_DIR, "profile_fw_iterations.pdf"))
println("  Saved: profile_fw_iterations.pdf")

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
savefig(p_feval, joinpath(RESULTS_DIR, "profile_fevals.pdf"))
println("  Saved: profile_fevals.pdf")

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
savefig(p_cpu, joinpath(RESULTS_DIR, "profile_cpu_time.pdf"))
println("  Saved: profile_cpu_time.pdf")

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
