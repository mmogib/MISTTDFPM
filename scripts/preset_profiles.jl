# preset_profiles.jl
# Dolan-Moré performance profiles comparing MISTTDFPM presets
#
# Automatically includes all presets from MISTTDFPM_PRESETS.
# Adding a new preset to MISTTDFPM.jl will auto-include it here.
#
# Run from jcode/:
#   julia scripts/preset_profiles.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles


# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("preset_profiles")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [10, 100, 1000, 5000, 10000]
const MAXITER = 10000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "preset_profiles")

# Build CONFIGS from all registered presets
const CONFIGS = [SolverConfig(string(k), v) for (k, v) in sort(collect(MISTTDFPM_PRESETS), by=first)]

# =============================================================================
# Build problem sets per dimension
# =============================================================================

problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]

print_config_summary(CONFIGS, problems_by_dim)

# =============================================================================
# Run benchmark
# =============================================================================

println("="^70)
println("PRESET PERFORMANCE PROFILES")
println("="^70)
println()

df = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER)
save_results(df, RESULTS_DIR, "preset_profiles_raw")

# =============================================================================
# Summary & performance profile matrix
# =============================================================================

print_benchmark_summary(df)

T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
    build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
save_results(T_df, RESULTS_DIR, "preset_profiles_matrix")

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
    title="Performance Profile — Presets (Iterations)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_iters, joinpath(RESULTS_DIR, "preset_profile_iterations.pdf"))
println("  Saved: preset_profile_iterations.pdf")

# FW iteration count profile
p_fw = performance_profile(
    PlotsBackend(),
    T_fw,
    config_names;
    title="Performance Profile — Presets (FW Projections)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_fw, joinpath(RESULTS_DIR, "preset_profile_fw_iterations.pdf"))
println("  Saved: preset_profile_fw_iterations.pdf")

# F-evaluations profile
p_feval = performance_profile(
    PlotsBackend(),
    T_feval,
    config_names;
    title="Performance Profile — Presets (F-evaluations)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_feval, joinpath(RESULTS_DIR, "preset_profile_fevals.pdf"))
println("  Saved: preset_profile_fevals.pdf")

# CPU time profile
p_cpu = performance_profile(
    PlotsBackend(),
    T_cpu,
    config_names;
    title="Performance Profile — Presets (CPU Time)",
    xlabel="τ",
    ylabel="P(r_{p,s} ≤ τ)",
    logscale=true,
    legend=:bottomright,
)
savefig(p_cpu, joinpath(RESULTS_DIR, "preset_profile_cpu_time.pdf"))
println("  Saved: preset_profile_cpu_time.pdf")

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
