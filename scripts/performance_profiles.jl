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

println("Solver configurations: $(length(CONFIGS))")
for c in CONFIGS
    println("  $(c.name): $(c.kwargs)")
end
println()
println("Problems per dimension:")
for (n, probs) in problems_by_dim
    println("  n=$n: $(length(probs)) problems")
end
println()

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
# Print summary table
# =============================================================================

println("\n--- Summary per configuration ---")
summary = combine(
    groupby(filter(:error => !, df), :config),
    :converged => mean => :conv_rate,
    :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
    :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw_iters,
)
sort!(summary, :mean_iters)

println("  ", rpad("Config", 25), rpad("ConvRate", 12), rpad("MeanIters", 12), "MeanFW")
println("  ", "-"^60)
for row in eachrow(summary)
    println("  ",
        rpad(row.config, 25),
        rpad(@sprintf("%.2f", row.conv_rate), 12),
        rpad(@sprintf("%.1f", row.mean_iters), 12),
        @sprintf("%.1f", row.mean_fw_iters))
end

# =============================================================================
# Build performance profile matrix
# =============================================================================

# Create unique problem identifiers
df.problem_id = df.problem .* "_n" .* string.(df.dimension)

problem_ids = unique(df.problem_id)
config_names = [c.name for c in CONFIGS]
n_problems = length(problem_ids)
n_configs = length(config_names)

println("\nPerformance matrix: $n_problems problems × $n_configs solvers")

# T[i, j] = iterations for problem i, solver j
T_iters = fill(Float64(MAXITER), n_problems, n_configs)
T_fw = fill(Float64(MAXITER), n_problems, n_configs)

for (j, cname) in enumerate(config_names)
    for (i, pid) in enumerate(problem_ids)
        rows = filter(r -> r.config == cname && r.problem_id == pid, df)
        if nrow(rows) == 1 && rows.converged[1] && !rows.error[1]
            T_iters[i, j] = Float64(rows.iterations[1])
            T_fw[i, j] = Float64(rows.fw_iters[1])
        end
    end
end

# Save T matrix as CSV
T_df = DataFrame(T_iters, Symbol.(config_names))
insertcols!(T_df, 1, :problem_id => problem_ids)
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

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
