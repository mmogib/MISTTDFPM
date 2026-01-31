# sensitivity_analysis.jl
# One-at-a-time (OAT) parameter sensitivity analysis for MISTTDFPM
#
# For each key parameter, vary it across a range while holding all others
# at defaults.  Measures: iteration count, FW projection calls, convergence.
#
# Run from jcode/:
#   julia scripts/sensitivity_analysis.jl

include("../src/includes.jl")
using Plots


# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("sensitivity")

# =============================================================================
# Configuration
# =============================================================================

const DIMENSIONS = [10, 100, 1000]
const MAXITER = 500
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "sensitivity")

# Parameter sweeps: ASCII label => (Unicode kwarg symbol, values)
const PARAM_SWEEPS = [
    ("lambda", :λ, [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]),
    ("rho", :ρ, [0.1, 0.3, 0.5, 0.7, 0.9]),
    ("sigma", :σ, [0.01, 0.05, 0.1, 0.2, 0.5]),
    ("eta", :η, [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]),
    ("alpha_min", :α_min, [0.001, 0.01, 0.1, 0.5, 1.0]),
    ("alpha_max", :α_max, [1.0, 5.0, 10.0, 50.0, 100.0]),
    ("kappa", :κ, [0.1, 0.5, 1.0, 5.0, 10.0]),
    ("t_bar", :t̄, [0.1, 0.25, 0.5, 0.75, 0.99]),
    ("theta_bar", :θ̄, [0.05, 0.1, 0.2, 0.3, 0.4, 0.49]),
    ("psi1", :ψ₁, [0.1, 0.5, 1.0, 2.0, 5.0]),
    ("psi2", :ψ₂, [0.1, 0.5, 1.0, 2.0, 5.0]),
]

# =============================================================================
# Build problem sets per dimension
# =============================================================================

problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]

println("Problems per dimension:")
for (n, probs) in problems_by_dim
    println("  n=$n: $(length(probs)) problems — $(join(get_name.(probs), ", "))")
end
println()

# =============================================================================
# Run sweeps
# =============================================================================

println("="^70)
println("SENSITIVITY ANALYSIS")
println("="^70)

all_results = DataFrame()

for (label, kwsym, values) in PARAM_SWEEPS
    println("\n--- Sweeping $label ($kwsym) over $(length(values)) values ---")

    configs = [SolverConfig("$(label)=$(v)", NamedTuple{(kwsym,)}((v,)))
               for v in values]

    df = run_benchmark(configs, problems_by_dim; maxiter=MAXITER)
    df.parameter .= label
    df.param_value .= [parse(Float64, split(r, "=")[2]) for r in df.config]

    append!(all_results, df)
end

# =============================================================================
# Save raw results
# =============================================================================

save_results(all_results, RESULTS_DIR, "sensitivity_raw")

# =============================================================================
# Compute summary statistics
# =============================================================================

println("\n" * "="^70)
println("SUMMARY")
println("="^70)

# Filter out errors and aggregate per (parameter, value)
df_ok = filter(r -> !r.error, all_results)

sensitivity_summary = combine(
    groupby(df_ok, [:parameter, :param_value]),
    :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
    :converged => mean => :conv_rate,
    :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw_iters,
)

save_results(sensitivity_summary, RESULTS_DIR, "sensitivity_summary")

# Print summary table per parameter
for label in unique(sensitivity_summary.parameter)
    df_p = filter(:parameter => ==(label), sensitivity_summary)
    sort!(df_p, :param_value)
    println("\n  $label:")
    println("  ", rpad("Value", 12), rpad("MeanIters", 12), rpad("ConvRate", 12), "MeanFW")
    println("  ", "-"^48)
    for row in eachrow(df_p)
        println("  ",
            rpad(@sprintf("%.4g", row.param_value), 12),
            rpad(@sprintf("%.1f", row.mean_iters), 12),
            rpad(@sprintf("%.2f", row.conv_rate), 12),
            @sprintf("%.1f", row.mean_fw_iters))
    end
end

# =============================================================================
# Parameter importance ranking
# =============================================================================

println("\n" * "="^70)
println("PARAMETER IMPORTANCE (by iteration count range)")
println("="^70)

importance = combine(
    groupby(sensitivity_summary, :parameter),
    :mean_iters => (x -> maximum(x) - minimum(x)) => :iter_range,
    :conv_rate => (x -> maximum(x) - minimum(x)) => :conv_range,
)
sort!(importance, :iter_range, rev=true)

println("\n  ", rpad("Parameter", 15), rpad("IterRange", 12), "ConvRateRange")
println("  ", "-"^40)
for row in eachrow(importance)
    println("  ",
        rpad(row.parameter, 15),
        rpad(@sprintf("%.1f", row.iter_range), 12),
        @sprintf("%.2f", row.conv_range))
end

save_results(importance, RESULTS_DIR, "sensitivity_importance")

# =============================================================================
# Plots
# =============================================================================

println("\nGenerating plots...")
mkpath(RESULTS_DIR)

# Line plot per parameter: value vs mean iterations
for label in unique(sensitivity_summary.parameter)
    df_p = filter(:parameter => ==(label), sensitivity_summary)
    sort!(df_p, :param_value)

    p = plot(
        df_p.param_value, df_p.mean_iters;
        xlabel=label, ylabel="Mean Iterations",
        title="Sensitivity: $label",
        marker=:circle, legend=false, linewidth=2,
    )
    savefig(p, joinpath(RESULTS_DIR, "sensitivity_$(label).pdf"))
end

# Importance bar chart
p_imp = bar(
    importance.parameter, importance.iter_range;
    xlabel="Parameter", ylabel="Iteration Count Range",
    title="Parameter Importance",
    legend=false, xrotation=45,
)
savefig(p_imp, joinpath(RESULTS_DIR, "sensitivity_importance.pdf"))

println("Plots saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
