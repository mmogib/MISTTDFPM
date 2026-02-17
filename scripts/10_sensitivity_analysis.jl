# sensitivity_analysis.jl
# One-at-a-time (OAT) parameter sensitivity analysis for MISTTDFPM
#
# For each key parameter, vary it across a range while holding all others
# at defaults.  Measures: iteration count, FW projection calls, convergence.
#
# Supports numeric, categorical, and conditional sweeps (parameters that
# require a base configuration, e.g. η₁_ls requires ls_type=:clipped).
#
# Run from jcode/:
#   julia --project=. scripts/10_sensitivity_analysis.jl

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

# Parameter sweeps: (ASCII label, Unicode kwarg symbol, values, base_kwargs)
# base_kwargs are applied alongside the swept value (for conditional sweeps).
const PARAM_SWEEPS = [
    # --- Core parameters ---
    ("lambda",    :λ,     [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99], (;)),
    ("rho",       :ρ,     [0.1, 0.3, 0.5, 0.7, 0.9],             (;)),
    ("sigma",     :σ,     [0.01, 0.05, 0.1, 0.2, 0.5],           (;)),
    ("eta",       :η,     [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],      (;)),
    ("alpha_min", :α_min, [0.001, 0.01, 0.1, 0.5, 1.0],         (;)),
    ("alpha_max", :α_max, [1.0, 5.0, 10.0, 50.0, 100.0],        (;)),
    ("kappa",     :κ,     [0.1, 0.5, 1.0, 5.0, 10.0],            (;)),
    ("xi_bar",    :ξ̄,     [0.05, 0.1, 0.3, 0.5, 0.7],            (;)),
    ("theta_bar", :θ̄,     [0.05, 0.1, 0.2, 0.3, 0.4, 0.49],     (;)),
    ("psi1",      :ψ₁,    [0.1, 0.5, 1.0, 2.0, 5.0],            (;)),
    ("psi2",      :ψ₂,    [0.1, 0.5, 1.0, 2.0, 5.0],            (;)),
    # --- Direction choice (categorical) ---
    ("p_choice",  :p_choice, [:F_w, :F_w_prev, :d_prev, :y],     (;)),
    # --- Line search type (categorical; η=1.0 for fair comparison) ---
    # LS I–VII from Ibrahim, Alshahrani & Al-Homidan (JOTA 2026) + legacy :bounded
    ("ls_type",   :ls_type,  [:constant, :residual, :normalized, :blend, :capped, :clipped, :adaptive],  (; η=1.0)),
    # --- Clipped-mode line search parameters (conditional on ls_type=:clipped) ---
    ("eta1_ls",   :η₁_ls, [0.0001, 0.001, 0.01, 0.1],           (; ls_type=:clipped, η=1.0)),
    ("eta2_ls",   :η₂_ls, [0.1, 0.3, 0.6, 0.9],                 (; ls_type=:clipped, η=1.0)),
    # --- Blend-mode blending parameter (conditional on ls_type=:blend) ---
    ("tau_blend", :τ_blend, [0.1, 0.3, 0.5, 0.7, 0.9],           (; ls_type=:blend, η=1.0)),
    # --- EMA smoothing of γ_k (conditional on ls_type=:clipped for tuned base) ---
    ("beta_smooth_clipped", :β_smooth, [0.3, 0.5, 0.7, 0.8, 0.9, 1.0],  (; ls_type=:clipped, η=1.0)),
    ("beta_smooth_capped",  :β_smooth, [0.3, 0.5, 0.7, 0.8, 0.9, 1.0],  (; ls_type=:capped, η=1.0)),
    # --- Direction type (categorical) ---
    ("dir_type",  :dir_type, [:AF, :STT, :hybrid_spectral, :hybrid_threeterm, :AF_reg],  (;)),
    # --- r-regularization (conditional on direction types that use it) ---
    ("r_stt",     :r,  [0.01, 0.05, 0.1, 0.2, 0.5],  (; dir_type=:STT, α_min=0.01)),
    ("r_AF_reg",  :r,  [0.01, 0.05, 0.1, 0.2, 0.5],  (; dir_type=:AF_reg)),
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

for (label, kwsym, values, base_kw) in PARAM_SWEEPS
    println("\n--- Sweeping $label ($kwsym) over $(length(values)) values ---")

    configs = [SolverConfig("$(label)=$(v)", merge(base_kw, NamedTuple{(kwsym,)}((v,))))
               for v in values]

    df = run_benchmark(configs, problems_by_dim; maxiter=MAXITER)
    df.parameter .= label
    df.param_value .= [split(r, "="; limit=2)[2] for r in df.config]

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
    println("  ", rpad("Value", 15), rpad("MeanIters", 12), rpad("ConvRate", 12), "MeanFW")
    println("  ", "-"^51)
    for row in eachrow(df_p)
        println("  ",
            rpad(row.param_value, 15),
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

for label in unique(sensitivity_summary.parameter)
    df_p = filter(:parameter => ==(label), sensitivity_summary)
    sort!(df_p, :param_value)

    # Try numeric line plot; fall back to bar chart for categorical params
    numeric_vals = tryparse.(Float64, df_p.param_value)
    if all(!isnothing, numeric_vals)
        p = plot(
            Float64.(numeric_vals), df_p.mean_iters;
            xlabel=label, ylabel="Mean Iterations",
            title="Sensitivity: $label",
            marker=:circle, legend=false, linewidth=2,
        )
    else
        p = bar(
            df_p.param_value, df_p.mean_iters;
            xlabel=label, ylabel="Mean Iterations",
            title="Sensitivity: $label",
            legend=false,
        )
    end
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
