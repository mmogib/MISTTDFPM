# parameter_search.jl
# Latin Hypercube Search for optimal MISTTDFPM parameters
#
# Generates LHS samples over a search space, evaluates each configuration
# across the test set, and ranks by shifted geometric mean of iteration ratios.
#
# Run from jcode/:
#   julia scripts/parameter_search.jl

include("../src/includes.jl")


# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("parameter_search")

# =============================================================================
# Configuration
# =============================================================================

const N_SAMPLES = 100
const DIMENSIONS = [10, 100, 1000]
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "search")

# Search space: (ASCII label, Unicode kwarg symbol, lower, upper)
# Update these after running sensitivity_analysis.jl to focus on important params.
const SEARCH_PARAMS = [
    ("eta", :η, 0.5, 10.0),
    ("rho", :ρ, 0.1, 0.9),
    ("kappa", :κ, 0.1, 5.0),
    ("lambda", :λ, 0.0, 0.99),
    ("t_bar", :t̄, 0.1, 0.75),
]

# =============================================================================
# Generate LHS samples
# =============================================================================

param_labels = [s[1] for s in SEARCH_PARAMS]
param_syms = [s[2] for s in SEARCH_PARAMS]
ranges = [(s[3], s[4]) for s in SEARCH_PARAMS]

samples = latin_hypercube(N_SAMPLES, ranges; seed=42)

println("="^70)
println("PARAMETER SEARCH (Latin Hypercube, N=$N_SAMPLES)")
println("="^70)
println()
println("Search space:")
for (label, sym, lo, hi) in SEARCH_PARAMS
    println("  $label ($sym): [$lo, $hi]")
end
println()

# =============================================================================
# Build solver configurations
# =============================================================================

configs = SolverConfig[]

for i in 1:N_SAMPLES
    kw = NamedTuple{Tuple(param_syms)}(Tuple(samples[i, :]))

    # Validate parameter combination
    if !validate_params(kw)
        continue
    end

    name = "LHS_$i"
    push!(configs, SolverConfig(name, kw))
end

# Add default baseline
push!(configs, SolverConfig("default", (;)))

println("Valid configurations: $(length(configs)) ($(length(configs)-1) LHS + 1 default)")
println()

# =============================================================================
# Build problem sets per dimension
# =============================================================================

problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]

println("Problems per dimension:")
for (n, probs) in problems_by_dim
    println("  n=$n: $(length(probs)) problems")
end
println()

# =============================================================================
# Run benchmark
# =============================================================================

df = run_benchmark(configs, problems_by_dim; maxiter=MAXITER)
save_results(df, RESULTS_DIR, "search_raw")

# =============================================================================
# Rank configurations
# =============================================================================

println("\n" * "="^70)
println("RANKING")
println("="^70)

# Compute best iteration count per (problem, dimension) among converged runs
df_conv = filter(r -> r.converged && !r.error, df)

best_iters = combine(
    groupby(df_conv, [:problem, :dimension]),
    :iterations => minimum => :best,
)

# Join back to get ratios
df_scored = leftjoin(df, best_iters, on=[:problem, :dimension])

# Compute ratios: converged -> iters/best, non-converged -> maxiter/best
df_scored.ratio = map(eachrow(df_scored)) do row
    if row.error || !row.converged
        best = ismissing(row.best) ? 1.0 : Float64(row.best)
        return Float64(MAXITER) / max(best, 1.0)
    else
        best = ismissing(row.best) ? 1.0 : Float64(row.best)
        return Float64(row.iterations) / max(best, 1.0)
    end
end

# Aggregate per config
rankings = combine(
    groupby(df_scored, :config),
    :ratio => (r -> shifted_geometric_mean(collect(r); shift=1.0)) => :sgm_ratio,
    :converged => mean => :conv_rate,
    :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
)

sort!(rankings, :sgm_ratio)
save_results(rankings, RESULTS_DIR, "search_rankings")

# Print top 20
n_show = min(20, nrow(rankings))
println("\nTop $n_show configurations:")
println("  ", rpad("Rank", 6), rpad("Config", 12), rpad("SGM", 10), rpad("ConvRate", 10), "MeanIters")
println("  ", "-"^50)
for (rank, row) in enumerate(eachrow(first(rankings, n_show)))
    println("  ",
        rpad(string(rank), 6),
        rpad(row.config, 12),
        rpad(@sprintf("%.3f", row.sgm_ratio), 10),
        rpad(@sprintf("%.2f", row.conv_rate), 10),
        @sprintf("%.1f", row.mean_iters))
end

# =============================================================================
# Report best parameters
# =============================================================================

println("\n" * "="^70)
println("BEST PARAMETERS")
println("="^70)

best_name = first(rankings).config

if startswith(best_name, "LHS_")
    idx = parse(Int, split(best_name, "_")[2])
    println("\nBest configuration: $best_name")
    println("  SGM ratio:       $(@sprintf("%.3f", first(rankings).sgm_ratio))")
    println("  Convergence rate: $(@sprintf("%.2f", first(rankings).conv_rate))")
    println("  Mean iterations:  $(@sprintf("%.1f", first(rankings).mean_iters))")
    println("\nParameter values:")
    for (j, (label, sym, lo, hi)) in enumerate(SEARCH_PARAMS)
        println("  $label ($sym) = $(@sprintf("%.6g", samples[idx, j]))")
    end
else
    println("\nBest configuration is '$best_name' (default parameters)")
    println("  SGM ratio:       $(@sprintf("%.3f", first(rankings).sgm_ratio))")
    println("  Convergence rate: $(@sprintf("%.2f", first(rankings).conv_rate))")
    println("  Mean iterations:  $(@sprintf("%.1f", first(rankings).mean_iters))")
end

# Also report default performance for comparison
default_row = filter(:config => ==("default"), rankings)
if nrow(default_row) == 1
    println("\nDefault baseline:")
    println("  SGM ratio:       $(@sprintf("%.3f", default_row.sgm_ratio[1]))")
    println("  Convergence rate: $(@sprintf("%.2f", default_row.conv_rate[1]))")
    println("  Mean iterations:  $(@sprintf("%.1f", default_row.mean_iters[1]))")
end

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
