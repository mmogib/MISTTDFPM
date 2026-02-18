# parameter_search.jl
# Two-phase Latin Hypercube parameter search for MISTTDFPM
#
# Phase 1: Per-variant LHS search — for each (dir_type, ls_type, p_choice) combo,
#           generate LHS samples over the search space and rank by F-eval SGM.
# Phase 2: Cross-comparison — top configs from each variant + baselines,
#           evaluated on larger dimensions.
#
# Run from jcode/:
#   julia --project=. scripts/20_parameter_search.jl

include("../src/includes.jl")


# =============================================================================
# Section 0: Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("parameter_search")

# =============================================================================
# Section 1: Constants
# =============================================================================

const N_SAMPLES = 80
const SEARCH_DIMS = [1000, 5000, 10000]
const CROSS_DIMS = [1000, 5000, 10000, 50000]
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "search")

const DIR_TYPES_SEARCH = [:AF, :STT, :hybrid_threeterm]
const LS_TYPES_SEARCH = [:clipped]       # can add :capped, :blend
const P_CHOICES = [:F_w, :F_w_prev, :d_prev, :y]

const TOP_N = 3
const FEVAL_PENALTY = MAXITER * 10

# Fixed parameters for all configs (not searched)
const FIXED_PARAMS = (; α_max=10.0, σ=0.1, ψ₁=1.0, ψ₂=1.0, θ̄=0.15)

# --- Search parameter pools ---

# Base params searched for ALL variants
const BASE_SEARCH_PARAMS = [
    ("eta", :η, 0.5, 2.0),
    ("rho", :ρ, 0.1, 0.9),
    ("sigma", :σ, 0.1, 0.9),
    ("kappa", :κ, 0.1, 10.0),
    ("lambda", :λ, 0.0, 10.0),
    ("alpha_min", :α_min, 0.5, 5.0),
    ("beta_smooth", :β_smooth, 0.3, 1.0),
    ("gamma_proj", :γ_proj, 1.0, 1.53),  # upper bound from γ < 2/(2θ̄+1) with θ̄=0.15
]

# AF-based directions also search ξ̄
const XI_BAR_PARAM = [("xi_bar", :ξ̄, 0.05, 0.8)]

# Directions using r-regularization also search r
const R_REG_PARAM = [("r", :r, 0.01, 0.5)]

# ls_type-specific extras
const CLIPPED_EXTRA = [("eta1_ls", :η₁_ls, 0.0001, 0.1), ("eta2_ls", :η₂_ls, 0.1, 0.9)]
const BLEND_EXTRA = [("tau_blend", :τ_blend, 0.05, 0.95)]

# Seeds: same within each (dir_type, ls_type) → fair p_choice comparison
const VARIANT_SEEDS = let
    d = Dict{Tuple{Symbol,Symbol},Int}()
    s = 42
    for dt in DIR_TYPES_SEARCH, ls in LS_TYPES_SEARCH
        d[(dt, ls)] = s
        s += 1
    end
    d
end

# --- Direction type properties ---
_uses_p_choice(dt::Symbol) = dt ∈ (:AF, :hybrid_spectral, :AF_reg)
_uses_xi_bar(dt::Symbol) = dt ∈ (:AF, :hybrid_spectral, :AF_reg)
_uses_r_reg(dt::Symbol) = dt ∈ (:STT, :hybrid_spectral, :AF_reg)

# =============================================================================
# Section 2: Helper functions
# =============================================================================

"""
    rank_configs(df; feval_penalty=FEVAL_PENALTY)

Rank solver configurations by shifted geometric mean of F-evaluation ratios.
Lower SGM is better.
"""
function rank_configs(df; feval_penalty=FEVAL_PENALTY)
    df_conv = filter(r -> r.converged && !r.error, df)

    best_fevals = combine(
        groupby(df_conv, [:problem, :dimension]),
        :f_evals => minimum => :best,
    )

    df_scored = leftjoin(df, best_fevals, on=[:problem, :dimension])

    df_scored.ratio = map(eachrow(df_scored)) do row
        if row.error || !row.converged
            best = ismissing(row.best) ? 1.0 : Float64(row.best)
            return Float64(feval_penalty) / max(best, 1.0)
        else
            best = ismissing(row.best) ? 1.0 : Float64(row.best)
            return Float64(row.f_evals) / max(best, 1.0)
        end
    end

    rankings = combine(
        groupby(df_scored, :config),
        :ratio => (r -> shifted_geometric_mean(collect(r); shift=1.0)) => :sgm_ratio,
        :converged => mean => :conv_rate,
        :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
        :f_evals => (x -> mean(Float64.(x[x.>=0]))) => :mean_fevals,
    )

    sort!(rankings, :sgm_ratio)
    return rankings
end

function print_rankings(rankings; n_show=10, title="Rankings")
    n_show = min(n_show, nrow(rankings))
    println("\n$title (top $n_show):")
    println("  ", rpad("Rank", 6), rpad("Config", 35), rpad("SGM_fev", 10), rpad("ConvRate", 10), rpad("MeanIters", 12), "MeanFevals")
    println("  ", "-"^87)
    for (rank, row) in enumerate(eachrow(first(rankings, n_show)))
        println("  ",
            rpad(string(rank), 6),
            rpad(row.config, 35),
            rpad(@sprintf("%.3f", row.sgm_ratio), 10),
            rpad(@sprintf("%.2f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 12),
            @sprintf("%.1f", row.mean_fevals))
    end
end

"""Build search params for a given (dir_type, ls_type) combination."""
function search_params_for(dir_type::Symbol, ls_type::Symbol)
    params = copy(BASE_SEARCH_PARAMS)
    _uses_xi_bar(dir_type) && append!(params, XI_BAR_PARAM)
    _uses_r_reg(dir_type) && append!(params, R_REG_PARAM)
    if ls_type === :clipped || ls_type === :adaptive
        append!(params, CLIPPED_EXTRA)
    elseif ls_type === :blend
        append!(params, BLEND_EXTRA)
    end
    return params
end

"""Validate a parameter combination. Checks AF-specific constraint and γ-θ̄ coupling."""
function validate_search_params(kw::NamedTuple)
    ρ = get(kw, :ρ, 0.5)
    θ̄ = get(kw, :θ̄, 0.15)
    α_min = get(kw, :α_min, 1.0)
    α_max = get(kw, :α_max, 10.0)
    ξ̄ = get(kw, :ξ̄, 0.5)
    γ_proj = get(kw, :γ_proj, 1.5)
    dir_type = get(kw, :dir_type, :AF)

    ok = (0 < ρ < 1) && (0 < θ̄ < 0.5) && (α_min < α_max)
    # Convergence constraint: γ < 2/(2θ̄+1)
    ok = ok && (γ_proj < 2 / (2θ̄ + 1))
    if _uses_xi_bar(dir_type)
        ok = ok && (0 < ξ̄ < 1) && (α_min - (1 + ξ̄)^2 / 4 > 0)
    end
    return ok
end

# =============================================================================
# Section 3: Phase 1 — Per-variant LHS Search
# =============================================================================

println("="^70)
println("PARAMETER SEARCH (Two-Phase LHS)")
println("="^70)
println()
println("Phase 1: Per-variant LHS search (N=$N_SAMPLES per variant)")
println("Search dimensions: $SEARCH_DIMS")
println("Cross-comparison dimensions: $CROSS_DIMS")
println("Direction types: $DIR_TYPES_SEARCH")
println("Line search types: $LS_TYPES_SEARCH")
println("Direction choices: $P_CHOICES")
println()

# Build problem sets for search dims
search_problems = [(n, safe_all_problems(n)) for n in SEARCH_DIMS]
println("Problems per search dimension:")
for (n, probs) in search_problems
    println("  n=$n: $(length(probs)) problems")
end
println()

# Store top configs per variant for Phase 2
top_configs_per_variant = Dict{String,Vector{SolverConfig}}()
all_samples = Dict{String,Matrix{Float64}}()
all_search_params = Dict{String,Vector}()

for dt in DIR_TYPES_SEARCH
    for ls in LS_TYPES_SEARCH
        sparams = search_params_for(dt, ls)
        param_labels = [s[1] for s in sparams]
        param_syms = [s[2] for s in sparams]
        ranges = [(s[3], s[4]) for s in sparams]

        seed = VARIANT_SEEDS[(dt, ls)]

        # For STT-based directions, p_choice doesn't affect direction → only test :F_w
        pc_list = _uses_p_choice(dt) ? P_CHOICES : [:F_w]

        println("\nSearch space for dir=:$dt, ls=:$ls ($(length(sparams)) params):")
        for (label, sym, lo, hi) in sparams
            println("  $label ($sym): [$lo, $hi]")
        end
        println("Fixed: ", FIXED_PARAMS)
        println("p_choice variants: $pc_list")
        println()

        # Generate LHS samples once per (dir_type, ls_type) — shared across p_choice variants
        samples = latin_hypercube(N_SAMPLES, ranges; seed=seed)

        # Save LHS samples to CSV for reproducibility
        samples_df = DataFrame(sample=1:N_SAMPLES)
        for (j, label) in enumerate(param_labels)
            samples_df[!, label] = samples[:, j]
        end
        save_results(samples_df, RESULTS_DIR, "search_lhs_samples_$(dt)_$(ls)")

        for pc in pc_list
            variant = "$(dt)_$(ls)_$(pc)"

            println("\n" * "="^70)
            println("Phase 1: dir=:$dt, ls=:$ls, p=$pc  (seed=$seed)")
            println("="^70)

            all_samples[variant] = samples
            all_search_params[variant] = sparams

            # Build SolverConfigs
            configs = SolverConfig[]

            for i in 1:N_SAMPLES
                kw_lhs = NamedTuple{Tuple(param_syms)}(Tuple(samples[i, :]))
                kw = merge(FIXED_PARAMS, kw_lhs, (; dir_type=dt, p_choice=pc, ls_type=ls))

                if !validate_search_params(kw)
                    continue
                end

                name = "LHS_$(variant)_$i"
                push!(configs, SolverConfig(name, kw))
            end

            # Add baselines
            base_kw = merge(MISTTDFPM_PRESETS[:default], (; dir_type=dt, p_choice=pc, ls_type=ls))
            push!(configs, SolverConfig("default_$(variant)", base_kw))
            push!(configs, SolverConfig("no_inertia", MISTTDFPM_PRESETS[:no_inertia]))

            println("Valid configs: $(length(configs)) ($(length(configs)-2) LHS + 2 baselines)")

            # Run benchmark
            df = run_benchmark(configs, search_problems; maxiter=MAXITER)
            save_results(df, RESULTS_DIR, "search_raw_$(variant)")

            # Rank
            rankings = rank_configs(df)
            save_results(rankings, RESULTS_DIR, "search_rankings_$(variant)")

            print_rankings(rankings; n_show=10, title="Phase 1 rankings for $(variant)")

            # Print parameter values for top LHS configs
            println("\nParameter values for top LHS configs ($(variant)):")
            for row in eachrow(first(rankings, min(5, nrow(rankings))))
                cname = row.config
                prefix = "LHS_$(variant)_"
                if startswith(cname, prefix) && length(cname) > length(prefix) && isdigit(cname[length(prefix)+1])
                    idx = parse(Int, cname[length(prefix)+1:end])
                    print("  $cname: ")
                    for (j, (label, sym, _, _)) in enumerate(sparams)
                        print("$label=$(@sprintf("%.6g", samples[idx, j])) ")
                    end
                    println()
                end
            end

            # Store top-N LHS configs for cross-comparison
            top = SolverConfig[]
            for row in eachrow(rankings)
                length(top) >= TOP_N && break
                cname = row.config
                prefix = "LHS_$(variant)_"
                if startswith(cname, prefix) && length(cname) > length(prefix) && isdigit(cname[length(prefix)+1])
                    idx = parse(Int, cname[length(prefix)+1:end])
                    kw_lhs = NamedTuple{Tuple(param_syms)}(Tuple(samples[idx, :]))
                    kw = merge(FIXED_PARAMS, kw_lhs, (; dir_type=dt, p_choice=pc, ls_type=ls))
                    push!(top, SolverConfig(cname, kw))
                end
            end
            top_configs_per_variant[variant] = top
            println("\nTop $TOP_N LHS → cross-comparison: $(length(top)) configs")
        end
    end
end

# =============================================================================
# Section 4: Phase 2 — Cross-Comparison
# =============================================================================

println("\n\n" * "="^70)
println("Phase 2: CROSS-COMPARISON")
println("="^70)

# Collect top configs from each variant + baselines
cross_configs = SolverConfig[]

for dt in DIR_TYPES_SEARCH, ls in LS_TYPES_SEARCH
    pc_list = _uses_p_choice(dt) ? P_CHOICES : [:F_w]
    for pc in pc_list
        variant = "$(dt)_$(ls)_$(pc)"
        if haskey(top_configs_per_variant, variant)
            append!(cross_configs, top_configs_per_variant[variant])
        end
    end
end

# Add baselines
push!(cross_configs, SolverConfig("no_inertia", MISTTDFPM_PRESETS[:no_inertia]))
push!(cross_configs, SolverConfig("default", MISTTDFPM_PRESETS[:default]))

println("\nCross-comparison configs: $(length(cross_configs))")
for c in cross_configs
    println("  $(c.name)")
end
println()

# Build problem sets for cross-comparison dims
cross_problems = [(n, safe_all_problems(n)) for n in CROSS_DIMS]
println("Problems per cross-comparison dimension:")
for (n, probs) in cross_problems
    println("  n=$n: $(length(probs)) problems")
end
println()

# Run benchmark
df_cross = run_benchmark(cross_configs, cross_problems; maxiter=MAXITER)
save_results(df_cross, RESULTS_DIR, "search_cross_comparison_raw")

# Rank
rankings_cross = rank_configs(df_cross)
save_results(rankings_cross, RESULTS_DIR, "search_cross_comparison_rankings")

print_rankings(rankings_cross; n_show=nrow(rankings_cross), title="Cross-comparison rankings (all configs)")

# =============================================================================
# Section 5: Final Report
# =============================================================================

println("\n\n" * "="^70)
println("FINAL REPORT")
println("="^70)

# Overall winner
best = first(rankings_cross)
println("\nOverall best: $(best.config)")
println("  SGM F-eval ratio: $(@sprintf("%.3f", best.sgm_ratio))")
println("  Convergence rate: $(@sprintf("%.2f", best.conv_rate))")
println("  Mean iterations:  $(@sprintf("%.1f", best.mean_iters))")
println("  Mean F-evals:     $(@sprintf("%.1f", best.mean_fevals))")

# Best per dir_type
println("\nBest per direction type:")
for dt in DIR_TYPES_SEARCH
    dt_rows = filter(:config => c -> startswith(c, "LHS_$(dt)_"), rankings_cross)
    if nrow(dt_rows) > 0
        best_dt = first(dt_rows)
        println("  :$dt → $(best_dt.config)  SGM=$(@sprintf("%.3f", best_dt.sgm_ratio))  conv=$(@sprintf("%.2f", best_dt.conv_rate))  fevals=$(@sprintf("%.1f", best_dt.mean_fevals))")
    end
end

# Report parameter values for the overall best if it's an LHS config
if startswith(best.config, "LHS_")
    local best_variant = nothing
    local best_idx = nothing
    for dt in DIR_TYPES_SEARCH, ls in LS_TYPES_SEARCH
        pc_list = _uses_p_choice(dt) ? P_CHOICES : [:F_w]
        for pc in pc_list
            variant = "$(dt)_$(ls)_$(pc)"
            prefix = "LHS_$(variant)_"
            if startswith(best.config, prefix) && length(best.config) > length(prefix) && isdigit(best.config[length(prefix)+1])
                best_variant = variant
                best_idx = parse(Int, best.config[length(prefix)+1:end])
                break
            end
        end
        best_variant !== nothing && break
    end

    if best_variant !== nothing && best_idx !== nothing
        samples = all_samples[best_variant]
        sparams = all_search_params[best_variant]

        println("\nRecommended preset parameters:")
        # Parse dir_type, ls_type, p_choice from variant
        parts = split(best_variant, "_"; limit=3)
        println("  dir_type = :$(parts[1])")
        println("  ls_type = :$(parts[2])")
        println("  p_choice = :$(parts[3])")
        for (j, (label, sym, _, _)) in enumerate(sparams)
            println("  $sym = $(@sprintf("%.6g", samples[best_idx, j]))")
        end
        println("  # Fixed: α_max=10.0, σ=0.1, ψ₁=ψ₂=1.0, θ̄=0.15")
    end
end

# Baselines for comparison
println("\nBaseline performance:")
for bname in ["no_inertia", "default"]
    brow = filter(:config => ==(bname), rankings_cross)
    if nrow(brow) == 1
        println("  $bname: SGM_fev=$(@sprintf("%.3f", brow.sgm_ratio[1]))  conv=$(@sprintf("%.2f", brow.conv_rate[1]))  fevals=$(@sprintf("%.1f", brow.mean_fevals[1]))")
    end
end

println("\nAll results saved to: $RESULTS_DIR")

# =============================================================================
# Section 6: Teardown
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
