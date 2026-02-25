# parameter_search.jl
# Scale-aware Latin Hypercube parameter search for MISTTDFPM (AF direction)
#
# Usage:
#   julia --project=. scripts/20_parameter_search.jl              # run everything
#   julia --project=. scripts/20_parameter_search.jl small        # Phase 1: Small tier only
#   julia --project=. scripts/20_parameter_search.jl mid large    # Phase 1: Mid + Large tiers
#   julia --project=. scripts/20_parameter_search.jl phase1       # Phase 1: all tiers
#   julia --project=. scripts/20_parameter_search.jl phase2       # Phase 2: cross-comparison (needs Phase 1 CSVs)
#   julia --project=. scripts/20_parameter_search.jl report       # Phase 3: final report (needs Phase 1+2 CSVs)
#
# Parts:
#   small     — Phase 1 Small tier only [1k, 5k, 10k]
#   mid       — Phase 1 Mid tier only [20k, 30k, 50k]
#   large     — Phase 1 Large tier only [75k, 100k, 120k]
#   phase1    — Phase 1 all tiers (= small + mid + large)
#   phase2    — Phase 2 cross-tier comparison (loads Phase 1 results from CSV)
#   report    — Phase 3 final report (loads Phase 1+2 results from CSV)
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

const N_SAMPLES = 50
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "search_scale")

const P_CHOICES = [:F_w, :F_w_prev, :d_prev, :y]

const TOP_N = 3
const FEVAL_PENALTY = MAXITER * 10

# --- Scale tiers ---
const TIERS = [
    (name="Small", dims=[1000, 5000, 10000],    seed=100),
    (name="Mid",   dims=[20000, 30000, 50000],   seed=200),
    (name="Large", dims=[75000, 100000, 120000],  seed=300),
]

# Cross-comparison: one representative dim from each tier
const CROSS_DIMS = [5000, 30000, 100000]

# Fixed parameters for all configs (not searched)
const FIXED_PARAMS = (; α_max=10.0, σ=0.1, ψ₁=1.0, ψ₂=1.0, θ̄=0.04, θ=k->0.036)

# --- Search parameter space (AF + clipped LS) ---
const SEARCH_PARAMS = [
    ("eta",         :η,        0.5,   2.0),
    ("rho",         :ρ,        0.1,   0.9),
    ("kappa",       :κ,        0.1,   10.0),
    ("lambda",      :λ,        0.0,   0.8),
    ("alpha_min",   :α_min,    0.5,   5.0),
    ("beta_smooth", :β_smooth, 0.3,   1.0),
    ("gamma_proj",  :γ_proj,   1.0,   1.8),
    ("xi_bar",      :ξ̄,        0.05,  0.8),
    ("eta1_ls",     :η₁_ls,    0.0001, 0.1),
    ("eta2_ls",     :η₂_ls,    0.1,   0.9),
]

const PARAM_LABELS = [s[1] for s in SEARCH_PARAMS]
const PARAM_SYMS   = [s[2] for s in SEARCH_PARAMS]
const PARAM_RANGES = [(s[3], s[4]) for s in SEARCH_PARAMS]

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
    println("  ", rpad("Rank", 6), rpad("Config", 40), rpad("SGM_fev", 10),
            rpad("ConvRate", 10), rpad("MeanIters", 12), "MeanFevals")
    println("  ", "-"^92)
    for (rank, row) in enumerate(eachrow(first(rankings, n_show)))
        println("  ",
            rpad(string(rank), 6),
            rpad(row.config, 40),
            rpad(@sprintf("%.3f", row.sgm_ratio), 10),
            rpad(@sprintf("%.2f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 12),
            @sprintf("%.1f", row.mean_fevals))
    end
end

"""Validate a parameter combination. Checks AF constraint and γ-θ̄ coupling."""
function validate_search_params(kw::NamedTuple)
    ρ      = get(kw, :ρ, 0.5)
    θ̄      = get(kw, :θ̄, 0.15)
    α_min  = get(kw, :α_min, 1.0)
    α_max  = get(kw, :α_max, 10.0)
    ξ̄      = get(kw, :ξ̄, 0.5)
    γ_proj = get(kw, :γ_proj, 1.5)

    ok = (0 < ρ < 1) && (0 < θ̄ < 0.5) && (α_min < α_max)
    ok = ok && (γ_proj < 2 / (2θ̄ + 1))
    ok = ok && (0 < ξ̄ < 1) && (α_min - (1 + ξ̄)^2 / 4 > 0)
    return ok
end

"""Extract (sample_index, p_choice) from config name like 'LHS_Small_d_prev_42'."""
function parse_lhs_config(config_name::AbstractString, tier_name::AbstractString)
    for pc in P_CHOICES
        prefix = "LHS_$(tier_name)_$(pc)_"
        if startswith(config_name, prefix) && length(config_name) > length(prefix)
            rest = config_name[length(prefix)+1:end]
            if all(isdigit, rest)
                return parse(Int, rest), pc
            end
        end
    end
    return nothing, nothing
end

"""Also try all tier names when tier is unknown."""
function parse_lhs_config(config_name::AbstractString)
    for tier in TIERS
        idx, pc = parse_lhs_config(config_name, tier.name)
        if idx !== nothing
            return idx, pc, tier.name
        end
    end
    return nothing, nothing, nothing
end

"""Build kwargs NamedTuple for an LHS sample."""
function params_for_sample(samples::Matrix{Float64}, idx::Int, pc::Symbol)
    kw_lhs = NamedTuple{Tuple(PARAM_SYMS)}(Tuple(samples[idx, :]))
    return merge(FIXED_PARAMS, kw_lhs, (; dir_type=:AF, p_choice=pc, ls_type=:clipped))
end

"""Regenerate LHS samples for a tier (deterministic from seed)."""
function get_tier_samples(tier)
    return latin_hypercube(N_SAMPLES, PARAM_RANGES; seed=tier.seed)
end

"""Load top configs for a tier from saved Phase 1 ranking CSVs."""
function load_tier_top_configs(tier)
    samples = get_tier_samples(tier)
    tops = SolverConfig[]
    for pc in P_CHOICES
        rpath = joinpath(RESULTS_DIR, "phase1_rankings_$(tier.name)_$(pc).csv")
        if !isfile(rpath)
            continue
        end
        rankings = CSV.read(rpath, DataFrame)
        sort!(rankings, :sgm_ratio)
        count = 0
        for row in eachrow(rankings)
            count >= TOP_N && break
            idx, _ = parse_lhs_config(row.config, tier.name)
            if idx !== nothing
                kw = params_for_sample(samples, idx, pc)
                push!(tops, SolverConfig(row.config, kw))
                count += 1
            end
        end
    end
    return tops, samples
end

"""Find overall best config for a tier from Phase 1 ranking CSVs."""
function load_tier_winner(tier)
    samples = get_tier_samples(tier)
    all_tier_dfs = DataFrame[]
    for pc in P_CHOICES
        rpath = joinpath(RESULTS_DIR, "phase1_rankings_$(tier.name)_$(pc).csv")
        if isfile(rpath)
            push!(all_tier_dfs, CSV.read(rpath, DataFrame))
        end
    end
    if isempty(all_tier_dfs)
        return nothing
    end
    combined = sort!(vcat(all_tier_dfs...), :sgm_ratio)
    best_row = first(combined)
    idx, pc = parse_lhs_config(best_row.config, tier.name)
    if idx !== nothing
        kw = params_for_sample(samples, idx, pc)
        return (;
            config=best_row.config, sgm=best_row.sgm_ratio,
            conv=best_row.conv_rate, mean_iters=best_row.mean_iters,
            p_choice=pc, params=kw)
    end
    return nothing
end

# =============================================================================
# Part: Phase 1 — Per-Tier LHS Search
# =============================================================================

function do_phase1(tier)
    println("\n" * "="^70)
    println("PHASE 1: $(tier.name) tier — dims=$(tier.dims)")
    println("="^70)

    # Generate LHS samples for this tier
    samples = get_tier_samples(tier)

    # Save LHS samples
    samples_df = DataFrame(sample=1:N_SAMPLES)
    for (j, label) in enumerate(PARAM_LABELS)
        samples_df[!, label] = samples[:, j]
    end
    mkpath(RESULTS_DIR)
    save_results(samples_df, RESULTS_DIR, "lhs_samples_$(tier.name)")

    # Build problems for this tier's dimensions
    tier_problems = [(n, safe_all_problems(n)) for n in tier.dims]
    println("\nProblems per dimension:")
    for (n, probs) in tier_problems
        println("  n=$n: $(length(probs)) problems")
    end

    for pc in P_CHOICES
        variant = "$(tier.name)_$(pc)"

        println("\n" * "-"^50)
        println("  $(tier.name) / p_choice=:$pc  (seed=$(tier.seed))")
        println("-"^50)

        # Build SolverConfigs
        configs = SolverConfig[]

        for i in 1:N_SAMPLES
            kw = params_for_sample(samples, i, pc)
            if !validate_search_params(kw)
                continue
            end
            push!(configs, SolverConfig("LHS_$(variant)_$i", kw))
        end

        # Add baseline with matching p_choice
        base_kw = merge(MISTTDFPM_PRESETS[:default], (; dir_type=:AF, p_choice=pc, ls_type=:clipped))
        push!(configs, SolverConfig("default_$(variant)", base_kw))

        println("  Valid configs: $(length(configs)) ($(length(configs)-1) LHS + 1 baseline)")

        # Run benchmark
        df = run_benchmark(configs, tier_problems; maxiter=MAXITER)
        save_results(df, RESULTS_DIR, "phase1_raw_$(variant)")

        # Rank
        rankings = rank_configs(df)
        save_results(rankings, RESULTS_DIR, "phase1_rankings_$(variant)")

        print_rankings(rankings; n_show=8, title="$(tier.name) / :$pc rankings")

        # Print parameter values for top LHS configs
        println("\n  Parameter values for top LHS configs:")
        for row in eachrow(first(rankings, min(5, nrow(rankings))))
            idx, _ = parse_lhs_config(row.config, tier.name)
            if idx !== nothing
                print("    $(row.config): ")
                for (j, label) in enumerate(PARAM_LABELS)
                    print("$label=$(@sprintf("%.4g", samples[idx, j])) ")
                end
                println()
            end
        end
    end

    # Print overall best for this tier
    winner = load_tier_winner(tier)
    if winner !== nothing
        println("\n*** $(tier.name) tier overall best: $(winner.config)")
        println("    SGM=$(@sprintf("%.3f", winner.sgm))  conv=$(@sprintf("%.2f", winner.conv))  iters=$(@sprintf("%.1f", winner.mean_iters))")
    end
end

# =============================================================================
# Part: Phase 2 — Cross-Tier Comparison
# =============================================================================

function do_phase2()
    println("\n\n" * "="^70)
    println("PHASE 2: CROSS-TIER COMPARISON")
    println("Dims: $CROSS_DIMS (one per tier)")
    println("="^70)

    # Collect top configs from all tiers (from saved CSVs)
    cross_configs = SolverConfig[]
    for tier in TIERS
        tops, _ = load_tier_top_configs(tier)
        if !isempty(tops)
            append!(cross_configs, tops)
            println("  $(tier.name): $(length(tops)) top configs loaded")
        else
            println("  $(tier.name): no Phase 1 results found — skipping")
        end
    end

    if isempty(cross_configs)
        println("No Phase 1 results found. Run phase1 first.")
        return
    end

    # Add baselines
    push!(cross_configs, SolverConfig("default", MISTTDFPM_PRESETS[:default]))
    push!(cross_configs, SolverConfig("no_inertia", MISTTDFPM_PRESETS[:no_inertia]))

    println("\nCross-comparison: $(length(cross_configs)) configs")
    for c in cross_configs
        println("  $(c.name)")
    end
    println()

    # Build problems for cross-comparison dims
    cross_problems = [(n, safe_all_problems(n)) for n in CROSS_DIMS]
    println("Problems per cross-comparison dimension:")
    for (n, probs) in cross_problems
        println("  n=$n: $(length(probs)) problems")
    end
    println()

    # Run benchmark
    mkpath(RESULTS_DIR)
    df_cross = run_benchmark(cross_configs, cross_problems; maxiter=MAXITER)
    save_results(df_cross, RESULTS_DIR, "phase2_cross_raw")

    # Overall rankings
    rankings_cross = rank_configs(df_cross)
    save_results(rankings_cross, RESULTS_DIR, "phase2_cross_rankings")

    print_rankings(rankings_cross; n_show=nrow(rankings_cross),
        title="Cross-tier rankings (all configs)")

    # Per-dimension rankings
    println("\n\nPer-dimension breakdown:")
    for n in CROSS_DIMS
        df_dim = filter(:dimension => ==(n), df_cross)
        if nrow(df_dim) > 0
            rankings_dim = rank_configs(df_dim)
            save_results(rankings_dim, RESULTS_DIR, "phase2_rankings_n$(n)")
            print_rankings(rankings_dim; n_show=5, title="Rankings at n=$n")
        end
    end
end

# =============================================================================
# Part: report — Final Report
# =============================================================================

function do_report()
    println("\n\n" * "="^70)
    println("FINAL REPORT: PARAMETER COMPARISON ACROSS SCALES")
    println("="^70)

    # --- Per-tier winners from Phase 1 ---
    println("\n--- Per-tier winners (Phase 1) ---\n")
    println(rpad("Tier", 8), rpad("Config", 40), rpad("SGM", 10), rpad("Conv", 8),
            rpad("Iters", 10), "p_choice")
    println("-"^84)

    tier_winners = Dict{String,NamedTuple}()
    for tier in TIERS
        w = load_tier_winner(tier)
        if w !== nothing
            tier_winners[tier.name] = w
            println(rpad(tier.name, 8), rpad(w.config, 40),
                    rpad(@sprintf("%.3f", w.sgm), 10),
                    rpad(@sprintf("%.2f", w.conv), 8),
                    rpad(@sprintf("%.1f", w.mean_iters), 10),
                    w.p_choice)
        else
            println(rpad(tier.name, 8), "No results")
        end
    end

    # --- Parameter values side-by-side ---
    println("\n--- Parameter values of per-tier winners ---\n")
    println(rpad("Parameter", 14), [rpad(tier.name, 14) for tier in TIERS]..., "Range")
    println("-"^(14 + 14 * length(TIERS) + 10))

    for (j, (label, sym, _, _)) in enumerate(SEARCH_PARAMS)
        vals = Float64[]
        parts_str = String[]
        for tier in TIERS
            if haskey(tier_winners, tier.name)
                v = get(tier_winners[tier.name].params, sym, NaN)
                push!(vals, v)
                push!(parts_str, @sprintf("%-14.4g", v))
            else
                push!(parts_str, rpad("N/A", 14))
            end
        end
        rng = length(vals) >= 2 ? @sprintf("%.4g", maximum(vals) - minimum(vals)) : "N/A"
        println(rpad(label, 14), join(parts_str), rng)
    end

    # --- Cross-comparison overall winner ---
    cross_rank_path = joinpath(RESULTS_DIR, "phase2_cross_rankings.csv")
    if isfile(cross_rank_path)
        rankings_cross = CSV.read(cross_rank_path, DataFrame)
        sort!(rankings_cross, :sgm_ratio)

        println("\n--- Cross-comparison overall winner ---\n")
        best_cross = first(rankings_cross)
        println("Config:     $(best_cross.config)")
        println("SGM:        $(@sprintf("%.3f", best_cross.sgm_ratio))")
        println("Conv rate:  $(@sprintf("%.2f", best_cross.conv_rate))")
        println("Mean iters: $(@sprintf("%.1f", best_cross.mean_iters))")
        println("Mean fevals:$(@sprintf("%.1f", best_cross.mean_fevals))")

        # Print its parameters
        idx, pc, tname = parse_lhs_config(best_cross.config)
        if idx !== nothing
            samples = get_tier_samples(TIERS[findfirst(t -> t.name == tname, TIERS)])
            println("\nFrom tier: $tname, p_choice: $pc")
            println("Recommended parameters:")
            for (j, (label, sym, _, _)) in enumerate(SEARCH_PARAMS)
                println("  $sym = $(@sprintf("%.6g", samples[idx, j]))")
            end
            println("  # Fixed: α_max=10.0, σ=0.1, ψ₁=ψ₂=1.0, θ̄=0.04")
        end

        # --- Per-dimension winners from cross-comparison ---
        println("\n--- Per-dimension winners (cross-comparison) ---\n")
        for n in CROSS_DIMS
            rpath = joinpath(RESULTS_DIR, "phase2_rankings_n$(n).csv")
            if isfile(rpath)
                df_dim_rank = CSV.read(rpath, DataFrame)
                sort!(df_dim_rank, :sgm_ratio)
                b = first(df_dim_rank)
                println("  n=$(rpad(n, 8)) $(rpad(b.config, 40)) SGM=$(@sprintf("%.3f", b.sgm_ratio))  conv=$(@sprintf("%.2f", b.conv_rate))")
            end
        end

        println("\nIf the same config wins (or near-wins) at all dims → universal params work.")
        println("If different configs dominate at different dims → scale-dependent regimes needed.")

        # --- Baselines ---
        println("\n--- Baseline comparison ---\n")
        for bname in ["default", "no_inertia"]
            brow = filter(:config => ==(bname), rankings_cross)
            if nrow(brow) == 1
                println("  $bname: SGM=$(@sprintf("%.3f", brow.sgm_ratio[1]))  conv=$(@sprintf("%.2f", brow.conv_rate[1]))  fevals=$(@sprintf("%.1f", brow.mean_fevals[1]))")
            end
        end
    else
        println("\nPhase 2 results not found (run phase2 first)")
    end

    println("\nAll results saved to: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "small", "mid", "large", "phase1", "phase2", "report"]
parts = isempty(ARGS) ? ["all"] : lowercase.(ARGS)

unknown = setdiff(parts, VALID_PARTS)
if !isempty(unknown)
    println("Unknown parts: $(join(unknown, ", "))")
    println("Valid: $(join(VALID_PARTS, ", "))")
    teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
    error("Unknown parts: $(join(unknown, ", "))")
end

run_all = "all" in parts
run_phase1 = "phase1" in parts

println("="^70)
println("SCALE-AWARE PARAMETER SEARCH")
println("="^70)
println()
println("N_SAMPLES = $N_SAMPLES per tier")
println("Direction: AF only, ls_type: clipped")
println("p_choices: $P_CHOICES")
println("Tiers:")
for tier in TIERS
    println("  $(tier.name): dims=$(tier.dims), seed=$(tier.seed)")
end
println("Cross-comparison dims: $CROSS_DIMS")
println()
println("Search space ($(length(SEARCH_PARAMS)) params):")
for (label, sym, lo, hi) in SEARCH_PARAMS
    println("  $label ($sym): [$lo, $hi]")
end
println("Fixed: ", FIXED_PARAMS)
println()

# Phase 1: run selected tiers
for tier in TIERS
    tier_key = lowercase(tier.name)
    if run_all || run_phase1 || tier_key in parts
        do_phase1(tier)
    end
end

(run_all || "phase2" in parts) && do_phase2()
(run_all || "report" in parts) && do_report()

# =============================================================================
# Teardown
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
