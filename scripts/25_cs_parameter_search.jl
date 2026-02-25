# 25_cs_parameter_search.jl
# LHS parameter search for MISTTDFPM on compressed sensing problems
#
# Usage:
#   julia --project=. scripts/25_cs_parameter_search.jl              # run everything
#   julia --project=. scripts/25_cs_parameter_search.jl search       # Phase 1: LHS search
#   julia --project=. scripts/25_cs_parameter_search.jl report       # Phase 2: report from CSV
#
# Checkpointing:
#   Results are saved after every batch of 20 configs.  If interrupted,
#   re-running "search" automatically resumes from the last checkpoint.
#   To start a FRESH search, delete jcode/results/cs_search/cs_search_raw.csv first.
#
# Design:
#   - 30 LHS samples (3 seeded + 27 random) × 8 categorical combos = 240 candidates
#   - Categorical: 4 p_choices × 2 ls_types (constant, clipped)
#   - Each candidate runs on 2 scrambled Hadamard CS problems (128×128)
#   - Ranking: convergence rate (primary), mean iterations (secondary)
#   - Seeded candidates leverage Experiment 1 winner, OAT findings, and DWT-tuned params
#
# Run from jcode/:
#   julia --project=. scripts/25_cs_parameter_search.jl

include("../src/includes.jl")

# =============================================================================
# Section 0: Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("cs_parameter_search")

# =============================================================================
# Section 1: Constants
# =============================================================================

const N_SAMPLES = 30
const MAXITER = 5000
const TIMEOUT = 120.0
const REL_CHANGE_TOL = 0.0     # disabled for DWT (use ε only)
const CS_EPS = 1e-2            # same as 65_ script
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "cs_search")

const P_CHOICES = [:d_prev, :F_w, :y, :F_w_prev]
const LS_TYPES = [:constant, :clipped]

const FEVAL_PENALTY = MAXITER * 10
const LHS_SEED = 500  # different from Experiment 1 seeds

# Fixed parameters (not searched)
const FIXED_PARAMS = (; α_max=10.0, σ=0.1, ψ₁=1.0, ψ₂=1.0, θ̄=0.04, θ=k -> 0.036, dir_type=:AF)

# --- Search parameter space (7 continuous dims) ---
# Ranges informed by Experiment 1 winner + OAT findings on CS
const SEARCH_PARAMS = [
    ("eta", :η, 0.1, 2.5),    # winner=1.419, OAT: 0.5 better
    ("rho", :ρ, 0.1, 0.8),    # winner=0.460
    ("kappa", :κ, 0.1, 10.0),    # winner=6.967, OAT: 0.5 much better
    ("alpha_min", :α_min, 0.1, 3.0),    # winner=0.740, OAT: 0.5 better
    ("xi_bar", :ξ̄, 0.05, 0.8),    # winner=0.393
    ("lambda", :λ, 0.0, 0.5),    # winner=0.200
    ("gamma_proj", :γ_proj, 0.5, 1.9),    # winner=1.782
]

const PARAM_LABELS = [s[1] for s in SEARCH_PARAMS]
const PARAM_SYMS = [s[2] for s in SEARCH_PARAMS]
const PARAM_RANGES = [(s[3], s[4]) for s in SEARCH_PARAMS]

# --- Seeded candidates (known-good starting points) ---
# Seed 1: Experiment 1 winner (LHS_Mid_F_w_26) continuous params
const SEED_EXP1_WINNER = [1.418932, 0.459911, 6.967435, 0.740454, 0.392972, 0.200025, 1.781509]
# Seed 2: OAT-suggested improvements (κ, η, α_min lowered)
const SEED_OAT_SUGGESTED = [0.5, 0.459911, 0.5, 0.5, 0.392972, 0.200025, 1.781509]
# Seed 3: DWT-tuned (η=1.0, α_min=0.5 from image sensitivity)
const SEED_DWT_TUNED = [1.0, 0.459911, 0.5, 0.5, 0.392972, 0.200025, 1.781509]

# Extra clipped-specific params (used when ls_type=:clipped)
const CLIPPED_PARAMS = (; β_smooth=0.712332, η₁_ls=0.085409, η₂_ls=0.881482)
# For ls_type=:constant, these are irrelevant but must be valid
const CONSTANT_PARAMS = (; β_smooth=1.0, η₁_ls=0.01, η₂_ls=0.9)

# =============================================================================
# Section 2: Helper functions
# =============================================================================

"""Validate a parameter combination."""
function validate_cs_params(kw::NamedTuple)
    ρ = get(kw, :ρ, 0.5)
    θ̄ = get(kw, :θ̄, 0.04)
    α_min = get(kw, :α_min, 1.0)
    α_max = get(kw, :α_max, 10.0)
    ξ̄ = get(kw, :ξ̄, 0.5)
    γ_proj = get(kw, :γ_proj, 1.5)

    ok = (0 < ρ < 1) && (0 < θ̄ < 0.5) && (α_min < α_max)
    ok = ok && (γ_proj < 2 / (2θ̄ + 1))
    ok = ok && (0 < ξ̄ < 1) && (α_min - (1 + ξ̄)^2 / 4 > 0)
    return ok
end

"""Build kwargs NamedTuple for a sample with given categorical choices."""
function build_params(sample_vec::Vector{Float64}, pc::Symbol, ls::Symbol)
    kw_cont = NamedTuple{Tuple(PARAM_SYMS)}(Tuple(sample_vec))
    ls_extras = (ls == :clipped) ? CLIPPED_PARAMS : CONSTANT_PARAMS
    return merge(FIXED_PARAMS, kw_cont, ls_extras, (; p_choice=pc, ls_type=ls, ε=CS_EPS))
end

"""Build config name."""
function config_name(prefix::String, idx::Int, pc::Symbol, ls::Symbol)
    return "$(prefix)_$(ls)_$(pc)_$(idx)"
end

"""Rank candidates by convergence rate (primary) then mean iterations (secondary)."""
function rank_cs_configs(df)
    rankings = combine(
        groupby(df, :config),
        :converged => mean => :conv_rate,
        :iterations => (x -> begin
            cv = x[x.>=0]
            isempty(cv) ? Inf : mean(Float64.(cv))
        end) => :mean_iters,
        :f_evals => (x -> begin
            cv = x[x.>=0]
            isempty(cv) ? Inf : mean(Float64.(cv))
        end) => :mean_fevals,
        :cpu_time => (x -> begin
            cv = x[x.>=0]
            isempty(cv) ? Inf : mean(Float64.(cv))
        end) => :mean_cpu,
        nrow => :n_problems,
    )

    # Sort: convergence rate descending, then mean_iters ascending
    sort!(rankings, [:conv_rate, :mean_iters], rev=[true, false])
    return rankings
end

function print_cs_rankings(rankings; n_show=15, title="CS Rankings")
    n_show = min(n_show, nrow(rankings))
    println("\n$title (top $n_show):")
    println("  ", rpad("Rank", 6), rpad("Config", 35), rpad("ConvRate", 10),
        rpad("MeanIters", 12), rpad("MeanFevals", 12), "MeanCPU")
    println("  ", "-"^95)
    for (rank, row) in enumerate(eachrow(first(rankings, n_show)))
        println("  ",
            rpad(string(rank), 6),
            rpad(row.config, 35),
            rpad(@sprintf("%.3f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 12),
            rpad(@sprintf("%.1f", row.mean_fevals), 12),
            @sprintf("%.3f", row.mean_cpu))
    end
end

"""Extract parameter values from a config name and samples matrix."""
function extract_params(config_name::AbstractString, samples::Matrix{Float64}, seeds::Dict{Int,Vector{Float64}})
    # Parse: prefix_ls_pc_idx
    parts = split(config_name, "_")
    if length(parts) < 4
        return nothing
    end
    idx_str = parts[end]
    if !all(isdigit, idx_str)
        return nothing
    end
    idx = parse(Int, idx_str)
    if haskey(seeds, idx)
        return seeds[idx]
    elseif 1 <= idx <= size(samples, 1)
        return samples[idx, :]
    end
    return nothing
end

# =============================================================================
# Part: Phase 1 — LHS Search
# =============================================================================

const BATCH_SIZE = 20   # configs per checkpoint batch

function do_search()
    println("\n" * "="^70)
    println("CS PARAMETER SEARCH — LHS + Seeded Candidates (with checkpointing)")
    println("="^70)
    println("  Samples: $N_SAMPLES (3 seeded + $(N_SAMPLES - 3) LHS)")
    println("  Categorical: $(length(P_CHOICES)) p_choices × $(length(LS_TYPES)) ls_types = $(length(P_CHOICES) * length(LS_TYPES)) combos")
    println("  Total candidates: $(N_SAMPLES * length(P_CHOICES) * length(LS_TYPES))")
    println("  Batch size: $BATCH_SIZE configs per checkpoint")
    println("  maxiter=$MAXITER, timeout=$(TIMEOUT)s, ε=$CS_EPS")

    # --- Generate LHS samples (deterministic — same every run) ---
    lhs_samples = latin_hypercube(N_SAMPLES - 3, PARAM_RANGES; seed=LHS_SEED)

    all_samples = vcat(
        reshape(SEED_EXP1_WINNER, 1, :),
        reshape(SEED_OAT_SUGGESTED, 1, :),
        reshape(SEED_DWT_TUNED, 1, :),
        lhs_samples,
    )
    @assert size(all_samples) == (N_SAMPLES, length(SEARCH_PARAMS))

    # Save samples
    mkpath(RESULTS_DIR)
    samples_df = DataFrame(sample=1:N_SAMPLES, type=vcat(["seed_exp1_winner", "seed_oat_suggested", "seed_dwt_tuned"], fill("lhs", N_SAMPLES - 3)))
    for (j, label) in enumerate(PARAM_LABELS)
        samples_df[!, label] = all_samples[:, j]
    end
    save_results(samples_df, RESULTS_DIR, "cs_lhs_samples")

    # --- Build problems ---
    println("\nLoading CS problems (2 images at 128x128 for speed)...")
    cs_problems = dwt_cs_problems(; imgsize=128, images=["cameraman", "mandrill"])
    println("  $(length(cs_problems)) problems loaded:")
    for p in cs_problems
        println("    $(p.name)  (dim=$(length(p.x0)))")
    end

    problems_by_dim = [(length(p.x0), [p]) for p in cs_problems]

    # --- Build all configs ---
    all_configs = SolverConfig[]
    n_invalid = 0

    for ls in LS_TYPES
        for pc in P_CHOICES
            for i in 1:N_SAMPLES
                sample_vec = all_samples[i, :]
                kw = build_params(collect(sample_vec), pc, ls)
                if !validate_cs_params(kw)
                    n_invalid += 1
                    continue
                end
                cname = config_name("CS", i, pc, ls)
                push!(all_configs, SolverConfig(cname, kw))
            end
        end
    end

    # Add default baseline
    default_kw = merge(FIXED_PARAMS, CONSTANT_PARAMS, (; p_choice=:F_w, ls_type=:clipped, ε=CS_EPS))
    push!(all_configs, SolverConfig("default_baseline", default_kw))

    n_total = length(all_configs)
    println("\n  Valid configs: $n_total ($(n_invalid) rejected by validation)")

    # =====================================================================
    # Checkpoint: load existing results and skip completed configs
    # =====================================================================
    raw_path = joinpath(RESULTS_DIR, "cs_search_raw.csv")
    done_configs = Set{String}()
    if isfile(raw_path)
        existing_df = CSV.read(raw_path, DataFrame)
        done_configs = Set(unique(existing_df.config))
        println("\n  CHECKPOINT FOUND: $(length(done_configs))/$n_total configs already saved")
        println("  File: $raw_path")
    end

    remaining = filter(c -> c.name ∉ done_configs, all_configs)
    n_done = n_total - length(remaining)

    if isempty(remaining)
        println("  All configs already completed! Skipping to ranking.")
    else
        n_batches = ceil(Int, length(remaining) / BATCH_SIZE)
        println("\n  Remaining: $(length(remaining)) configs in $n_batches batches")
        println()

        for bi in 1:n_batches
            i_start = (bi - 1) * BATCH_SIZE + 1
            i_end = min(bi * BATCH_SIZE, length(remaining))
            batch = remaining[i_start:i_end]
            saved_so_far = n_done + i_start - 1

            println("=" ^ 60)
            println("BATCH $bi/$n_batches  |  $(length(batch)) configs  |  $saved_so_far/$n_total saved so far")
            println("=" ^ 60)

            batch_df = run_benchmark(batch, problems_by_dim;
                maxiter=MAXITER, timeout=TIMEOUT, rel_change_tol=REL_CHANGE_TOL)

            # Append to checkpoint CSV
            if isfile(raw_path)
                CSV.write(raw_path, batch_df; append=true)
            else
                CSV.write(raw_path, batch_df)
            end

            saved_so_far += length(batch)
            println("\n  >> CHECKPOINT SAVED: batch $bi/$n_batches complete ($saved_so_far/$n_total configs)")
            println()
        end
    end

    # =====================================================================
    # Ranking: load full checkpoint CSV and analyze
    # =====================================================================
    df = CSV.read(raw_path, DataFrame)
    println("\nLoaded $(nrow(df)) result rows for $(length(unique(df.config))) configs")

    # --- Overall rankings ---
    rankings = rank_cs_configs(df)
    save_results(rankings, RESULTS_DIR, "cs_search_rankings")
    print_cs_rankings(rankings; n_show=20, title="Overall CS Rankings")

    # --- Per ls_type rankings ---
    for ls in LS_TYPES
        sub = filter(r -> contains(r.config, "_$(ls)_") || r.config == "default_baseline", df)
        if nrow(sub) > 0
            sub_rank = rank_cs_configs(sub)
            save_results(sub_rank, RESULTS_DIR, "cs_search_rankings_$(ls)")
            print_cs_rankings(sub_rank; n_show=10, title="Rankings -- ls_type=:$ls")
        end
    end

    # --- Per p_choice rankings ---
    for pc in P_CHOICES
        sub = filter(r -> contains(r.config, "_$(pc)_") || r.config == "default_baseline", df)
        if nrow(sub) > 0
            sub_rank = rank_cs_configs(sub)
            print_cs_rankings(sub_rank; n_show=5, title="Rankings -- p_choice=:$pc")
        end
    end

    # --- Print winner parameters ---
    println("\n" * "="^70)
    println("WINNER ANALYSIS")
    println("="^70)

    winner = first(rankings)
    println("\nOverall winner: $(winner.config)")
    println("  ConvRate: $(@sprintf("%.3f", winner.conv_rate))")
    println("  MeanIters: $(@sprintf("%.1f", winner.mean_iters))")
    println("  MeanFevals: $(@sprintf("%.1f", winner.mean_fevals))")
    println("  MeanCPU: $(@sprintf("%.3f", winner.mean_cpu))")

    # Extract and print parameter values for top 5
    seeds_map = Dict(1 => SEED_EXP1_WINNER, 2 => SEED_OAT_SUGGESTED, 3 => SEED_DWT_TUNED)
    println("\nTop 5 parameter values:")
    println("  ", rpad("Config", 35),
        join([rpad(l, 12) for l in PARAM_LABELS]))
    println("  ", "-"^(35 + 12 * length(PARAM_LABELS)))

    for row in eachrow(first(rankings, 5))
        params = extract_params(row.config, all_samples, seeds_map)
        if params !== nothing
            vals = join([@sprintf("%-12.4f", v) for v in params])
            println("  ", rpad(row.config, 35), vals)
        else
            println("  ", rpad(row.config, 35), "(baseline)")
        end
    end

    # --- Comparison: seeded vs best LHS ---
    println("\nSeeded candidate performance:")
    for i in 1:3
        seed_label = i == 1 ? "Exp1 winner" : i == 2 ? "OAT suggested" : "DWT tuned"
        for ls in LS_TYPES
            for pc in P_CHOICES
                cname = config_name("CS", i, pc, ls)
                row = filter(r -> r.config == cname, rankings)
                if nrow(row) > 0
                    r = first(row)
                    rank_pos = findfirst(==(cname), rankings.config)
                    println("  $(rpad(cname, 35)) conv=$(@sprintf("%.3f", r.conv_rate)) iters=$(@sprintf("%.1f", r.mean_iters)) (rank #$rank_pos)")
                end
            end
        end
    end

    return rankings, all_samples
end

# =============================================================================
# Part: Report — Load and analyze saved results
# =============================================================================

function do_report()
    println("\n" * "="^70)
    println("CS PARAMETER SEARCH — Report from saved CSV")
    println("="^70)

    raw_path = joinpath(RESULTS_DIR, "cs_search_raw.csv")
    if !isfile(raw_path)
        println("ERROR: No saved results found at $raw_path")
        println("Run the search first: julia --project=. scripts/25_cs_parameter_search.jl search")
        return
    end

    df = CSV.read(raw_path, DataFrame)
    println("  Loaded $(nrow(df)) rows from $raw_path")

    rankings = rank_cs_configs(df)
    print_cs_rankings(rankings; n_show=20, title="Overall CS Rankings (from saved)")

    # Per-combo analysis
    for ls in LS_TYPES
        for pc in P_CHOICES
            sub = filter(r -> contains(r.config, "_$(ls)_$(pc)_"), df)
            if nrow(sub) > 0
                sub_rank = rank_cs_configs(sub)
                best = first(sub_rank)
                println("  Best $(ls)/$(pc): $(best.config) conv=$(@sprintf("%.3f", best.conv_rate)) iters=$(@sprintf("%.1f", best.mean_iters))")
            end
        end
    end

    # Summarize by categorical combo
    println("\nSummary by categorical combination:")
    println("  ", rpad("ls_type", 12), rpad("p_choice", 12), rpad("BestConv", 10), rpad("BestIters", 12), "Winner")
    println("  ", "-"^70)
    for ls in LS_TYPES
        for pc in P_CHOICES
            sub = filter(r -> contains(r.config, "_$(ls)_$(pc)_"), df)
            if nrow(sub) > 0
                sub_rank = rank_cs_configs(sub)
                best = first(sub_rank)
                println("  ", rpad(string(ls), 12), rpad(string(pc), 12),
                    rpad(@sprintf("%.3f", best.conv_rate), 10),
                    rpad(@sprintf("%.1f", best.mean_iters), 12),
                    best.config)
            end
        end
    end
end

# =============================================================================
# Section: ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "search", "report"]

requested = if isempty(ARGS)
    ["all"]
else
    [lowercase(strip(a)) for a in ARGS]
end

for r in requested
    if r ∉ VALID_PARTS
        println("WARNING: Unknown part '$r'. Valid parts: $(join(VALID_PARTS, ", "))")
    end
end

run_search = "all" in requested || "search" in requested
run_report = "all" in requested || "report" in requested

println("\n" * "="^70)
println("CS Parameter Search")
println("="^70)
println("Parts requested: $(join(requested, ", "))")
println("  search = $run_search")
println("  report = $run_report")

if run_search
    do_search()
end

if run_report && !run_search
    # Only run standalone report if search wasn't just done (search already prints everything)
    do_report()
end

# Cleanup logging
teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)

println("\nDone! Results in: $RESULTS_DIR")
