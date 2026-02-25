# sensitivity_analysis.jl
# Comprehensive parameter sensitivity analysis for MISTTDFPM
#
# Usage:
#   julia --project=. scripts/10_sensitivity_analysis.jl              # run everything
#   julia --project=. scripts/10_sensitivity_analysis.jl oat          # OAT sweeps only (Part 1+2)
#   julia --project=. scripts/10_sensitivity_analysis.jl joint        # Joint γ-θ̄ grid only (Part 3)
#   julia --project=. scripts/10_sensitivity_analysis.jl benchmark    # all benchmarks (oat + joint)
#   julia --project=. scripts/10_sensitivity_analysis.jl plots        # generate plots from CSV
#   julia --project=. scripts/10_sensitivity_analysis.jl summary      # print summaries from CSV
#
# Parts:
#   oat       — Part 1 (OAT sweeps) + Part 2 (θ_k sweep), saves sensitivity_raw.csv
#   joint     — Part 3 (joint γ-θ̄ grid + θ_k tolerance sweep), saves gamma_theta CSVs
#   benchmark — run all benchmarks (= oat + joint)
#   plots     — generate all plots from saved CSVs
#   summary   — print all summaries from saved CSVs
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

# Feasibility bound: max θ̄ for a given γ
max_theta_bar(γ) = 1/γ - 0.5

# OAT parameter sweeps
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
    ("gamma_proj",:γ_proj, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],      (;)),
    ("psi1",      :ψ₁,    [0.1, 0.5, 1.0, 2.0, 5.0],            (;)),
    ("psi2",      :ψ₂,    [0.1, 0.5, 1.0, 2.0, 5.0],            (;)),
    # --- Direction choice (categorical) ---
    ("p_choice",  :p_choice, [:F_w, :F_w_prev, :d_prev, :y],     (;)),
    # --- Line search type (categorical; η=1.0 for fair comparison) ---
    ("ls_type",   :ls_type,  [:constant, :residual, :normalized, :blend, :capped, :clipped, :adaptive],  (; η=1.0)),
    # --- Clipped-mode line search parameters (conditional on ls_type=:clipped) ---
    ("eta1_ls",   :η₁_ls, [0.0001, 0.001, 0.01, 0.1],           (; ls_type=:clipped, η=1.0)),
    ("eta2_ls",   :η₂_ls, [0.1, 0.3, 0.6, 0.9],                 (; ls_type=:clipped, η=1.0)),
    # --- Blend-mode blending parameter (conditional on ls_type=:blend) ---
    ("tau_blend", :τ_blend, [0.1, 0.3, 0.5, 0.7, 0.9],           (; ls_type=:blend, η=1.0)),
    # --- EMA smoothing of γ_k ---
    ("beta_smooth_clipped", :β_smooth, [0.3, 0.5, 0.7, 0.8, 0.9, 1.0],  (; ls_type=:clipped, η=1.0)),
    ("beta_smooth_capped",  :β_smooth, [0.3, 0.5, 0.7, 0.8, 0.9, 1.0],  (; ls_type=:capped, η=1.0)),
    # --- Direction type (categorical) ---
    ("dir_type",  :dir_type, [:AF, :STT, :hybrid_spectral, :hybrid_threeterm, :AF_reg],  (;)),
    # --- r-regularization (conditional on direction types that use it) ---
    ("r_stt",     :r,  [0.01, 0.05, 0.1, 0.2, 0.5],  (; dir_type=:STT, α_min=0.01)),
    ("r_AF_reg",  :r,  [0.01, 0.05, 0.1, 0.2, 0.5],  (; dir_type=:AF_reg)),
]

# Joint γ-θ̄ grid
const GAMMA_VALUES = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8]
const THETA_FRACTIONS = [0.2, 0.5, 0.8, 0.95]
const THETA_SAFETY = 0.9
const THETA_K_SWEEP_GAMMAS = [1.0, 1.3, 1.5]

# CSV paths
const OAT_RAW_CSV = joinpath(RESULTS_DIR, "sensitivity_raw.csv")
const OAT_SUMMARY_CSV = joinpath(RESULTS_DIR, "sensitivity_summary.csv")
const OAT_IMPORTANCE_CSV = joinpath(RESULTS_DIR, "sensitivity_importance.csv")
const JOINT_RAW_CSV = joinpath(RESULTS_DIR, "gamma_theta_joint_raw.csv")
const JOINT_SUMMARY_CSV = joinpath(RESULTS_DIR, "gamma_theta_joint_summary.csv")
const SWEEP_RAW_CSV = joinpath(RESULTS_DIR, "gamma_theta_k_sweep_raw.csv")
const SWEEP_SUMMARY_CSV = joinpath(RESULTS_DIR, "gamma_theta_k_sweep_summary.csv")

# =============================================================================
# Part: oat — OAT parameter sweeps + θ_k sweep
# =============================================================================

function do_oat()
    println("="^70)
    println("PART 1+2: OAT PARAMETER SWEEPS")
    println("="^70)

    problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]
    println("\nProblems per dimension:")
    for (n, probs) in problems_by_dim
        println("  n=$n: $(length(probs)) problems — $(join(get_name.(probs), ", "))")
    end
    println()

    all_results = DataFrame()

    # Part 1: OAT sweeps
    for (label, kwsym, values, base_kw) in PARAM_SWEEPS
        println("\n--- Sweeping $label ($kwsym) over $(length(values)) values ---")

        configs = [SolverConfig("$(label)=$(v)", merge(base_kw, NamedTuple{(kwsym,)}((v,))))
                   for v in values]

        df = run_benchmark(configs, problems_by_dim; maxiter=MAXITER)
        df.parameter .= label
        df.param_value .= [split(r, "="; limit=2)[2] for r in df.config]

        append!(all_results, df)
    end

    # Part 2: θ_k projection tolerance sweep
    println("\n--- Sweeping theta_k (projection tolerance) ---")

    theta_k_values = [0.01, 0.05, 0.1, 0.143, 0.2, 0.3, 0.4]
    theta_k_configs = SolverConfig[]
    for θ_k in theta_k_values
        θ̄_val = min(0.49, θ_k / 0.9)
        let tv = θ_k, tb = θ̄_val
            push!(theta_k_configs, SolverConfig(
                "theta_k=$tv",
                (; γ_proj=1.0, θ̄=tb, θ=k -> tv)
            ))
        end
    end

    df_tk = run_benchmark(theta_k_configs, problems_by_dim; maxiter=MAXITER)
    df_tk.parameter .= "theta_k"
    df_tk.param_value .= [split(r, "="; limit=2)[2] for r in df_tk.config]
    append!(all_results, df_tk)

    mkpath(RESULTS_DIR)
    save_results(all_results, RESULTS_DIR, "sensitivity_raw")
end

# =============================================================================
# Part: joint — Joint γ-θ̄ grid
# =============================================================================

function do_joint()
    println("\n" * "="^70)
    println("PART 3: JOINT γ-θ̄ SENSITIVITY")
    println("="^70)
    println("\nConvergence constraint: γ < 2/(2θ̄ + 1)")
    println()

    problems_by_dim = [(n, safe_all_problems(n)) for n in DIMENSIONS]

    println("Feasibility bounds:")
    println("  ", rpad("γ", 8), rpad("max θ̄", 12), "θ̄ values tested")
    println("  ", "-"^60)

    joint_configs = SolverConfig[]

    for γ in GAMMA_VALUES
        θ̄_max = max_theta_bar(γ)
        if θ̄_max <= 0.005
            println("  ", rpad(γ, 8), rpad(@sprintf("%.4f", θ̄_max), 12), "(skipped)")
            continue
        end

        θ̄_vals = Float64[]
        for frac in THETA_FRACTIONS
            θ̄_candidate = frac * θ̄_max
            if θ̄_candidate >= 0.005
                push!(θ̄_vals, round(θ̄_candidate; digits=4))
            end
        end

        println("  ", rpad(γ, 8), rpad(@sprintf("%.4f", θ̄_max), 12),
                join([@sprintf("%.4f", v) for v in θ̄_vals], ", "))

        for θ̄ in θ̄_vals
            θ_fixed_val = THETA_SAFETY * θ̄

            let θ̄_cap = θ̄, θ_val = θ_fixed_val
                push!(joint_configs, SolverConfig(
                    "γ=$(γ)_θ̄=$(θ̄)_fixed",
                    (; γ_proj=γ, θ̄=θ̄_cap, θ=k -> θ_val)
                ))
            end

            let θ̄_cap = θ̄, θ_init = θ_fixed_val
                push!(joint_configs, SolverConfig(
                    "γ=$(γ)_θ̄=$(θ̄)_decay",
                    (; γ_proj=γ, θ̄=θ̄_cap, θ=k -> θ_init / (k + 1))
                ))
            end
        end
    end

    println("\nTotal joint configs: $(length(joint_configs))")

    # θ_k tolerance sweep at representative γ values
    theta_k_sweep_configs = SolverConfig[]
    for γ in THETA_K_SWEEP_GAMMAS
        θ̄_max = max_theta_bar(γ)
        θ_k_vals = filter(v -> v < θ̄_max * THETA_SAFETY,
            [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])

        println("  γ=$γ θ_k sweep: $(round.(θ_k_vals; digits=4))")

        for θ_k in θ_k_vals
            θ̄_val = min(θ̄_max * 0.99, θ_k / THETA_SAFETY)
            let γ_val = γ, θ̄_cap = θ̄_val, θ_val = θ_k
                push!(theta_k_sweep_configs, SolverConfig(
                    "γ=$(γ)_θk=$(round(θ_k; digits=4))",
                    (; γ_proj=γ_val, θ̄=θ̄_cap, θ=k -> θ_val)
                ))
            end
        end
    end

    println("Total θ_k sweep configs: $(length(theta_k_sweep_configs))")

    # Run joint grid
    println("\nRunning joint γ-θ̄ grid...")
    df_joint = run_benchmark(joint_configs, problems_by_dim; maxiter=MAXITER)

    df_joint.gamma = [parse(Float64, match(r"γ=([0-9.]+)", r).captures[1]) for r in df_joint.config]
    df_joint.theta_bar = [parse(Float64, match(r"θ̄=([0-9.]+)", r).captures[1]) for r in df_joint.config]
    df_joint.schedule = [occursin("_fixed", r) ? "fixed" : "decay" for r in df_joint.config]

    # Run θ_k sweep
    println("\nRunning θ_k tolerance sweep...")
    df_theta_k_sweep = run_benchmark(theta_k_sweep_configs, problems_by_dim; maxiter=MAXITER)

    df_theta_k_sweep.gamma = [parse(Float64, match(r"γ=([0-9.]+)", r).captures[1]) for r in df_theta_k_sweep.config]
    df_theta_k_sweep.theta_k_val = [parse(Float64, match(r"θk=([0-9.]+)", r).captures[1]) for r in df_theta_k_sweep.config]

    mkpath(RESULTS_DIR)
    save_results(df_joint, RESULTS_DIR, "gamma_theta_joint_raw")
    save_results(df_theta_k_sweep, RESULTS_DIR, "gamma_theta_k_sweep_raw")
end

# =============================================================================
# Part: summary — Print all summaries from CSV
# =============================================================================

function do_summary()
    # --- OAT summary ---
    if isfile(OAT_RAW_CSV)
        all_results = CSV.read(OAT_RAW_CSV, DataFrame)

        println("\n" * "="^70)
        println("SUMMARY: OAT SWEEPS")
        println("="^70)

        df_ok = filter(r -> !r.error, all_results)

        sensitivity_summary = combine(
            groupby(df_ok, [:parameter, :param_value]),
            :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
            :converged => mean => :conv_rate,
            :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw_iters,
        )

        save_results(sensitivity_summary, RESULTS_DIR, "sensitivity_summary")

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

        # Parameter importance ranking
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
    else
        println("\nOAT results not found (run oat first)")
    end

    # --- Joint γ-θ̄ summary ---
    if isfile(JOINT_RAW_CSV)
        df_joint = CSV.read(JOINT_RAW_CSV, DataFrame)

        println("\n" * "="^70)
        println("SUMMARY: JOINT γ-θ̄ GRID")
        println("="^70)

        df_j_ok = filter(r -> !r.error, df_joint)

        joint_summary = combine(
            groupby(df_j_ok, [:gamma, :theta_bar, :schedule]),
            :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
            :converged => mean => :conv_rate,
            :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw,
            :cpu_time => mean => :mean_cpu,
            :f_evals => (x -> mean(x[x.>=0])) => :mean_fev,
        )
        sort!(joint_summary, [:gamma, :theta_bar, :schedule])

        save_results(joint_summary, RESULTS_DIR, "gamma_theta_joint_summary")

        for sched in ["fixed", "decay"]
            df_s = filter(:schedule => ==(sched), joint_summary)
            println("\n  Schedule: $sched θ_k")
            println("  ", rpad("γ", 6), rpad("θ̄", 8), rpad("MeanIter", 10),
                    rpad("ConvRate", 10), rpad("MeanFW", 10), rpad("MeanCPU", 10), "MeanFev")
            println("  ", "-"^64)
            for row in eachrow(df_s)
                println("  ",
                    rpad(row.gamma, 6),
                    rpad(@sprintf("%.4f", row.theta_bar), 8),
                    rpad(@sprintf("%.1f", row.mean_iters), 10),
                    rpad(@sprintf("%.3f", row.conv_rate), 10),
                    rpad(@sprintf("%.1f", row.mean_fw), 10),
                    rpad(@sprintf("%.3f", row.mean_cpu), 10),
                    @sprintf("%.1f", row.mean_fev))
            end
        end

        # Optimal configurations
        println("\n" * "="^70)
        println("OPTIMAL (γ, θ̄) CONFIGURATIONS")
        println("="^70)

        if nrow(joint_summary) > 0
            ranked = sort(joint_summary, [:conv_rate, :mean_iters], rev=[true, false])
            println("\n  Top 10 by convergence rate (then iterations):")
            println("  ", rpad("γ", 6), rpad("θ̄", 8), rpad("Sched", 8),
                    rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFW", 10), "MeanCPU")
            println("  ", "-"^62)
            for row in eachrow(first(ranked, 10))
                println("  ",
                    rpad(row.gamma, 6),
                    rpad(@sprintf("%.4f", row.theta_bar), 8),
                    rpad(row.schedule, 8),
                    rpad(@sprintf("%.3f", row.conv_rate), 10),
                    rpad(@sprintf("%.1f", row.mean_iters), 10),
                    rpad(@sprintf("%.1f", row.mean_fw), 10),
                    @sprintf("%.3f", row.mean_cpu))
            end

            good = filter(:conv_rate => >=(0.5), ranked)
            if nrow(good) > 0
                cpu_ranked = sort(good, :mean_cpu)
                println("\n  Top 5 by CPU time (among conv_rate >= 0.5):")
                println("  ", rpad("γ", 6), rpad("θ̄", 8), rpad("Sched", 8),
                        rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFW", 10), "MeanCPU")
                println("  ", "-"^62)
                for row in eachrow(first(cpu_ranked, 5))
                    println("  ",
                        rpad(row.gamma, 6),
                        rpad(@sprintf("%.4f", row.theta_bar), 8),
                        rpad(row.schedule, 8),
                        rpad(@sprintf("%.3f", row.conv_rate), 10),
                        rpad(@sprintf("%.1f", row.mean_iters), 10),
                        rpad(@sprintf("%.1f", row.mean_fw), 10),
                        @sprintf("%.3f", row.mean_cpu))
                end
            end
        end
    else
        println("\nJoint γ-θ̄ results not found (run joint first)")
    end

    # --- θ_k sweep summary ---
    if isfile(SWEEP_RAW_CSV)
        df_theta_k_sweep = CSV.read(SWEEP_RAW_CSV, DataFrame)

        println("\n" * "="^70)
        println("SUMMARY: θ_k TOLERANCE SWEEP")
        println("="^70)

        df_t_ok = filter(r -> !r.error, df_theta_k_sweep)

        theta_k_sweep_summary = combine(
            groupby(df_t_ok, [:gamma, :theta_k_val]),
            :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
            :converged => mean => :conv_rate,
            :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw,
            :cpu_time => mean => :mean_cpu,
        )
        sort!(theta_k_sweep_summary, [:gamma, :theta_k_val])

        save_results(theta_k_sweep_summary, RESULTS_DIR, "gamma_theta_k_sweep_summary")

        for γ in THETA_K_SWEEP_GAMMAS
            df_g = filter(:gamma => ==(γ), theta_k_sweep_summary)
            println("\n  γ = $γ (max θ̄ = $(round(max_theta_bar(γ); digits=4)))")
            println("  ", rpad("θ_k", 10), rpad("MeanIter", 10), rpad("ConvRate", 10),
                    rpad("MeanFW", 10), "MeanCPU")
            println("  ", "-"^50)
            for row in eachrow(df_g)
                println("  ",
                    rpad(@sprintf("%.4f", row.theta_k_val), 10),
                    rpad(@sprintf("%.1f", row.mean_iters), 10),
                    rpad(@sprintf("%.3f", row.conv_rate), 10),
                    rpad(@sprintf("%.1f", row.mean_fw), 10),
                    @sprintf("%.3f", row.mean_cpu))
            end
        end
    else
        println("\nθ_k sweep results not found (run joint first)")
    end
end

# =============================================================================
# Part: plots — Generate all plots from CSV
# =============================================================================

function do_plots()
    println("\n--- Generating plots ---")
    mkpath(RESULTS_DIR)

    # --- OAT plots ---
    if isfile(OAT_SUMMARY_CSV)
        sensitivity_summary = CSV.read(OAT_SUMMARY_CSV, DataFrame)

        for label in unique(sensitivity_summary.parameter)
            df_p = filter(:parameter => ==(label), sensitivity_summary)
            sort!(df_p, :param_value)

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

        if isfile(OAT_IMPORTANCE_CSV)
            importance = CSV.read(OAT_IMPORTANCE_CSV, DataFrame)
            p_imp = bar(
                importance.parameter, importance.iter_range;
                xlabel="Parameter", ylabel="Iteration Count Range",
                title="Parameter Importance",
                legend=false, xrotation=45,
            )
            savefig(p_imp, joinpath(RESULTS_DIR, "sensitivity_importance.pdf"))
        end

        println("  OAT plots saved")
    else
        println("  OAT summary CSV not found — run summary first")
    end

    # --- Joint γ-θ̄ plots ---
    if isfile(JOINT_SUMMARY_CSV)
        joint_summary = CSV.read(JOINT_SUMMARY_CSV, DataFrame)

        # Heatmaps (γ vs θ̄) per schedule
        for sched in ["fixed", "decay"]
            df_s = filter(:schedule => ==(sched), joint_summary)
            nrow(df_s) == 0 && continue

            θ̄_line = range(0, 0.5; length=100)
            γ_line = [2 / (2θ + 1) for θ in θ̄_line]

            for (metric, col, title_suffix, clims_arg) in [
                ("iters", :mean_iters, "Mean Iterations", (0, maximum(df_s.mean_iters))),
                ("conv",  :conv_rate,  "Convergence Rate", (0, 1)),
                ("cpu",   :mean_cpu,   "Mean CPU Time (s)", nothing),
            ]
                p = plot(; xlabel="θ̄", ylabel="γ", title="$title_suffix ($sched θ_k)")

                kw = clims_arg === nothing ? () : (; clims=clims_arg)
                for row in eachrow(df_s)
                    scatter!(p, [row.theta_bar], [row.gamma];
                        marker_z=[row[col]], markersize=12, markershape=:circle,
                        color=:viridis, label=false, kw...)
                end

                plot!(p, θ̄_line, γ_line; label="γ = 2/(2θ̄+1)", color=:red, linewidth=2, linestyle=:dash)
                savefig(p, joinpath(RESULTS_DIR, "heatmap_$(metric)_$(sched).pdf"))
            end
        end

        # γ sweep at different θ̄ fractions
        df_fixed = filter(:schedule => ==("fixed"), joint_summary)
        if nrow(df_fixed) > 0
            p = plot(; xlabel="γ", ylabel="Mean Iterations",
                     title="Effect of γ at different θ̄ levels (fixed θ_k)",
                     legend=:topleft)

            for frac in THETA_FRACTIONS
                df_frac = DataFrame()
                for γ in GAMMA_VALUES
                    θ̄_target = round(frac * max_theta_bar(γ); digits=4)
                    rows = filter(r -> r.gamma == γ && abs(r.theta_bar - θ̄_target) < 0.001, df_fixed)
                    append!(df_frac, rows)
                end
                if nrow(df_frac) > 0
                    sort!(df_frac, :gamma)
                    plot!(p, df_frac.gamma, df_frac.mean_iters;
                        marker=:circle, linewidth=2, label="θ̄/θ̄_max ≈ $frac")
                end
            end

            savefig(p, joinpath(RESULTS_DIR, "gamma_sweep_by_theta_fraction.pdf"))
        end

        # Fixed vs decay comparison
        if nrow(joint_summary) > 0
            p = plot(; xlabel="Config index", ylabel="Mean Iterations",
                     title="Fixed vs Decay θ_k Schedule",
                     legend=:topleft)

            for sched in ["fixed", "decay"]
                df_s = filter(:schedule => ==(sched), joint_summary)
                sort!(df_s, [:gamma, :theta_bar])
                plot!(p, 1:nrow(df_s), df_s.mean_iters;
                    marker=:circle, linewidth=2, label=sched)
            end
            savefig(p, joinpath(RESULTS_DIR, "fixed_vs_decay_comparison.pdf"))
        end

        println("  Joint γ-θ̄ plots saved")
    else
        println("  Joint summary CSV not found — run summary first")
    end

    # --- θ_k sweep plots ---
    if isfile(SWEEP_SUMMARY_CSV)
        theta_k_sweep_summary = CSV.read(SWEEP_SUMMARY_CSV, DataFrame)

        for γ in THETA_K_SWEEP_GAMMAS
            df_g = filter(:gamma => ==(γ), theta_k_sweep_summary)
            nrow(df_g) == 0 && continue
            sort!(df_g, :theta_k_val)

            p = plot(df_g.theta_k_val, df_g.mean_iters;
                xlabel="θ_k (constant tolerance)", ylabel="Mean Iterations",
                title="Projection Tolerance Sweep (γ=$γ)",
                marker=:circle, linewidth=2, label="Iterations",
                legend=:topleft)

            p_fw = twinx(p)
            plot!(p_fw, df_g.theta_k_val, df_g.mean_fw;
                ylabel="Mean FW Iterations", marker=:square, linewidth=2,
                label="FW iters", color=:red, linestyle=:dash, legend=:topright)

            savefig(p, joinpath(RESULTS_DIR, "theta_k_sweep_gamma_$(γ).pdf"))
        end

        println("  θ_k sweep plots saved")
    else
        println("  θ_k sweep summary CSV not found — run summary first")
    end

    println("All plots saved to: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "oat", "joint", "benchmark", "plots", "summary"]
parts = isempty(ARGS) ? ["all"] : lowercase.(ARGS)

unknown = setdiff(parts, VALID_PARTS)
if !isempty(unknown)
    println("Unknown parts: $(join(unknown, ", "))")
    println("Valid: $(join(VALID_PARTS, ", "))")
    teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
    error("Unknown parts: $(join(unknown, ", "))")
end

run_all = "all" in parts
run_bench = "benchmark" in parts

(run_all || run_bench || "oat" in parts)   && do_oat()
(run_all || run_bench || "joint" in parts) && do_joint()
(run_all || "summary" in parts)            && do_summary()
(run_all || "plots" in parts)              && do_plots()

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
