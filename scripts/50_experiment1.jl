# 50_experiment1.jl
# Experiment 1: Large-scale comparison — MISTTDFPM vs reference algorithms
#
# Usage:
#   julia --project=. scripts/50_experiment1.jl              # run everything
#   julia --project=. scripts/50_experiment1.jl small         # benchmark small dims only
#   julia --project=. scripts/50_experiment1.jl small mid     # benchmark small + mid dims
#   julia --project=. scripts/50_experiment1.jl large         # benchmark large dims only
#   julia --project=. scripts/50_experiment1.jl benchmark     # benchmark all dims
#   julia --project=. scripts/50_experiment1.jl profiles plots # post-process only
#   julia --project=. scripts/50_experiment1.jl latex summary  # regenerate tables/summary
#
# Parts:
#   small     — benchmark dims [1k, 5k, 10k]
#   mid       — benchmark dims [20k, 30k, 50k]
#   large     — benchmark dims [80k, 100k, 120k]
#   benchmark — benchmark all dims (= small + mid + large)
#   profiles  — build Dolan-Moré profile matrices from CSV
#   plots     — generate performance profile PDFs
#   latex     — generate LaTeX tables from CSV
#   summary   — print aggregate stats from CSV
#
# Results merge into experiment1_raw.csv. Re-running a scale tier replaces
# its dimensions; other tiers are preserved.
#
# Run from jcode/:
#   julia --project=. scripts/50_experiment1.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles
using Colors

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("experiment1")

# =============================================================================
# Configuration
# =============================================================================

const DIMS_SMALL = [1_000, 5_000, 10_000]
const DIMS_MID = [20_000, 30_000, 50_000]
const DIMS_LARGE = [80_000, 100_000, 120_000]
const DIMS_ALL = vcat(DIMS_SMALL, DIMS_MID, DIMS_LARGE)

const MAXITER = 5000
const TIMEOUT = 120.0
const N_STARTING_POINTS = 10
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "experiment1")
const RAW_CSV = joinpath(RESULTS_DIR, "experiment1_raw.csv")

# Base solver configurations (6 solvers — used for all tiers)
const BASE_CONFIGS = [
    SolverConfig("MISTTDFPM", (;), MISTTDFPM),
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
]
const BASE_CONFIG_NAMES = [c.name for c in BASE_CONFIGS]

function configs_for_dims(dims)
    return copy(BASE_CONFIGS)
end

# Style: colors and line styles per algorithm (order matches BASE_CONFIGS)
const STYLE_COLORS = [
    RGB(0.0, 0.45, 0.70),   # MISTTDFPM           — blue
    RGB(0.0, 0.62, 0.45),   # IHZIPM              — green
    RGB(0.58, 0.40, 0.74),  # STTDFPM             — purple
    RGB(0.58, 0.40, 0.74),  # ISTTDFPM            — purple (dashed)
    RGB(0.80, 0.47, 0.65),  # STTDFPM-inexact     — pink
    RGB(0.80, 0.47, 0.65),  # ISTTDFPM-inexact    — pink (dashed)
]
const STYLE_LS = [:solid, :solid, :solid, :dash, :solid, :dash]
const STYLE_LW = [2.5, 1.8, 1.8, 1.5, 1.8, 1.5]

# Inexact-projection solvers (for FW profile): MISTTDFPM, IHZIPM, STTDFPM-inexact, ISTTDFPM-inexact
const INEXACT_IDX = [1, 2, 5, 6]

# =============================================================================
# Helper functions
# =============================================================================

function styled_profile(T, names, colors, ls, lw; title="")
    p = performance_profile(
        PlotsBackend(), T, names;
        title=title,
        xlabel="τ",
        ylabel="P(r_{p,s} ≤ τ)",
        logscale=true,
        legend=:bottomright,
        linestyles=ls,
    )
    for (i, s) in enumerate(p.series_list)
        s[:linecolor] = colors[i]
        s[:linewidth] = lw[i]
    end
    return p
end

"""
    generate_latex_table(df, dim; maxiter=5000)

Generate a LaTeX table for a single dimension showing iterations, F-evals,
FW projections, and CPU time for each (problem, solver) pair.
Non-converged entries are marked with †.
"""
function generate_latex_table(df, dim; maxiter=5000)
    df_dim = filter(r -> r.dimension == dim, df)
    problems = unique(df_dim.problem)
    configs = unique(df_dim.config)

    lines = String[]
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Numerical results for \$n = $(dim)\$.}")
    push!(lines, "\\label{tab:exp1_n$(dim)}")
    push!(lines, "\\footnotesize")

    ncols = 1 + length(configs)
    col_spec = "l" * repeat("r", length(configs))
    push!(lines, "\\begin{tabular}{$col_spec}")
    push!(lines, "\\toprule")

    header = "Problem"
    for c in configs
        header *= " & $c"
    end
    header *= " \\\\"
    push!(lines, header)

    push!(lines, "\\midrule")
    push!(lines, "\\multicolumn{$(ncols)}{l}{\\textit{Iterations (F-evaluations)}} \\\\")
    push!(lines, "\\midrule")

    for prob in problems
        row = replace(prob, "_" => "\\_")
        for c in configs
            r = filter(r -> r.problem == prob && r.config == c, df_dim)
            if nrow(r) == 1
                r1 = first(eachrow(r))
                if r1.error
                    row *= " & ERR"
                elseif !r1.converged
                    row *= " & NC"
                else
                    row *= @sprintf(" & %d (%d)", r1.iterations, r1.f_evals)
                end
            else
                row *= " & ---"
            end
        end
        row *= " \\\\"
        push!(lines, row)
    end

    push!(lines, "\\midrule")

    conv_row = "Conv. rate"
    for c in configs
        df_c = filter(r -> r.config == c && !r.error, df_dim)
        rate = nrow(df_c) > 0 ? mean(df_c.converged) : 0.0
        conv_row *= @sprintf(" & %.2f", rate)
    end
    conv_row *= " \\\\"
    push!(lines, conv_row)

    mean_row = "Mean iter."
    for c in configs
        df_c = filter(r -> r.config == c && r.converged && !r.error, df_dim)
        if nrow(df_c) > 0
            mean_row *= @sprintf(" & %.1f", mean(df_c.iterations))
        else
            mean_row *= " & ---"
        end
    end
    mean_row *= " \\\\"
    push!(lines, mean_row)

    push!(lines, "\\bottomrule")
    push!(lines, "\\end{tabular}")
    push!(lines, "\\end{table}")

    return join(lines, "\n")
end

function load_raw_csv()
    isfile(RAW_CSV) || error("$(RAW_CSV) not found — run benchmark first")
    return CSV.read(RAW_CSV, DataFrame)
end

function compute_profiles(df)
    # Use only BASE_CONFIGS for profiles (present in all tiers)
    return build_profile_matrices(df, BASE_CONFIGS; maxiter=MAXITER)
end

# =============================================================================
# Part: benchmark
# =============================================================================

function do_benchmark(dims)
    configs = configs_for_dims(dims)

    println("="^70)
    println("EXPERIMENT 1: LARGE-SCALE COMPARISON")
    println("="^70)
    println("\nBenchmarking dimensions: $dims")
    println()

    problems_by_dim = [(n, expand_starting_points(safe_all_problems(n); k=N_STARTING_POINTS)) for n in dims]
    print_config_summary(configs, problems_by_dim)

    total_runs = sum(length(configs) * length(probs) for (_, probs) in problems_by_dim)
    println("Total benchmark runs: $total_runs")
    println()

    # Feasibility check at largest dimension in this batch
    n_max = maximum(dims)
    println("--- Feasibility check at n=$n_max ---")
    probs_max = expand_starting_points(safe_all_problems(n_max); k=N_STARTING_POINTS)
    println("  Problems at n=$n_max: $(length(probs_max))")

    if length(probs_max) > 0
        test_prob = first(probs_max)
        println("  Quick test: $(get_name(test_prob)) with MISTTDFPM...")
        test_config = SolverConfig("feasibility_check", (;), MISTTDFPM)
        result = run_single(test_config, test_prob; maxiter=100)
        if result.error
            println("  ⚠  Error at n=$n_max: $(result.error_msg)")
            println("  Consider reducing max dimension.")
        else
            println("  ✓  n=$n_max feasible: $(result.iterations) iters, cpu=$(round(result.cpu_time, digits=3))s")
        end
    end
    println()

    # Run benchmark
    df_new = run_benchmark(configs, problems_by_dim; maxiter=MAXITER, timeout=TIMEOUT)
    print_benchmark_summary(df_new)

    # Merge with existing results (preserve other dimensions)
    mkpath(RESULTS_DIR)
    if isfile(RAW_CSV)
        old_df = CSV.read(RAW_CSV, DataFrame)
        kept = filter(r -> !(r.dimension in dims), old_df)
        merged = vcat(kept, df_new)
    else
        merged = df_new
    end
    sort!(merged, [:dimension, :problem, :config])
    CSV.write(RAW_CSV, merged)
    println("\nResults saved: $(RAW_CSV)")
    println("  $(nrow(merged)) rows, dims=$(sort(unique(merged.dimension)))")
end

# =============================================================================
# Part: profiles
# =============================================================================

function do_profiles()
    println("\n--- Building performance profile matrices ---")
    df = load_raw_csv()
    T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
        compute_profiles(df)
    save_results(T_df, RESULTS_DIR, "experiment1_matrix")
    println("  Saved: experiment1_matrix.csv")
end

# =============================================================================
# Part: plots
# =============================================================================

function do_plots()
    println("\n--- Generating performance profile plots ---")
    df = load_raw_csv()
    T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names =
        compute_profiles(df)
    mkpath(RESULTS_DIR)

    p_iters = styled_profile(T_iters, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
        title="Performance Profile (Iterations)")
    savefig(p_iters, joinpath(RESULTS_DIR, "exp1_iterations.pdf"))
    println("  Saved: exp1_iterations.pdf")

    p_feval = styled_profile(T_feval, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
        title="Performance Profile (F-evaluations)")
    savefig(p_feval, joinpath(RESULTS_DIR, "exp1_fevals.pdf"))
    println("  Saved: exp1_fevals.pdf")

    p_cpu = styled_profile(T_cpu, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
        title="Performance Profile (CPU Time)")
    savefig(p_cpu, joinpath(RESULTS_DIR, "exp1_cpu_time.pdf"))
    println("  Saved: exp1_cpu_time.pdf")

    T_fw_inexact = T_fw[:, INEXACT_IDX]
    fw_names = config_names[INEXACT_IDX]
    fw_colors = STYLE_COLORS[INEXACT_IDX]
    fw_ls = STYLE_LS[INEXACT_IDX]
    fw_lw = STYLE_LW[INEXACT_IDX]
    p_fw = styled_profile(T_fw_inexact, fw_names, fw_colors, fw_ls, fw_lw;
        title="Performance Profile (FW Projections — inexact only)")
    savefig(p_fw, joinpath(RESULTS_DIR, "exp1_fw_iterations.pdf"))
    println("  Saved: exp1_fw_iterations.pdf")
end

# =============================================================================
# Part: latex
# =============================================================================

function do_latex()
    println("\n--- Generating LaTeX tables ---")
    df = load_raw_csv()
    dims = sort(unique(df.dimension))

    latex_path = joinpath(RESULTS_DIR, "experiment1_tables.tex")
    open(latex_path, "w") do io
        println(io, "% Auto-generated LaTeX tables for Experiment 1")
        println(io, "% Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
        println(io, "% Dimensions: $dims")
        println(io)
        for n in dims
            println(io, generate_latex_table(df, n; maxiter=MAXITER))
            println(io)
        end
    end
    println("  Saved: experiment1_tables.tex (dims=$dims)")
end

# =============================================================================
# Part: summary
# =============================================================================

function do_summary()
    df = load_raw_csv()
    dims = sort(unique(df.dimension))

    println("\n" * "="^70)
    println("EXPERIMENT 1 SUMMARY")
    println("="^70)
    println("Dimensions in CSV: $dims")

    # Per-solver summary across all dimensions
    summary_df = combine(
        groupby(filter(:error => !, df), :config),
        :converged => mean => :conv_rate,
        :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
        :f_evals => (x -> mean(Float64.(x[x.>=0]))) => :mean_fevals,
        :cpu_time => (x -> mean(Float64.(x[x.>=0]))) => :mean_cpu,
    )
    sort!(summary_df, :mean_iters)

    println("\nOverall performance (all dimensions):")
    println("  ", rpad("Solver", 22), rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFev", 10), "MeanCPU(s)")
    println("  ", "-"^62)
    for row in eachrow(summary_df)
        println("  ",
            rpad(row.config, 22),
            rpad(@sprintf("%.2f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 10),
            rpad(@sprintf("%.1f", row.mean_fevals), 10),
            @sprintf("%.4f", row.mean_cpu))
    end

    # Per-dimension convergence rates
    all_configs = sort(unique(df.config))
    println("\nConvergence rates by dimension:")
    print("  ", rpad("Solver", 26))
    for n in dims
        print(rpad("n=$n", 12))
    end
    println()
    print("  ", "-"^(26 + 12 * length(dims)))
    println()
    for c in all_configs
        print("  ", rpad(c, 26))
        for n in dims
            df_cn = filter(r -> r.config == c && r.dimension == n && !r.error, df)
            rate = nrow(df_cn) > 0 ? mean(df_cn.converged) : NaN
            print(rpad(isnan(rate) ? "—" : @sprintf("%.2f", rate), 12))
        end
        println()
    end

    println("\nAll results in: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "small", "mid", "large", "benchmark", "profiles", "plots", "latex", "summary"]
parts = isempty(ARGS) ? ["all"] : lowercase.(ARGS)

unknown = setdiff(parts, VALID_PARTS)
if !isempty(unknown)
    println("Unknown parts: $(join(unknown, ", "))")
    println("Valid: $(join(VALID_PARTS, ", "))")
    teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
    error("Unknown parts: $(join(unknown, ", "))")
end

run_all = "all" in parts

# Determine benchmark dimensions
bench_dims = Int[]
(run_all || "small" in parts) && append!(bench_dims, DIMS_SMALL)
(run_all || "mid" in parts) && append!(bench_dims, DIMS_MID)
(run_all || "large" in parts) && append!(bench_dims, DIMS_LARGE)
("benchmark" in parts) && (bench_dims = copy(DIMS_ALL))
bench_dims = sort(unique(bench_dims))

if !isempty(bench_dims)
    do_benchmark(bench_dims)
end

(run_all || "profiles" in parts) && do_profiles()
(run_all || "plots" in parts) && do_plots()
(run_all || "latex" in parts) && do_latex()
(run_all || "summary" in parts) && do_summary()

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
