# 55_experiment2_general.jl
# Experiment 2: General constraint comparison — problems WITHOUT closed-form projection
#
# Motivation:
#   Experiment 1 uses constraints (balls, boxes, simplices) with O(n) exact projections,
#   which favors STTDFPM/ISTTDFPM. This experiment uses BallBoxSet (Ball2 ∩ Box) and
#   BoxLinearSet (Box + halfspaces) where exact projection requires a QP solver.
#   MISTTDFPM/IHZIPM use Frank-Wolfe inexact projection (only needs σ), while
#   STTDFPM/ISTTDFPM must fall back to FW with γ≈0 (very expensive).
#
# Usage:
#   julia --project=. scripts/55_experiment2_general.jl              # run everything
#   julia --project=. scripts/55_experiment2_general.jl small        # benchmark dims [100, 500]
#   julia --project=. scripts/55_experiment2_general.jl large        # benchmark dims [1000, 5000]
#   julia --project=. scripts/55_experiment2_general.jl benchmark    # benchmark all dims
#   julia --project=. scripts/55_experiment2_general.jl profiles plots # post-process only
#   julia --project=. scripts/55_experiment2_general.jl latex summary  # regenerate tables/summary
#
# Parts:
#   small     — benchmark dims [100, 500]
#   large     — benchmark dims [1000, 5000]
#   benchmark — benchmark all dims (= small + large)
#   profiles  — build Dolan-Moré profile matrices from CSV
#   plots     — generate performance profile PDFs
#   latex     — generate LaTeX tables from CSV
#   summary   — print aggregate stats from CSV
#
# Results merge into experiment2_raw.csv. Re-running a scale tier replaces
# its dimensions; other tiers are preserved.
#
# Run from jcode/:
#   julia --project=. scripts/55_experiment2_general.jl

include("../src/includes.jl")
using Plots
using BenchmarkProfiles
using Colors

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("experiment2_general")

# =============================================================================
# Configuration
# =============================================================================

const DIMS_SMALL = [100, 500]
const DIMS_LARGE = [1_000, 5_000]
const DIMS_ALL   = vcat(DIMS_SMALL, DIMS_LARGE)

const MAXITER = 5000
const TIMEOUT = 120.0   # seconds per solve — prevents exact-projection fallback from hanging
const M_HALFSPACES = 20
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "experiment2")
const RAW_CSV = joinpath(RESULTS_DIR, "experiment2_raw.csv")

# Solver configurations (6 solvers)
const CONFIGS = [
    SolverConfig("MISTTDFPM", (;), MISTTDFPM),
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
]
const CONFIG_NAMES = [c.name for c in CONFIGS]

# Style: colors and line styles per algorithm (order matches CONFIGS)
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

# Inexact-projection solvers (for FW profile)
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

function generate_latex_table(df, dim; maxiter=5000)
    df_dim = filter(r -> r.dimension == dim, df)
    problems = unique(df_dim.problem)
    configs = unique(df_dim.config)

    lines = String[]
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Numerical results for general constraint problems, \$n = $(dim)\$.}")
    push!(lines, "\\label{tab:exp2_n$(dim)}")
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
    push!(lines, "\\multicolumn{$(ncols)}{l}{\\textit{Iterations (F-evaluations) [CPU time in s]}} \\\\")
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
                    row *= @sprintf(" & NC [%.1f]", r1.cpu_time)
                else
                    row *= @sprintf(" & %d (%d) [%.2f]", r1.iterations, r1.f_evals, r1.cpu_time)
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

    cpu_row = "Mean CPU (s)"
    for c in configs
        df_c = filter(r -> r.config == c && r.converged && !r.error, df_dim)
        if nrow(df_c) > 0
            cpu_row *= @sprintf(" & %.3f", mean(df_c.cpu_time))
        else
            cpu_row *= " & ---"
        end
    end
    cpu_row *= " \\\\"
    push!(lines, cpu_row)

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
    return build_profile_matrices(df, CONFIGS; maxiter=MAXITER)
end

# =============================================================================
# Part: benchmark
# =============================================================================

function do_benchmark(dims)
    println("="^70)
    println("EXPERIMENT 2: GENERAL CONSTRAINT COMPARISON")
    println("="^70)
    println("\nBenchmarking dimensions: $dims")
    println("Constraint types: BallBoxSet (Ball2 ∩ Box), BoxLinearSet (Box + $(M_HALFSPACES) halfspaces)")
    println("Timeout per solve: $(TIMEOUT)s")
    println()

    problems_by_dim = [(n, general_constraint_problems(n; m_halfspaces=M_HALFSPACES)) for n in dims]
    print_config_summary(CONFIGS, problems_by_dim)

    total_runs = sum(length(CONFIGS) * length(probs) for (_, probs) in problems_by_dim)
    println("Total benchmark runs: $total_runs")
    println()

    # Feasibility check at smallest dimension (quick σ test)
    n_min = minimum(dims)
    println("--- Feasibility check at n=$n_min ---")
    probs_min = general_constraint_problems(n_min; m_halfspaces=M_HALFSPACES)
    println("  Problems at n=$n_min: $(length(probs_min))")

    for (i, prob) in enumerate(probs_min)
        pname = get_name(prob)
        C = get_C(prob)
        ctype = typeof(C).name.name
        print("  [$i] $pname ($ctype): ")

        x0 = get_x0(prob)
        if !(x0 ∈ C)
            println("SKIP — x0 not in C")
            continue
        end

        test_config = SolverConfig("feasibility_check", (;), MISTTDFPM)
        result = run_single(test_config, prob; maxiter=50, timeout=30.0)
        if result.error
            println("ERR — $(result.error_msg)")
        else
            println("$(result.iterations) iters, ‖F‖=$(round(result.final_residual, sigdigits=3)), cpu=$(round(result.cpu_time, digits=3))s")
        end
    end
    println()

    # Run benchmark
    println("Running benchmark with timeout=$(TIMEOUT)s per solve...")
    df_new = run_benchmark(CONFIGS, problems_by_dim; maxiter=MAXITER, timeout=TIMEOUT)
    print_benchmark_summary(df_new)

    # Timeout/error analysis
    println("\n--- Timeout / Error Analysis ---")
    for c in CONFIG_NAMES
        df_c = filter(r -> r.config == c, df_new)
        n_total = nrow(df_c)
        n_conv = sum(df_c.converged .& .!df_c.error)
        n_nc = sum(.!df_c.converged .& .!df_c.error)
        n_err = sum(df_c.error)
        n_timeout = sum((.!df_c.converged .& .!df_c.error .& (df_c.cpu_time .> TIMEOUT * 0.9)))
        println("  $(rpad(c, 22)) conv=$n_conv  NC=$n_nc  err=$n_err  likely_timeout=$n_timeout  / $n_total")
    end

    # Merge with existing results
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
    save_results(T_df, RESULTS_DIR, "experiment2_matrix")
    println("  Saved: experiment2_matrix.csv")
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
        title="Performance Profile — Iterations (General Constraints)")
    savefig(p_iters, joinpath(RESULTS_DIR, "exp2_iterations.pdf"))
    println("  Saved: exp2_iterations.pdf")

    p_feval = styled_profile(T_feval, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
        title="Performance Profile — F-evaluations (General Constraints)")
    savefig(p_feval, joinpath(RESULTS_DIR, "exp2_fevals.pdf"))
    println("  Saved: exp2_fevals.pdf")

    p_cpu = styled_profile(T_cpu, config_names, STYLE_COLORS, STYLE_LS, STYLE_LW;
        title="Performance Profile — CPU Time (General Constraints)")
    savefig(p_cpu, joinpath(RESULTS_DIR, "exp2_cpu_time.pdf"))
    println("  Saved: exp2_cpu_time.pdf")

    T_fw_inexact = T_fw[:, INEXACT_IDX]
    fw_names = config_names[INEXACT_IDX]
    fw_colors = STYLE_COLORS[INEXACT_IDX]
    fw_ls = STYLE_LS[INEXACT_IDX]
    fw_lw = STYLE_LW[INEXACT_IDX]
    p_fw = styled_profile(T_fw_inexact, fw_names, fw_colors, fw_ls, fw_lw;
        title="Performance Profile — FW Projections (General Constraints)")
    savefig(p_fw, joinpath(RESULTS_DIR, "exp2_fw_iterations.pdf"))
    println("  Saved: exp2_fw_iterations.pdf")
end

# =============================================================================
# Part: latex
# =============================================================================

function do_latex()
    println("\n--- Generating LaTeX tables ---")
    df = load_raw_csv()
    dims = sort(unique(df.dimension))

    latex_path = joinpath(RESULTS_DIR, "experiment2_tables.tex")
    open(latex_path, "w") do io
        println(io, "% Auto-generated LaTeX tables for Experiment 2 (General Constraints)")
        println(io, "% Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
        println(io, "% Constraint types: BallBoxSet (Ball2 ∩ Box), BoxLinearSet (Box + $(M_HALFSPACES) halfspaces)")
        println(io, "% Timeout: $(TIMEOUT)s per solve")
        println(io, "% Dimensions: $dims")
        println(io)
        for n in dims
            println(io, generate_latex_table(df, n; maxiter=MAXITER))
            println(io)
        end
    end
    println("  Saved: experiment2_tables.tex (dims=$dims)")
end

# =============================================================================
# Part: summary
# =============================================================================

function do_summary()
    df = load_raw_csv()
    dims = sort(unique(df.dimension))

    println("\n" * "="^70)
    println("EXPERIMENT 2 SUMMARY")
    println("="^70)
    println("Dimensions in CSV: $dims")

    # Per-solver summary
    summary_df = combine(
        groupby(filter(:error => !, df), :config),
        :converged => mean => :conv_rate,
        :iterations => (x -> mean(Float64.(x[x.>=0]))) => :mean_iters,
        :f_evals => (x -> mean(Float64.(x[x.>=0]))) => :mean_fevals,
        :fw_iters => (x -> mean(Float64.(x[x.>=0]))) => :mean_fw,
        :cpu_time => (x -> mean(Float64.(x[x.>=0]))) => :mean_cpu,
    )
    sort!(summary_df, :mean_iters)

    println("\nOverall performance (all dimensions):")
    println("  ", rpad("Solver", 22), rpad("ConvRate", 10), rpad("MeanIter", 10), rpad("MeanFev", 10), rpad("MeanFW", 10), "MeanCPU(s)")
    println("  ", "-"^72)
    for row in eachrow(summary_df)
        println("  ",
            rpad(row.config, 22),
            rpad(@sprintf("%.2f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 10),
            rpad(@sprintf("%.1f", row.mean_fevals), 10),
            rpad(@sprintf("%.1f", row.mean_fw), 10),
            @sprintf("%.4f", row.mean_cpu))
    end

    # Per-dimension convergence rates
    println("\nConvergence rates by dimension:")
    print("  ", rpad("Solver", 22))
    for n in dims
        print(rpad("n=$n", 12))
    end
    println()
    print("  ", "-"^(22 + 12 * length(dims)))
    println()
    for c in CONFIG_NAMES
        print("  ", rpad(c, 22))
        for n in dims
            df_cn = filter(r -> r.config == c && r.dimension == n && !r.error, df)
            rate = nrow(df_cn) > 0 ? mean(df_cn.converged) : 0.0
            print(rpad(@sprintf("%.2f", rate), 12))
        end
        println()
    end

    # Per-constraint-type analysis
    println("\n--- Per Constraint Type ---")
    for ctype in ["BallBox", "BoxLinear"]
        pattern = ctype == "BallBox" ? "BallBox" : "Polytope"
        df_ct = filter(r -> occursin(pattern, r.problem), df)

        if nrow(df_ct) == 0
            println("  $ctype: no matching problems")
            continue
        end

        println("  $ctype problems:")
        for c in CONFIG_NAMES
            df_cc = filter(r -> r.config == c && !r.error, df_ct)
            if nrow(df_cc) > 0
                conv_rate = mean(df_cc.converged)
                conv_rows = filter(r -> r.converged, df_cc)
                mean_iter = nrow(conv_rows) > 0 ? mean(conv_rows.iterations) : NaN
                mean_fw = nrow(conv_rows) > 0 ? mean(conv_rows.fw_iters) : NaN
                mean_cpu = nrow(conv_rows) > 0 ? mean(conv_rows.cpu_time) : NaN
                @printf("    %-22s conv=%.2f  iter=%.1f  FW=%.1f  cpu=%.3fs\n",
                        c, conv_rate, mean_iter, mean_fw, mean_cpu)
            else
                @printf("    %-22s (all errors)\n", c)
            end
        end
    end

    # Key comparison: exact vs inexact projection cost
    println("\n--- Key comparison: exact-fallback vs inexact projection ---")
    println("  STTDFPM/ISTTDFPM use FW with γ≈1e-10 (near-exact) → very expensive per projection")
    println("  MISTTDFPM/IHZIPM use FW with θ_k→0 (inexact) → much cheaper per projection")
    println()

    for ctype in ["BallBox", "BoxLinear"]
        pattern = ctype == "BallBox" ? "BallBox" : "Polytope"
        df_ct = filter(r -> occursin(pattern, r.problem) && r.converged && !r.error, df)
        if nrow(df_ct) == 0
            continue
        end

        println("  $ctype problems (converged solves):")
        for c in ["MISTTDFPM", "STTDFPM", "ISTTDFPM"]
            df_cc = filter(r -> r.config == c, df_ct)
            if nrow(df_cc) > 0
                @printf("    %-22s mean_FW=%8.1f  mean_cpu=%8.3fs  mean_iter=%6.1f\n",
                        c, mean(df_cc.fw_iters), mean(df_cc.cpu_time), mean(df_cc.iterations))
            end
        end
    end

    println("\nAll results in: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "small", "large", "benchmark", "profiles", "plots", "latex", "summary"]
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
(run_all || "large" in parts) && append!(bench_dims, DIMS_LARGE)
("benchmark" in parts)        && (bench_dims = copy(DIMS_ALL))
bench_dims = sort(unique(bench_dims))

if !isempty(bench_dims)
    do_benchmark(bench_dims)
end

(run_all || "profiles" in parts) && do_profiles()
(run_all || "plots" in parts)    && do_plots()
(run_all || "latex" in parts)    && do_latex()
(run_all || "summary" in parts)  && do_summary()

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
