# 15_cs_sensitivity.jl
# OAT parameter sensitivity for MISTTDFPM on compressed sensing problems
#
# Usage:
#   julia --project=. scripts/15_cs_sensitivity.jl              # run everything
#   julia --project=. scripts/15_cs_sensitivity.jl signal       # signal recovery sweeps only
#   julia --project=. scripts/15_cs_sensitivity.jl image        # image restoration sweeps only
#   julia --project=. scripts/15_cs_sensitivity.jl benchmark    # signal + image sweeps
#   julia --project=. scripts/15_cs_sensitivity.jl summary      # print summary from CSV
#   julia --project=. scripts/15_cs_sensitivity.jl plots        # generate plots from CSV
#
# Parts:
#   signal    — OAT sweeps on sparse signal recovery problems
#   image     — OAT sweeps on image restoration problems
#   benchmark — run all sweeps (= signal + image)
#   summary   — print parameter importance from CSV
#   plots     — generate sensitivity plots from CSV
#
# Run from jcode/:
#   julia --project=. scripts/15_cs_sensitivity.jl

include("../src/includes.jl")
using Plots

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("cs_sensitivity")

# =============================================================================
# Configuration
# =============================================================================

const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "cs_sensitivity")

# Signal recovery: rel_change_tol=1e-5 (matching R20), timeout=120s
const SIGNAL_REL_TOL = 1e-5
const SIGNAL_TIMEOUT = 120.0

# Image restoration: no rel_change_tol, timeout=300s (shorter for sensitivity)
const IMAGE_REL_TOL = 0.0
const IMAGE_TIMEOUT = 300.0
const IMAGE_EPS = 1e-2

# Signal recovery sizes for sweeps (2 representative sizes)
const SIGNAL_SIZES = [(256, 1024, 32), (512, 2048, 64)]
const N_SIGNAL_INSTANCES = 3  # fewer instances for speed

# Image restoration for sweeps (smaller image for speed)
const IMAGE_SIZE = 64
const IMAGE_BSNR = 40

# CSV paths
const SIGNAL_RAW_CSV = joinpath(RESULTS_DIR, "cs_signal_sensitivity_raw.csv")
const IMAGE_RAW_CSV = joinpath(RESULTS_DIR, "cs_image_sensitivity_raw.csv")
const SIGNAL_SUMMARY_CSV = joinpath(RESULTS_DIR, "cs_signal_sensitivity_summary.csv")
const IMAGE_SUMMARY_CSV = joinpath(RESULTS_DIR, "cs_image_sensitivity_summary.csv")

# =============================================================================
# Parameter sweeps (key params only — focused on what matters for CS)
# =============================================================================

const PARAM_SWEEPS = [
    ("lambda",      :λ,        [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],  (;)),
    ("eta",         :η,        [0.1, 0.5, 1.0, 1.5, 2.0, 5.0],        (;)),
    ("rho",         :ρ,        [0.1, 0.3, 0.5, 0.7, 0.9],             (;)),
    ("kappa",       :κ,        [0.1, 0.5, 1.0, 5.0, 10.0],            (;)),
    ("alpha_min",   :α_min,    [0.1, 0.5, 1.0, 2.0, 5.0],             (;)),
    ("xi_bar",      :ξ̄,        [0.05, 0.1, 0.3, 0.5, 0.7],            (;)),
    ("gamma_proj",  :γ_proj,   [1.0, 1.2, 1.4, 1.5, 1.6, 1.8],       (;)),
    ("beta_smooth", :β_smooth, [0.3, 0.5, 0.7, 0.9, 1.0],            (;)),
    ("eta1_ls",     :η₁_ls,    [0.001, 0.01, 0.05, 0.1],             (;)),
    ("eta2_ls",     :η₂_ls,    [0.3, 0.5, 0.7, 0.9],                 (;)),
    ("p_choice",    :p_choice, [:F_w, :F_w_prev, :d_prev, :y],        (;)),
    ("ls_type",     :ls_type,  [:constant, :residual, :capped, :clipped, :adaptive], (; η=1.0)),
]

# =============================================================================
# Helpers
# =============================================================================

"""
    recover_signal(z, n)

Extract the recovered signal x = u - v from decision variable z = (u; v).
"""
recover_signal(z, n) = z[1:n] .- z[n+1:2n]

"""
    compute_mse(x_recovered, x_true)

Mean squared error: (1/n) * ||x_rec - x_true||^2
"""
compute_mse(x_recovered, x_true) = sum((x_recovered .- x_true).^2) / length(x_true)

"""
    run_cs_single(F, C, x0, config; maxiter, rel_change_tol, timeout, ε)

Run a solver on a CS problem and return metrics.
"""
function run_cs_single(config::SolverConfig, prob::Problem;
        maxiter=MAXITER, rel_change_tol=SIGNAL_REL_TOL, timeout=SIGNAL_TIMEOUT,
        ε::Float64=1e-6)
    F = get_F(prob)
    C = get_C(prob)
    x0 = get_x0(prob)
    try
        solver = config.constructor(F, C; x0=x0, ε=ε, config.kwargs...)
        reset(solver.it)
        reset(solver.f_evals)
        elapsed = @elapsed begin
            x, k, converged = solve(solver; maxiter=maxiter,
                rel_change_tol=rel_change_tol, timeout=timeout)
        end
        final_res = (x !== nothing) ? norm(F(x)) : NaN
        n_fevals = value(solver.f_evals)
        return (x=x, iterations=k, cpu_time=elapsed, converged=converged,
                residual=final_res, f_evals=n_fevals, error=false, error_msg="")
    catch e
        return (x=nothing, iterations=-1, cpu_time=0.0, converged=false,
                residual=NaN, f_evals=0, error=true, error_msg=sprint(showerror, e))
    end
end

# =============================================================================
# Part: signal — OAT sweeps on sparse signal recovery
# =============================================================================

function do_signal()
    println("="^70)
    println("CS SENSITIVITY: SPARSE SIGNAL RECOVERY")
    println("="^70)
    println()

    println("Sizes: ", join(["(m=$m, n=$n, k=$k)" for (m,n,k) in SIGNAL_SIZES], ", "))
    println("Instances per size: $N_SIGNAL_INSTANCES")
    println("Parameters to sweep: $(length(PARAM_SWEEPS))")
    println()

    all_results = DataFrame()

    for (label, kwsym, values, base_kw) in PARAM_SWEEPS
        println("\n--- Sweeping $label ($kwsym) over $(length(values)) values ---")

        for val in values
            kw = merge(base_kw, NamedTuple{(kwsym,)}((val,)))
            config = SolverConfig("$(label)=$(val)", kw)

            for (m, n, k) in SIGNAL_SIZES
                for inst in 1:N_SIGNAL_INSTANCES
                    seed = 42 + inst - 1
                    prob = sparse_signal_problem(; m=m, n=n, k_sparse=k, seed=seed)

                    # Reconstruct x_true
                    rng = Random.Xoshiro(seed)
                    x_true = zeros(n)
                    nonzero_idx = randperm(rng, n)[1:k]
                    x_true[nonzero_idx] = randn(rng, k)

                    result = run_cs_single(config, prob)

                    mse_val = NaN
                    if result.x !== nothing
                        x_rec = recover_signal(result.x, n)
                        mse_val = compute_mse(x_rec, x_true)
                    end

                    push!(all_results, (
                        parameter=label, param_value=string(val),
                        config=config.name, m=m, n=n, k_sparse=k, instance=inst,
                        iterations=result.iterations, f_evals=result.f_evals,
                        cpu_time=result.cpu_time, converged=result.converged,
                        residual=result.residual, mse=mse_val,
                        error=result.error, error_msg=result.error_msg
                    ); cols=:union)
                end
            end
        end
    end

    mkpath(RESULTS_DIR)
    CSV.write(SIGNAL_RAW_CSV, all_results)
    println("\nSaved: $SIGNAL_RAW_CSV ($(nrow(all_results)) rows)")
end

# =============================================================================
# Part: image — OAT sweeps on image restoration
# =============================================================================

function do_image()
    println("\n" * "="^70)
    println("CS SENSITIVITY: IMAGE RESTORATION")
    println("="^70)
    println()

    println("Image: cameraman $(IMAGE_SIZE)×$(IMAGE_SIZE), BSNR=$(IMAGE_BSNR)")
    println("Parameters to sweep: $(length(PARAM_SWEEPS))")
    println()

    x_true = load_test_image("cameraman", IMAGE_SIZE)
    prob = image_restoration_problem(x_true; blur_sigma=3.0, bsnr=Float64(IMAGE_BSNR), τ_factor=0.01)
    n_pixels = IMAGE_SIZE * IMAGE_SIZE

    all_results = DataFrame()

    for (label, kwsym, values, base_kw) in PARAM_SWEEPS
        println("\n--- Sweeping $label ($kwsym) over $(length(values)) values ---")

        for val in values
            kw = merge(base_kw, NamedTuple{(kwsym,)}((val,)))
            config = SolverConfig("$(label)=$(val)", kw)

            result = run_cs_single(config, prob;
                ε=IMAGE_EPS, rel_change_tol=IMAGE_REL_TOL, timeout=IMAGE_TIMEOUT)

            mse_val = NaN
            psnr_val = NaN
            if result.x !== nothing
                x_rec = recover_signal(result.x, n_pixels)
                mse_val = compute_mse(x_rec, vec(x_true))
                psnr_val = mse_val > 0 ? 10 * log10(1.0 / mse_val) : Inf
            end

            conv_tag = result.converged ? "" : "NC "
            if !result.error
                println("    $(rpad("$(label)=$(val)", 30)) $(conv_tag)k=$(result.iterations), PSNR=$(@sprintf("%.2f", psnr_val))")
            end

            push!(all_results, (
                parameter=label, param_value=string(val),
                config=config.name,
                iterations=result.iterations, f_evals=result.f_evals,
                cpu_time=result.cpu_time, converged=result.converged,
                residual=result.residual, mse=mse_val, psnr=psnr_val,
                error=result.error, error_msg=result.error_msg
            ); cols=:union)
        end
    end

    mkpath(RESULTS_DIR)
    CSV.write(IMAGE_RAW_CSV, all_results)
    println("\nSaved: $IMAGE_RAW_CSV ($(nrow(all_results)) rows)")
end

function load_test_image(name::String, target_size::Int)
    img = testimage(name)
    img_gray = Gray.(img)
    img_resized = imresize(img_gray, (target_size, target_size))
    return Float64.(img_resized)
end

# =============================================================================
# Part: summary — Print sensitivity results from CSV
# =============================================================================

function do_summary()
    for (csv_path, label, metric_name, metric_col) in [
        (SIGNAL_RAW_CSV, "SIGNAL RECOVERY", "MSE", :mse),
        (IMAGE_RAW_CSV, "IMAGE RESTORATION", "PSNR", :psnr),
    ]
        if !isfile(csv_path)
            println("\n$label: no results (run $(label == "SIGNAL RECOVERY" ? "signal" : "image") first)")
            continue
        end

        df = CSV.read(csv_path, DataFrame)
        df_ok = filter(r -> !r.error, df)

        println("\n" * "="^70)
        println("SENSITIVITY SUMMARY: $label")
        println("="^70)

        # Aggregate per parameter value
        summary_df = combine(
            groupby(df_ok, [:parameter, :param_value]),
            :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
            :f_evals => (x -> mean(x[x.>=0])) => :mean_fevals,
            :cpu_time => mean => :mean_cpu,
            :converged => mean => :conv_rate,
            metric_col => (x -> mean(filter(!isnan, x))) => Symbol("mean_$(metric_col)"),
        )

        csv_out = replace(csv_path, "_raw.csv" => "_summary.csv")
        CSV.write(csv_out, summary_df)

        for param in unique(summary_df.parameter)
            df_p = filter(:parameter => ==(param), summary_df)
            sort!(df_p, :param_value)
            println("\n  $param:")
            println("  ", rpad("Value", 15), rpad("MeanIter", 10), rpad("MeanFev", 10),
                    rpad("ConvRate", 10), rpad("CPU", 10), "Mean$(uppercase(string(metric_col)))")
            println("  ", "-"^65)
            for row in eachrow(df_p)
                metric_val = row[Symbol("mean_$(metric_col)")]
                println("  ",
                    rpad(row.param_value, 15),
                    rpad(@sprintf("%.1f", row.mean_iters), 10),
                    rpad(@sprintf("%.1f", row.mean_fevals), 10),
                    rpad(@sprintf("%.2f", row.conv_rate), 10),
                    rpad(@sprintf("%.3f", row.mean_cpu), 10),
                    isnan(metric_val) ? "---" : @sprintf("%.4e", metric_val))
            end
        end

        # Parameter importance
        println("\n  PARAMETER IMPORTANCE (by iteration range):")
        importance = combine(
            groupby(summary_df, :parameter),
            :mean_iters => (x -> maximum(x) - minimum(x)) => :iter_range,
            :conv_rate => (x -> maximum(x) - minimum(x)) => :conv_range,
        )
        sort!(importance, :iter_range, rev=true)

        println("  ", rpad("Parameter", 20), rpad("IterRange", 12), "ConvRange")
        println("  ", "-"^44)
        for row in eachrow(importance)
            println("  ",
                rpad(row.parameter, 20),
                rpad(@sprintf("%.1f", row.iter_range), 12),
                @sprintf("%.2f", row.conv_range))
        end
    end
end

# =============================================================================
# Part: plots — Generate sensitivity plots from CSV
# =============================================================================

function do_plots()
    println("\n--- Generating CS sensitivity plots ---")
    mkpath(RESULTS_DIR)

    for (csv_path, label, prefix) in [
        (SIGNAL_RAW_CSV, "Signal Recovery", "signal"),
        (IMAGE_RAW_CSV, "Image Restoration", "image"),
    ]
        summary_csv = replace(csv_path, "_raw.csv" => "_summary.csv")
        if !isfile(summary_csv)
            println("  $label summary not found — run summary first")
            continue
        end

        summary_df = CSV.read(summary_csv, DataFrame)

        for param in unique(summary_df.parameter)
            df_p = filter(:parameter => ==(param), summary_df)
            sort!(df_p, :param_value)

            numeric_vals = tryparse.(Float64, df_p.param_value)
            if all(!isnothing, numeric_vals)
                p = plot(
                    Float64.(numeric_vals), df_p.mean_iters;
                    xlabel=param, ylabel="Mean Iterations",
                    title="CS $label: $param",
                    marker=:circle, legend=false, linewidth=2,
                )
            else
                p = bar(
                    df_p.param_value, df_p.mean_iters;
                    xlabel=param, ylabel="Mean Iterations",
                    title="CS $label: $param",
                    legend=false,
                )
            end
            savefig(p, joinpath(RESULTS_DIR, "$(prefix)_$(param).pdf"))
        end
        println("  $label plots saved")
    end

    println("All plots saved to: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "signal", "image", "benchmark", "summary", "plots"]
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

(run_all || run_bench || "signal" in parts) && do_signal()
(run_all || run_bench || "image" in parts)  && do_image()
(run_all || "summary" in parts)             && do_summary()
(run_all || "plots" in parts)               && do_plots()

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
