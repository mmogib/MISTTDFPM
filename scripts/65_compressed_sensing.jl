# 65_compressed_sensing.jl
# Compressed sensing: image recovery from partial DWT measurements
#
# Usage:
#   julia --project=. scripts/65_compressed_sensing.jl              # run everything
#   julia --project=. scripts/65_compressed_sensing.jl partA        # DWT scaling (cameraman at 64²/128²/256²)
#   julia --project=. scripts/65_compressed_sensing.jl partB        # DWT generality (4 images, ratio=0.3 & 0.5)
#   julia --project=. scripts/65_compressed_sensing.jl partC        # visual comparison (cameraman 128², PNGs)
#   julia --project=. scripts/65_compressed_sensing.jl benchmark    # all benchmark parts (A+B+C)
#   julia --project=. scripts/65_compressed_sensing.jl latex        # generate LaTeX tables from CSV
#   julia --project=. scripts/65_compressed_sensing.jl summary      # print aggregate stats from CSV
#   julia --project=. scripts/65_compressed_sensing.jl fresh partA  # delete checkpoints then run partA
#
# Parts:
#   partA     — DWT scaling: cameraman at 64², 128², 256², ratio=0.5
#   partB     — DWT generality: 4 images at 128², ratio=0.3 and 0.5
#   partC     — visual comparison: cameraman 128², save PNGs
#   benchmark — run all benchmark parts (= partA + partB + partC)
#   latex     — generate LaTeX tables from CSV
#   summary   — print aggregate stats from CSV
#   fresh     — delete checkpoint CSVs before running (combine with other parts)
#
# Run from jcode/:
#   julia --project=. scripts/65_compressed_sensing.jl

include("../src/includes.jl")

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("compressed_sensing")

# =============================================================================
# Configuration
# =============================================================================

const MAXITER = 5000
const TIMEOUT = 600.0
const IMAGE_EPS = 1e-2
const IMAGE_REL_TOL = 0.0
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "compressed_sensing")

# CS-tuned MISTTDFPM (25_ search winner: sample 2 clipped F_w_prev, scrambled Hadamard)
const CS_DWT_OVERRIDES = (; preset=:cs)

const SOLVER_CONFIGS = [
    SolverConfig("MISTTDFPM", CS_DWT_OVERRIDES, MISTTDFPM),
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
]

const CONFIG_NAMES = [c.name for c in SOLVER_CONFIGS]

# Part A: scaling sizes (must be powers of 2 for Wavelets.jl)
const SCALING_SIZES = [64, 128, 256]
const SCALING_RATIO = 0.5

# Part B: generality
const IMAGE_NAMES = ["cameraman", "peppers", "house"]
const RATIOS = [0.3, 0.5]
const IMG_SIZE = 128

# CSV paths
const PARTA_CSV = joinpath(RESULTS_DIR, "partA_scaling_raw.csv")
const PARTB_CSV = joinpath(RESULTS_DIR, "partB_generality_raw.csv")

# =============================================================================
# Checkpointing helpers
# =============================================================================

const CS_COLUMNS = [:config, :image, :imgsize, :ratio,
    :iterations, :f_evals, :cpu_time, :converged, :residual,
    :mse, :psnr, :snr, :error, :error_msg]
const CS_TYPES = [String, String, Int, Float64,
    Int, Int, Float64, Bool, Float64,
    Float64, Float64, Float64, Bool, String]

"""
    load_checkpoint_df(csv_path) -> DataFrame

Load existing checkpoint CSV or return empty DataFrame with correct schema.
"""
function load_checkpoint_df(csv_path::String)
    if isfile(csv_path)
        return CSV.read(csv_path, DataFrame)
    end
    return DataFrame([col => Vector{T}() for (col, T) in zip(CS_COLUMNS, CS_TYPES)])
end

"""
    save_checkpoint_df(df, csv_path)

Save checkpoint DataFrame to CSV (overwrite).
"""
function save_checkpoint_df(df::DataFrame, csv_path::String)
    mkpath(dirname(csv_path))
    CSV.write(csv_path, df)
end

# =============================================================================
# Helper functions
# =============================================================================

"""
    run_cs_single(config, prob; maxiter, rel_change_tol, timeout, ε)

Run a solver and return the solution vector along with metrics.
Unlike run_single() from benchmark.jl which returns BenchmarkResult,
this returns the actual solution vector needed for MSE/PSNR/SNR computation.
"""
function run_cs_single(config::SolverConfig, prob::Problem;
        maxiter=MAXITER, rel_change_tol=IMAGE_REL_TOL, timeout=TIMEOUT,
        ε::Float64=IMAGE_EPS)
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

"""
    recover_signal(z, n)

Extract the recovered signal x = u - v from decision variable z = (u; v).
"""
recover_signal(z, n) = z[1:n] .- z[n+1:2n]

"""
    recover_image_dwt(z, imgsize; wt=wavelet(WT.db4), L=nothing)

Recover a spatial-domain image from the NCP solution z = (u; v).
The NCP is formulated in wavelet domain, so c = u - v gives wavelet
coefficients and we apply IDWT to get the image.
"""
function recover_image_dwt(z, imgsize::Int; wt=wavelet(WT.db4), L::Union{Int,Nothing}=nothing)
    n = imgsize * imgsize
    c = z[1:n] .- z[n+1:2n]  # wavelet coefficients
    dwt_L = L === nothing ? maxtransformlevels(imgsize) : L
    return _dwt_inverse(c, imgsize, wt, dwt_L)
end

"""
    compute_mse(x_recovered, x_true)

Mean squared error: (1/n) * ||x̃ - x*||²
"""
compute_mse(x_recovered, x_true) = sum((x_recovered .- x_true).^2) / length(x_true)

"""
    compute_psnr(mse; peak=1.0)

Peak signal-to-noise ratio in dB: 10 * log₁₀(peak² / MSE)
"""
compute_psnr(mse; peak=1.0) = mse > 0 ? 10 * log10(peak^2 / mse) : Inf

"""
    compute_snr(x_recovered, x_true)

Signal-to-noise ratio in dB: 20 * log₁₀(||x*|| / ||x* - x̃||)
Convention from Ma et al. (2023).
"""
function compute_snr(x_recovered, x_true)
    err_norm = norm(x_true .- x_recovered)
    sig_norm = norm(x_true)
    return err_norm > 0 ? 20 * log10(sig_norm / err_norm) : Inf
end

"""
    fmt_val(val, fmt_sym)

Format a numeric value with the given format symbol.
"""
function fmt_val(val, fmt_sym::Symbol)
    fmt_sym == :itr && return @sprintf("%.1f", val)
    fmt_sym == :cpu && return @sprintf("%.4f", val)
    fmt_sym == :mse && return @sprintf("%.2e", val)
    fmt_sym == :psnr && return @sprintf("%.2f", val)
    fmt_sym == :snr && return @sprintf("%.2f", val)
    return string(val)
end

function load_test_image(name::String, target_size::Int)
    img = testimage(name)
    img_gray = Gray.(img)
    img_resized = imresize(img_gray, (target_size, target_size))
    return Float64.(img_resized)
end

# =============================================================================
# Part A: DWT Scaling (cameraman at 64², 128², 256²)
# =============================================================================

function do_partA()
    println("="^70)
    println("PART A: DWT SCALING (cameraman, ratio=$(SCALING_RATIO))")
    println("="^70)
    println()

    existing_df = load_checkpoint_df(PARTA_CSV)
    if nrow(existing_df) > 0
        println("  Loaded checkpoint: $(nrow(existing_df)) rows from $(PARTA_CSV)")
    end

    for sz in SCALING_SIZES
        # Check if this size is already done
        if nrow(filter(r -> r.imgsize == sz, existing_df)) > 0
            println("\n  SKIP: cameraman $(sz)×$(sz) — already in checkpoint")
            continue
        end

        println("\n  cameraman $(sz)×$(sz) (dim=$(2*sz^2)), ratio=$(SCALING_RATIO)")
        x_true = load_test_image("cameraman", sz)
        prob = dwt_cs_problem(x_true; ratio=SCALING_RATIO, seed=42)

        new_rows = DataFrame([col => Vector{T}() for (col, T) in zip(CS_COLUMNS, CS_TYPES)])
        for config in SOLVER_CONFIGS
            result = run_cs_single(config, prob)

            mse_val = NaN
            psnr_val = NaN
            snr_val = NaN
            if result.x !== nothing
                x_rec = recover_image_dwt(result.x, sz)
                mse_val = compute_mse(x_rec, vec(x_true))
                psnr_val = compute_psnr(mse_val)
                snr_val = compute_snr(x_rec, vec(x_true))
            end

            conv_tag = result.converged ? "" : "NC "
            status = result.error ? "ERR" :
                     @sprintf("%sk=%d, PSNR=%.2f, SNR=%.2f, ‖F‖=%.1e", conv_tag,
                              result.iterations, psnr_val, snr_val, result.residual)
            println("    $(rpad(config.name, 20)) $status")

            push!(new_rows, (
                config=config.name, image="cameraman", imgsize=sz, ratio=SCALING_RATIO,
                iterations=result.iterations, f_evals=result.f_evals,
                cpu_time=result.cpu_time, converged=result.converged,
                residual=result.residual, mse=mse_val, psnr=psnr_val, snr=snr_val,
                error=result.error, error_msg=result.error_msg
            ))
        end

        existing_df = vcat(existing_df, new_rows)
        save_checkpoint_df(existing_df, PARTA_CSV)
        println("  CHECKPOINT: size $(sz)² complete ($(nrow(existing_df)) rows saved)")
    end

    println("\nPart A done: $(nrow(existing_df)) total rows in $(PARTA_CSV)")
end

# =============================================================================
# Part B: DWT Generality (4 images × 2 ratios)
# =============================================================================

function do_partB()
    println("="^70)
    println("PART B: DWT GENERALITY ($(IMG_SIZE)×$(IMG_SIZE), ratios=$(RATIOS))")
    println("="^70)
    println()

    existing_df = load_checkpoint_df(PARTB_CSV)
    if nrow(existing_df) > 0
        println("  Loaded checkpoint: $(nrow(existing_df)) rows from $(PARTB_CSV)")
    end

    for imgname in IMAGE_NAMES
        # Check if this image is already done (both ratios)
        if nrow(filter(r -> r.image == imgname, existing_df)) > 0
            println("\n  SKIP: $imgname — already in checkpoint")
            continue
        end

        new_rows = DataFrame([col => Vector{T}() for (col, T) in zip(CS_COLUMNS, CS_TYPES)])
        for ratio in RATIOS
            println("\n  $imgname $(IMG_SIZE)×$(IMG_SIZE), ratio=$ratio (dim=$(2*IMG_SIZE^2))")
            x_true = load_test_image(imgname, IMG_SIZE)
            prob = dwt_cs_problem(x_true; ratio=ratio, seed=42)

            for config in SOLVER_CONFIGS
                result = run_cs_single(config, prob)

                mse_val = NaN
                psnr_val = NaN
                snr_val = NaN
                if result.x !== nothing
                    x_rec = recover_image_dwt(result.x, IMG_SIZE)
                    mse_val = compute_mse(x_rec, vec(x_true))
                    psnr_val = compute_psnr(mse_val)
                    snr_val = compute_snr(x_rec, vec(x_true))
                end

                conv_tag = result.converged ? "" : "NC "
                status = result.error ? "ERR" :
                         @sprintf("%sk=%d, PSNR=%.2f, SNR=%.2f, ‖F‖=%.1e", conv_tag,
                                  result.iterations, psnr_val, snr_val, result.residual)
                println("    $(rpad(config.name, 20)) $status")

                push!(new_rows, (
                    config=config.name, image=imgname, imgsize=IMG_SIZE, ratio=ratio,
                    iterations=result.iterations, f_evals=result.f_evals,
                    cpu_time=result.cpu_time, converged=result.converged,
                    residual=result.residual, mse=mse_val, psnr=psnr_val, snr=snr_val,
                    error=result.error, error_msg=result.error_msg
                ))
            end
        end

        existing_df = vcat(existing_df, new_rows)
        save_checkpoint_df(existing_df, PARTB_CSV)
        println("  CHECKPOINT: $(imgname) complete ($(nrow(existing_df)) rows saved)")
    end

    println("\nPart B done: $(nrow(existing_df)) total rows in $(PARTB_CSV)")
end

# =============================================================================
# Part C: Visual Comparison (cameraman 128², save PNGs)
# =============================================================================

function do_partC()
    println("="^70)
    println("PART C: VISUAL COMPARISON (cameraman $(IMG_SIZE)×$(IMG_SIZE), ratio=$(SCALING_RATIO))")
    println("="^70)
    println()

    mkpath(RESULTS_DIR)

    x_true_vis = load_test_image("cameraman", IMG_SIZE)
    prob_vis = dwt_cs_problem(x_true_vis; ratio=SCALING_RATIO, seed=42)
    n_pixels_vis = IMG_SIZE * IMG_SIZE

    # Save original image
    save(joinpath(RESULTS_DIR, "visual_original.png"), Gray.(x_true_vis))
    println("  Saved: visual_original.png")

    # Generate and save zero-filled reconstruction (IDWT of A^T b)
    # This shows the naive reconstruction from partial wavelet coefficients
    let
        wt = wavelet(WT.db4)
        dwt_L = maxtransformlevels(IMG_SIZE)
        rng = Random.Xoshiro(42)
        n = IMG_SIZE * IMG_SIZE
        m = round(Int, SCALING_RATIO * n)
        indices = sort(randperm(rng, n)[1:m])
        c_true = _dwt_forward(vec(x_true_vis), IMG_SIZE, wt, dwt_L)
        noise = 0.01 .* randn(rng, m)
        b = c_true[indices] .+ noise
        # Zero-filled: embed b into full coefficient space, then IDWT
        c_zf = zeros(n)
        c_zf[indices] = b
        x_zf = _dwt_inverse(c_zf, IMG_SIZE, wt, dwt_L)
        obs_img = clamp.(reshape(x_zf, IMG_SIZE, IMG_SIZE), 0.0, 1.0)
        save(joinpath(RESULTS_DIR, "visual_zerofilled.png"), Gray.(obs_img))
        println("  Saved: visual_zerofilled.png (zero-filled IDWT)")
    end

    # Run each solver and save recovered images
    for config in SOLVER_CONFIGS
        result = run_cs_single(config, prob_vis)
        if result.x !== nothing
            x_rec = recover_image_dwt(result.x, IMG_SIZE)
            rec_img = clamp.(reshape(x_rec, IMG_SIZE, IMG_SIZE), 0.0, 1.0)
            fname = "visual_recovered_$(replace(config.name, "-" => "_")).png"
            save(joinpath(RESULTS_DIR, fname), Gray.(rec_img))

            mse_val = compute_mse(x_rec, vec(x_true_vis))
            psnr_val = compute_psnr(mse_val)
            snr_val = compute_snr(x_rec, vec(x_true_vis))
            println("  Saved: $fname (PSNR=$(round(psnr_val, digits=2)), SNR=$(round(snr_val, digits=2)))")
        else
            println("  $(config.name): no solution (error=$(result.error))")
        end
    end
end

# =============================================================================
# Part: latex
# =============================================================================

function do_latex()
    println("\n" * "="^70)
    println("GENERATING LATEX TABLES")
    println("="^70)

    scaling_results = CSV.read(PARTA_CSV, DataFrame)
    generality_results = CSV.read(PARTB_CSV, DataFrame)

    latex_path = joinpath(RESULTS_DIR, "compressed_sensing_tables.tex")
    open(latex_path, "w") do io
        println(io, "% Auto-generated LaTeX tables for compressed sensing (partial DWT)")
        println(io, "% Generated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
        println(io)

        # ─── Table 1: DWT scaling ─────────────────────────────────────────────────
        println(io, "% === Part A: DWT Scaling (cameraman) ===")
        println(io, "\\begin{table}[htbp]")
        println(io, "\\centering")
        println(io, "\\caption{Image recovery from partial DWT measurements (cameraman, \$r=0.5\$, \$\\sigma=0.01\$): scaling with image size.}")
        println(io, "\\label{tab:dwt_scaling}")
        println(io, "\\footnotesize")
        println(io, "\\begin{tabular}{ll" * repeat("r", length(CONFIG_NAMES)) * "}")
        println(io, "\\toprule")

        header = "Size & Metric"
        for c in CONFIG_NAMES
            header *= " & $c"
        end
        header *= " \\\\"
        println(io, header)
        println(io, "\\midrule")

        for sz in SCALING_SIZES
            for (metric, label, fmt_sym) in [
                (:iterations, "Itr", :itr),
                (:cpu_time, "CPU(s)", :cpu),
                (:psnr, "PSNR", :psnr),
                (:snr, "SNR", :snr),
            ]
                row = metric == :iterations ? "\$$(sz)\\times$(sz)\$ & $label" : " & $label"
                for cname in CONFIG_NAMES
                    df_c = filter(r -> r.config == cname && r.imgsize == sz && !r.error, scaling_results)
                    if nrow(df_c) > 0
                        val = getproperty(first(eachrow(df_c)), metric)
                        if isnan(val)
                            row *= " & ---"
                        else
                            row *= " & " * fmt_val(val, fmt_sym)
                        end
                    else
                        row *= " & ---"
                    end
                end
                row *= " \\\\"
                println(io, row)
            end
            if sz != SCALING_SIZES[end]
                println(io, "\\midrule")
            end
        end

        println(io, "\\bottomrule")
        println(io, "\\end{tabular}")
        println(io, "\\end{table}")
        println(io)

        # ─── Table 2: DWT generality ───────────────────────────────────────────────
        println(io, "% === Part B: DWT Generality ===")
        for ratio in RATIOS
            println(io, "\\begin{table}[htbp]")
            println(io, "\\centering")
            println(io, "\\caption{Image recovery from partial DWT measurements ($(IMG_SIZE)\\texttimes$(IMG_SIZE), \$r=$(ratio)\$, \$\\sigma=0.01\$): different test images.}")
            println(io, "\\label{tab:dwt_generality_r$(Int(round(ratio*100)))}")
            println(io, "\\footnotesize")
            println(io, "\\begin{tabular}{ll" * repeat("r", length(CONFIG_NAMES)) * "}")
            println(io, "\\toprule")

            header = "Image & Metric"
            for c in CONFIG_NAMES
                header *= " & $c"
            end
            header *= " \\\\"
            println(io, header)
            println(io, "\\midrule")

            for imgname in IMAGE_NAMES
                for (metric, label, fmt_sym) in [
                    (:iterations, "Itr", :itr),
                    (:cpu_time, "CPU(s)", :cpu),
                    (:snr, "SNR", :snr),
                ]
                    img_label = uppercasefirst(imgname)
                    row = metric == :iterations ? "$img_label & $label" : " & $label"
                    for cname in CONFIG_NAMES
                        df_c = filter(r -> r.config == cname && r.image == imgname &&
                                           r.ratio == ratio && !r.error, generality_results)
                        if nrow(df_c) > 0
                            val = getproperty(first(eachrow(df_c)), metric)
                            if isnan(val)
                                row *= " & ---"
                            else
                                row *= " & " * fmt_val(val, fmt_sym)
                            end
                        else
                            row *= " & ---"
                        end
                    end
                    row *= " \\\\"
                    println(io, row)
                end
                if imgname != IMAGE_NAMES[end]
                    println(io, "\\midrule")
                end
            end

            println(io, "\\bottomrule")
            println(io, "\\end{tabular}")
            println(io, "\\end{table}")
            println(io)
        end
    end
    println("  Saved: compressed_sensing_tables.tex")
end

# =============================================================================
# Part: summary
# =============================================================================

function do_summary()
    println("\n" * "="^70)
    println("COMPRESSED SENSING APPLICATION SUMMARY")
    println("="^70)

    # Part A summary
    if isfile(PARTA_CSV)
        scaling_results = CSV.read(PARTA_CSV, DataFrame)
        println("\nPart A — DWT Scaling (cameraman, ratio=$(SCALING_RATIO)):")
        println("  ", rpad("Solver", 22), rpad("Size", 8), rpad("Itr", 8),
                rpad("CPU(s)", 10), rpad("PSNR", 8), rpad("SNR", 8), "Conv")
        println("  ", "-"^74)
        for sz in SCALING_SIZES
            for cname in CONFIG_NAMES
                df_c = filter(r -> r.config == cname && r.imgsize == sz && !r.error, scaling_results)
                if nrow(df_c) > 0
                    r = first(df_c)
                    conv_str = r.converged ? "Y" : "N"
                    println("  ", rpad(cname, 22),
                            rpad("$(sz)²", 8),
                            rpad(@sprintf("%.0f", r.iterations), 8),
                            rpad(@sprintf("%.4f", r.cpu_time), 10),
                            rpad(@sprintf("%.2f", r.psnr), 8),
                            rpad(@sprintf("%.2f", r.snr), 8),
                            conv_str)
                end
            end
            println()
        end
    else
        println("\nPart A: no results (run partA first)")
    end

    # Part B summary
    if isfile(PARTB_CSV)
        generality_results = CSV.read(PARTB_CSV, DataFrame)
        println("\nPart B — DWT Generality ($(IMG_SIZE)×$(IMG_SIZE)):")
        println("  ", rpad("Solver", 22), rpad("AvgItr", 10), rpad("AvgCPU", 10),
                rpad("AvgSNR", 10), "ConvRate")
        println("  ", "-"^62)
        for cname in CONFIG_NAMES
            df_c = filter(r -> r.config == cname && !r.error, generality_results)
            if nrow(df_c) > 0
                snr_vals = filter(!isnan, df_c.snr)
                println("  ", rpad(cname, 22),
                        rpad(@sprintf("%.1f", mean(df_c.iterations)), 10),
                        rpad(@sprintf("%.4f", mean(df_c.cpu_time)), 10),
                        rpad(length(snr_vals) > 0 ? @sprintf("%.2f", mean(snr_vals)) : "---", 10),
                        @sprintf("%.0f%%", 100*mean(df_c.converged)))
            end
        end
    else
        println("\nPart B: no results (run partB first)")
    end

    println("\nAll results in: $RESULTS_DIR")
end

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = ["all", "parta", "partb", "partc", "benchmark", "latex", "summary", "fresh"]
parts = isempty(ARGS) ? ["all"] : lowercase.(ARGS)

unknown = setdiff(parts, VALID_PARTS)
if !isempty(unknown)
    println("Unknown parts: $(join(unknown, ", "))")
    println("Valid: $(join(VALID_PARTS, ", "))")
    teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
    error("Unknown parts: $(join(unknown, ", "))")
end

# Delete existing checkpoint CSVs if "fresh" requested
if "fresh" in parts
    for csv in [PARTA_CSV, PARTB_CSV]
        if isfile(csv)
            rm(csv)
            println("Deleted checkpoint: $csv")
        end
    end
end

run_all = "all" in parts
run_bench = "benchmark" in parts

println("="^70)
println("COMPRESSED SENSING: IMAGE RECOVERY FROM PARTIAL DWT MEASUREMENTS")
println("="^70)
println()
println("Solvers: $(length(SOLVER_CONFIGS))")
println("  DWT overrides: $CS_DWT_OVERRIDES")
for c in SOLVER_CONFIGS
    println("  $(c.name)")
end
println("\nε=$IMAGE_EPS, rel_change_tol=$IMAGE_REL_TOL (disabled), timeout=$(TIMEOUT)s")
println("maxiter=$MAXITER")
println()

(run_all || run_bench || "parta" in parts) && do_partA()
(run_all || run_bench || "partb" in parts) && do_partB()
(run_all || run_bench || "partc" in parts) && do_partC()
(run_all || "latex" in parts)              && do_latex()
(run_all || "summary" in parts)            && do_summary()

# =============================================================================
# Close logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
