# 70_convergence_history.jl
# Convergence history plots: log₁₀(‖F(xₖ)‖) vs iteration k
#
# Usage:
#   julia --project=. scripts/70_convergence_history.jl           # run everything
#   julia --project=. scripts/70_convergence_history.jl run       # Part A: solve & save CSV
#   julia --project=. scripts/70_convergence_history.jl plot      # Part B: generate PDF plots
#   julia --project=. scripts/70_convergence_history.jl latex     # Part C: print LaTeX figure environments
#
# Design:
#   6 problems (2 per constraint type) × 2 dimensions (n=1000, n=100000) × 6 solvers
#   Starting point: sp04_const2 (x₀ = 2·1)
#   Y-axis: log₁₀(‖F(xₖ)‖), X-axis: iteration k
#   Output: 2 figures (one per dimension), each with 2×3 subplots
#
# Run from jcode/:
#   julia --project=. scripts/70_convergence_history.jl

include("../src/includes.jl")
using Plots

# =============================================================================
# Configuration
# =============================================================================

const DIMS = [100_000]
const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "convergence_history")
const RAW_CSV = joinpath(RESULTS_DIR, "convergence_raw.csv")
const IMGS_DIR = joinpath(@__DIR__, "..", "..", "paper", "imgs")

# 6 representative problems (2 per constraint type)
const PROBLEM_CONSTRUCTORS = [
    # Ball constraints
    ("Exponential-Ball", exponential_ball),
    ("PENALTY1-Ball", penalty1_ball),
    # Box constraints
    ("SmoothSine-Box", smooth_sine_box),
    ("PolynomialI-Box", polynomial_i_box),
    # Triangle constraints
    ("NonsmoothSine-Triangle", nonsmooth_sine_triangle),
    ("ModifiedNonsmoothSine-Triangle", modified_nonsmooth_sine_triangle),
]

# Solver configurations (same 6 as Experiment 1, with tighter ε)
const EPS = 1e-7
const SOLVER_CONFIGS = [
    SolverConfig("MISTTDFPM", (; ε=EPS), MISTTDFPM),
    SolverConfig("IHZIPM", (; ε=EPS), IHZIPM),
    SolverConfig("STTDFPM", (; ε=EPS), STTDFPM),
    SolverConfig("ISTTDFPM", (; ε=EPS), ISTTDFPM),
    SolverConfig("STTDFPM-inexact", (; ε=EPS, proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; ε=EPS, proj_type=:inexact), ISTTDFPM),
]

# Plot styling (matches Experiment 1)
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

# Short display names for legends
const SOLVER_SHORT = ["MISTTDFPM", "IHZIPM", "STTDFPM", "ISTTDFPM",
    "STTDFPM-inex", "ISTTDFPM-inex"]

# Short problem labels for subplot titles
const PROBLEM_SHORT = [
    "Exponential (Ball)",
    "PENALTY1 (Ball)",
    "SmoothSine (Box)",
    "PolynomialI (Box)",
    "NonsmoothSine (Tri)",
    "Mod.NonsmoothSine (Tri)",
]

# =============================================================================
# ARGS dispatch
# =============================================================================

const VALID_PARTS = Set(["all", "run", "plot", "latex"])
parts = isempty(ARGS) ? ["all"] : ARGS
for p in parts
    p ∈ VALID_PARTS || error("Unknown part: $p. Valid: $(join(VALID_PARTS, ", "))")
end
do_all = "all" in parts
do_run = do_all || "run" in parts
do_plot = do_all || "plot" in parts
do_latex = do_all || "latex" in parts

# =============================================================================
# Part A: Run solvers and collect residual histories
# =============================================================================

if do_run
    println("="^70)
    println("Part A: Running convergence history experiments")
    println("="^70)

    mkpath(RESULTS_DIR)

    # Collect all rows for CSV
    rows = NamedTuple{(:solver, :problem, :dimension, :iteration, :residual),Tuple{String,String,Int,Int,Float64}}[]

    for n in DIMS
        println("\n--- Dimension n = $n ---")
        for (prob_name, prob_constructor) in PROBLEM_CONSTRUCTORS
            prob_base = prob_constructor(n)
            C = get_C(prob_base)
            # Use sp04_const2: x₀ = 2·ones(n), projected to be feasible
            x0_raw = 2.0 * ones(n)
            x0 = ensure_feasible(C, x0_raw)
            prob = with_x0(prob_base, x0, "sp04_const2")

            for (si, config) in enumerate(SOLVER_CONFIGS)
                print("  $(config.name) on $(prob_name) (n=$n)... ")
                result = run_single(config, prob; maxiter=MAXITER, track_residuals=true)

                if result.error
                    println("ERROR: $(result.error_msg)")
                    continue
                end

                status = result.converged ? "conv in $(result.iterations) iters" : "NC ($(result.iterations) iters)"
                println(status)

                # Save residual history
                rh = result.residual_history
                if rh !== nothing && !isempty(rh)
                    for (iter_idx, res_val) in enumerate(rh)
                        push!(rows, (; solver=config.name, problem=prob_name,
                            dimension=n, iteration=iter_idx - 1, residual=res_val))
                    end
                end
            end
        end
    end

    # Write CSV
    df = DataFrame(rows)
    CSV.write(RAW_CSV, df)
    println("\nResults saved to: $RAW_CSV")
    println("Total rows: $(nrow(df))")
end

# =============================================================================
# Part B: Generate plots
# =============================================================================

if do_plot
    println("\n" * "="^70)
    println("Part B: Generating convergence history plots")
    println("="^70)

    if !isfile(RAW_CSV)
        error("CSV not found: $RAW_CSV — run Part A first")
    end

    df = CSV.read(RAW_CSV, DataFrame)
    mkpath(RESULTS_DIR)
    mkpath(IMGS_DIR)

    for n in DIMS
        println("\n--- Generating figure for n = $n ---")
        df_dim = filter(r -> r.dimension == n, df)

        # 2×3 subplot layout
        subplots = []
        for (pi, (prob_name, _)) in enumerate(PROBLEM_CONSTRUCTORS)
            df_prob = filter(r -> r.problem == prob_name, df_dim)

            p = plot(;
                title=PROBLEM_SHORT[pi],
                xlabel=pi > 4 ? "Iteration k" : "",
                ylabel=pi ∈ (1, 3, 5) ? "log₁₀ ‖F(xₖ)‖" : "",
                legend=pi == 1 ? :topright : false,
                titlefontsize=9,
                guidefontsize=8,
                tickfontsize=7,
                legendfontsize=6,
            )

            for (si, config) in enumerate(SOLVER_CONFIGS)
                df_solver = filter(r -> r.solver == config.name, df_prob)
                if nrow(df_solver) == 0
                    continue
                end

                sort!(df_solver, :iteration)
                iters = df_solver.iteration
                residuals = df_solver.residual

                # Compute log₁₀, replacing 0 with a small floor
                log_res = log10.(max.(residuals, 1e-16))

                plot!(p, iters, log_res;
                    label=SOLVER_SHORT[si],
                    color=STYLE_COLORS[si],
                    linestyle=STYLE_LS[si],
                    linewidth=STYLE_LW[si],
                )
            end

            # Add horizontal line at ε = 10⁻⁹
            hline!(p, [log10(EPS)]; color=:gray, linestyle=:dot, linewidth=0.8, label="")

            push!(subplots, p)
        end

        fig = plot(subplots...; layout=(2, 3), size=(900, 500), margin=3Plots.mm)

        # Save PDF
        pdf_name = "convergence_n$(n).pdf"
        pdf_path = joinpath(RESULTS_DIR, pdf_name)
        savefig(fig, pdf_path)
        println("  Saved: $pdf_path")

        # Copy to paper/imgs/
        imgs_path = joinpath(IMGS_DIR, pdf_name)
        cp(pdf_path, imgs_path; force=true)
        println("  Copied to: $imgs_path")
    end
end

# =============================================================================
# Part C: Print LaTeX figure environments
# =============================================================================

if do_latex
    println("\n" * "="^70)
    println("Part C: LaTeX figure environments")
    println("="^70)

    # Read CSV for summary info
    if isfile(RAW_CSV)
        df = CSV.read(RAW_CSV, DataFrame)

        println("\n% --- Summary: iterations to convergence ---")
        for n in DIMS
            df_dim = filter(r -> r.dimension == n, df)
            println("% n = $n:")
            for (prob_name, _) in PROBLEM_CONSTRUCTORS
                df_prob = filter(r -> r.problem == prob_name, df_dim)
                for config in SOLVER_CONFIGS
                    df_s = filter(r -> r.solver == config.name, df_prob)
                    if nrow(df_s) > 0
                        max_iter = maximum(df_s.iteration)
                        final_res = df_s.residual[end]
                        conv = final_res < EPS ? "conv" : "NC"
                        @printf("%%   %-20s on %-35s: %4d iters, ‖F‖=%.2e (%s)\n",
                            config.name, prob_name, max_iter, final_res, conv)
                    end
                end
            end
        end
    end

    println("\n% --- LaTeX figure environments ---")
    println(raw"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{imgs/convergence_n100000.pdf}
\caption{Convergence history at $n=100{,}000$:
$\log_{10}\lVert F(x_k)\rVert$ versus iteration~$k$ for six
representative problems. The dashed grey line marks the stopping
tolerance $\varepsilon=10^{-9}$.}
\label{fig:conv_n100000}
\end{figure}
""")
end

println("\nDone.")
