# benchmark.jl
# Shared benchmarking infrastructure for parameter tuning
#
# Provides: SolverConfig, BenchmarkResult, run_single, run_benchmark,
#           safe_all_problems, latin_hypercube, shifted_geometric_mean,
#           save_results, validate_params
#
# NOTE: Dependencies loaded via deps.jl

# =============================================================================
# Data structures
# =============================================================================

"""
    SolverConfig(name, kwargs)

Named parameter configuration for constructing MISTTDFPM solvers.
`kwargs` is a NamedTuple of keyword arguments passed to the MISTTDFPM constructor.

# Examples
```julia
SolverConfig("default", (;))                     # all defaults
SolverConfig("low-inertia", (; λ=0.3))           # override λ only
SolverConfig("aggressive-ls", (; ρ=0.7, σ=0.01)) # override line search
```
"""
struct SolverConfig
    name::String
    kwargs::NamedTuple
end

"""
    BenchmarkResult

Result of running a single solver configuration on a single problem.
"""
struct BenchmarkResult
    config_name::String
    problem_name::String
    dimension::Int
    iterations::Int
    converged::Bool
    final_residual::Float64
    fw_iterations::Int
    error::Bool
    error_msg::String
end

# =============================================================================
# Core benchmarking functions
# =============================================================================

"""
    run_single(config::SolverConfig, prob::Problem; maxiter=5000, stag_window=50, stag_tol=0.99, div_factor=1e6) -> BenchmarkResult

Run a single solver configuration on a single problem.
Handles all edge cases (AssertionError, non-convergence, unexpected exceptions).

Early termination is passed through to `solve()`:
- Stagnation: residual hasn't improved by `stag_tol` over `stag_window` iterations.
- Divergence: residual exceeds `div_factor` times the initial residual.
"""
function run_single(config::SolverConfig, prob::Problem; maxiter=5000, stag_window=50, stag_tol=0.99, div_factor=1e6)
    pname = get_name(prob)
    n = get_dimension(prob)
    try
        F = get_F(prob)
        C = get_C(prob)
        x0 = get_x0(prob)

        solver = MISTTDFPM(F, C; x0=x0, config.kwargs...)
        reset(solver.it)
        x, k, converged = solve(solver; maxiter=maxiter, stag_window=stag_window, stag_tol=stag_tol, div_factor=div_factor)

        final_res = (x !== nothing) ? norm(F(x)) : NaN
        fw_iters = value(solver.it)

        return BenchmarkResult(config.name, pname, n, k, converged, final_res, fw_iters, false, "")
    catch e
        return BenchmarkResult(config.name, pname, n, -1, false, NaN, 0, true, sprint(showerror, e))
    end
end

"""
    run_benchmark(configs, problems_by_dim; maxiter=5000, show_progress=true) -> DataFrame

Run all configurations across all problems at all dimensions.

# Arguments
- `configs`: `Vector{SolverConfig}`
- `problems_by_dim`: iterable of `(n, Vector{Problem})` pairs
- `maxiter`: maximum iterations per solve
- `show_progress`: show ProgressMeter bar

Returns a DataFrame with one row per (config, problem, dimension) triple.
"""
function run_benchmark(configs, problems_by_dim; maxiter=5000, show_progress=true)
    total = sum(length(configs) * length(probs) for (_, probs) in problems_by_dim)
    results = BenchmarkResult[]
    sizehint!(results, total)

    p = show_progress ? Progress(total; desc="Benchmarking: ", showspeed=true) : nothing
    n_conv = 0
    n_fail = 0
    n_err  = 0
    dim_idx = 0
    n_dims = length(collect(problems_by_dim))

    for (n, probs) in problems_by_dim
        dim_idx += 1
        dim_done = 0
        dim_total = length(probs) * length(configs)

        for prob in probs
            for config in configs
                result = run_single(config, prob; maxiter=maxiter)
                push!(results, result)
                dim_done += 1

                if result.error
                    n_err += 1
                elseif result.converged
                    n_conv += 1
                else
                    n_fail += 1
                end

                if show_progress
                    status = result.error ? "ERR" :
                             result.converged ? "$(result.iterations)it ‖F‖=$(@sprintf("%.1e", result.final_residual))" :
                             "NC (‖F‖=$(@sprintf("%.1e", result.final_residual)))"
                    done = n_conv + n_fail + n_err
                    conv_pct = done > 0 ? @sprintf("%.0f%%", 100.0 * n_conv / done) : "—"
                    next!(p; showvalues=[
                        (:dimension, "n=$n  ($dim_idx/$n_dims dims, $dim_done/$dim_total in current)"),
                        (:config, config.name),
                        (:problem, get_name(prob)),
                        (:last_result, status),
                        (:tally, "$(n_conv) conv ($conv_pct), $(n_fail) NC, $(n_err) err / $(done) total"),
                    ])
                end
            end
        end
    end

    DataFrame(
        config     = [r.config_name for r in results],
        problem    = [r.problem_name for r in results],
        dimension  = [r.dimension for r in results],
        iterations = [r.iterations for r in results],
        converged  = [r.converged for r in results],
        residual   = [r.final_residual for r in results],
        fw_iters   = [r.fw_iterations for r in results],
        error      = [r.error for r in results],
        error_msg  = [r.error_msg for r in results],
    )
end

# =============================================================================
# Problem collection helpers
# =============================================================================

"""
    safe_all_problems(n; skip_triangle_above=500)

Like `all_problems(n)` but filters out problems where x0 is not in C
(e.g., ModifiedTridiagonal-Triangle) and skips HPolyhedron-based problems
above the given dimension threshold to avoid excessive computation time.
"""
function safe_all_problems(n; skip_triangle_above=500)
    probs = Problem[]
    for prob in all_problems(n)
        # Skip triangle/HPolyhedron problems at high dimension
        if n > skip_triangle_above && occursin("Triangle", get_name(prob))
            continue
        end
        # Skip problems where x0 is not in C
        try
            x0 = get_x0(prob)
            C = get_C(prob)
            if x0 ∈ C
                push!(probs, prob)
            end
        catch
            # Skip problems that error on membership check
        end
    end
    return probs
end

# =============================================================================
# Latin Hypercube Sampling
# =============================================================================

"""
    latin_hypercube(N, ranges; seed=42)

Generate N Latin Hypercube samples over the given parameter ranges.

# Arguments
- `N`: number of samples
- `ranges`: Vector of `(lo, hi)` tuples, one per parameter

Returns: Matrix of size `(N, length(ranges))`
"""
function latin_hypercube(N, ranges; seed=42)
    rng = Random.MersenneTwister(seed)
    d = length(ranges)
    samples = zeros(N, d)

    for j in 1:d
        lo, hi = ranges[j]
        perm = randperm(rng, N)
        for i in 1:N
            u = (perm[i] - 1 + rand(rng)) / N
            samples[i, j] = lo + u * (hi - lo)
        end
    end

    return samples
end

# =============================================================================
# Aggregation and I/O utilities
# =============================================================================

"""
    shifted_geometric_mean(values; shift=1.0)

Compute shifted geometric mean: exp(mean(log.(v .+ shift))) - shift.
Standard approach for aggregating iteration counts across problems.
"""
function shifted_geometric_mean(values; shift=1.0)
    shifted = values .+ shift
    exp(mean(log.(shifted))) - shift
end

"""
    save_results(df::DataFrame, dir::String, basename::String)

Save DataFrame as CSV. Creates the directory if it doesn't exist.
Returns the CSV file path.
"""
function save_results(df::DataFrame, dir::String, basename::String)
    mkpath(dir)
    csv_path = joinpath(dir, basename * ".csv")
    CSV.write(csv_path, df)
    println("Results saved to: $csv_path")
    return csv_path
end

# =============================================================================
# Parameter validation
# =============================================================================

"""
    validate_params(kwargs::NamedTuple) -> Bool

Check that a parameter combination satisfies MISTTDFPM constructor assertions.
"""
function validate_params(kwargs::NamedTuple)
    ρ = get(kwargs, :ρ, 0.5)
    θ̄ = get(kwargs, :θ̄, 0.4)
    t̄ = get(kwargs, :t̄, 0.5)
    α_min = get(kwargs, :α_min, 0.1)
    α_max = get(kwargs, :α_max, 10.0)

    return (0 < ρ < 1) && (0 < θ̄ < 0.5) && (0 < t̄ < 1) && (α_min < α_max)
end

# =============================================================================
# Logging setup helper
# =============================================================================

"""
    setup_logging(script_name::String)

Set up tee logging to results/logs/log_<script_name>_<timestamp>.txt.
Returns `(logpath, original_stdout, rd, wr, tee_task, logfile)`.

Call `teardown_logging(original_stdout, rd, wr, tee_task, logfile)` when done.
"""
function setup_logging(script_name::String)
    logdir = joinpath(@__DIR__, "..", "results", "logs")
    mkpath(logdir)

    timestamp = Dates.format(Dates.now(), "yyyymmdd_HHMMss")
    logpath = joinpath(logdir, "log_$(script_name)_$(timestamp).txt")
    logfile = open(logpath, "w")
    original_stdout = stdout

    rd, wr = redirect_stdout()
    tee_task = @async begin
        try
            while !eof(rd)
                data = readavailable(rd)
                write(original_stdout, data)
                write(logfile, data)
                flush(original_stdout)
                flush(logfile)
            end
        catch
        end
    end

    println("Log file: $logpath")
    println("Timestamp: $timestamp")
    println()

    return (logpath, original_stdout, rd, wr, tee_task, logfile)
end

"""
    teardown_logging(original_stdout, rd, wr, tee_task, logfile, logpath)

Close the tee logging setup.
"""
function teardown_logging(original_stdout, rd, wr, tee_task, logfile, logpath)
    flush(stdout)
    redirect_stdout(original_stdout)
    close(wr)
    wait(tee_task)
    close(rd)
    flush(logfile)
    close(logfile)
    println("Log saved to: $logpath")
end
