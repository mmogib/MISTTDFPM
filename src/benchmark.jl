# benchmark.jl
# Shared benchmarking infrastructure for parameter tuning
#
# Provides: SolverConfig, BenchmarkResult, run_single, run_benchmark,
#           safe_all_problems, latin_hypercube, shifted_geometric_mean,
#           save_results, print_config_summary, print_benchmark_summary,
#           build_profile_matrices, validate_params
#
# NOTE: Dependencies loaded via deps.jl

# =============================================================================
# Data structures
# =============================================================================

"""
    SolverConfig(name, kwargs, [constructor])

Named parameter configuration for constructing solvers.

`kwargs` is a NamedTuple of keyword arguments passed to the constructor.
`constructor` is a callable `(F, C; x0, kwargs...) -> solver`; defaults to `MISTTDFPM`.

# Examples
```julia
SolverConfig("default", (;))                           # MISTTDFPM with defaults
SolverConfig("low-inertia", (; λ=0.3))                 # MISTTDFPM, override λ
SolverConfig("IHZIPM", (;), IHZIPM)                    # IHZIPM with paper defaults
SolverConfig("STTDFPM", (;), STTDFPM)                  # STTDFPM with paper defaults
SolverConfig("ISTTDFPM", (; t̄=0.2), ISTTDFPM)          # ISTTDFPM, override t̄
```
"""
struct SolverConfig
    name::String
    kwargs::NamedTuple
    constructor::Any      # (F, C; x0, kwargs...) -> solver
end

# Backward-compatible: defaults to MISTTDFPM
SolverConfig(name::String, kwargs::NamedTuple) = SolverConfig(name, kwargs, MISTTDFPM)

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
    cpu_time::Float64
    f_evals::Int
    mean_ls_bt::Float64
    max_ls_bt::Int
    mean_step_size::Float64
    error::Bool
    error_msg::String
    residual_history::Union{Nothing, Vector{Float64}}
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
function run_single(config::SolverConfig, prob::Problem; maxiter=5000, stag_window=50, stag_tol=0.99, div_factor=1e6, timeout=0.0, rel_change_tol=0.0, track_residuals=false)
    pname = get_name(prob)
    n = get_dimension(prob)
    try
        F = get_F(prob)
        C = get_C(prob)
        x0 = get_x0(prob)

        solver = config.constructor(F, C; x0=x0, config.kwargs...)
        reset(solver.it)
        reset(solver.f_evals)
        elapsed = @elapsed begin
            x, k, converged, res_hist = solve(solver; maxiter=maxiter, stag_window=stag_window, stag_tol=stag_tol, div_factor=div_factor, timeout=timeout, rel_change_tol=rel_change_tol, track_residuals=track_residuals)
        end

        final_res = (x !== nothing) ? norm(F(x)) : NaN
        fw_iters = value(solver.it)
        n_fevals = value(solver.f_evals)
        ls_stats = ls_summary(solver.ls_tracker)

        return BenchmarkResult(config.name, pname, n, k, converged, final_res, fw_iters, elapsed, n_fevals,
                               ls_stats.mean_bt, ls_stats.max_bt, ls_stats.mean_step, false, "", res_hist)
    catch e
        return BenchmarkResult(config.name, pname, n, -1, false, NaN, 0, 0.0, 0, 0.0, 0, 0.0, true, sprint(showerror, e), nothing)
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
function run_benchmark(configs, problems_by_dim; maxiter=5000, show_progress=true, timeout=0.0, rel_change_tol=0.0)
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
                result = run_single(config, prob; maxiter=maxiter, timeout=timeout, rel_change_tol=rel_change_tol)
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
                             result.converged ? "$(result.iterations)it $(result.f_evals)fev ‖F‖=$(@sprintf("%.1e", result.final_residual))" :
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
        cpu_time   = [r.cpu_time for r in results],
        f_evals    = [r.f_evals for r in results],
        mean_ls_bt = [r.mean_ls_bt for r in results],
        max_ls_bt  = [r.max_ls_bt for r in results],
        mean_step  = [r.mean_step_size for r in results],
        error      = [r.error for r in results],
        error_msg  = [r.error_msg for r in results],
    )
end

# =============================================================================
# Problem collection helpers
# =============================================================================

"""
    safe_all_problems(n)

Like `all_problems(n)` but filters out problems where x0 is not in C
(e.g., ModifiedTridiagonal-Triangle where x0=ones(n) violates ∑x ≤ 1).
"""
function safe_all_problems(n)
    probs = Problem[]
    for prob in all_problems(n)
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
    rng = Random.Xoshiro(seed)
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
# Reporting and profile-matrix helpers
# =============================================================================

"""
    print_config_summary(configs, problems_by_dim)

Print solver configuration names/kwargs and problem counts per dimension.
"""
function print_config_summary(configs, problems_by_dim)
    println("Solver configurations: $(length(configs))")
    for c in configs
        println("  $(c.name): $(c.kwargs)")
    end
    println()
    println("Problems per dimension:")
    for (n, probs) in problems_by_dim
        println("  n=$n: $(length(probs)) problems")
    end
    println()
end

"""
    print_benchmark_summary(df)

Print a formatted summary table grouped by config: convergence rate,
mean iterations, and mean FW iterations.
"""
function print_benchmark_summary(df)
    println("\n--- Summary per configuration ---")
    summary = combine(
        groupby(filter(:error => !, df), :config),
        :converged => mean => :conv_rate,
        :iterations => (x -> mean(x[x.>=0])) => :mean_iters,
        :fw_iters => (x -> mean(x[x.>=0])) => :mean_fw_iters,
        :f_evals => (x -> mean(x[x.>=0])) => :mean_fevals,
        :mean_ls_bt => mean => :mean_bt,
        :max_ls_bt => maximum => :max_bt,
        :mean_step => mean => :mean_step,
        :cpu_time => (x -> mean(x[x.>=0])) => :mean_cpu,
    )
    sort!(summary, :mean_iters)

    println("  ", rpad("Config", 25), rpad("ConvRate", 10), rpad("MeanIters", 12),
            rpad("MeanFW", 10), rpad("MeanFev", 12), rpad("MeanBT", 10),
            rpad("MaxBT", 8), rpad("MeanStep", 12), "MeanCPU(s)")
    println("  ", "-"^110)
    for row in eachrow(summary)
        println("  ",
            rpad(row.config, 25),
            rpad(@sprintf("%.2f", row.conv_rate), 10),
            rpad(@sprintf("%.1f", row.mean_iters), 12),
            rpad(@sprintf("%.1f", row.mean_fw_iters), 10),
            rpad(@sprintf("%.1f", row.mean_fevals), 12),
            rpad(@sprintf("%.1f", row.mean_bt), 10),
            rpad(string(row.max_bt), 8),
            rpad(@sprintf("%.4f", row.mean_step), 12),
            @sprintf("%.4f", row.mean_cpu))
    end
end

"""
    build_profile_matrices(df, configs; maxiter=10000)

Pivot the benchmark DataFrame into matrices (problems × solvers) for iterations,
FW iterations, F-evaluations, and CPU time, with non-converged entries filled
with `maxiter` (or `max_cpu` for CPU time).

Returns `(T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names)`.
"""
function build_profile_matrices(df, configs; maxiter=10000)
    df = copy(df)
    df.problem_id = df.problem .* "_n" .* string.(df.dimension)

    problem_ids = unique(df.problem_id)
    config_names = [c.name for c in configs]
    n_problems = length(problem_ids)
    n_configs = length(config_names)

    println("\nPerformance matrix: $n_problems problems × $n_configs solvers")

    T_iters = fill(Float64(maxiter), n_problems, n_configs)
    T_fw    = fill(Float64(maxiter), n_problems, n_configs)
    T_feval = fill(Float64(maxiter), n_problems, n_configs)
    # For CPU time, use the max observed time among converged solves as penalty
    max_cpu = maximum(df[df.converged .& .!df.error, :cpu_time]; init=1.0)
    T_cpu   = fill(2.0 * max_cpu, n_problems, n_configs)

    for (j, cname) in enumerate(config_names)
        for (i, pid) in enumerate(problem_ids)
            rows = filter(r -> r.config == cname && r.problem_id == pid, df)
            if nrow(rows) == 1 && rows.converged[1] && !rows.error[1]
                T_iters[i, j] = Float64(rows.iterations[1])
                T_fw[i, j]    = Float64(rows.fw_iters[1])
                T_feval[i, j] = Float64(rows.f_evals[1])
                T_cpu[i, j]   = Float64(rows.cpu_time[1])
            end
        end
    end

    # Save T matrix as CSV
    T_df = DataFrame(T_iters, Symbol.(config_names))
    insertcols!(T_df, 1, :problem_id => problem_ids)

    return (T_iters, T_fw, T_feval, T_cpu, T_df, problem_ids, config_names)
end

# =============================================================================
# Parameter validation
# =============================================================================

"""
    validate_params(kwargs::NamedTuple) -> Bool

Check that a parameter combination satisfies MISTTDFPM constructor assertions.
Supports both Algorithm 1 and Algorithm 2 parameter constraints.
"""
function validate_params(kwargs::NamedTuple)
    ρ = get(kwargs, :ρ, 0.549)
    θ̄ = get(kwargs, :θ̄, 0.15)
    α_min = get(kwargs, :α_min, 4.31)
    α_max = get(kwargs, :α_max, 10.0)
    ξ̄ = get(kwargs, :ξ̄, 0.418)
    γ_proj = get(kwargs, :γ_proj, 1.5)
    dir_type = get(kwargs, :dir_type, :AF)

    ok = (0 < ρ < 1) && (0 < θ̄ < 0.5) && (α_min < α_max)
    # Convergence constraint: γ < 2/(2θ̄+1)
    ok = ok && (γ_proj < 2 / (2θ̄ + 1))
    if dir_type ∈ (:AF, :hybrid_spectral, :AF_reg)
        ok = ok && (0 < ξ̄ < 1) && (α_min - (1 + ξ̄)^2 / 4 > 0)
    end
    return ok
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
