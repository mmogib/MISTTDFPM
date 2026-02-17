# 60_traffic_application.jl
# Traffic Assignment Problem — Lo & Chen (2000) 5-node network
#
# Solves the UE traffic assignment via NCP reformulation F(ν) = 0
# using MISTTDFPM and reference solvers.
#
# Two scenarios:
#   1. Additive path costs (standard UE)
#   2. Non-additive: 5-unit extra on Path 4 (links 2-3-5)
#
# Decision variable: ν = (f₁, f₂, f₃, f₄, π¹, π²) ∈ R⁶₊
#
# Run from jcode/:
#   julia --project=. scripts/60_traffic_application.jl

include("../src/includes.jl")

# =============================================================================
# Logging
# =============================================================================

logpath, _orig_stdout, _rd, _wr, _tee_task, _logfile =
    setup_logging("traffic_application")

# =============================================================================
# Configuration
# =============================================================================

const MAXITER = 5000
const RESULTS_DIR = joinpath(@__DIR__, "..", "results", "traffic")
mkpath(RESULTS_DIR)

# Solver configurations
const CONFIGS = [
    SolverConfig("MISTTDFPM", (;), MISTTDFPM),
    SolverConfig("IHZIPM", (;), IHZIPM),
    SolverConfig("STTDFPM", (;), STTDFPM),
    SolverConfig("STTDFPM-inexact", (; proj_type=:inexact), STTDFPM),
    SolverConfig("ISTTDFPM", (;), ISTTDFPM),
    SolverConfig("ISTTDFPM-inexact", (; proj_type=:inexact), ISTTDFPM),
]

# Known solutions from Lo & Chen (2000)
const KNOWN_SOLUTIONS = Dict(
    "Traffic-Additive"    => [2.52, 12.48, 4.09, 14.66, 53.87, 38.65],
    "Traffic-NonAdditive" => [0.00, 15.00, 13.63, 5.12, 50.33, 40.10],
)

# Variable labels
const VAR_LABELS = ["f₁", "f₂", "f₃", "f₄", "π¹", "π²"]

# =============================================================================
# Helper: compute link flows and path costs from solution
# =============================================================================

function report_solution(name, ν)
    f = ν[1:4]
    π1, π2 = ν[5], ν[6]

    # Link flows
    link_flows = TA_DELTA * f

    # BPR link costs
    t = [_ta_bpr(link_flows[a], TA_LINKS[a, 1], TA_LINKS[a, 2]) for a in 1:5]

    # Path costs
    μ = TA_DELTA_T * t

    println("  Solution ν:")
    for i in 1:6
        println("    $(VAR_LABELS[i]) = $(round(ν[i]; digits=4))")
    end
    println("  Link flows: ", join([round(v; digits=2) for v in link_flows], ", "))
    println("  Link costs: ", join([round(v; digits=2) for v in t], ", "))
    println("  Path costs: μ = ", join([round(v; digits=2) for v in μ], ", "))
    println("  Min OD costs: π¹=$(round(π1; digits=2)), π²=$(round(π2; digits=2))")

    if haskey(KNOWN_SOLUTIONS, name)
        ν_star = KNOWN_SOLUTIONS[name]
        err = norm(ν .- ν_star)
        println("  ‖ν - ν*‖ = $(round(err; digits=6))")
    end
end

# =============================================================================
# Run experiments
# =============================================================================

problems = traffic_problems()

println("="^70)
println("TRAFFIC ASSIGNMENT PROBLEM — Lo & Chen (2000)")
println("="^70)
println()
println("Network: 5 nodes, 5 links, 2 OD pairs, 4 paths")
println("OD demands: (1,5)=15.0, (2,5)=18.75")
println("Solvers: ", join([c.name for c in CONFIGS], ", "))
println()

# Collect results for summary table
results = []

for prob in problems
    println("="^70)
    println("Scenario: $(prob.name)")
    println("="^70)

    if haskey(KNOWN_SOLUTIONS, prob.name)
        println("Known solution: ν* = ", KNOWN_SOLUTIONS[prob.name])
    end
    println()

    for cfg in CONFIGS
        print("  $(cfg.name)... ")

        try
            solver = cfg.constructor(prob.F, prob.C; cfg.kwargs..., x0=copy(prob.x0))
            x, k, converged = solve(solver; maxiter=MAXITER, verbose=false)

            residual = norm(prob.F(x))
            fev = solver.f_evals.value

            if converged
                println("✓ converged in $k iterations (‖F‖=$(round(residual; sigdigits=3)), fevals=$fev)")
                report_solution(prob.name, x)
            else
                println("✗ did not converge after $k iterations (‖F‖=$(round(residual; sigdigits=3)))")
            end

            push!(results, (;
                scenario=prob.name,
                solver=cfg.name,
                converged=converged,
                iterations=k,
                residual=residual,
                fevals=fev,
                solution=converged ? x : nothing
            ))
        catch e
            println("ERROR: $e")
            push!(results, (;
                scenario=prob.name,
                solver=cfg.name,
                converged=false,
                iterations=-1,
                residual=NaN,
                fevals=0,
                solution=nothing
            ))
        end
        println()
    end
end

# =============================================================================
# Summary table
# =============================================================================

println()
println("="^70)
println("SUMMARY")
println("="^70)
println()

for scenario in ["Traffic-Additive", "Traffic-NonAdditive"]
    println("--- $scenario ---")
    @printf("  %-20s  %5s  %5s  %8s  %8s\n", "Solver", "Conv", "Iters", "‖F(ν)‖", "F-evals")
    @printf("  %s\n", "-"^55)
    for r in filter(x -> x.scenario == scenario, results)
        conv_str = r.converged ? "✓" : "✗"
        iter_str = r.iterations >= 0 ? string(r.iterations) : "ERR"
        @printf("  %-20s  %5s  %5s  %8.2e  %8d\n",
            r.solver, conv_str, iter_str, r.residual, r.fevals)
    end
    println()
end

# =============================================================================
# Save results
# =============================================================================

# CSV summary
df = DataFrame(
    Scenario = [r.scenario for r in results],
    Solver = [r.solver for r in results],
    Converged = [r.converged for r in results],
    Iterations = [r.iterations for r in results],
    Residual = [r.residual for r in results],
    FEvals = [r.fevals for r in results],
)
CSV.write(joinpath(RESULTS_DIR, "traffic_results.csv"), df)
println("Results saved to: $(joinpath(RESULTS_DIR, "traffic_results.csv"))")

# =============================================================================
# Cleanup logging
# =============================================================================

teardown_logging(_orig_stdout, _rd, _wr, _tee_task, _logfile, logpath)
