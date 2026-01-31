# includes.jl
# Entry point - includes all source files in correct order
#
# Usage: include("src/includes.jl")

# 1. Dependencies (packages)
include("deps.jl")

# 2. Inexact projection (Frank-Wolfe method)
include("conditionalGradient.jl")

# 3. Direction computation (inertial + spectral three-term)
include("direction.jl")

# 4. Line search
include("linesearch.jl")

# 5. Main algorithm
include("MISTTDFPM.jl")

# 5b. Exact projection helper (for STTDFPM/ISTTDFPM)
include("exact_projection.jl")

# 5c. Reference algorithms
include("IHZIPM.jl")
include("ISTTDFPM.jl")

# 6. Test problems
include("problems.jl")

# 7. Benchmarking utilities
include("benchmark.jl")
