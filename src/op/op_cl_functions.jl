"""
    cl_op(op_dgp, lam, L0, cl_init;
          reps_final, reps_bracket, bracket_step,
          arl_truncation_factor, chart_choice, d, m, ced, ad,
          verbose, cl_tol, seed)

Compute the critical limit `cl` for an EWMA control chart based on ordinal patterns
such that the in-control Average Run Length (ARL) equals `L0`.

The search proceeds in two phases:
1. **Bracketing**: A coarse Monte Carlo estimate (using `reps_bracket` replications)
   steps away from `cl_init` in increments of `bracket_step` until an interval
   `[a, b]` is found where the ARL crosses `L0`.
2. **Refinement**: The ITP root-finding algorithm narrows the bracket to
   within `cl_tol` using full Monte Carlo estimates (`reps_final` replications).
   The bracket is checked with `reps_final` replications first and widened if needed.

Using a fixed `seed` ensures the ARL function behaves smoothly across
evaluations within a single call, which is required for the root finder to
work reliably. With large `reps_final`, the result is accurate regardless of
which seed is used. Pass `seed=nothing` (default) for independent results
across calls, or fix the seed for reproducibility.

# Arguments
- `op_dgp::Union{ContinuousDGPIC,DiscreteDGPIC}`: Data-generating process under the
  in-control distribution.
- `lam`: EWMA smoothing parameter λ ∈ (0, 1].
- `L0`: Target in-control ARL.
- `cl_init`: Initial guess for the critical limit. Does not need to be precise —
  a rough value in the right ballpark is sufficient.

# Keyword Arguments
- `reps_final=10_000`: Replications used during the ITP refinement phase.
- `reps_bracket=1_000`: Replications used during the bracketing phase.
- `bracket_step=0.01`: Step size for the bracketing search.
- `arl_truncation_factor=50`: Individual simulation runs are capped at
  `arl_truncation_factor * L0` steps during bracketing.
- `chart_choice`: Control chart statistic to use. Required. For `Shannon` and
  `ShannonExtropy`, the statistic and the returned limit are in the logarithm base of the
  chart, which must be larger than 1. Both default to base 2 in ComplexityMeasures.jl. Use
  `Shannon(base=exp(1))` for the natural logarithm used in the papers. The limit can only be
  used with the same base in [`monitor_op`](@ref), `arl_op_ic`, and `arl_op_oc`.
- `d::Union{Int,Vector{Int}}=1`: Delay value or vector.
- `m::Int=3`: Pattern length. `RotationalAsymmetry()` and `UpDownScaling()` require `m = 3`,
  and `Persistence()` requires `m ≥ 3`.
- `ced::Bool=false`: Use conditional expected delay?
- `ad::Int=100`: Number of iterations for ced.
- `cl_tol=1e-4`: Absolute convergence tolerance on `cl` for the ITP phase.
- `seed=nothing`: Random seed. The same integer (e.g. `seed=42`) gives the same limit for
  any number of threads. With `nothing`, the seed is drawn from the global random number
  generator. Apart from this draw, the state of the generator is not changed.
- `verbose=false`: If `true`, prints progress information at each evaluation.

# Returns
- `cl::Float64`: The critical limit achieving an in-control ARL of `L0`.

# Example
```julia
op_dgp = ContinuousDGPIC(Normal(0, 1))
cl = cl_op(op_dgp, 0.1, 370.0, 0.24; chart_choice=Persistence(), seed=42)
```
"""
function cl_op(
    op_dgp, lam, L0, cl_init;
    reps_final=10_000,
    reps_bracket=1_000,
    bracket_step=0.01,
    arl_truncation_factor=50,
    chart_choice,
    d=1,
    m=3,
    ced=false,
    ad=100,
    verbose=false,
    cl_tol=1e-4,
    seed=nothing
)
    # Shannon and ShannonExtropy signal below the limit, so the ARL decreases in cl.
    lower_sided = chart_choice isa Union{Shannon,ShannonExtropy}

    return _search_cl(
        L0, cl_init;
        reps_final, reps_bracket, bracket_step, arl_truncation_factor, verbose, cl_tol, seed, lower_sided
    ) do cl, reps, rl_max
        arl_op_ic(
            op_dgp, lam, cl, reps;
            chart_choice=chart_choice, d=d, m=m, ced=ced, ad=ad,
            rl_max=rl_max
        )
    end
end
