"""
    cl_sop_bp_bootstrap(data::Array{T,3}, lam, L0, cl_init, w;
                        reps_final, reps_bracket, bracket_step,
                        arl_truncation_factor, chart_choice, refinement,
                        verbose, cl_tol, seed) where {T<:Real}

Compute the critical limit `cl` for a BP-EWMA-SOP control chart using a
bootstrap approach, such that the in-control ARL equals `L0`.

Relative type frequencies are pre-computed once from `data` before the
search, so all ARL evaluations reuse the same empirical distribution.

The simulated chart starts at the mean type frequencies of `data`, and its statistic is
centered at the value for these frequencies. A chart with this limit must do the same.
Pass the same images as `phase1` to [`monitor_sop_bp`](@ref), see the example. Without `phase1`, the
chart starts at the values for spatially independent images and usually signals at once.
Images with ties need noise. Add it to `data` before the call and use the same array for
`phase1`.

The search proceeds in two phases:
1. **Bracketing**: A coarse Monte Carlo estimate (using `reps_bracket` replications)
   steps away from `cl_init` in increments of `bracket_step` until an interval
   `[a, b]` is found where the ARL crosses `L0`.
2. **Refinement**: The ITP root-finding algorithm narrows the bracket to
   within `cl_tol` using full Monte Carlo estimates (`reps_final` replications).
   The bracket is checked with `reps_final` replications first and widened if needed.

Using a fixed `seed` ensures the ARL function behaves smoothly across
evaluations within a single call. With large `reps_final`, the result is accurate
regardless of which seed is used. Pass `seed=nothing` (default) for independent
results across calls, or fix the seed for reproducibility.

# Arguments
- `data::Array{T,3}`: 3D array of images used to compute the empirical
  relative type frequencies for bootstrapping.
- `lam`: EWMA smoothing parameter λ ∈ (0, 1].
- `L0`: Target in-control ARL.
- `cl_init`: Initial guess for the critical limit.
- `w`: Window size for the BP-statistic.

# Keyword Arguments
- `reps_final=10_000`: Replications used during the ITP refinement phase.
- `reps_bracket=1_000`: Replications used during the bracketing phase.
- `bracket_step=0.001`: Step size for the bracketing search.
- `arl_truncation_factor=50`: Individual simulation runs are capped at
  `arl_truncation_factor * L0` steps during bracketing.
- `chart_choice=TauTilde()`: Control chart statistic to use.
- `refinement=OrdinaryType()`: SOP classification; a `RefinedType` applies a refined chart computation.
- `cl_tol=1e-4`: Absolute convergence tolerance on `cl` for the ITP phase.
- `seed=nothing`: Random seed. The same integer (e.g. `seed=42`) gives the same limit for
  any number of threads. With `nothing`, the seed is drawn from the global random number
  generator. Apart from this draw, the state of the generator is not changed.
- `verbose=false`: If `true`, prints progress information at each evaluation.

# Returns
- `cl::Float64`: The critical limit achieving an in-control ARL of `L0`.

# Example
```julia
# The limits of Box-Pierce type charts are small and need a small step and tolerance.
phase1 = randn(20, 20, 500)
cl = cl_sop_bp_bootstrap(phase1, 0.1, 370.0, 0.001, 3;
  bracket_step=0.0001, cl_tol=1e-6, seed=42)

# Monitor new images with this limit
images = randn(20, 20, 40)
res = monitor_sop_bp(images, 0.1, cl, 3; phase1=phase1)
```
"""
function cl_sop_bp_bootstrap(
    data::Array{T,3}, lam, L0, cl_init, w;
    reps_final=10_000,
    reps_bracket=1_000,
    bracket_step=0.001,
    arl_truncation_factor=50,
    chart_choice=TauTilde(),
    refinement=OrdinaryType(),
    verbose=false,
    cl_tol=1e-4,
    seed=nothing
) where {T<:Real}

    # Pre-compute relative type frequencies once from data.
    p_array = compute_p_array_sop_bp(data, w; chart_choice=chart_choice, refinement=refinement)

    return _search_cl(
        L0, cl_init;
        reps_final, reps_bracket, bracket_step, arl_truncation_factor, verbose, cl_tol, seed
    ) do cl, reps, rl_max
        arl_sop_bp_bootstrap(
            p_array, lam, cl, w, reps;
            chart_choice=chart_choice, rl_max=rl_max
        )
    end
end
