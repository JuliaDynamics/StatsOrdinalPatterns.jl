# Search for the control limit that gives a target in-control ARL, shared by all `cl_*`
# functions.

# Number of times the bracket is widened if it does not hold with `reps_final` replications.
const _MAX_WIDENING_STEPS = 20

# Return the control limit for which the in-control ARL equals `L0`. `arl(cl, reps, rl_max)`
# returns the simulated `(ARL, standard error)` for the limit `cl`.
#
# `lower_sided=true` is for charts that signal below the limit, whose ARL decreases in `cl`.
#
# Every evaluation starts from the same random numbers, so `arl` is a deterministic function
# of `cl`. The state of the global random number generator is restored at the end.
function _search_cl(
  arl, L0, cl_init;
  reps_final, reps_bracket, bracket_step, arl_truncation_factor, verbose, cl_tol, seed,
  lower_sided::Bool=false
)
  # Random.seed! rejects negative seeds on Julia 1.10, hence UInt64. The state is saved after
  # this draw. Otherwise, two calls in a row would use the same seed.
  seed = isnothing(seed) ? rand(UInt64) : seed
  rng_state = copy(Random.default_rng())

  # ARL(cl) - L0. The values are stored because the check of the bracket and the root finder
  # both need the ARL at the ends of the bracket.
  evaluated = Dict{Tuple{Float64,Int,Int},Float64}()
  function arl_diff(cl, reps, rl_max)
    return get!(evaluated, (cl, reps, rl_max)) do
      Random.seed!(seed)
      res = arl(cl, reps, rl_max)
      if verbose
        println("  cl = ", round(cl, digits=6), " | ARL = ", round(res[1], digits=4))
      end
      res[1] - L0
    end
  end

  try
    bracket = _find_bracket(arl_diff, L0, cl_init;
      reps_bracket, bracket_step, arl_truncation_factor, verbose, lower_sided)

    if verbose
      println("\n" * "="^60)
      println(" STEP 2: Root Finding via ITP")
      println(" reps = $reps_final | no truncation | tolerance = $cl_tol")
      println("="^60)
    end
    final_diff(cl) = arl_diff(cl, reps_final, typemax(Int))
    bracket = _check_bracket(final_diff, bracket, L0; reps_final, bracket_step, verbose, lower_sided)

    # The limit is an end of the bracket if the ARL there is exactly L0.
    for cl in bracket
      iszero(final_diff(cl)) && return cl
    end
    return find_zero(final_diff, bracket, Roots.ITP(), xatol=cl_tol, verbose=verbose)
  finally
    copy!(Random.default_rng(), rng_state)
  end
end

# Step 1: find an interval that contains the limit, using few replications and truncated runs.
function _find_bracket(
  arl_diff, L0, cl_init;
  reps_bracket, bracket_step, arl_truncation_factor, verbose, lower_sided
)
  # Cap ARL runs to avoid wasting replications far from the root.
  trunc_val = round(Int, arl_truncation_factor * L0) # rl_max must be an Int
  cap_val = trunc_val / 10
  coarse_diff(cl) = arl_diff(cl, reps_bracket, trunc_val)

  if verbose
    println("\n" * "="^60)
    println(" STEP 1: Bracket Search")
    println(" reps = $reps_bracket | truncation cap = $trunc_val | step size = $bracket_step")
    println("="^60)
  end

  a = cl_init
  f_a = coarse_diff(a)

  # If cl_init hits the truncation cap, shift down until we get a real ARL estimate.
  if !lower_sided && f_a >= cap_val
    if verbose
      println("  [!] cl_init hits truncation cap. Shifting down:")
    end
    while f_a >= cap_val
      a -= bracket_step
      f_a = coarse_diff(a)
      if verbose
        println("      → cl = ", round(a, digits=6), " | ARL - L0 = ", round(f_a, digits=4), " (cap = $cap_val)")
      end
    end
  end

  # The ARL increases in cl, except for lower-sided charts.
  direction = (f_a < 0) == lower_sided ? -1.0 : 1.0
  b = a + direction * bracket_step
  f_b = coarse_diff(b)

  search_iter = 0
  while f_a * f_b > 0
    b += direction * bracket_step
    f_b = coarse_diff(b)
    search_iter += 1
    if search_iter > 100
      error("Could not find a bracket. Check if cl_init is reasonable.")
    end
  end

  if verbose
    println("-"^60)
    println(" Bracket found: [", round(min(a, b), digits=6), ", ", round(max(a, b), digits=6), "]")
    println("-"^60)
  end
  return (min(a, b), max(a, b))
end

# The bracket was found with `reps_bracket` replications. With `reps_final` replications, the
# ARL at an end close to the limit can be on the other side of `L0`. The bracket is then
# moved by `bracket_step` until the ARL crosses `L0`.
function _check_bracket(
  final_diff, bracket, L0;
  reps_final, bracket_step, verbose, lower_sided
)
  a, b = bracket
  for step in 0:_MAX_WIDENING_STEPS
    f_a, f_b = final_diff(a), final_diff(b)
    f_a * f_b <= 0 && return (a, b)
    step == _MAX_WIDENING_STEPS && break

    # Both ARLs are too small or both are too large, so one end is still a valid bound.
    a, b = (f_a < 0) == lower_sided ? (a - bracket_step, a) : (b, b + bracket_step)
    if verbose
      println("  [!] No sign change with $reps_final replications. New bracket: [",
        round(a, digits=6), ", ", round(b, digits=6), "]")
    end
  end
  error("The bracket found with `reps_bracket` replications does not contain the control " *
        "limit with `reps_final` = $reps_final replications, and widening it " *
        "$_MAX_WIDENING_STEPS times by `bracket_step` = $bracket_step did not help (last " *
        "bracket [$a, $b], target ARL $L0). Increase `reps_bracket` or `bracket_step`.")
end
