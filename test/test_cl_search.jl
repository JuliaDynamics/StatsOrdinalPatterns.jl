# The search for the control limit shared by all `cl_*` functions.

# `_search_cl` with the default settings of the `cl_*` functions
_test_search(arl, L0, cl_init; kwargs...) = StatsOrdinalPatterns._search_cl(arl, L0, cl_init;
  (reps_final=1000, reps_bracket=100, bracket_step=0.1, arl_truncation_factor=50,
    verbose=false, cl_tol=1e-8, seed=1, kwargs...)...)

@testset "bracket without a sign change in the refinement phase" begin
  # The bracketing phase uses `reps_bracket` and the root finder `reps_final` replications.
  # If the ARL at one end of the bracket is close to L0, the two can be on different sides
  # of L0. `find_zero` then stopped with "The interval [a,b] is not a bracketing interval".
  # `shift` moves the ARL curve between the two phases by a given amount.
  increasing(shift) = (cl, reps, rl_max) -> (100 * cl + (reps == 1000 ? shift : 0.0), 0.0)
  decreasing(shift) = (cl, reps, rl_max) -> (200 - 100 * cl + (reps == 1000 ? shift : 0.0), 0.0)

  for shift in (0.0, 8.0, -8.0, 55.0, -55.0)
    @test _test_search(increasing(shift), 50.0, 0.42) ≈ (50 - shift) / 100 atol = 1e-6
    @test _test_search(decreasing(shift), 50.0, 1.42; lower_sided=true) ≈ (150 + shift) / 100 atol = 1e-6
  end

  # The curve never reaches L0 with `reps_final`: a clear message instead of an endless search
  msg = try
    _test_search((cl, reps, rl_max) -> (reps == 1000 ? 10.0 : 100 * cl, 0.0), 50.0, 0.42)
  catch e
    sprint(showerror, e)
  end
  @test occursin("reps_final", msg) && occursin("reps_bracket", msg)

  # The ARL is exactly L0 at an end of the bracket
  @test _test_search((cl, reps, rl_max) -> (cl < 0.45 ? 40.0 : 50.0, 0.0), 50.0, 0.42) ≈ 0.52
end

@testset "cl_sop finds a limit for seeds without a sign change" begin
  # Without the check, these seeds stop with an ArgumentError.
  for seed in (1, 6, 22)
    dgp = ICSTS(11, 11, Normal(0, 1))
    cl = cl_sop(dgp, 0.1, 20.0, 0.02, 1, 1; chart_choice=TauTilde(), reps_bracket=500,
      reps_final=2000, bracket_step=0.002, seed)
    @test 0.015 < cl < 0.025
    Random.seed!(seed)
    arl, se = arl_sop_ic(dgp, 0.1, cl, 1, 1, 2000; chart_choice=TauTilde())
    @test abs(arl - 20) < 3 * se
  end
end

@testset "cl_* do not reset the global random numbers" begin
  dgp = ContinuousDGPIC(Normal(0, 1))
  limit(seed) = cl_acf(dgp, 0.1, 20.0, 0.2; reps_final=120, reps_bracket=120,
    bracket_step=0.1, seed)

  Random.seed!(7)
  expected = rand(3)
  Random.seed!(7)
  limit(42)
  @test rand(3) == expected
  # The random numbers of new tasks are restored, too
  Random.seed!(7)
  expected = fetch(Threads.@spawn rand(3))
  Random.seed!(7)
  limit(42)
  @test fetch(Threads.@spawn rand(3)) == expected

  # Without a seed, one number is drawn, so two calls do not use the same seed
  Random.seed!(7)
  rand(UInt64)
  expected = rand(3)
  Random.seed!(7)
  limit(nothing)
  @test rand(3) == expected
  Random.seed!(7)
  @test limit(nothing) != limit(nothing)

  # The state is also restored after an error
  Random.seed!(7)
  expected = rand(3)
  Random.seed!(7)
  @test_throws ErrorException _test_search((cl, reps, rl_max) -> (10.0, 0.0), 50.0, 0.42)
  @test rand(3) == expected
end
