# Pattern lengths supported by the statistics of Bandt (2019).
#
# `UpDownBalance` and `Persistence` only use the increasing and the decreasing pattern and
# are defined for every pattern length. They used to read the frequencies at the fixed
# positions 1 and 6, which are the two monotone patterns for m = 3 only. For m = 4,
# position 6 is an arbitrary pattern, and the subtracted constant 1/3 was wrong as well, so
# the bootstrap test had no power. `RotationalAsymmetry` and `UpDownScaling` are defined
# for m = 3 only and must raise an error instead of returning a number.

using ComplexityMeasures: complexity, probabilities, OrdinalPatterns
using TimeseriesSurrogates: RandomShuffle

# Share of windows of length m and delay d that are increasing and decreasing, counted
# without the Lehmer index
function _monotone_shares(x, m, d)
  windows = [x[i:d:(i+(m-1)*d)] for i in 1:(length(x)-(m-1)*d)]
  return count(issorted, windows) / length(windows),
         count(w -> issorted(w; rev=true), windows) / length(windows)
end

# AR(1) with exponential errors: dependent, and the increasing and the decreasing pattern
# have different probabilities
function _ar1_exp_series(n, phi, seed)
  rng = MersenneTwister(seed)
  x = zeros(n)
  for t in 2:n
    x[t] = phi * x[t-1] + randexp(rng)
  end
  return x
end

@testset "monotone patterns are the first and the last Lehmer index" begin
  for m in 2:7
    @test StatsOrdinalPatterns.perm_to_lehm_idx(collect(1:m)) == 1
    @test StatsOrdinalPatterns.perm_to_lehm_idx(collect(m:-1:1)) == factorial(m)
  end
end

@testset "m = 3 gives the statistics of Bandt (2019)" begin
  rng = Xoshiro(1)
  for _ in 1:100
    p = rand(rng, 6)
    p ./= sum(p)
    @test chart_stat_op(p, UpDownBalance()) === p[1] - p[6]
    @test chart_stat_op(p, Persistence()) === p[1] + p[6] - 1 / 3
    @test chart_stat_op(p, RotationalAsymmetry()) === p[3] + p[5] - p[2] - p[4]
    @test chart_stat_op(p, UpDownScaling()) === p[2] + p[3] - p[5] - p[4]
  end
end

@testset "UpDownBalance and Persistence count monotone patterns for every m" begin
  for x in (randn(Xoshiro(2), 400), ar1_series(400, 0.7, 3), cumsum(randn(Xoshiro(4), 400)))
    for m in 2:6, d in 1:3
      up, down = _monotone_shares(x, m, d)
      @test stat_op(x; chart_choice=UpDownBalance(), m=m, d=d)[1] ≈ up - down atol = 1e-12
      m >= 3 || continue
      @test stat_op(x; chart_choice=Persistence(), m=m, d=d)[1] ≈ up + down - 2 / factorial(m) atol = 1e-12
    end
  end
end

@testset "values for uniform frequencies and for monotone series" begin
  x = collect(1.0:30.0)
  for m in 2:6
    uniform = fill(1 / factorial(m), factorial(m))
    # The expected value for i.i.d. data is 0
    @test chart_stat_op(uniform, UpDownBalance()) == 0
    @test stat_op(x; chart_choice=UpDownBalance(), m=m)[1] == 1
    @test stat_op(reverse(x); chart_choice=UpDownBalance(), m=m)[1] == -1
    m >= 3 || continue
    @test chart_stat_op(uniform, Persistence()) ≈ 0 atol = 1e-15
    for y in (x, reverse(x))
      @test stat_op(y; chart_choice=Persistence(), m=m)[1] ≈ 1 - 2 / factorial(m)
    end
  end
end

@testset "bootstrap distribution is centered at 0 for m > 3" begin
  # Before the fix, the bootstrap mean of Persistence at m = 4 was about -0.25
  Random.seed!(5)
  x = randn(500)
  for chart in (UpDownBalance(), Persistence()), m in 4:5
    @test abs(mean(bootstrap_op(x, 1000; chart_choice=chart, m=m))) < 0.01
  end
end

@testset "bootstrap test: size and power for m > 3" begin
  Random.seed!(6)
  reject(x, chart, m) = test_op_bootstrap(x, 200; chart_choice=chart, m=m).boot_reject
  for chart in (UpDownBalance(), Persistence())
    size_hat = rejection_rate(s -> reject(randn(MersenneTwister(s), 500), chart, 4), SIZE_REPS)
    @test SIZE_LOWER <= size_hat <= SIZE_UPPER
  end
  for m in 4:5
    @test rejection_rate(s -> reject(ar1_series(500, 0.6, s), Persistence(), m), 100) > 0.8
    @test rejection_rate(s -> reject(_ar1_exp_series(500, 0.6, s), UpDownBalance(), m), 100) > 0.8
  end
end

@testset "all functions run with UpDownBalance and Persistence for m = 4" begin
  Random.seed!(7)
  x = ar1_series(300, 0.5, 8)
  ic, oc = ContinuousDGPIC(Normal(0, 1)), AR1(0.5, Normal(0, 1))
  for chart in (UpDownBalance(), Persistence())
    stat = stat_op(x; chart_choice=chart, m=4)[1]
    @test test_op_bootstrap(x, 50; chart_choice=chart, m=4).stat ≈ stat
    @test test_op_surrogate(x, RandomShuffle(), 50; chart_choice=chart, m=4, rng=Xoshiro(1)).stat ≈ stat
    @test complexity(chart, probabilities(OrdinalPatterns{4}(1), x)) ≈ stat
    @test test_op_bp_bootstrap(x, 50, 1; chart_choice=chart, m=4).stat ≈ (300 - 3) * stat^2
    @test monitor_op(x, 0.1, 0.1; chart_choice=chart, m=4).stats ==
          stat_op(x, 0.1; chart_choice=chart, m=4)[1]
    @test arl_op_ic(ic, 0.1, 0.1, 100; chart_choice=chart, m=4, rl_max=1000)[1] >
          arl_op_oc(oc, 0.1, 0.1, 100; chart_choice=chart, m=4, rl_max=1000)[1] > 0
    cl = cl_op(ic, 0.1, 20.0, 0.1; chart_choice=chart, m=4, reps_final=500, reps_bracket=200, seed=1)
    @test 0 < cl < 1
  end
end

@testset "unsupported pattern lengths raise an ArgumentError" begin
  x = randn(Xoshiro(9), 100)
  ic, oc = ContinuousDGPIC(Normal(0, 1)), AR1(0.5, Normal(0, 1))
  unsupported = [(RotationalAsymmetry(), 2), (RotationalAsymmetry(), 4), (RotationalAsymmetry(), 5),
    (UpDownScaling(), 2), (UpDownScaling(), 4), (UpDownScaling(), 5), (Persistence(), 2)]
  for (chart, m) in unsupported
    kw = (; chart_choice=chart, m=m)
    calls = [
      () -> chart_stat_op(fill(1 / factorial(m), factorial(m)), chart),
      () -> stat_op(x; kw...),
      () -> stat_op(x, 0.1; kw...),
      () -> stat_op_bp(x, 2; kw...),
      () -> bootstrap_op(x, 10; kw...),
      () -> bootstrap_op_bp(x, 10, 2; kw...),
      () -> test_op(x; kw...),
      () -> test_op_bp(x, 2; kw...),
      () -> test_op_bootstrap(x, 10; kw...),
      () -> test_op_bp_bootstrap(x, 10, 2; kw...),
      () -> test_op_surrogate(x, RandomShuffle(), 10; kw...),
      () -> monitor_op(x, 0.1, 0.1; kw...),
      # These compute the statistic in tasks. The error must not be a TaskFailedException.
      () -> arl_op_ic(ic, 0.1, 0.1, 10; kw...),
      () -> arl_op_oc(oc, 0.1, 0.1, 10; kw...),
      () -> cl_op(ic, 0.1, 20.0, 0.1; kw...),
      () -> complexity(chart, probabilities(OrdinalPatterns{m}(1), x)),
    ]
    for f in calls
      err = try f() catch e; e end
      @test err isa ArgumentError
      # The message names the chart and the pattern length
      @test err isa ArgumentError && occursin("$(chart) is only defined", err.msg) &&
            occursin("got m = $m", err.msg)
    end
  end
  # A vector that does not hold the frequencies of all m! patterns
  @test_throws ArgumentError chart_stat_op(fill(0.2, 5), Persistence())
end

@testset "asymptotic tests refer to the bootstrap for m > 3" begin
  x = randn(Xoshiro(10), 100)
  for chart in (UpDownBalance(), Persistence())
    err = try test_op(x; chart_choice=chart, m=4) catch e; e end
    @test err isa ArgumentError && occursin("test_op_bootstrap", err.msg)
    err = try test_op_bp(x, 2; chart_choice=chart, m=4) catch e; e end
    @test err isa ArgumentError && occursin("test_op_bp_bootstrap", err.msg)
  end
end
