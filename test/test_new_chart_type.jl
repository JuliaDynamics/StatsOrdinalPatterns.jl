# Adding a chart type for ordinal patterns, as described on the documentation page
# "Code structure".
#
# Regression: the bootstrap test, the asymptotic p-value, the Box-Pierce statistic, and the
# control limit search each had their own list of chart types. A type that was missing in one
# of them was treated like an entropy or returned `nothing`, without an error. The side of
# the rejection region is now defined by `_tail_op` only.

using ComplexityMeasures: ComplexityEstimator
using TimeseriesSurrogates: RandomShuffle

# Copies of existing charts under a new type, one for each side of the rejection region
struct _LowerChart <: ComplexityEstimator end
struct _UpperChart <: ComplexityEstimator end
struct _TwoSidedChart <: ComplexityEstimator end
# A chart without a method of `_tail_op`
struct _IncompleteChart <: ComplexityEstimator end

const _CHART_COPIES = (
  _LowerChart() => Shannon(base=exp(1)),
  _UpperChart() => DistanceToWhiteNoise(),
  _TwoSidedChart() => Persistence(),
)

for (copy, original) in _CHART_COPIES
  @eval StatsOrdinalPatterns.chart_stat_op(p, ::$(typeof(copy))) = chart_stat_op(p, $original)
  @eval StatsOrdinalPatterns._tail_op(::$(typeof(copy))) = StatsOrdinalPatterns._tail_op($original)
end
StatsOrdinalPatterns.chart_stat_op(p, ::_IncompleteChart) = chart_stat_op(p, DistanceToWhiteNoise())

@testset "a new chart type needs only chart_stat_op and _tail_op" begin
  ic = ContinuousDGPIC(Normal(0, 1))
  limits = (1.7, 0.05, 0.15)
  for ((copy, original), limit) in zip(_CHART_COPIES, limits)
    # Independent and dependent data
    for x in (randn(Xoshiro(1), 300), ar1_series(300, 0.8, 2))
      results = map((copy, original)) do chart_choice
        Random.seed!(3)
        boot = test_op_bootstrap(x, 200; chart_choice)
        surr = test_op_surrogate(x, RandomShuffle(), 200; chart_choice, rng=Xoshiro(4))
        (boot.stat, boot.boot_crit, boot.boot_pval, boot.boot_reject,
          surr.surr_crit, surr.surr_pval, surr.surr_reject,
          monitor_op(x, 0.1, limit; chart_choice).alarm)
      end
      @test results[1] == results[2]
    end
    limit_search(chart_choice) =
      cl_op(ic, 0.1, 20, limit; chart_choice, reps_final=200, reps_bracket=100, seed=5)
    @test limit_search(copy) == limit_search(original)
  end
end

@testset "a missing step raises an error" begin
  x = randn(Xoshiro(1), 300)
  chart = _IncompleteChart()
  @test_throws MethodError test_op_bootstrap(x, 20; chart_choice=chart)
  @test_throws MethodError test_op_surrogate(x, RandomShuffle(), 20; chart_choice=chart)
  @test_throws MethodError monitor_op(x, 0.1, 0.1; chart_choice=chart)
  @test_throws MethodError cl_op(ContinuousDGPIC(Normal(0, 1)), 0.1, 20, 0.05; chart_choice=chart)

  # Asymptotic and Box-Pierce tests need formulas of their own
  for c in (_UpperChart(), chart)
    @test_throws MethodError test_op(x; chart_choice=c)
    @test_throws ArgumentError StatsOrdinalPatterns._asymp_pval(c, 0.1, 298, 3)
    @test_throws ArgumentError stat_op_bp(x, 3; chart_choice=c)
    @test_throws ArgumentError test_op_bp(x, 3; chart_choice=c)
    @test_throws ArgumentError test_op_bp_bootstrap(x, 20, 3; chart_choice=c)
  end
end
