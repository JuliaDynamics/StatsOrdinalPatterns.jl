# P-values of the asymptotic tests: accuracy in the far tail, range and monotonicity.
#
# Regression: the p-values were computed as `1 - cdf`. For the generalized chi-squared
# null distributions the cdf has an absolute error of about 1e-6, so small p-values were
# noise and sometimes negative. For the other distributions the difference is exactly 0
# once the p-value falls below about 1e-16.

# Ruben's series for P(sum(w[i] * Chisq(ν[i])) > x) with positive weights. This is a mixture
# of central chi-squared tails with positive coefficients, so nothing cancels. It shares no
# code and no idea with the contour integral in src/other/gchisq_tail.jl.
function _ruben_ccdf(w, ν, xs::AbstractVector)
  β = minimum(w)
  K = 500 + ceil(Int, maximum(xs) / β)   # enough terms for the largest x
  g = [sum(ν[i] * (1 - β / w[i])^k for i in eachindex(w)) / 2 for k in 1:K]
  a = zeros(K + 1)
  a[1] = prod((β ./ w) .^ (ν ./ 2))
  for k in 1:K
    a[k+1] = sum(g[j] * a[k-j+1] for j in 1:k) / k
  end
  n = sum(ν)
  return [sum(a[k+1] * ccdf(Chisq(n + 2k), x / β) for k in 0:K) for x in xs]
end
_ruben_ccdf(w, ν, x::Real) = only(_ruben_ccdf(w, ν, [x]))

const _GC_NULLS = (
  StatsOrdinalPatterns._gc_op,
  StatsOrdinalPatterns._gc_sop(OrdinaryType()),
  StatsOrdinalPatterns._gc_sop(RotationType()),
  StatsOrdinalPatterns._gc_sop(DirectionType()),
  StatsOrdinalPatterns._gc_sop(DiagonalType()),
)

@testset "generalized chi-squared tail: reference values" begin
  tail = StatsOrdinalPatterns._gchisq_ccdf
  for d in _GC_NULLS
    xs = [1e-6, 0.01, 0.5, 2.0, 5.0, 10.0, 17.0, 25.0]
    for (x, reference) in zip(xs, _ruben_ccdf(d.w, d.ν, xs))
      @test tail(d, x) ≈ reference rtol = 1e-9
    end
    # Equal to the old p-value up to the old integration error where that was usable
    for x in (0.1, 0.5, 1.0, 2.0, 3.0)
      @test tail(d, x) ≈ 1 - cdf(d, x) atol = 3e-6
    end
    p = [tail(d, x) for x in 0.0:0.1:60.0]
    @test all(0 .< p .<= 1)
    @test all(diff(p) .< 0)
    @test tail(d, 0.0) == 1.0
    @test tail(d, -1.0) == 1.0
    @test tail(d, 1e-300) ≈ 1.0 rtol = 1e-14
    @test tail(d, 1e6) == 0.0
    @test tail(d, Inf) == 0.0
    @test isnan(tail(d, NaN))
    # Long dependent series give huge statistics. This took several seconds at first.
    @test (@elapsed tail(d, 1e6)) < 1
  end
  # One weight only: an ordinary chi-squared distribution
  chisq(ν) = StatsOrdinalPatterns._GChisqDist([1.0], [ν], [0.0], 0.0, 0.0)
  @test tail(chisq(3.0), 30.0) ≈ ccdf(Chisq(3), 30) rtol = 1e-10
  @test tail(chisq(4.0), 80.0) ≈ ccdf(Chisq(4), 80) rtol = 1e-10
  # Not covered by the formula
  @test_throws ArgumentError tail(
    StatsOrdinalPatterns._GChisqDist([1.0, -1.0], ones(2), zeros(2), 0.0, 0.0), 1.0)
end

@testset "small p-values of the entropy tests" begin
  z = cumsum(randn(MersenneTwister(1), 500))
  n = length(z) - 2
  for chart in (Shannon(), ShannonExtropy(), DistanceToWhiteNoise())
    res = test_op(z; chart_choice=chart)
    @test 0 < res.asymp_pval < 1e-6
    @test res.asymp_reject
    bp = test_op_bp(z, 1; chart_choice=chart)
    @test 0 < bp.asymp_pval < 1e-6
  end
  d = StatsOrdinalPatterns._gc_op
  res = test_op(z; chart_choice=DistanceToWhiteNoise())
  @test res.asymp_pval ≈ _ruben_ccdf(d.w, d.ν, n * res.stat) rtol = 1e-6

  # A smooth surface is strongly dependent in space
  surface = [sin(i / 9) + cos(j / 7) + 0.3 * sin(i * j / 40) for i in 1:28, j in 1:12]
  for rf in (OrdinaryType(), RotationType(), DirectionType(), DiagonalType())
    res = test_sop(surface, 1, 1; chart_choice=ShannonExtropy(), refinement=rf)
    d = StatsOrdinalPatterns._gc_sop(rf)
    @test 0 < res.asymp_pval < 1e-6
    @test res.asymp_pval ≈ _ruben_ccdf(d.w, d.ν, 27 * 11 * res.stat) rtol = 1e-6
  end
end

@testset "small p-values of the other tests are not rounded to zero" begin
  x = cumsum(cumsum(randn(MersenneTwister(2), 400)))
  @test 0 < test_acf(x, 1).asymp_pval < 1e-16
  @test 0 < test_op(x; chart_choice=Persistence()).asymp_pval < 1e-16
  @test 0 < test_op(x; chart_choice=DistanceToWhiteNoise(), m=2).asymp_pval < 0.1
  y = cumsum(randn(MersenneTwister(2), 400) .+ 0.4)
  @test 0 < test_op_bp(y, 3; chart_choice=UpDownBalance()).asymp_pval < 1e-16
  surface = [i + 2.0j for i in 1:16, j in 1:16]
  @test 0 < test_sacf(surface, 1, 1).asymp_pval < 1e-16
  @test 0 < test_sacf_bp(surface, 1).asymp_pval < 1e-16
  @test 0 < test_sop(surface, 1, 1; chart_choice=TauTilde()).asymp_pval < 1e-16

  a, b = randn(MersenneTwister(3), 4000), randn(MersenneTwister(4), 2000)
  p_value = test_op_changepoint(a, vcat(a[1:2000], b)).asymp_pval
  @test 0 < p_value < 1e-16
end
