# Inference for ordinal pattern statistics away from white noise, following Rey, Frery,
# Gambini, and Lucini (2024), doi 10.1016/j.chaos.2024.115481.

using Combinatorics: permutations
using LinearAlgebra: I, diagm, dot, tr

const _SOP = StatsOrdinalPatterns
const _TS_CHARTS = (Shannon(), Shannon(base=exp(1)), ShannonExtropy(), Renyi(1 / 3), Renyi(2, exp(1)),
  Renyi(1), Tsallis(0.5), Tsallis(2; k=3), Tsallis(1), DistanceToWhiteNoise(), UpDownBalance(),
  Persistence(), RotationalAsymmetry(), UpDownScaling())

# Asymptotic distributions of the pattern frequencies for m = 3. The paper numbers the
# patterns by the ranks of the values, and the package by the sorting permutation. This swaps
# the patterns 4 and 5.
const _P45 = [1, 2, 3, 5, 4, 6]
# Random walk, Equations (42) and (43)
const _RW_P = [2, 1, 1, 1, 1, 2] ./ 8
const _RW_Σ = ([60 -6 -6 -6 -6 -36; -6 15 7 -9 -1 -6; -6 7 15 -1 -9 -6; -6 -9 -1 15 7 -6;
  -6 -1 -9 7 15 -6; -36 -6 -6 -6 -6 60] ./ 192)[_P45, _P45]
# Series of independent values -1 and 1, Equations (44) and (45). Pattern 6 does not occur.
const _TS_P = [4, 1, 1, 1, 1, 0] ./ 8
const _TS_Σ = ([16 -8 -8 0 0 0; -8 7 3 -3 1 0; -8 3 7 1 -3 0; 0 -3 1 3 -1 0; 0 1 -3 -1 3 0;
  0 0 0 0 0 0] ./ 64)[_P45, _P45]

# Exact covariance matrix for i.i.d. series. All orders of the observations that two
# overlapping patterns cover are equally likely.
function _iid_covariance(m)
  k = factorial(m)
  Σ = diagm(fill(1 / k, k)) .- (2m - 1) / k^2
  for l in 1:m-1
    orders = collect(permutations(1:m+l))
    for x in orders
      i, j = _SOP.perm_to_lehm_idx.(sortperm.((x[1:m], x[1+l:m+l])))
      Σ[i, j] += 1 / length(orders)
      Σ[j, i] += 1 / length(orders)
    end
  end
  return Σ
end

@testset "values and variances of Table 2 in Rey et al. (2024)" begin
  tsallis(q) = Tsallis(q; k=(q - 1) / (1 - 6.0^(1 - q)))   # scaled to a maximum of 1
  for (p, Σ, table) in (
    (_RW_P, _RW_Σ, (0.9671320, 0.0374138, 0.9756630, 0.0204154, 3.2599210, 0.0608574)),
    (_TS_P, _TS_Σ, (0.7737056, 0.1496551, 0.7735966, 0.0594949, 2.7937005, 0.1616843)))
    values = Float64[]
    for chart in (Shannon(base=6), tsallis(0.5), Renyi(1 / 3))
      push!(values, _SOP._op_delta_value(p, chart), _SOP._op_variance(p, Σ, chart))
    end
    @test values ≈ collect(table) atol = 1e-6
  end
end

@testset "derivatives match finite differences" begin
  for m in 2:4, seed in 1:3
    k = factorial(m)
    p = rand(Xoshiro(seed), k) .+ 0.1
    p ./= sum(p)
    for chart in _TS_CHARTS
      _SOP._supports_pattern_length(chart, m) || continue
      g = _SOP._op_gradient(p, chart)
      # Only the differences between the patterns matter, because the frequencies sum to 1
      numeric = map(2:k) do i
        h = 1e-6
        e = zeros(k)
        e[i], e[1] = h, -h
        (_SOP._op_delta_value(p .+ e, chart) - _SOP._op_delta_value(p .- e, chart)) / 2h
      end
      @test g[2:end] .- g[1] ≈ numeric atol = 1e-6 * (1 + maximum(abs, g))
    end
  end
end

@testset "special values of the derivatives" begin
  p = [0.4, 0.0, 0.2, 0.1, 0.1, 0.2]
  for chart in _TS_CHARTS
    @test all(isfinite, _SOP._op_gradient(p, chart))
    @test all(isfinite, _SOP._op_gradient([1.0, 0, 0, 0, 0, 0], chart))
  end
  # Continuous in q at the Shannon entropy
  @test _SOP._op_gradient(p, Tsallis(1 + 1e-7)) ≈ _SOP._op_gradient(p, Shannon(base=exp(1))) atol = 1e-6
  @test_throws ArgumentError _SOP._op_gradient(p, Tsallis(-1))
  @test_throws ArgumentError _SOP._op_gradient(p, Renyi(0))
  @test_throws ArgumentError _SOP._op_gradient(fill(1 / 24, 24), UpDownScaling())
  # The statistics of Bandt are linear, so the derivatives give the value itself
  for (chart, shift) in ((UpDownBalance(), 0), (Persistence(), 1 / 3), (RotationalAsymmetry(), 0),
    (UpDownScaling(), 0))
    @test dot(_SOP._op_gradient(p, chart), p) - shift ≈ chart_stat_op(p, chart)
  end
end

@testset "covariance matrix: exact values" begin
  # Variances of the statistics of Bandt under white noise, as used by `crit_val_op`
  Σ = _iid_covariance(3)
  u = fill(1 / 6, 6)
  for (chart, var) in ((UpDownBalance(), 1 / 3), (Persistence(), 8 / 45), (RotationalAsymmetry(), 2 / 5),
    (UpDownScaling(), 2 / 3))
    @test _SOP._op_variance(u, Σ, chart) ≈ var
    @test crit_val_op(100; chart_choice=chart) ≈ quantile(Normal(), 0.975) * sqrt(var / 100)
  end
  @test _SOP._op_variance([0.5, 0.5], _iid_covariance(2), UpDownBalance()) ≈ 1 / 3
  # The variance of all other statistics is zero under white noise
  for chart in _TS_CHARTS[1:10]
    @test _SOP._op_variance(u, Σ, chart) == 0
  end

  # The estimator converges to the exact matrices
  rng, n = Xoshiro(1), 400_000
  for (x, p, S) in ((randn(rng, n), u, Σ), (cumsum(randn(rng, n)), _RW_P, _RW_Σ),
    (rand(rng, (-1, 1), n), _TS_P, _TS_Σ))
    codes = _SOP._op_codes(x, 3, 1)
    p̂ = _SOP._op_frequencies(codes, 6)
    @test p̂ ≈ p atol = 0.01
    @test _SOP._op_covariance(codes, p̂, 2) ≈ S atol = 0.02
  end
end

@testset "covariance matrix: properties" begin
  x = ar1_series(300, 0.6, 2)
  for m in 2:4, d in 1:3
    k, max_lag = factorial(m), (m - 1) * d
    codes = _SOP._op_codes(x, m, d)
    p = _SOP._op_frequencies(codes, k)
    @test p == count_op(x; m, d)[1][1]
    Σ = _SOP._op_covariance(codes, p, max_lag)
    @test Σ == Σ'
    @test abs(sum(Σ)) < 1e-12
    # The same variance from the autocovariances of the series g[codes]
    for chart in (Shannon(), DistanceToWhiteNoise(), UpDownBalance())
      g = _SOP._op_gradient(p, chart)
      z = g[codes] .- mean(g[codes])
      n = length(z)
      σ² = mean(abs2, z) + 2 * sum(mean(z[1:n-l] .* z[1+l:n]) for l in 1:max_lag)
      @test _SOP._op_variance(p, Σ, chart) ≈ σ²
    end
  end
  # Constant variance scale: base of the logarithm and factor k
  codes = _SOP._op_codes(x, 3, 1)
  p = _SOP._op_frequencies(codes, 6)
  Σ = _SOP._op_covariance(codes, p, 2)
  v(chart) = _SOP._op_variance(p, Σ, chart)
  @test v(Shannon(base=2)) ≈ v(Shannon(base=exp(1))) / log(2)^2
  @test v(Tsallis(2; k=3)) ≈ 9 * v(Tsallis(2))
  @test v(Renyi(2)) ≈ v(Tsallis(2)) ≈ v(DistanceToWhiteNoise())
  # No variance if a series has only one pattern or the observed patterns are equally likely
  @test _SOP._op_variance([1.0, 0, 0, 0, 0, 0], _SOP._op_covariance(ones(Int, 50), [1.0, 0, 0, 0, 0, 0], 2),
    Shannon()) == 0
end

@testset "comparison with the R code of Rey et al. (2024)" begin
  # Results of the functions `sigma2q` and `HShannon`, `HTsallis`, `HRenyi` of the R package
  # StatOrdPattHxC (commit 2323b9a) for two random walks with a simple random number generator
  function lcg(n, s)
    x = zeros(n)
    for i in 1:n
      s = mod(16807s, 2147483647)
      x[i] = s / 2147483647
    end
    return x
  end
  # The R code uses only every ℓ-th pattern at lag ℓ
  function r_covariance(codes, p)
    Σ = diagm(p) .- 5 .* p .* p'
    for l in 1:2
      s = codes[1:l:end]
      for t in 1:length(s)-1
        Σ[s[t], s[t+1]] += 1 / (length(s) - 1)
        Σ[s[t+1], s[t]] += 1 / (length(s) - 1)
      end
    end
    return Σ
  end
  charts = (Shannon(base=6), Tsallis(0.5; k=-0.5 / (1 - sqrt(6))), Renyi(1 / 3))
  for (n, s, vars) in ((400, 12345, (0.0439716770666, 0.017696767189, 0.108503763114)),
    (300, 777, (0.029714015262, 0.0179404274217, 0.0547427799363)))
    codes = _SOP._op_codes(cumsum(lcg(n, s) .- 0.5), 3, 1)
    p = _SOP._op_frequencies(codes, 6)
    Σ = r_covariance(codes, p)
    for (chart, var) in zip(charts, vars)
      g = _SOP._op_gradient(p, chart)
      @test dot(g, Σ, g) ≈ var rtol = 1e-10
    end
    if n == 400
      @test chart_stat_op(p, charts[1]) ≈ 0.975928152829 atol = 1e-11
      @test chart_stat_op(p, charts[2]) ≈ 0.982172248493 atol = 1e-11
      @test chart_stat_op(p, Renyi(1 / 3, 6)) ≈ 0.992163250826 atol = 1e-11
      # All pairs, with the R functions for everything else
      g = _SOP._op_gradient(p, charts[1])
      @test dot(g, _SOP._op_covariance(codes, p, 2), g) ≈ 0.0260891614 atol = 1e-8
    end
  end
end

@testset "estimated variances match the variance over many series" begin
  # Random walk with delay 2. The lags between the multiples of 2 matter here.
  n, reps = 2_000, 1_500
  charts = (Shannon(), Renyi(2), ShannonExtropy(), Persistence(), UpDownBalance())
  values, vars = zeros(reps, length(charts)), zeros(reps, length(charts))
  for r in 1:reps
    codes = _SOP._op_codes(cumsum(randn(Xoshiro(r), n)), 3, 2)
    p = _SOP._op_frequencies(codes, 6)
    Σ = _SOP._op_covariance(codes, p, 4)
    for (j, chart) in enumerate(charts)
      values[r, j] = _SOP._op_delta_value(p, chart)
      vars[r, j] = _SOP._op_variance(p, Σ, chart)
    end
  end
  for j in eachindex(charts)
    @test mean(vars[:, j]) ≈ (n - 4) * var(values[:, j]) rtol = 0.2
  end
end

# --- Public functions: test for two series and confidence interval ---

_same(a, b) = all(isequal(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)))

@testset "test_op_twosample: definition of the statistic" begin
  x, y = cumsum(randn(Xoshiro(1), 600)), ar1_series(450, 0.5, 2)
  for m in 2:4, d in 1:2, chart in _TS_CHARTS
    _SOP._supports_pattern_length(chart, m) || continue
    r = test_op_twosample(x, y; chart_choice=chart, m, d)
    @test r.est_x == stat_op(x; chart_choice=chart, m, d)[1]
    @test r.est_y == stat_op(y; chart_choice=chart, m, d)[1]
    @test (r.n_x, r.n_y) == (600 - (m - 1) * d, 450 - (m - 1) * d)
    @test r.asymp_crit ≈ 1.959963984540054
    @test r.asymp_pval ≈ 2 * ccdf(Normal(), abs(r.stat))
    @test r.asymp_reject == (r.asymp_pval < 0.05)
    @test sign(r.stat) == sign(r.est_x - r.est_y)
    if !(chart isa Renyi) || chart.q == 1
      @test r.stat ≈ (r.est_x - r.est_y) / hypot(r.se_x, r.se_y)
    end
    # Swapping the series changes the sign only
    s = test_op_twosample(y, x; chart_choice=chart, m, d)
    @test s.stat ≈ -r.stat
    @test s.asymp_pval ≈ r.asymp_pval
    @test (s.est_x, s.se_x, s.n_x) == (r.est_y, r.se_y, r.n_y)
  end
  # The logarithm base and the factor k have no effect
  w(chart) = test_op_twosample(x, y; chart_choice=chart).stat
  @test w(Shannon()) ≈ w(Shannon(base=exp(1))) ≈ w(Shannon(base=6)) ≈ w(Renyi(1)) ≈ w(Tsallis(1))
  @test w(ShannonExtropy()) ≈ w(ShannonExtropy(base=10))
  @test w(Tsallis(2)) ≈ w(Tsallis(2; k=5)) ≈ w(Renyi(2)) ≈ -w(DistanceToWhiteNoise())
  @test w(Tsallis(0.5)) ≈ w(Renyi(0.5, 6))
  # alpha changes the critical value only
  r = test_op_twosample(x, y; chart_choice=Persistence(), alpha=0.1)
  @test r.asymp_crit ≈ quantile(Normal(), 0.95)
  @test r.stat == w(Persistence())
end

@testset "standard error of the Rényi entropy" begin
  # Delta method for the entropy itself, from the derivatives of `stat_op`
  x = ar1_series(800, 0.7, 3)
  codes = _SOP._op_codes(x, 3, 1)
  p = _SOP._op_frequencies(codes, 6)
  Σ = _SOP._op_covariance(codes, p, 2)
  for chart in (Renyi(0.4), Renyi(2, exp(1)), Renyi(5, 6))
    g = map(1:6) do i
      e = 1e-6 .* ((1:6) .== i)
      (chart_stat_op(p .+ e, chart) - chart_stat_op(p .- e, chart)) / 2e-6
    end
    g .-= dot(p, g)
    @test confint_op(x; chart_choice=chart).se ≈ sqrt(dot(g, Σ, g) / 798) rtol = 1e-6
  end
end

@testset "confint_op" begin
  x = cumsum(randn(Xoshiro(4), 700))
  for m in 2:4, chart in _TS_CHARTS
    _SOP._supports_pattern_length(chart, m) || continue
    r = confint_op(x; chart_choice=chart, m)
    @test r.est == stat_op(x; chart_choice=chart, m)[1]
    @test r.ci[1] <= r.est <= r.ci[2]
    lo, hi = _SOP._op_stat_range(chart, factorial(m))
    @test lo <= r.ci[1] && r.ci[2] <= hi
    if !(chart isa Renyi) || chart.q == 1
      @test collect(r.ci) ≈ clamp.(r.est .+ [-1, 1] .* quantile(Normal(), 0.975) .* r.se, lo, hi)
    end
    # A higher level gives a wider interval
    wide = confint_op(x; chart_choice=chart, m, alpha=0.01)
    @test wide.ci[1] <= r.ci[1] && r.ci[2] <= wide.ci[2]
    # The same estimate and standard error as in the test
    t = test_op_twosample(x, x[1:500]; chart_choice=chart, m)
    @test (t.est_x, t.se_x, t.n_x) == (r.est, r.se, r.n_patterns)
  end
  # The interval for Rényi is the transformed interval for the sum of p^q
  for q in (0.5, 2)
    r, t = confint_op(x; chart_choice=Renyi(q, exp(1))), confint_op(x; chart_choice=Tsallis(q))
    @test collect(r.ci) ≈ [log(1 - (q - 1) * h) / (1 - q) for h in t.ci]
  end
  # Range of the statistics
  range(chart, k) = _SOP._op_stat_range(chart, k)
  @test all(range(Shannon(base=6), 6) .≈ (0, 1))
  @test all(range(Renyi(3, 24), 24) .≈ (0, 1))
  @test all(range(ShannonExtropy(base=exp(1)), 6) .≈ (0, 5 * log(6 / 5)))
  @test all(range(DistanceToWhiteNoise(), 6) .≈ (0, 5 / 6))
  @test all(range(Persistence(), 6) .≈ (-1 / 3, 2 / 3))
  @test range(UpDownBalance(), 2) == range(RotationalAsymmetry(), 6) == range(UpDownScaling(), 6) == (-1, 1)
  # Limited to the possible values, also if the sum of p^q would become negative
  y = [collect(1.0:20); 0.5; collect(21.0:30)]
  for chart in (Shannon(), Renyi(6), Renyi(0.2), Tsallis(3))
    @test 0 <= confint_op(y; chart_choice=chart, alpha=1e-6).ci[1]
    @test confint_op(y; chart_choice=chart, alpha=1e-6).ci[2] <= range(chart, 6)[2]
  end
end

@testset "near_uniform" begin
  for chart in _TS_CHARTS
    k = 6
    u = fill(1 / k, k)
    g = _SOP._op_gradient(u, chart)
    @test _SOP._op_degenerate_at_uniform(chart) == all(≈(g[1]; atol=1e-10), g)
  end
  flagged(x; m=3) = confint_op(x; chart_choice=Shannon(), m).near_uniform
  for m in 2:4
    @test 0.90 <= mean(flagged(randn(Xoshiro(r), 1_000); m) for r in 1:500) <= 0.99
  end
  @test !any(flagged(cumsum(randn(Xoshiro(r), 1_000))) for r in 1:200)
  # Both series have to be close to equally likely patterns
  wn, rw = randn(Xoshiro(1), 1_000), cumsum(randn(Xoshiro(2), 1_000))
  @test flagged(wn) && !flagged(rw)
  @test test_op_twosample(wn, wn[1:700]; chart_choice=Shannon()).near_uniform
  @test !test_op_twosample(wn, rw; chart_choice=Shannon()).near_uniform
  # Series without a usable covariance matrix
  @test !flagged(1:50)
  @test confint_op(repeat([0, 1], 50) .+ (1:100) .* 1e-6; chart_choice=UpDownBalance(), m=2).near_uniform isa Bool
end

@testset "special cases" begin
  trend, x = collect(1.0:60), cumsum(randn(Xoshiro(3), 300))
  # Both variances are zero
  r = test_op_twosample(trend, trend[1:40]; chart_choice=Shannon())
  @test isnan(r.stat) && isnan(r.asymp_pval) && !r.asymp_reject
  @test r.se_x == r.se_y == 0
  @test occursin("not available", sprint(show, r))
  r = confint_op(trend; chart_choice=Shannon())
  @test all(isnan, r.ci) && r.se == 0
  @test occursin("not available", sprint(show, r))
  # One variance is zero
  @test isfinite(test_op_twosample(trend, x; chart_choice=Shannon()).stat)
  # Negative variance: the up and down steps alternate, with one exception
  z = [isodd(t) ? Float64(t) : -Float64(t) for t in 1:41]
  z[20] = 19.5
  r = confint_op(z; chart_choice=UpDownBalance(), m=2)
  @test isnan(r.se) && all(isnan, r.ci)
  r = test_op_twosample(z, x; chart_choice=UpDownBalance(), m=2)
  @test isnan(r.stat) && isnan(r.se_x) && r.se_y > 0 && !r.asymp_reject
  # Missing patterns
  ts = rand(Xoshiro(1), (-1, 1), 500)
  @test count_op(ts)[2][6] == 0
  for chart in _TS_CHARTS
    @test isfinite(test_op_twosample(ts, x; chart_choice=chart).stat)
  end
  # More lags
  a, b = confint_op(x; chart_choice=Shannon()), confint_op(x; chart_choice=Shannon(), max_lag=10)
  @test a.est == b.est && a.se != b.se
  # Integer data and noise for ties. The input is not changed.
  ints = rand(Xoshiro(2), 0:3, 400)
  copy_ints = copy(ints)
  Random.seed!(1)
  r1 = test_op_twosample(ints, x; chart_choice=Shannon(), add_noise=true)
  Random.seed!(1)
  noisy, noisy_x = ints .+ rand(400), x .+ rand(300)
  @test _same(r1, test_op_twosample(noisy, noisy_x; chart_choice=Shannon()))
  @test ints == copy_ints
  @test confint_op(ints; chart_choice=Shannon(), add_noise=true).est >
        confint_op(ints; chart_choice=Shannon()).est
  # The longest pattern
  @test isfinite(confint_op(randn(Xoshiro(1), 3_000); chart_choice=UpDownBalance(), m=6).se)
end

@testset "wrong arguments" begin
  x = randn(Xoshiro(1), 100)
  for f in (x -> (; kw...) -> confint_op(x; kw...), x -> (; kw...) -> test_op_twosample(x, x; kw...))
    @test_throws UndefKeywordError f(x)()
    for (chart, kw) in ((Shannon(), (; m=1)), (Shannon(), (; m=7)), (Shannon(), (; d=0)),
      (Shannon(), (; alpha=0)), (Shannon(), (; alpha=1)), (Shannon(), (; max_lag=1)),
      (Shannon(), (; d=2, max_lag=3)), (Shannon(), (; max_lag=97)), (Shannon(base=0.5), (;)),
      (Persistence(), (; m=2)), (UpDownScaling(), (; m=4)), (Renyi(-1), (;)), (Tsallis(2; k=-1), (;)))
      @test_throws ArgumentError f(x)(; chart_choice=chart, kw...)
    end
    @test f(x)(; chart_choice=Shannon(), max_lag=96) isa Any
    @test_throws ArgumentError f(x[1:5])(; chart_choice=Shannon())
    @test f(x[1:6])(; chart_choice=Shannon()) isa Any
  end
  @test_throws ArgumentError test_op_twosample(x, x[1:5]; chart_choice=Shannon())
end

@testset "printed results" begin
  wn, rw = randn(Xoshiro(1), 1_000), cumsum(randn(Xoshiro(2), 1_000))
  note = "close to equally likely"
  r = test_op_twosample(wn, wn[1:700]; chart_choice=Shannon())
  @test occursin(note, sprint(show, r))
  @test occursin("998 patterns", sprint(show, r)) && occursin("698 patterns", sprint(show, r))
  @test !occursin(note, sprint(show, test_op_twosample(wn, wn[1:700]; chart_choice=Persistence())))
  @test !occursin("Note", sprint(show, test_op_twosample(wn, rw; chart_choice=Shannon())))
  @test occursin("95.0% interval", sprint(show, confint_op(rw; chart_choice=Shannon())))
  @test occursin("90.0% interval", sprint(show, confint_op(rw; chart_choice=Shannon(), alpha=0.1)))
  @test occursin(note, sprint(show, confint_op(wn; chart_choice=Shannon())))
end

@testset "rejection rates and coverage" begin
  reps, n = 500, 1_000
  rw(r) = cumsum(randn(Xoshiro(r), n))
  rate(f) = mean(f, 1:reps)
  for chart in (Shannon(), Renyi(2), Tsallis(0.5), ShannonExtropy(), DistanceToWhiteNoise(), Persistence(),
    UpDownBalance())
    @test 0.01 <= rate(r -> test_op_twosample(rw(r), rw(r + reps); chart_choice=chart).asymp_reject) <= 0.10
    # Exact values for the random walk
    value = chart_stat_op(_RW_P, chart)
    @test 0.90 <= rate(r -> (ci = confint_op(rw(r); chart_choice=chart).ci; ci[1] <= value <= ci[2])) <= 0.99
  end
  wn(r) = randn(Xoshiro(r + 10_000), n)
  @test 0.01 <= rate(r -> test_op_twosample(wn(r), wn(r + reps); chart_choice=Persistence()).asymp_reject) <= 0.10
  @test rate(r -> test_op_twosample(wn(r), wn(r + reps); chart_choice=Shannon()).asymp_reject) <= 0.01
  @test rate(r -> test_op_twosample(wn(r), rw(r); chart_choice=Shannon()).asymp_reject) >= 0.95
end

# --- Bootstrap version of the test for two series ---

@testset "test_op_twosample_bootstrap: definition" begin
  x, y = cumsum(randn(Xoshiro(1), 600)), ar1_series(450, 0.5, 2)
  boot(a, b, n; kw...) = (Random.seed!(1); test_op_twosample_bootstrap(a, b, n; kw...))
  for m in 2:4, d in 1:2, chart in _TS_CHARTS
    _SOP._supports_pattern_length(chart, m) || continue
    r = boot(x, y, 200; chart_choice=chart, block_size=20, m, d, alpha=0.1)
    a = test_op_twosample(x, y; chart_choice=chart, m, d)
    @test (r.est_x, r.est_y, r.near_uniform) == (a.est_x, a.est_y, a.near_uniform)
    @test r.stat == r.est_x - r.est_y
    @test r.n_boot == length(r.boot_dist) == 200
    @test r.boot_crit == quantile(abs.(r.boot_dist), 0.9)
    @test r.boot_pval == count(abs.(r.boot_dist) .>= abs(r.stat)) / 200
    @test r.boot_reject == (abs(r.stat) > r.boot_crit)
  end
  # The spread of the resampled differences matches the asymptotic standard error
  for chart in (Shannon(), Renyi(2), DistanceToWhiteNoise(), Persistence())
    a = test_op_twosample(x, y; chart_choice=chart)
    r = boot(x, y, 4_000; chart_choice=chart, block_size=20)
    @test std(r.boot_dist) ≈ hypot(a.se_x, a.se_y) rtol = 0.25
    @test abs(mean(r.boot_dist)) < std(r.boot_dist)
  end
  # The logarithm base has no effect on the p-value
  @test boot(x, y, 300; chart_choice=Shannon(), block_size=20).boot_pval ==
        boot(x, y, 300; chart_choice=Shannon(base=6), block_size=20).boot_pval
end

@testset "blocks consist of patterns" begin
  # In the up and down series, only 2 patterns occur. Blocks of observations would create others.
  x = repeat([0.0, 1.0], 100) .+ (1:200) .* 1e-6
  @test count(>(0), count_op(x)[2]) == 2
  r = test_op_twosample_bootstrap(x, x[1:150], 200; chart_choice=Persistence(), block_size=5)
  @test all(b -> abs(b) < 1e-12, r.boot_dist)
  @test r.stat == 0 && r.boot_pval == 1 && !r.boot_reject
end

@testset "test_op_twosample_bootstrap: seeds, noise, and errors" begin
  x, y = randn(Xoshiro(1), 200), randn(Xoshiro(2), 150)
  f(; kw...) = test_op_twosample_bootstrap(x, y, 150; chart_choice=Persistence(), block_size=10, kw...)
  Random.seed!(4)
  first_call, second_call = f(), f()
  Random.seed!(4)
  @test _same(f(), first_call) && _same(f(), second_call)
  @test first_call.boot_dist != second_call.boot_dist
  ints = rand(Xoshiro(3), 0:2, 200)
  copy_ints = copy(ints)
  Random.seed!(1)
  r = test_op_twosample_bootstrap(ints, y, 50; chart_choice=Shannon(), block_size=10, add_noise=true)
  Random.seed!(1)
  noisy, noisy_y = ints .+ rand(200), y .+ rand(150)
  @test _same(r, test_op_twosample_bootstrap(noisy, noisy_y, 50; chart_choice=Shannon(), block_size=10))
  @test ints == copy_ints

  @test_throws UndefKeywordError test_op_twosample_bootstrap(x, y, 10; chart_choice=Shannon())
  for kw in ((; block_size=0), (; block_size=75), (; m=1), (; m=7), (; d=0), (; alpha=1.5), (; m=2),
    (; chart_choice=Shannon(base=1)), (; chart_choice=UpDownScaling(), m=4))
    @test_throws ArgumentError f(; kw...)
  end
  @test f(; block_size=74) isa OPTwoSampleTestResultBoot
  @test_throws ArgumentError test_op_twosample_bootstrap(x, y, 0; chart_choice=Shannon(), block_size=5)
  @test_throws ArgumentError test_op_twosample_bootstrap(x, y[1:5], 9; chart_choice=Shannon(), block_size=1)
end

@testset "test_op_twosample_bootstrap: printed result" begin
  wn, rw = randn(Xoshiro(1), 1_000), cumsum(randn(Xoshiro(2), 1_000))
  text(x, y, chart) = sprint(show, test_op_twosample_bootstrap(x, y, 100; chart_choice=chart, block_size=20))
  @test occursin("close to equally likely", text(wn, wn[1:700], Shannon()))
  @test !occursin("Note", text(wn, wn[1:700], Persistence()))
  t = text(rw, wn, Shannon())
  @test startswith(t, "OPTwoSampleTestResultBoot") && !occursin("Note", t)
  @test occursin("n_boot = 100", t) && occursin("< 0.01", t) && occursin("Reject H₀:      true", t)
end

@testset "test_op_twosample_bootstrap: rejection rates" begin
  reps, n = 300, 1_000
  rate(f) = mean(r -> f(r).boot_reject, 1:reps)
  rw(r) = cumsum(randn(Xoshiro(r), n))
  wn(r) = randn(Xoshiro(r + 10_000), n)
  boot(x, y, chart) = test_op_twosample_bootstrap(x, y, 200; chart_choice=chart, block_size=20)
  Random.seed!(1)
  for chart in (Shannon(), Tsallis(0.5), Persistence())
    @test 0.01 <= rate(r -> boot(rw(r), rw(r + reps), chart)) <= 0.10
  end
  @test 0.01 <= rate(r -> boot(wn(r), wn(r + reps), Persistence())) <= 0.10
  @test rate(r -> boot(wn(r), rw(r), Shannon())) >= 0.95
end
