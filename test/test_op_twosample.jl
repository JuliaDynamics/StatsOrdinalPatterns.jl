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
