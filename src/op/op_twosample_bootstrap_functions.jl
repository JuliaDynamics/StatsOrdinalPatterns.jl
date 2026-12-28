# Bootstrap version of the test for two independent series. It goes beyond Rey et al. (2024).
#
# The blocks consist of consecutive patterns and not of consecutive observations. Two
# neighboring blocks of observations would create patterns that do not occur in the series.

"""
    OPTwoSampleTestResultBoot

Result of the bootstrap test for two independent time series
[`test_op_twosample_bootstrap`](@ref).

Fields:
- `chart`: the chart choice the test was computed for.
- `stat::Float64`: value of the test statistic, the difference `est_x - est_y`.
- `boot_crit::Float64`: bootstrap critical value for the absolute difference.
- `boot_pval::Float64`: bootstrap two-sided p-value.
- `boot_reject::Bool`: whether the null hypothesis is rejected at the chosen level.
- `n_boot::Int`: number of bootstrap replications.
- `boot_dist::Vector{Float64}`: the `n_boot` resampled differences minus the observed
  difference, i.e. the bootstrap null distribution.
- `est_x::Float64`, `est_y::Float64`: estimates of the two series, as returned by
  [`stat_op`](@ref).
- `near_uniform::Bool`: whether both series are close to equally likely patterns, see
  [`OPTwoSampleTestResult`](@ref).

With Makie loaded, `plot(res)` draws a histogram of `boot_dist` with the rejection region,
the critical value and the observed difference.
"""
struct OPTwoSampleTestResultBoot{C}
  chart::C
  stat::Float64
  boot_crit::Float64
  boot_pval::Float64
  boot_reject::Bool
  n_boot::Int
  boot_dist::Vector{Float64}
  est_x::Float64
  est_y::Float64
  near_uniform::Bool
end

function Base.show(io::IO, r::OPTwoSampleTestResultBoot)
  println(io, "OPTwoSampleTestResultBoot")
  println(io, "  Chart:            ", r.chart)
  println(io, "  H₀:               the statistic has the same value for both processes")
  println(io, "  First series:     ", round(r.est_x,     digits=4))
  println(io, "  Second series:    ", round(r.est_y,     digits=4))
  println(io, "  Difference:       ", round(r.stat,      digits=4))
  println(io, "  ─────────────────────────────")
  println(io, "  Bootstrap  (n_boot = ", r.n_boot, ")")
  println(io, "    Critical value: ", round(r.boot_crit, digits=4))
  println(io, "    p-value:        ", _fmt_pval(r.boot_pval, r.n_boot))
  print(io,   "    Reject H₀:      ", r.boot_reject)
  if r.near_uniform && _op_degenerate_at_uniform(r.chart)
    print(io, "\n  Note: The patterns are close to equally likely, as for white noise. The\n",
      "        bootstrap is not reliable for this statistic.")
  end
end

"""
    test_op_twosample_bootstrap(ts_x, ts_y, n_boot; chart_choice, block_size, m=3, d=1,
                                alpha=0.05, add_noise=false)

Test with a block bootstrap whether a statistic based on ordinal patterns has the same value
for the processes behind two independent time series, and return an
[`OPTwoSampleTestResultBoot`](@ref). The test is two-sided.

The function tests the same null hypothesis as [`test_op_twosample`](@ref). It does not use the
asymptotic variance, which can be useful if neighboring patterns are dependent over many
lags. Each series is resampled separately in blocks of consecutive patterns. The observed
difference of the two estimates is compared with the resampled differences, from which the
observed difference is subtracted. The method is an extension of this package and not part of
Rey, Frery, Gambini, and Lucini (2024).

The resampling runs in parallel. `Random.seed!` before the call makes the result reproducible
for any number of threads.

- `ts_x`, `ts_y`: the two time series. Their lengths can differ.
- `n_boot::Int`: number of bootstrap replications.
- `chart_choice`: one of `Shannon()`, `ShannonExtropy()`, `Renyi(q)`, `Tsallis(q)`,
  `DistanceToWhiteNoise()`, `UpDownBalance()`, `Persistence()`, `RotationalAsymmetry()`,
  `UpDownScaling()`.
- `block_size::Int`: number of consecutive patterns in a block, at most half of the patterns of
  the shorter series. There is no default, because a suitable value depends on the data. Blocks
  that are too short ignore a part of the dependence. Try several values.
- `m::Int=3`: length of the ordinal patterns, from 2 to 6. `RotationalAsymmetry()` and
  `UpDownScaling()` require `m = 3`, and `Persistence()` requires `m ≥ 3`.
- `d::Int=1`: delay between observations of a pattern.
- `alpha=0.05`: significance level.
- `add_noise::Bool=false`: add uniform noise to both series to break ties. It is only suitable
  for integer data. The noise is added once, before the resampling.

The two series must be independent of each other. For two series that are close to white noise,
the entropies, the extropy, and `DistanceToWhiteNoise()` are not reliable, and the field
`near_uniform` is `true`.

```julia
x, y = cumsum(randn(1000)), randn(1000)
test_op_twosample_bootstrap(x, y, 1_000; chart_choice=Renyi(2), block_size=40)
```
"""
function test_op_twosample_bootstrap(
  ts_x, ts_y, n_boot::Int; chart_choice, block_size::Int, m::Int=3, d::Int=1, alpha=0.05,
  add_noise::Bool=false
)
  max_lag = (m - 1) * d
  _check_op_inference(chart_choice, m, d, alpha, max_lag)
  n_boot >= 1 || throw(ArgumentError("n_boot must be at least 1, got n_boot = $n_boot."))
  if add_noise
    ts_x = ts_x .+ rand(length(ts_x))
    ts_y = ts_y .+ rand(length(ts_y))
  end
  x = _op_estimate(ts_x, chart_choice, m, d, max_lag)
  y = _op_estimate(ts_y, chart_choice, m, d, max_lag)
  1 <= block_size <= min(x.n, y.n) ÷ 2 || throw(ArgumentError(
    "block_size must be between 1 and $(min(x.n, y.n) ÷ 2), which is half of the patterns of " *
    "the shorter series, got block_size = $block_size."
  ))

  stat = x.est - y.est
  boot_dist = _simulate_boot(n_boot) do range
    p = zeros(factorial(m))
    codes_x, codes_y = similar(x.codes), similar(y.codes)
    map(range) do _
      _resample_1d!(codes_x, x.codes, block_size)
      _resample_1d!(codes_y, y.codes, block_size)
      est_x = chart_stat_op(_op_frequencies!(p, codes_x), chart_choice)
      est_y = chart_stat_op(_op_frequencies!(p, codes_y), chart_choice)
      est_x - est_y - stat
    end
  end

  crit = quantile(abs.(boot_dist), 1 - alpha)
  return OPTwoSampleTestResultBoot(
    chart_choice, stat, crit, mean(b -> abs(b) >= abs(stat), boot_dist),
    _signals(stat, crit, :two_sided), n_boot, boot_dist, x.est, y.est,
    x.near_uniform && y.near_uniform
  )
end
