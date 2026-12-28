# Asymptotic variance of the ordinal pattern statistics, following Rey, Frery, Gambini, and
# Lucini (2024), doi 10.1016/j.chaos.2024.115481.
#
# The relative frequencies p̂ of the patterns are asymptotically normal with a covariance
# matrix Σ / n. A statistic T(p̂) is then asymptotically normal with variance g'Σg / n, where g
# is the vector of the derivatives of T (delta method). The paper treats the Shannon, Rényi,
# and Tsallis entropy. The derivatives of the other statistics are our extension.
#
# This does not work if all patterns are equally likely, for example for white noise. The
# derivatives of the entropies, of the extropy, and of Δ are then all equal, and the variance
# is zero.

# --- 1. Pattern sequence and covariance matrix ---

# Lehmer index of the pattern at every time point
function _op_codes(ts, m::Int, d::Int)
  codes = Vector{Int}(undef, length(ts) - (m - 1) * d)
  win, idx_used = zeros(Int, m), zeros(Int, m)
  for i in eachindex(codes)
    sortperm!(win, view(ts, range(i; step=d, length=m)))
    codes[i] = perm_to_lehm_idx!(win, idx_used)
    fill!(idx_used, 0)
  end
  return codes
end

# Relative frequencies of the `n_types` patterns
_op_frequencies(codes, n_types::Int) = _op_frequencies!(zeros(n_types), codes)
function _op_frequencies!(p, codes)
  fill!(p, 0)
  for c in codes
    p[c] += 1
  end
  return p ./= length(codes)
end

# Covariance matrix Σ of √n (p̂ - p), Equations (6), (9), and (10) of Rey et al. (2024):
#
#   Σ = diag(p) - (2L + 1) p p' + Σ_{ℓ=1}^{L} (Q(ℓ) + Q(ℓ)')
#
# Q(ℓ)[i, j] is the relative frequency of pattern i at time t and pattern j at time t + ℓ. The
# sum contains every lag ℓ up to L = `max_lag`. Patterns with a delay d share observations up
# to lag (m - 1)d, but patterns of a random walk are also dependent at the lags between the
# multiples of d.
#
# The R code of the authors uses only every ℓ-th pair at lag ℓ. All pairs are used here, so the
# results differ slightly from the R code.
function _op_covariance(codes, p, max_lag::Int)
  n = length(codes)
  Σ = -(2 * max_lag + 1) .* (p .* p')
  for i in eachindex(p)
    Σ[i, i] += p[i]
  end
  for l in 1:max_lag
    w = 1 / (n - l)
    for t in 1:n-l
      i, j = codes[t], codes[t+l]
      Σ[i, j] += w
      Σ[j, i] += w
    end
  end
  return Σ
end

# --- 2. Derivatives ---

# Quantity whose difference is tested. It is the statistic itself, except for the Rényi
# entropy. The paper uses the sum f = Σ p^q for it, see Equation (40).
_op_delta_value(p, chart_choice) = chart_stat_op(p, chart_choice)
function _op_delta_value(p, chart_choice::Renyi)
  _check_entropy_parameters(chart_choice)
  q = chart_choice.q
  q ≈ 1 && return chart_stat_op(p, Shannon(base=chart_choice.base))
  return sum(x -> x > 0 ? x^q : 0.0, p)
end

# Derivatives of `_op_delta_value` for every pattern, up to a constant that is the same for all
# patterns. The constant has no effect because the frequencies sum to 1. The derivative of an
# entropy does not exist for a pattern that does not occur. It is set to zero, which leaves
# the pattern out, as in the paper.

# Equation (17)
function _op_gradient(p, chart_choice::Shannon)
  b = log_base(chart_choice)
  return [x > 0 ? -(log(x) + 1) / b : 0.0 for x in p]
end

function _op_gradient(p, chart_choice::ShannonExtropy)
  b = log_base(chart_choice)
  return [x < 1 ? (log(1 - x) + 1) / b : 0.0 for x in p]
end

# Equation (18). The constant k / (q - 1) keeps the values finite for q close to 1.
function _op_gradient(p, chart_choice::Tsallis)
  _check_entropy_parameters(chart_choice)
  (; q, k) = chart_choice
  q ≈ 1 && return _op_gradient(p, Shannon(base=chart_choice.base))
  return [x > 0 ? k * (1 - q * x^(q - 1)) / (q - 1) : 0.0 for x in p]
end

# Equation (19)
function _op_gradient(p, chart_choice::Renyi)
  _check_entropy_parameters(chart_choice)
  q = chart_choice.q
  q ≈ 1 && return _op_gradient(p, Shannon(base=chart_choice.base))
  return [x > 0 ? q * x^(q - 1) : 0.0 for x in p]
end

_op_gradient(p, ::DistanceToWhiteNoise) = 2 .* (p .- 1 / length(p))

# The statistics of Bandt (2019) are sums and differences of frequencies.
function _op_gradient(p, chart_choice::Union{UpDownBalance,Persistence})
  _check_pattern_length(chart_choice, _pattern_length(p))
  g = zeros(length(p))
  g[begin] = 1.0
  g[end] = chart_choice isa Persistence ? 1.0 : -1.0
  return g
end

function _op_gradient(p, chart_choice::RotationalAsymmetry)
  _check_pattern_length(chart_choice, _pattern_length(p))
  return [0.0, -1.0, 1.0, -1.0, 1.0, 0.0]
end

function _op_gradient(p, chart_choice::UpDownScaling)
  _check_pattern_length(chart_choice, _pattern_length(p))
  return [0.0, 1.0, 1.0, -1.0, -1.0, 0.0]
end

# --- 3. Variance ---

# Asymptotic variance g'Σg of √n (T(p̂) - T(p)), Equations (27), (30), and (32).
#
# The derivatives are centered first. A constant in the derivatives then has no effect in finite
# samples either, where the rows of Σ do not sum exactly to zero. Values that are zero except
# for rounding errors are set to zero. The estimate can be negative in short series, because Σ
# is not always positive semidefinite. The caller has to handle this.
function _op_variance(p, Σ, chart_choice)
  g = _op_gradient(p, chart_choice)
  size_g = sum(p .* g .^ 2)
  g .-= dot(p, g)
  σ² = dot(g, Σ, g)
  return abs(σ²) <= 1e-14 * size_g ? 0.0 : σ²
end

# --- 4. Estimates and standard errors of one series ---

# Is the hypothesis that all patterns are equally likely not rejected at the 5% level? The test
# statistic n ‖p̂ - 1/k‖² is a weighted sum of chi-squared variables. It is approximated by
# a scaled chi-squared variable with the same mean and variance. This check is not in the paper.
function _op_near_uniform(p, Σ, n::Int)
  k = length(p)
  trace, trace_sq = tr(Σ), sum(abs2, Σ)
  # No usable variance, for example for a periodic series
  trace > 0 || return maximum(x -> abs(x - 1 / k), p) < 1e-8
  scale, df = trace_sq / trace, trace^2 / trace_sq
  return ccdf(Chisq(df), n * sum(x -> (x - 1 / k)^2, p) / scale) >= 0.05
end

# Does the variance of the statistic vanish if all patterns are equally likely? This holds if
# all derivatives are then equal, namely for the entropies, the extropy, and Δ.
_op_degenerate_at_uniform(_) = true
_op_degenerate_at_uniform(::Union{UpDownBalance,Persistence,RotationalAsymmetry,UpDownScaling}) = false

# Absolute derivative of the statistic with respect to `_op_delta_value`. It converts the
# standard error to the scale of `stat_op`.
_op_delta_slope(value, chart_choice) = 1.0
function _op_delta_slope(value, chart_choice::Renyi)
  chart_choice.q ≈ 1 && return 1.0
  return 1 / (abs(1 - chart_choice.q) * value * log_base(chart_choice))
end

# Statistic of one series from `_op_delta_value`
_op_from_delta_value(value, chart_choice) = value
function _op_from_delta_value(value, chart_choice::Renyi)
  chart_choice.q ≈ 1 && return value
  return log(max(value, 0.0)) / (1 - chart_choice.q) / log_base(chart_choice)
end

# Smallest and largest possible value of the statistic for `k` patterns. All statistics take
# them either if only one pattern occurs or if all patterns are equally likely.
function _op_stat_range(chart_choice, k::Int)
  values = [chart_stat_op([Float64(i == j) for i in 1:k], chart_choice) for j in 1:k]
  return extrema(push!(values, chart_stat_op(fill(1 / k, k), chart_choice)))
end

function _check_op_inference(chart_choice, m, d, alpha, max_lag)
  2 <= m <= 6 || throw(ArgumentError("m must be between 2 and 6, got m = $m."))
  d >= 1 || throw(ArgumentError("d must be at least 1, got d = $d."))
  0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1, got alpha = $alpha."))
  max_lag >= (m - 1) * d || throw(ArgumentError(
    "max_lag must be at least (m - 1) * d = $((m - 1) * d), because the patterns share " *
    "observations up to this lag, got max_lag = $max_lag."
  ))
  return _check_op_chart(chart_choice, m)
end

# Estimate and standard error of one series. `value` and `se_value` are on the scale of
# `_op_delta_value`, `est` and `se` on the scale of `stat_op`. The standard error is `NaN` if
# the estimated variance is negative.
function _op_estimate(ts, chart_choice, m::Int, d::Int, max_lag::Int)
  n = length(ts) - (m - 1) * d
  n >= max_lag + 2 || throw(ArgumentError(
    "a series with $(length(ts)) observations is too short for m = $m, d = $d, and " *
    "max_lag = $max_lag. At least $(max_lag + 2 + (m - 1) * d) observations are necessary."
  ))
  codes = _op_codes(ts, m, d)
  p = _op_frequencies(codes, factorial(m))
  Σ = _op_covariance(codes, p, max_lag)
  value = _op_delta_value(p, chart_choice)
  σ² = _op_variance(p, Σ, chart_choice)
  se_value = σ² < 0 ? NaN : sqrt(σ² / n)
  se = se_value * _op_delta_slope(value, chart_choice)
  est = chart_stat_op(p, chart_choice)
  return (; est, se, value, se_value, n, codes, near_uniform=_op_near_uniform(p, Σ, n))
end

# --- 5. Test for two independent series ---

"""
    OPTwoSampleTestResult

Result of the asymptotic test for two independent time series [`test_op_twosample`](@ref).

Fields:
- `chart`: the chart choice the test was computed for.
- `stat::Float64`: value of the test statistic `W`, the standardized difference of the two
  estimates. It is positive if the estimate of the first series is larger.
- `asymp_crit::Float64`: asymptotic critical value for the absolute value of `W`.
- `asymp_pval::Float64`: asymptotic two-sided p-value.
- `asymp_reject::Bool`: whether the null hypothesis is rejected at the chosen level.
- `est_x::Float64`, `est_y::Float64`: estimates of the two series, as returned by
  [`stat_op`](@ref).
- `se_x::Float64`, `se_y::Float64`: standard errors of the two estimates. A standard error is
  `NaN` if the estimated variance is negative.
- `n_x::Int`, `n_y::Int`: number of ordinal patterns of the two series.
- `near_uniform::Bool`: whether both series are close to equally likely patterns, for example
  because they are white noise. The entropies, the extropy, and `DistanceToWhiteNoise()` then
  almost never reject.
"""
struct OPTwoSampleTestResult{C}
  chart::C
  stat::Float64
  asymp_crit::Float64
  asymp_pval::Float64
  asymp_reject::Bool
  est_x::Float64
  est_y::Float64
  se_x::Float64
  se_y::Float64
  n_x::Int
  n_y::Int
  near_uniform::Bool
end

_fmt_estimate(est, se, n) = "$(round(est, digits=4)) (standard error $(_fmt_sig(se)), $n patterns)"

# Notes below the printed results
function _print_op_note(io, chart_choice, available::Bool, near_uniform::Bool, what)
  if !available
    print(io, "\n  Note: $what not available, because an estimated variance is zero or negative.")
  end
  if near_uniform && _op_degenerate_at_uniform(chart_choice)
    print(io, "\n  Note: The patterns are close to equally likely, as for white noise. The\n",
      "        normal approximation does not hold for this statistic.")
  end
end

function Base.show(io::IO, r::OPTwoSampleTestResult)
  println(io, "OPTwoSampleTestResult")
  println(io, "  Chart:            ", r.chart)
  println(io, "  H₀:               the statistic has the same value for both processes")
  println(io, "  First series:     ", _fmt_estimate(r.est_x, r.se_x, r.n_x))
  println(io, "  Second series:    ", _fmt_estimate(r.est_y, r.se_y, r.n_y))
  println(io, "  Statistic W:      ", round(r.stat,       digits=4))
  println(io, "  ─────────────────────────────")
  println(io, "  Asymptotic test")
  println(io, "    Critical value: ", round(r.asymp_crit, digits=4))
  println(io, "    p-value:        ", _fmt_pval(r.asymp_pval))
  print(io,   "    Reject H₀:      ", r.asymp_reject)
  _print_op_note(io, r.chart, !isnan(r.stat), r.near_uniform, "The test is")
end

"""
    test_op_twosample(ts_x, ts_y; chart_choice, m=3, d=1, alpha=0.05,
                      max_lag=(m - 1) * d, add_noise=false)

Test whether a statistic based on ordinal patterns has the same value for the processes behind
two independent time series, and return an [`OPTwoSampleTestResult`](@ref). The test is
two-sided.

The method was proposed by Rey, Frery, Gambini, and Lucini (2024)
<doi:10.1016/j.chaos.2024.115481> for the Shannon, the Rényi, and the Tsallis entropy. The
other statistics are an extension of this package. The test statistic is

``W = \\frac{\\hat{H}_x - \\hat{H}_y}{\\sqrt{\\hat{\\sigma}^2_x / n_x + \\hat{\\sigma}^2_y / n_y}}``

and is compared with the standard normal distribution. The variances account for the
dependence between neighboring patterns. For `Renyi(q)`, the sum ``\\sum_i \\hat{p}_i^q`` takes
the place of the entropy, as in the paper. The sign of `W` is always the sign of the difference
of the two entropies.

- `ts_x`, `ts_y`: the two time series. Their lengths can differ.
- `chart_choice`: one of `Shannon()`, `ShannonExtropy()`, `Renyi(q)`, `Tsallis(q)`,
  `DistanceToWhiteNoise()`, `UpDownBalance()`, `Persistence()`, `RotationalAsymmetry()`,
  `UpDownScaling()`. The logarithm base has no effect on `W`. `Shannon(base=factorial(m))` gives
  entropies between 0 and 1.
- `m::Int=3`: length of the ordinal patterns, from 2 to 6. `RotationalAsymmetry()` and
  `UpDownScaling()` require `m = 3`, and `Persistence()` requires `m ≥ 3`.
- `d::Int=1`: delay between observations of a pattern.
- `alpha=0.05`: significance level.
- `max_lag::Int=(m - 1) * d`: largest lag at which patterns are treated as dependent. The
  default is the largest lag at which two patterns share observations, as in the paper. A larger
  value can be necessary for processes with strong dependence.
- `add_noise::Bool=false`: add uniform noise to both series to break ties. It is only suitable
  for integer data.

Please note the following points:

- The two series must be independent of each other. Use [`stat_op_dependence`](@ref) to measure
  whether two series move together.
- Two different processes can have the same entropy. If the test does not reject, the series
  need not behave alike.
- If all patterns are equally likely, as for white noise, the variance of the entropies, of the
  extropy, and of `DistanceToWhiteNoise()` is zero. For two such series, the test almost never
  rejects, and the field `near_uniform` is `true`. The other four statistics do not have this
  problem. Use [`test_op`](@ref) to test a single series for serial dependence.
- The test needs long series. As a rough guide, each series should have at least `40 * m!`
  patterns.
- The test is not suitable for processes with a long memory. For fractional Brownian motion with
  Hurst exponent 0.7, it rejected a true null hypothesis in about 8% to 14% of the cases instead of 5%.
- `W` and the p-value are `NaN` if an estimated variance is negative or if both are zero. The
  null hypothesis is then not rejected.

```julia
x, y = cumsum(randn(1000)), randn(1000)
test_op_twosample(x, y; chart_choice=Shannon())
test_op_twosample(x, y; chart_choice=Persistence())
```
"""
function test_op_twosample(
  ts_x, ts_y; chart_choice, m::Int=3, d::Int=1, alpha=0.05, max_lag::Int=(m - 1) * d,
  add_noise::Bool=false
)
  _check_op_inference(chart_choice, m, d, alpha, max_lag)
  if add_noise
    ts_x = ts_x .+ rand(length(ts_x))
    ts_y = ts_y .+ rand(length(ts_y))
  end
  x = _op_estimate(ts_x, chart_choice, m, d, max_lag)
  y = _op_estimate(ts_y, chart_choice, m, d, max_lag)

  # Equations (39) and (40). The sum in the Rényi entropy falls if the entropy rises for q > 1,
  # so the sign is taken from the estimates.
  se = sqrt(x.se_value^2 + y.se_value^2)
  stat = se > 0 ? copysign((x.value - y.value) / se, x.est - y.est) : NaN
  crit = quantile(Normal(), 1 - alpha / 2)
  return OPTwoSampleTestResult(
    chart_choice, stat, crit, 2 * ccdf(Normal(), abs(stat)), _signals(stat, crit, :two_sided),
    x.est, y.est, x.se, y.se, x.n, y.n, x.near_uniform && y.near_uniform
  )
end

# --- 6. Confidence interval ---

"""
    OPConfintResult

Asymptotic confidence interval for a statistic based on ordinal patterns, see
[`confint_op`](@ref).

Fields:
- `chart`: the chart choice the interval was computed for.
- `est::Float64`: estimate, as returned by [`stat_op`](@ref).
- `se::Float64`: standard error of the estimate. It is `NaN` if the estimated variance is
  negative.
- `ci::Tuple{Float64,Float64}`: lower and upper limit of the interval.
- `alpha::Float64`: the confidence level is `1 - alpha`.
- `n_patterns::Int`: number of ordinal patterns.
- `near_uniform::Bool`: whether the series is close to equally likely patterns, for example
  because it is white noise. The intervals for the entropies, the extropy, and
  `DistanceToWhiteNoise()` are then not reliable.
"""
struct OPConfintResult{C}
  chart::C
  est::Float64
  se::Float64
  ci::Tuple{Float64,Float64}
  alpha::Float64
  n_patterns::Int
  near_uniform::Bool
end

function Base.show(io::IO, r::OPConfintResult)
  level = string(round(100 * (1 - r.alpha), digits=2), "%")
  println(io, "OPConfintResult")
  println(io, "  Chart:            ", r.chart)
  println(io, "  Estimate:         ", round(r.est, digits=4))
  println(io, "  Standard error:   ", _fmt_sig(r.se))
  println(io, "  Patterns:         ", r.n_patterns)
  print(io,   "  ", rpad(level * " interval:", 18), "[", round(r.ci[1], digits=4), ", ",
    round(r.ci[2], digits=4), "]")
  _print_op_note(io, r.chart, !isnan(r.ci[1]), r.near_uniform, "The interval is")
end

"""
    confint_op(ts; chart_choice, m=3, d=1, alpha=0.05, max_lag=(m - 1) * d, add_noise=false)

Compute an asymptotic confidence interval with level `1 - alpha` for a statistic based on
ordinal patterns, and return an [`OPConfintResult`](@ref). It shows how precisely the statistic
is estimated from the time series `ts`.

The interval is the estimate plus and minus a normal quantile times the standard error. The
standard error follows Rey, Frery, Gambini, and Lucini (2024)
<doi:10.1016/j.chaos.2024.115481>, see [`test_op_twosample`](@ref). The interval is limited to
the possible values of the statistic. For `Renyi(q)`, it is computed for the sum
``\\sum_i \\hat{p}_i^q`` and then transformed, so it is not symmetric around the estimate.

The keyword arguments are the same as in [`test_op_twosample`](@ref).

If all patterns are equally likely, as for white noise, the variance of the entropies, of the
extropy, and of `DistanceToWhiteNoise()` is zero, and their intervals are not reliable. The field
`near_uniform` is then `true`. Use [`test_op`](@ref) to test for serial dependence. The limits are
`NaN` if the estimated variance is zero or negative.

```julia
x = cumsum(randn(1000))
res = confint_op(x; chart_choice=Shannon(base=6))
res.ci
```
"""
function confint_op(
  ts; chart_choice, m::Int=3, d::Int=1, alpha=0.05, max_lag::Int=(m - 1) * d,
  add_noise::Bool=false
)
  _check_op_inference(chart_choice, m, d, alpha, max_lag)
  if add_noise
    ts = ts .+ rand(length(ts))
  end
  (; est, se, value, se_value, n, near_uniform) = _op_estimate(ts, chart_choice, m, d, max_lag)
  if se_value > 0
    half = quantile(Normal(), 1 - alpha / 2) * se_value
    limits = minmax(_op_from_delta_value(value - half, chart_choice),
      _op_from_delta_value(value + half, chart_choice))
    ci = clamp.(limits, _op_stat_range(chart_choice, factorial(m))...)
  else
    ci = (NaN, NaN)
  end
  return OPConfintResult(chart_choice, est, se, ci, Float64(alpha), n, near_uniform)
end
