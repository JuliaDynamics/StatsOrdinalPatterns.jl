# Test for equal entropies of two independent time series, following Rey, Frery, Gambini, and
# Lucini (2024), doi 10.1016/j.chaos.2024.115481.
#
# The relative frequencies p̂ of the patterns are asymptotically normal with a covariance
# matrix Σ / n. A statistic T(p̂) is then asymptotically normal with variance g'Σg / n, where g
# is the vector of the derivatives of T (delta method).
#
# This does not work if all patterns are equally likely, for example for white noise. The
# derivatives of an entropy are then all equal, and the variance is zero.

# --- 1. Pattern sequence and covariance matrix ---

# Lehmer index of the pattern at every time point
function _op_codes(ts, m::Int)
  codes = Vector{Int}(undef, length(ts) - m + 1)
  win, idx_used = zeros(Int, m), zeros(Int, m)
  for i in eachindex(codes)
    sortperm!(win, view(ts, range(i; length=m)))
    codes[i] = perm_to_lehm_idx!(win, idx_used)
    fill!(idx_used, 0)
  end
  return codes
end

# Relative frequencies of the `n_types` patterns
function _op_frequencies(codes, n_types::Int)
  p = zeros(n_types)
  for c in codes
    p[c] += 1
  end
  return p ./= length(codes)
end

# Covariance matrix Σ of √n (p̂ - p), Equations (6), (9), and (10) of Rey et al. (2024):
#
#   Σ = diag(p) - (2m - 1) p p' + Σ_{ℓ=1}^{m-1} (Q(ℓ) + Q(ℓ)')
#
# Q(ℓ)[i, j] is the relative frequency of pattern i at time t and pattern j at time t + ℓ. Two
# patterns share observations up to lag m - 1.
#
# The R code of the authors uses only every ℓ-th pair at lag ℓ. All pairs are used here, so the
# results differ slightly from the R code.
function _op_covariance(codes, p, m::Int)
  n = length(codes)
  Σ = -(2m - 1) .* (p .* p')
  for i in eachindex(p)
    Σ[i, i] += p[i]
  end
  for l in 1:m-1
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

# Absolute derivative of the statistic with respect to `_op_delta_value`. It converts the
# standard error to the scale of `stat_op`.
_op_delta_slope(value, chart_choice) = 1.0
function _op_delta_slope(value, chart_choice::Renyi)
  chart_choice.q ≈ 1 && return 1.0
  return 1 / (abs(1 - chart_choice.q) * value * log_base(chart_choice))
end

function _check_op_twosample(chart_choice, m, alpha)
  chart_choice isa Union{Shannon,Renyi,Tsallis} || throw(ArgumentError(
    "chart_choice must be Shannon(), Renyi(q), or Tsallis(q), got $chart_choice."
  ))
  2 <= m <= 6 || throw(ArgumentError("m must be between 2 and 6, got m = $m."))
  0 < alpha < 1 || throw(ArgumentError("alpha must be between 0 and 1, got alpha = $alpha."))
  return _check_op_chart(chart_choice, m)
end

# Estimate and standard error of one series. `value` and `se_value` are on the scale of
# `_op_delta_value`, `est` and `se` on the scale of `stat_op`. The standard error is `NaN` if
# the estimated variance is negative.
function _op_estimate(ts, chart_choice, m::Int)
  n = length(ts) - m + 1
  n >= m + 1 || throw(ArgumentError(
    "a series with $(length(ts)) observations is too short for m = $m. At least $(2m) " *
    "observations are necessary."
  ))
  codes = _op_codes(ts, m)
  p = _op_frequencies(codes, factorial(m))
  Σ = _op_covariance(codes, p, m)
  value = _op_delta_value(p, chart_choice)
  σ² = _op_variance(p, Σ, chart_choice)
  se_value = σ² < 0 ? NaN : sqrt(σ² / n)
  se = se_value * _op_delta_slope(value, chart_choice)
  return (; est=chart_stat_op(p, chart_choice), se, value, se_value, n)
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
end

_fmt_estimate(est, se, n) = "$(round(est, digits=4)) (standard error $(_fmt_sig(se)), $n patterns)"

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
  isnan(r.stat) &&
    print(io, "\n  Note: The test is not available, because an estimated variance is zero or negative.")
end

"""
    test_op_twosample(ts_x, ts_y; chart_choice, m=3, alpha=0.05, add_noise=false)

Test whether the ordinal patterns of two independent time series have the same entropy, and
return an [`OPTwoSampleTestResult`](@ref). The test is two-sided.

The method was proposed by Rey, Frery, Gambini, and Lucini (2024)
<doi:10.1016/j.chaos.2024.115481>. The test statistic is

``W = \\frac{\\hat{H}_x - \\hat{H}_y}{\\sqrt{\\hat{\\sigma}^2_x / n_x + \\hat{\\sigma}^2_y / n_y}}``

and is compared with the standard normal distribution. The variances account for the
dependence between patterns that share observations. For `Renyi(q)`, the sum
``\\sum_i \\hat{p}_i^q`` takes the place of the entropy, as in the paper. The sign of `W` is always
the sign of the difference of the two entropies.

- `ts_x`, `ts_y`: the two time series. Their lengths can differ.
- `chart_choice`: one of `Shannon()`, `Renyi(q)`, `Tsallis(q)`. The logarithm base has no effect
  on `W`. `Shannon(base=factorial(m))` gives entropies between 0 and 1.
- `m::Int=3`: length of the ordinal patterns, from 2 to 6.
- `alpha=0.05`: significance level.
- `add_noise::Bool=false`: add uniform noise to both series to break ties. It is only suitable
  for integer data.

Please note the following points:

- The two series must be independent of each other. Use [`stat_op_dependence`](@ref) to measure
  whether two series move together.
- Two different processes can have the same entropy. If the test does not reject, the series
  need not behave alike.
- The test is not suitable for two series that are close to white noise. All patterns are then
  equally likely, the variance of the entropy is zero, and the test almost never rejects. Use
  [`test_op`](@ref) to test a single series for serial dependence.
- `W` and the p-value are `NaN` if an estimated variance is negative or if both are zero. The
  null hypothesis is then not rejected.

```julia
x, y = cumsum(randn(1000)), randn(1000)
test_op_twosample(x, y; chart_choice=Shannon())
```
"""
function test_op_twosample(
  ts_x, ts_y; chart_choice, m::Int=3, alpha=0.05, add_noise::Bool=false
)
  _check_op_twosample(chart_choice, m, alpha)
  if add_noise
    ts_x = ts_x .+ rand(length(ts_x))
    ts_y = ts_y .+ rand(length(ts_y))
  end
  x = _op_estimate(ts_x, chart_choice, m)
  y = _op_estimate(ts_y, chart_choice, m)

  # Equations (39) and (40). The sum in the Rényi entropy falls if the entropy rises for q > 1,
  # so the sign is taken from the estimates.
  se = sqrt(x.se_value^2 + y.se_value^2)
  stat = se > 0 ? copysign((x.value - y.value) / se, x.est - y.est) : NaN
  crit = quantile(Normal(), 1 - alpha / 2)
  return OPTwoSampleTestResult(
    chart_choice, stat, crit, 2 * ccdf(Normal(), abs(stat)), _signals(stat, crit, :two_sided),
    x.est, y.est, x.se, y.se, x.n, y.n
  )
end
