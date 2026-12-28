
"""
    DistanceToWhiteNoise()

Chart choice for the Δ-chart. The statistic measures the squared Euclidean distance of the
ordinal-pattern distribution to the uniform distribution obtained under white noise. See
Equation (3) in Weiß and Testik (2023).
"""
struct DistanceToWhiteNoise <: ComplexityEstimator end

"""
    UpDownBalance()

Chart choice for the β-chart (up-down balance) by Bandt (2019), Equation (3). The
statistic is the relative frequency of the increasing pattern minus the relative frequency
of the decreasing pattern. It is available for every pattern length `m ≥ 2`:

``\\hat{\\beta} = \\hat{p}_1 - \\hat{p}_{m!}``

The patterns are ordered by their Lehmer index (see [`perm_to_lehm_idx`](@ref)), so the
increasing pattern is always the first and the decreasing pattern always the last of the
`m!` patterns. The statistic is 1 for an increasing and -1 for a decreasing time series.
For `m = 3`, it is the statistic ``\\hat{p}_1 - \\hat{p}_6`` of Bandt (2019).

Asymptotic tests are available for `m = 2` and `m = 3`. Use [`test_op_bootstrap`](@ref)
for longer patterns.
"""
struct UpDownBalance <: ComplexityEstimator end

"""
    Persistence()

Chart choice for the τ-chart (persistence) by Bandt (2019), Equation (4). The statistic is
the relative frequency of the two monotone patterns minus its expected value `2 / m!` for
i.i.d. data. It is available for every pattern length `m ≥ 3`:

``\\hat{\\tau} = \\hat{p}_1 + \\hat{p}_{m!} - 2/m!``

The patterns are ordered by their Lehmer index (see [`perm_to_lehm_idx`](@ref)), so the
increasing pattern is always the first and the decreasing pattern always the last of the
`m!` patterns. For `m = 3`, this is the statistic ``\\hat{p}_1 + \\hat{p}_6 - 1/3`` of
Bandt (2019). For `m = 2`, both patterns are monotone and the statistic would always be 0,
so this length raises an `ArgumentError`.

The asymptotic test is available for `m = 3`. Use [`test_op_bootstrap`](@ref) for longer
patterns. Monotone patterns become rare for large `m`, so long patterns need long time
series.

The charts for generalized ordinal patterns use another statistic with this chart choice,
see [`chart_stat_gop`](@ref).
"""
struct Persistence <: ComplexityEstimator end

"""
    RotationalAsymmetry()

Chart choice for the γ-chart (rotational asymmetry) by Bandt (2019), Equation (5). The
statistic is defined for pattern length `m = 3` only:

``\\hat{\\gamma} = \\hat{p}_3 + \\hat{p}_5 - \\hat{p}_2 - \\hat{p}_4``

Any other pattern length raises an `ArgumentError`.
"""
struct RotationalAsymmetry <: ComplexityEstimator end

"""
    UpDownScaling()

Chart choice for the δ-chart (up-down scaling) by Bandt (2019), Equation (6). The
statistic is defined for pattern length `m = 3` only:

``\\hat{\\delta} = \\hat{p}_2 + \\hat{p}_3 - \\hat{p}_4 - \\hat{p}_5``

Any other pattern length raises an `ArgumentError`.
"""
struct UpDownScaling <: ComplexityEstimator end

# Pattern lengths for which a chart statistic is defined. β and τ only use the two monotone
# patterns, which are the first and the last pattern in the Lehmer order for every m. τ is
# constant for m = 2, where every pattern is monotone. γ and δ are contrasts of the four
# other patterns of length 3. The package has no version of them for longer patterns.
_supports_pattern_length(_, m) = true
_supports_pattern_length(::UpDownBalance, m) = m >= 2
_supports_pattern_length(::Persistence, m) = m >= 3
_supports_pattern_length(::Union{RotationalAsymmetry,UpDownScaling}, m) = m == 3

_pattern_length_text(::UpDownBalance) = "m ≥ 2"
_pattern_length_text(::Persistence) = "m ≥ 3"
_pattern_length_text(::Union{RotationalAsymmetry,UpDownScaling}) = "m = 3"

# Throw an `ArgumentError` if the statistic is not defined for pattern length `m`.
# `chart_stat_op` calls this check, so it covers every function that computes a statistic.
# Functions that compute it in separate tasks call it before they start the tasks, because
# the error would otherwise arrive as a `TaskFailedException`.
function _check_pattern_length(chart_choice, m)
  _supports_pattern_length(chart_choice, m) || throw(ArgumentError(
    "$(chart_choice) is only defined for ordinal patterns of length " *
    "$(_pattern_length_text(chart_choice)), got m = $m."
  ))
  return nothing
end

# Check the pattern length and the parameters of a chart, such as the logarithm base, by
# computing its statistic once. The simulations call this before they start their tasks.
function _check_op_chart(chart_choice, m)
  chart_stat_op(fill(1 / factorial(m), factorial(m)), chart_choice)
  return nothing
end

# Pattern length m of a vector with the frequencies of all m! patterns
function _pattern_length(p_vec)
  m, m_fact = 1, 1
  while m_fact < length(p_vec)
    m += 1
    m_fact *= m
  end
  m_fact == length(p_vec) || throw(ArgumentError(
    "the vector of pattern frequencies must have m! elements, got $(length(p_vec))."
  ))
  return m
end

"""
    chart_stat_op(p_vec, chart_choice)

Compute the (in-control) chart statistic of an ordinal-pattern distribution `p_vec` for the
given chart choice.

- `p_vec`: vector of (relative) ordinal-pattern frequencies of length `m!`, ordered by
  their Lehmer index (see [`perm_to_lehm_idx`](@ref)).
- `chart_choice`: one of `Shannon()`, `ShannonExtropy()`, `Renyi(q)`, `Tsallis(q)`,
  `DistanceToWhiteNoise()`, `UpDownBalance()`, `Persistence()`, `RotationalAsymmetry()`,
  `UpDownScaling()`.

Returns the value of the chart statistic. The Shannon and Shannon-extropy statistics
follow Equation (3) in Weiß and Testik (2023); the β-, τ-, γ- and δ-statistics follow
Equations (3) to (6) in Bandt (2019).

The Shannon and Shannon-extropy statistics are computed in the logarithm base of
`chart_choice`, which must be larger than 1. Note that `Shannon()` and `ShannonExtropy()`
default to base 2 in ComplexityMeasures.jl; use `Shannon(base=exp(1))` for the natural
logarithm used in the papers. See the section on the logarithm base in the docs.

The Rényi and the Tsallis entropy of order `q` generalize the Shannon entropy:

``H^{R}_q = \\frac{1}{1-q} \\log \\sum_i \\hat{p}_i^q, \\qquad
H^{T}_q = \\frac{k}{q-1} \\Big(1 - \\sum_i \\hat{p}_i^q\\Big)``

The types are those of ComplexityMeasures.jl. An order `q < 1` gives rare patterns more
weight than the Shannon entropy, and an order `q > 1` gives them less weight. The order must
be positive and finite. `Renyi(q, base)` uses base 2 by default, and the base must be larger
than 1. `Tsallis(q; k)` has no logarithm and therefore no base, and the factor `k`, by default
1, must be positive. As in ComplexityMeasures.jl, both return the Shannon entropy in the base
of the chart for `q = 1`, for `Tsallis` without the factor `k`.

The statistics support the following pattern lengths. Other lengths raise an
`ArgumentError`.

| Chart choice | Pattern length |
|:-------------|:---------------|
| `Shannon()`, `ShannonExtropy()`, `Renyi(q)`, `Tsallis(q)`, `DistanceToWhiteNoise()` | any `m` |
| `UpDownBalance()` | `m ≥ 2` |
| `Persistence()` | `m ≥ 3` |
| `RotationalAsymmetry()`, `UpDownScaling()` | `m = 3` only |
"""
function chart_stat_op(p_vec, chart_choice::Shannon) # H-chart: Equation (3), page 342, Weiss and Testik (2023)
  value = 0.0
  for i in axes(p_vec, 1)
    p_vec[i] > 0 && (value -= p_vec[i] * log(p_vec[i])) # to avoid log(0)
  end
  return value / log_base(chart_choice)
end

# Hex-chart: Equation (3), page 342, Weiss and Testik (2023), Equation (15), page 6 in the paper
function chart_stat_op(p_vec, chart_choice::ShannonExtropy)
  value = 0.0
  for i in axes(p_vec, 1)
    p_vec[i] < 1 && (value -= (1 - p_vec[i]) * log(1 - p_vec[i])) # to avoid log of negative value
  end
  return value / log_base(chart_choice)
end

# Rényi entropy of order q. The largest frequency is taken out of the sum, because all p^q
# are rounded to zero for a large order q, and the entropy would be infinite.
function chart_stat_op(p_vec, chart_choice::Renyi)
  _check_entropy_parameters(chart_choice)
  q = chart_choice.q
  q ≈ 1 && return chart_stat_op(p_vec, Shannon(base=chart_choice.base))
  p_max = maximum(p_vec)
  value = 0.0
  for i in axes(p_vec, 1)
    p_vec[i] > 0 && (value += (p_vec[i] / p_max)^q)
  end
  return (log(value) + q * log(p_max)) / (1 - q) / log_base(chart_choice)
end

# Tsallis entropy of order q
function chart_stat_op(p_vec, chart_choice::Tsallis)
  _check_entropy_parameters(chart_choice)
  (; q, k) = chart_choice
  q ≈ 1 && return chart_stat_op(p_vec, Shannon(base=chart_choice.base))
  value = 0.0
  for i in axes(p_vec, 1)
    p_vec[i] > 0 && (value += p_vec[i]^q)
  end
  return k * (1 - value) / (q - 1)
end

# The order q = 0 only counts the patterns that occur, and q = Inf only uses the largest
# frequency. Both are not differentiable and are left out. A negative factor k would flip the
# sign of the entropy and thereby the direction of the lower sided tests.
function _check_entropy_parameters(chart_choice::Union{Renyi,Tsallis})
  q = chart_choice.q
  isfinite(q) && q > 0 || throw(ArgumentError(
    "the order q of $(chart_choice) must be positive and finite, got q = $q."
  ))
  chart_choice isa Tsallis && !(isfinite(chart_choice.k) && chart_choice.k > 0) && throw(
    ArgumentError("the factor k of $(chart_choice) must be positive and finite, " *
                  "got k = $(chart_choice.k).")
  )
  return nothing
end

# Natural logarithm of the logarithm base of an entropy chart.
#
# The asymptotic theory of all tests is derived for the natural logarithm. An entropy in
# base b equals the entropy under the natural logarithm divided by log(b), so the
# statistics are computed with the natural logarithm and divided by `log_base` at the end,
# and theoretical quantities are converted the same way. Every Shannon, ShannonExtropy, or Renyi
# computation passes through this function, which makes it the single place where the
# base is validated. Bases in (0, 1) are rejected because log(b) < 0 flips the sign of the
# entropy and thereby the direction of every lower sided test, without raising an error.
function log_base(chart_choice::Union{Shannon,ShannonExtropy,Renyi})
  base = chart_choice.base
  base > 1 || throw(ArgumentError(
    "the logarithm base of $(chart_choice) must be larger than 1, got base = $base. " *
    "Use for example $(_natural_log_example(chart_choice)) for the natural " *
    "logarithm."
  ))
  return log(base)
end

_natural_log_example(chart_choice) = "$(nameof(typeof(chart_choice)))(base=exp(1))"
_natural_log_example(chart_choice::Renyi) = "Renyi($(chart_choice.q), exp(1))"

# All other charts carry no logarithm base.
log_base(_) = 1.0

# Δ-chart: Equation (3), page 342, Weiss and Testik (2023)
function chart_stat_op(p_vec, ::DistanceToWhiteNoise)
  op_length = length(p_vec)
  value = 0.0
  for i in axes(p_vec, 1)
    value += (p_vec[i] - 1 / op_length)^2
  end
  return value
end

# β-chart: Bandt (2019), equation (3), for any pattern length m ≥ 2
function chart_stat_op(p_vec, chart_choice::UpDownBalance)
  _check_pattern_length(chart_choice, _pattern_length(p_vec))
  return first(p_vec) - last(p_vec)
end

# τ-chart: Bandt (2019), equation (4), for any pattern length m ≥ 3
function chart_stat_op(p_vec, chart_choice::Persistence)
  _check_pattern_length(chart_choice, _pattern_length(p_vec))
  return first(p_vec) + last(p_vec) - 2 / length(p_vec)
end

# γ-chart: Bandt (2019), equation (5), m = 3 only
function chart_stat_op(p_vec, chart_choice::RotationalAsymmetry)
  _check_pattern_length(chart_choice, _pattern_length(p_vec))
  return p_vec[3] + p_vec[5] - p_vec[2] - p_vec[4]
end

# δ-chart: Bandt (2019), equation (6), m = 3 only
function chart_stat_op(p_vec, chart_choice::UpDownScaling)
  _check_pattern_length(chart_choice, _pattern_length(p_vec))
  return p_vec[2] + p_vec[3] - p_vec[5] - p_vec[4]
end
