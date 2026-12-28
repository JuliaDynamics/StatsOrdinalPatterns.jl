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
function _op_frequencies(codes, n_types::Int)
  p = zeros(n_types)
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
