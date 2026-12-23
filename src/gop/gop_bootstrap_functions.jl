# Bootstrap test of serial dependence based on generalized ordinal patterns, see
# Scheme 3 in Weiß and Schnurr (2024).

# ------------------------------------------------------------------------------
# 1. DISTANCES
# ------------------------------------------------------------------------------
"""
    GOPDistance

Abstract type for the distances between the observed and the expected distribution of the
generalized ordinal patterns (GOPs) used by [`test_gop_bootstrap`](@ref):
[`L1Distance`](@ref), [`L2Distance`](@ref), and [`HellingerDistance`](@ref).
"""
abstract type GOPDistance end

"""
    L1Distance()

Distance for [`test_gop_bootstrap`](@ref): the sum of the absolute differences,
``\\sum_i |p_i - p_{0,i}|``.
"""
struct L1Distance <: GOPDistance end

"""
    L2Distance()

Distance for [`test_gop_bootstrap`](@ref): the Euclidean distance,
``\\sqrt{\\sum_i (p_i - p_{0,i})^2}``.
"""
struct L2Distance <: GOPDistance end

"""
    HellingerDistance()

Distance for [`test_gop_bootstrap`](@ref): the sum of the squared differences of the square
roots, ``\\sum_i (\\sqrt{p_i} - \\sqrt{p_{0,i}})^2``, as in Weiß and Schnurr (2024). Other
definitions of the Hellinger distance take the square root of this sum or multiply it by 1/2.
"""
struct HellingerDistance <: GOPDistance end

_gop_distance(p, p0, ::L1Distance) = sum(abs(a - b) for (a, b) in zip(p, p0))
_gop_distance(p, p0, ::L2Distance) = sqrt(sum(abs2(a - b) for (a, b) in zip(p, p0)))
_gop_distance(p, p0, ::HellingerDistance) = sum(abs2(sqrt(a) - sqrt(b)) for (a, b) in zip(p, p0))

# The distances are not chart statistics.
function _check_ewma_gop_chart(fname, chart_choice)
  chart_choice isa GOPDistance || return nothing
  throw(ArgumentError("$fname: $chart_choice is a distance for test_gop_bootstrap. The EWMA " *
                      "charts need D_Chart() or Persistence()."))
end

# ------------------------------------------------------------------------------
# 2. STATISTIC
# ------------------------------------------------------------------------------
# Groups of patterns for `grouped=true`, as indices of the 13 patterns in the order of
# `compute_lookup_array_gop`: monotone upward {123, 122, 112}, monotone downward
# {321, 221, 211}, and the rest.
const _GOP_GROUPS = ((1, 10, 8), (6, 13, 11), (2, 3, 4, 5, 7, 9, 12))

_group_gops(p) = map(group -> sum(p[i] for i in group), _GOP_GROUPS)

# Distance between the relative GOP frequencies of `data` and the expected frequencies `p0`.
# `p`, `win`, and `ix` are work vectors.
function _gop_test_stat!(p, win, ix, data, p0, chart_choice, grouped, d)
  number_of_patterns = length(data) - 2d
  fill!(p, 0.0)
  for i in 1:number_of_patterns
    competerank!(win, view(data, i:d:(i+2d)), ix)
    p[_LOOKUP_GOP[win[1], win[2], win[3]]] += 1
  end
  p ./= number_of_patterns
  return grouped ? _gop_distance(_group_gops(p), _group_gops(p0), chart_choice) :
         _gop_distance(p, p0, chart_choice)
end

# Fill `resampled` with blocks drawn with replacement. `block_size=1` draws single values.
function _resample_1d!(resampled, data, block_size)
  n = length(data)
  curr_idx = 1
  while curr_idx <= n
    start_pos = rand(1:(n-block_size+1))
    for j in 0:min(block_size - 1, n - curr_idx)
      resampled[curr_idx+j] = data[start_pos+j]
    end
    curr_idx += block_size
  end
  return resampled
end

# Check the arguments. Returns the observed statistic and the resampled statistics.
function _bootstrap_gop(fname, data, n_boot; chart_choice, grouped, m, d, block_size)
  _check_chart(fname, chart_choice, L1Distance, L2Distance, HellingerDistance)
  m == 3 || throw(ArgumentError("$fname: only patterns of length m = 3 are supported, got $m."))
  d >= 1 || throw(ArgumentError("$fname: d must be at least 1, got $d."))
  n_boot >= 1 || throw(ArgumentError("$fname: n_boot must be at least 1, got $n_boot."))
  n = length(data)
  n > 2d || throw(ArgumentError("$fname: at least $(2d + 1) observations are needed for d = $d, got $n."))
  1 <= block_size <= n ||
    throw(ArgumentError("$fname: block_size must be between 1 and the length $n of the data, got $block_size."))
  all(isinteger, data) ||
    throw(ArgumentError("$fname: data must be a count or ordinal series with integer values."))

  # The patterns only depend on the ranks. Coding the observed values as 1, 2, ... removes
  # gaps in the support.
  values = sort(unique(data))
  codes = [searchsortedfirst(values, x) for x in data]
  frequencies = [count(==(k), codes) / n for k in eachindex(values)]

  # The expected pattern distribution under independence follows from the sample marginal
  # distribution. It is computed once and used for the observed and the resampled series.
  p0 = zeros(13)
  fill_p0!(p0, DiscreteNonParametric(eachindex(values), frequencies))

  p, win, ix = zeros(13), zeros(Int, 3), zeros(Int, 3)
  stat = _gop_test_stat!(p, win, ix, codes, p0, chart_choice, grouped, d)
  resampled = similar(codes)
  boot_dist = map(1:n_boot) do _
    _resample_1d!(resampled, codes, block_size)
    _gop_test_stat!(p, win, ix, resampled, p0, chart_choice, grouped, d)
  end
  return stat, boot_dist
end

# ------------------------------------------------------------------------------
# 3. BOOTSTRAP WRAPPER
# ------------------------------------------------------------------------------
"""
    bootstrap_gop(data, n_boot; chart_choice=L2Distance(), grouped=false, m=3, d=1,
      block_size=1)

Generate the bootstrap distribution of the distance between the observed and the expected
distribution of the generalized ordinal patterns (GOPs) of `data`, see
[`test_gop_bootstrap`](@ref). Returns the vector of the `n_boot` resampled statistics.

- `data`: count or ordinal time series with integer values.
- `n_boot::Int`: number of bootstrap replications.
- `chart_choice`: [`L1Distance`](@ref)`()`, [`L2Distance`](@ref)`()`, or
  [`HellingerDistance`](@ref)`()`.
- `grouped::Bool=false`: use three groups of patterns instead of all 13 patterns.
- `m::Int=3`: length of the patterns. Only `3` is supported.
- `d::Int=1`: delay between observations of a pattern.
- `block_size::Int=1`: set `> 1` to resample blocks and preserve serial dependence.
"""
function bootstrap_gop(
  data::AbstractVector{<:Real},
  n_boot::Int;
  chart_choice=L2Distance(),
  grouped::Bool=false,
  m::Int=3,
  d::Int=1,
  block_size::Int=1
)
  _, boot_dist = _bootstrap_gop("bootstrap_gop", data, n_boot; chart_choice, grouped, m, d, block_size)
  return boot_dist
end

# ------------------------------------------------------------------------------
# 4. BOOTSTRAP TEST
# ------------------------------------------------------------------------------
"""
    GOPTestResultBoot

Result of the bootstrap test based on generalized ordinal patterns
[`test_gop_bootstrap`](@ref).

Fields:
- `chart`: the distance the test was computed for.
- `stat::Float64`: value of the test statistic.
- `boot_crit::Float64`: bootstrap critical value.
- `boot_pval::Float64`: bootstrap p-value.
- `boot_reject::Bool`: whether the null hypothesis is rejected at the chosen level.
- `n_boot::Int`: number of bootstrap replications.
- `boot_dist::Vector{Float64}`: the `n_boot` resampled statistics (bootstrap null
  distribution). With Makie loaded, `plot(res)` draws it as a histogram.
- `grouped::Bool`: whether the three groups of patterns were used.
"""
struct GOPTestResultBoot{C}
  chart::C
  stat::Float64
  boot_crit::Float64
  boot_pval::Float64
  boot_reject::Bool
  n_boot::Int
  boot_dist::Vector{Float64}
  grouped::Bool
end

function Base.show(io::IO, r::GOPTestResultBoot)
  println(io, "GOPTestResultBoot")
  println(io, "  Chart:            ", r.chart)
  println(io, "  Patterns:         ", r.grouped ? "3 groups" : "all 13")
  println(io, "  Statistic:        ", round(r.stat, digits=4))
  println(io, "  ─────────────────────────────")
  println(io, "  Bootstrap  (n_boot = ", r.n_boot, ")")
  println(io, "    Critical value: ", round(r.boot_crit, digits=4))
  println(io, "    p-value:        ", _fmt_pval(r.boot_pval, r.n_boot))
  print(io,   "    Reject H₀:      ", r.boot_reject)
end

"""
    test_gop_bootstrap(data, n_boot; chart_choice=L2Distance(), grouped=false, m=3, d=1,
      alpha=0.05, block_size=1)

Test the null hypothesis that the count or ordinal time series `data` is serially independent
with the bootstrap test based on generalized ordinal patterns (GOPs) of Weiß and Schnurr
(2024, Scheme 3). Returns a [`GOPTestResultBoot`](@ref).

The statistic is the distance between the relative frequencies of the 13 GOPs in `data` and
the pattern distribution that is expected under independence. The latter is computed from the
relative frequencies of the values in `data` (see [`fill_p0!`](@ref)), so no null distribution
has to be specified. The same expected distribution is used for the series resampled from
`data`. The test rejects for large values of the statistic. The p-value is the share of
resampled statistics that are at least as large as the observed one.

- `data`: count or ordinal time series with integer values (integers or floats such as `3.0`).
- `n_boot::Int`: number of bootstrap replications.
- `chart_choice`: [`L1Distance`](@ref)`()`, [`L2Distance`](@ref)`()`, or
  [`HellingerDistance`](@ref)`()`.
- `grouped::Bool=false`: compare the frequencies of three groups of patterns instead of all 13
  patterns: the monotone upward patterns {123, 122, 112}, the monotone downward patterns
  {321, 221, 211}, and all others.
- `m::Int=3`: length of the patterns. Only `3` is supported.
- `d::Int=1`: delay between observations of a pattern.
- `alpha=0.05`: significance level.
- `block_size::Int=1`: set `> 1` to resample blocks and preserve serial dependence.

```julia
data = rand(Poisson(2), 200)
test_gop_bootstrap(data, 1000; chart_choice=L2Distance())
test_gop_bootstrap(data, 1000; chart_choice=HellingerDistance(), grouped=true)
```
"""
function test_gop_bootstrap(
  data::AbstractVector{<:Real},
  n_boot::Int;
  chart_choice=L2Distance(),
  grouped::Bool=false,
  m::Int=3,
  d::Int=1,
  alpha::Float64=0.05,
  block_size::Int=1
)
  stat, boot_dist = _bootstrap_gop("test_gop_bootstrap", data, n_boot;
    chart_choice, grouped, m, d, block_size)
  boot_crit = quantile(boot_dist, 1 - alpha)
  boot_pval = count(>=(stat), boot_dist) / n_boot
  return GOPTestResultBoot(chart_choice, stat, boot_crit, boot_pval, stat > boot_crit, n_boot,
    boot_dist, grouped)
end
