# Monitoring an observed series or image sequence with a calibrated control chart.
#
# The sequential `stat_*(data, lam, ...)` functions return the EWMA chart statistics and
# the `cl_*` functions return the control limit, but nothing in the package tied the two
# together: the user had to apply the alarm rule by hand. `ControlChartResult` records the
# statistics, the limit, the alarm rule and the first alarm in one object, which is also
# what the Makie extension plots.

# Name of each family, short name for plot titles, and what one time step is.
const _CHART_FAMILIES = (
  op=(name="ordinal patterns (OP)", short="OP", unit="observation"),
  gop=(name="generalized ordinal patterns (GOP)", short="GOP", unit="observation"),
  acf=(name="autocorrelation (ACF)", short="ACF", unit="observation"),
  kappa=(name="qualitative dependence (kappa)", short="Kappa", unit="observation"),
  sop=(name="spatial ordinal patterns (SOP)", short="SOP", unit="image"),
  sop_bp=(name="Box-Pierce type SOP", short="SOP Box-Pierce", unit="image"),
  sacf=(name="spatial autocorrelation (SACF)", short="SACF", unit="image"),
  sacf_bp=(name="Box-Pierce type SACF", short="SACF Box-Pierce", unit="image"),
)

"""
    ControlChartResult

Result of monitoring an observed series or image sequence with an EWMA control chart.
Returned by all monitoring functions:

- time series: [`monitor_op`](@ref), [`monitor_gop`](@ref), [`monitor_acf`](@ref),
  [`monitor_kappa`](@ref),
- image sequences: [`monitor_sop`](@ref), [`monitor_sop_bp`](@ref), [`monitor_sacf`](@ref),
  [`monitor_sacf_bp`](@ref).

Fields:
- `family::Symbol`: `:op`, `:gop`, `:acf`, `:kappa`, `:sop`, `:sop_bp`, `:sacf`, or
  `:sacf_bp`, as in the name of the monitoring function.
- `chart`: the chart choice the statistics were computed for, or `nothing` for the families
  without a choice (ACF and SACF).
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit.
- `stats::Vector{Float64}`: the sequentially computed EWMA chart statistics.
- `time::UnitRange{Int}`: for each entry of `stats`, the index of the observation at which
  it becomes available. For ordinal patterns this is the last observation of the pattern
  window, so `time` starts at `(m - 1) * d + 1`. The ACF and kappa charts use pairs of
  observations, so `time` starts at 2. For image sequences it is the image index.
- `alarm::Union{Int,Nothing}`: position in `stats` of the first signal, or `nothing` if the
  chart never signals. The corresponding observation index is `time[alarm]`.
- `tail::Symbol`: side of the rejection region, `:lower` (signal when `stats[t] < cl`),
  `:upper` (`stats[t] > cl`) or `:two_sided` (`abs(stats[t] - center) > cl`).
- `center::Float64`: in-control value of the statistic. It is 0 except for
  [`monitor_sop`](@ref) with in-control values from Phase I images. The limits of a
  two-sided chart are `center - cl` and `center + cl`.
- `params::NamedTuple`: further settings, namely `w` for the Box-Pierce type charts and
  `acf_version` for the ACF chart.

The last two fields can be left out of the constructor.

With Makie loaded, `plot(res)` draws the statistics against the control limit(s) with the
rejection region shaded and the first alarm marked; see the plotting tutorial in the docs.
"""
struct ControlChartResult{C,P<:NamedTuple}
  family::Symbol
  chart::C
  lam::Float64
  cl::Float64
  stats::Vector{Float64}
  time::UnitRange{Int}
  alarm::Union{Int,Nothing}
  tail::Symbol
  center::Float64
  params::P
end

ControlChartResult(family, chart, lam, cl, stats, time, alarm, tail) =
  ControlChartResult(family, chart, Float64(lam), Float64(cl), stats, time, alarm, tail, 0.0, (;))

function Base.show(io::IO, r::ControlChartResult)
  family = _CHART_FAMILIES[r.family]
  println(io, "ControlChartResult")
  println(io, "  Family:           ", family.name)
  isnothing(r.chart) || println(io, "  Chart:            ", r.chart)
  for (key, value) in pairs(r.params)
    println(io, "  ", rpad("$key:", 18), value)
  end
  println(io, "  λ:                ", r.lam)
  println(io, "  Control limit:    ", _fmt_sig(r.cl))
  iszero(r.center) || println(io, "  Center:           ", _fmt_sig(r.center),
    " (limits ", join(_fmt_sig.(_chart_limits(r)), " and "), ")")
  println(io, "  Alarm rule:       ", _alarm_rule_string(r))
  println(io, "  Statistics:       ", length(r.stats), " (", family.unit, "s ",
    first(r.time), " to ", last(r.time), ")")
  if isnothing(r.alarm)
    print(io, "  First alarm:      none")
  else
    print(io, "  First alarm:      ", family.unit, " ", r.time[r.alarm],
      " (statistic ", _fmt_sig(r.stats[r.alarm]), ")")
  end
end

function _alarm_rule_string(r::ControlChartResult)
  r.tail === :lower && return "stat < cl"
  r.tail === :upper && return "stat > cl"
  return iszero(r.center) ? "|stat| > cl" : "|stat - center| > cl"
end

# The limit(s) on the scale of the statistic
_chart_limits(r::ControlChartResult) =
  r.tail === :two_sided ? [r.center - r.cl, r.center + r.cl] : [r.cl]

# Apply the alarm rule to the statistics and collect the result. `first_time` is the index of
# the observation or image at which the first statistic is available.
function _control_chart(
  family::Symbol, chart, lam, cl, stats, first_time::Int, tail::Symbol;
  center=0.0, params=(;)
)
  n_nan = count(isnan, stats)
  n_nan > 0 && @warn "$n_nan of $(length(stats)) chart statistics are NaN. They give no alarm."
  alarm = findfirst(s -> _signals(s - center, cl, tail), stats)
  time = first_time:(first_time + length(stats) - 1)
  return ControlChartResult(family, chart, Float64(lam), Float64(cl), stats, time, alarm, tail,
    Float64(center), params)
end

# --- Checks of the arguments ---

_is_integer_valued(::DiscreteUnivariateDistribution) = true
_is_integer_valued(dist::DiscreteNonParametric) = all(isinteger, support(dist))

# The ordinal and qualitative charts need the probabilities of integer categories.
function _check_discrete_null(fname, null_dist)
  null_dist isa DiscreteUnivariateDistribution && _is_integer_valued(null_dist) && return nothing
  throw(ArgumentError("$fname: null_dist must be a discrete univariate distribution with " *
                      "integer support from Distributions.jl, such as Poisson(2) or " *
                      "DiscreteNonParametric([0, 1, 2], [0.5, 0.3, 0.2]), got $null_dist."))
end

# The ACF chart only uses the mean and the variance.
function _check_moments_null(fname, null_dist)
  null_dist isa UnivariateDistribution && isfinite(mean(null_dist)) &&
    isfinite(var(null_dist)) && var(null_dist) > 0 && return nothing
  throw(ArgumentError("$fname: null_dist must be a univariate distribution from " *
                      "Distributions.jl with a finite mean and a finite positive variance, " *
                      "such as Normal(0, 1) or Poisson(2), got $null_dist."))
end

function _check_chart(fname, chart_choice, allowed...)
  any(T -> chart_choice isa T, allowed) && return nothing
  names = join(["$(nameof(T))()" for T in allowed], ", ", " or ")
  throw(ArgumentError("$fname: chart_choice must be $names, got $chart_choice."))
end

_check_sop_chart(fname, chart_choice) =
  _check_chart(fname, chart_choice, TauHat, KappaHat, TauTilde, KappaTilde)

# In-control values can come from Phase I images or from the caller, but not from both.
function _check_phase1(fname, phase1, type_freq_init, stat_ic)
  isnothing(phase1) || (isnothing(type_freq_init) && all(iszero, stat_ic)) ||
    throw(ArgumentError("$fname: use either phase1 or type_freq_init and stat_ic, not both."))
  return nothing
end

# --- Time series ---

"""
    monitor_op(data, lam, cl; chart_choice, m=3, d=1, add_noise=false)

Monitor the time series `data` with the EWMA control chart based on ordinal patterns and
return a [`ControlChartResult`](@ref) with the chart statistics, the control limit and
the first alarm.

The statistics are those of `stat_op(data, lam; ...)`, and the alarm rule is the one of
the chart: the chart signals when the statistic falls below `cl` for `Shannon()`,
`ShannonExtropy()`, `Renyi(q)`, and `Tsallis(q)`, exceeds `cl` for `DistanceToWhiteNoise()`, and exceeds `cl` in
absolute value for the four statistics of Bandt (2019).

- `data`: the time series.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_op`](@ref).
- `chart_choice`: one of `Shannon()`, `ShannonExtropy()`, `Renyi(q)`, `Tsallis(q)`,
  `DistanceToWhiteNoise()`, `UpDownBalance()`, `Persistence()`, `RotationalAsymmetry()`,
  `UpDownScaling()`.
  For `Shannon`, `ShannonExtropy`, and `Renyi`, the statistic is in the logarithm base of
  the chart, which must be larger than 1. They default to base 2 in ComplexityMeasures.jl.
  Use `Shannon(base=exp(1))` for the natural logarithm used in the papers. The control
  limit `cl` must be given in the same base. A limit above the largest possible entropy
  gives a warning, because every statistic would be an alarm.
- `m::Int=3`: length of the ordinal patterns. `RotationalAsymmetry()` and `UpDownScaling()`
  require `m = 3`, and `Persistence()` requires `m ≥ 3`.
- `d::Int=1`: delay between observations of a pattern.
- `add_noise::Bool=false`: add uniform noise to `data` to break ties.

```julia
x = randn(400)
res = monitor_op(x, 0.1, 0.25; chart_choice=Persistence())
res.alarm            # position of the first signal in res.stats, or nothing
```
"""
function monitor_op(data, lam, cl; chart_choice, m::Int=3, d::Int=1, add_noise::Bool=false)
  stats, _ = stat_op(data, lam; chart_choice=chart_choice, m=m, d=d, add_noise=add_noise)
  tail = _tail_op(chart_choice)
  if tail === :lower
    # The entropy is largest if all patterns are equally likely.
    max_stat = chart_stat_op(fill(1 / factorial(m), factorial(m)), chart_choice)
    cl > max_stat && @warn "monitor_op: cl = $cl is larger than the largest possible value " *
                           "$(_fmt_sig(max_stat)) of $chart_choice for m = $m, so every " *
                           "statistic is an alarm. The limit was probably computed for " *
                           "another logarithm base or another entropy."
  end
  return _control_chart(:op, chart_choice, lam, cl, stats, _op_window_length(m, d), tail)
end

"""
    monitor_gop(data, lam, cl, null_dist; chart_choice=D_Chart(), d=1)

Monitor the discrete-valued time series `data` with the EWMA control chart based on
generalized ordinal patterns (GOPs) of length 3 and return a [`ControlChartResult`](@ref)
with the chart statistics, the control limit and the first alarm.

The statistics are those of `stat_gop(data, null_dist, lam; chart_choice, d)`. The chart
signals when the statistic exceeds `cl`.

- `data`: the discrete-valued time series.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_gop`](@ref).
- `null_dist`: in-control distribution, a discrete distribution with integer support from
  Distributions.jl. It must be the distribution `cl` was computed for with [`cl_gop`](@ref)
  and must not be estimated from the monitored data. It can be a known distribution, a model
  fitted to Phase I data, or the relative frequencies of Phase I data (see the example).
- `chart_choice`: [`D_Chart`](@ref)`()` or `Persistence()`.
- `d::Int=1`: delay between observations of a pattern.

```julia
phase1 = rand(Poisson(2), 500)
values = sort(unique(phase1))
null_dist = DiscreteNonParametric(values, [count(==(v), phase1) / 500 for v in values])
cl = cl_gop(DiscreteDGPIC(null_dist, false), 0.1, 200.0, 0.1; chart_choice=D_Chart())

res = monitor_gop(rand(Poisson(2), 300), 0.1, cl, null_dist; chart_choice=D_Chart())
```
"""
function monitor_gop(
  data::AbstractVector{<:Real}, lam, cl, null_dist; chart_choice=D_Chart(), d::Int=1
)
  _check_chart("monitor_gop", chart_choice, D_Chart, Persistence)
  _check_discrete_null("monitor_gop", null_dist)
  stats = stat_gop(data, null_dist, lam; chart_choice, d)
  return _control_chart(:gop, chart_choice, lam, cl, stats, _op_window_length(3, d), :upper)
end

"""
    monitor_acf(data, lam, cl, null_dist; acf_version=1)

Monitor the time series `data` with the EWMA control chart based on the lag-1
autocorrelation (ACF) and return a [`ControlChartResult`](@ref) with the chart statistics,
the control limit and the first alarm.

The statistics are those of `stat_acf(data, lam, null_dist; acf_version)`. The chart signals
when `abs(stat) > cl`.

- `data`: the time series.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_acf`](@ref).
- `null_dist`: in-control distribution, a continuous or discrete univariate distribution from
  Distributions.jl. Only its mean and variance are used here. It must be the distribution
  `cl` was computed for with [`cl_acf`](@ref) and must not be estimated from the monitored
  data. It can be a known distribution or a model fitted to Phase I data (see the example).
- `acf_version::Int=1`: version of the statistic (1, 2, or 3), see [`stat_acf`](@ref). Must be
  the same as in `cl_acf`.

```julia
null_dist = fit(Normal, randn(500))      # Phase I data
cl = cl_acf(ContinuousDGPIC(null_dist), 0.1, 200.0, 0.3)

res = monitor_acf(randn(300), 0.1, cl, null_dist)
```
"""
function monitor_acf(data::AbstractVector{<:Real}, lam, cl, null_dist; acf_version::Int=1)
  acf_version in 1:3 ||
    throw(ArgumentError("monitor_acf: acf_version must be 1, 2, or 3, got $acf_version."))
  _check_moments_null("monitor_acf", null_dist)
  stats = stat_acf(data, lam, null_dist; acf_version)
  return _control_chart(:acf, nothing, lam, cl, stats, 2, :two_sided; params=(; acf_version))
end

"""
    monitor_kappa(data, lam, cl, null_dist; chart_choice)

Monitor the qualitative or discrete-valued time series `data` with the EWMA control chart
based on a κ statistic and return a [`ControlChartResult`](@ref) with the chart statistics,
the control limit and the first alarm.

The statistics are those of `stat_kappa(data, lam, null_dist; chart_choice)`. The chart
signals when `abs(stat) > cl`.

- `data`: the time series. Categories must be coded as integers.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_kappa`](@ref).
- `null_dist`: in-control distribution, a discrete distribution with integer support from
  Distributions.jl. It must be the distribution `cl` was computed for with
  [`cl_kappa`](@ref) and must not be estimated from the monitored data. It can be a known
  distribution, a model fitted to Phase I data, or the relative frequencies of Phase I data
  (see the example).
- `chart_choice`: one of [`KappaN1`](@ref)`()`, [`KappaN2`](@ref)`()` (nominal data),
  [`KappaO1`](@ref)`()`, [`KappaO2`](@ref)`()` (ordinal data).

Values of `data` outside the support of `null_dist` have no category of their own and give a
warning. The nominal charts then count no category at all for this observation. The ordinal
charts treat values below the support like its minimum, and count no category for values
above it. Use a `null_dist` that contains all possible categories.

```julia
phase1 = rand(Categorical([0.5, 0.3, 0.2]), 500)
null_dist = Categorical([count(==(k), phase1) / 500 for k in 1:3])
cl = cl_kappa(DiscreteDGPIC(null_dist, false), 0.1, 200.0, 0.2; chart_choice=KappaN2())

res = monitor_kappa(rand(null_dist, 300), 0.1, cl, null_dist; chart_choice=KappaN2())
```
"""
function monitor_kappa(data::AbstractVector{<:Real}, lam, cl, null_dist; chart_choice)
  _check_chart("monitor_kappa", chart_choice, KappaN1, KappaN2, KappaO1, KappaO2)
  _check_discrete_null("monitor_kappa", null_dist)
  lower, upper = get_bounds(null_dist)
  n_outside = count(x -> !(isinteger(x) && lower <= x <= upper), data)
  n_outside > 0 && @warn "monitor_kappa: $n_outside of $(length(data)) values are outside " *
                         "the support $lower:$upper of null_dist and have no category of " *
                         "their own."
  stats = stat_kappa(Vector(data), lam, null_dist; chart_choice)
  return _control_chart(:kappa, chart_choice, lam, cl, stats, 2, :two_sided)
end

# --- Image sequences ---

"""
    monitor_sop(data, lam, cl, d1, d2; chart_choice=TauTilde(), refinement=OrdinaryType(),
      add_noise=false, noise_dist=Uniform(0, 1), phase1=nothing, type_freq_init=nothing,
      stat_ic=0.0)

Monitor the image sequence `data` (a 3D array, rows × columns × time) with the EWMA
control chart based on spatial ordinal patterns and return a [`ControlChartResult`](@ref)
with the chart statistics, the control limit and the first alarm.

The statistics are those of `stat_sop(data, lam, d1, d2; ...)`. All four monitoring
statistics are two sided, so the chart signals when `abs(stat - stat_ic) > cl`.

- `data::Array{<:Real,3}`: the image sequence.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_sop`](@ref) or
  [`cl_sop_bootstrap`](@ref).
- `d1::Int`, `d2::Int`: row and column delays.
- `chart_choice`: one of [`TauHat`](@ref)`()`, [`KappaHat`](@ref)`()`,
  [`TauTilde`](@ref)`()`, [`KappaTilde`](@ref)`()`.
- `refinement`: [`OrdinaryType`](@ref)`()` for the classical SOP classification, or one of
  [`RotationType`](@ref)`()`, [`DirectionType`](@ref)`()`, [`DiagonalType`](@ref)`()`.
  Must be the same as in the call that produced `cl`.
- `add_noise::Bool=false`, `noise_dist`: add noise to break ties, as in `stat_sop`.
- `phase1::Array{<:Real,3}`: the Phase I images that were passed to
  [`cl_sop_bootstrap`](@ref). **Required for a bootstrap limit.** The chart then starts at the
  mean type frequencies of these images and is centered at their statistic, as in the
  simulation of the limit. `add_noise` is not applied to `phase1`.
- `type_freq_init=nothing`, `stat_ic=0.0`: the initial type frequencies and the in-control
  value of the statistic, for in-control values that are not computed from `phase1`. The
  defaults belong to limits from [`cl_sop`](@ref), where the images are spatially independent.

```julia
images = randn(11, 11, 40)
res = monitor_sop(images, 0.1, 0.03, 1, 1; chart_choice=TauTilde())

# Limit from Phase I images
phase1 = randn(11, 11, 200)
cl = cl_sop_bootstrap(phase1, 0.1, 200.0, 0.03, 1, 1)
res = monitor_sop(images, 0.1, cl, 1, 1; phase1=phase1)
```
"""
function monitor_sop(
  data::Array{<:Real,3}, lam, cl, d1::Int, d2::Int;
  chart_choice=TauTilde(),
  refinement::SOPClassification=OrdinaryType(),
  add_noise::Bool=false,
  noise_dist::UnivariateDistribution=Uniform(0, 1),
  phase1::Union{Nothing,Array{<:Real,3}}=nothing,
  type_freq_init=nothing,
  stat_ic::Real=0.0
)
  _check_sop_chart("monitor_sop", chart_choice)
  _check_phase1("monitor_sop", phase1, type_freq_init, stat_ic)
  if !isnothing(phase1)
    p_array = compute_p_array_sop(phase1, d1, d2; chart_choice=chart_choice, refinement=refinement)
    type_freq_init = vec(mean(p_array, dims=1))
    stat_ic = chart_stat_sop(type_freq_init, chart_choice)
  end
  stats = stat_sop(data, lam, d1, d2; chart_choice=chart_choice, refinement=refinement,
    add_noise=add_noise, noise_dist=noise_dist, type_freq_init=type_freq_init)
  return _control_chart(:sop, chart_choice, lam, cl, stats, 1, :two_sided; center=stat_ic)
end

"""
    monitor_sop_bp(data, lam, cl, w; chart_choice=TauTilde(), refinement=OrdinaryType(),
      add_noise=false, noise_dist=Uniform(0, 1), phase1=nothing, type_freq_init=nothing,
      stat_ic=0.0)

Monitor the image sequence `data` (a 3D array, rows × columns × time) with the EWMA control
chart based on the Box-Pierce type statistic for spatial ordinal patterns and return a
[`ControlChartResult`](@ref) with the chart statistics, the control limit and the first alarm.

The statistics are those of `stat_sop_bp(data, lam, w; ...)`. The chart signals when the
statistic exceeds `cl`.

- `data::Array{<:Real,3}`: the image sequence.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_sop_bp`](@ref) or
  [`cl_sop_bp_bootstrap`](@ref).
- `w::Int`: window size. Delays `1:w` in both directions are used.
- `chart_choice`, `refinement`, `add_noise`, `noise_dist`: as in [`monitor_sop`](@ref).
- `phase1::Array{<:Real,3}`: the Phase I images that were passed to
  [`cl_sop_bp_bootstrap`](@ref). **Required for a bootstrap limit.** The chart then starts at
  the mean type frequencies of these images, and the statistic of every delay combination is
  centered at its Phase I value before it is squared. `add_noise` is not applied to `phase1`.
- `type_freq_init=nothing`, `stat_ic=0.0`: initial type frequencies and in-control values of
  the statistics, passed to [`stat_sop_bp`](@ref), for in-control values that are not computed
  from `phase1`.

`TauHat()` and `TauTilde()` do not have the in-control value 0 for a refined classification.
They can only be used with a `refinement` if the in-control values are given by `phase1` or
`stat_ic`.

```julia
images = randn(11, 11, 40)
cl = 0.0037   # in-control ARL of about 200, see the example of cl_sop_bp
res = monitor_sop_bp(images, 0.1, cl, 3)
```
"""
function monitor_sop_bp(
  data::Array{<:Real,3}, lam, cl, w::Int;
  chart_choice=TauTilde(),
  refinement::SOPClassification=OrdinaryType(),
  add_noise::Bool=false,
  noise_dist::UnivariateDistribution=Uniform(0, 1),
  phase1::Union{Nothing,Array{<:Real,3}}=nothing,
  type_freq_init=nothing,
  stat_ic::Union{Float64,Vector{Float64}}=0.0
)
  _check_sop_chart("monitor_sop_bp", chart_choice)
  _check_phase1("monitor_sop_bp", phase1, type_freq_init, stat_ic)
  if refinement isa RefinedType && chart_choice isa Union{TauHat,TauTilde} &&
     isnothing(phase1) && all(iszero, stat_ic)
    throw(ArgumentError("monitor_sop_bp: the in-control value of $chart_choice is not 0 for " *
                        "$refinement. Use KappaHat() or KappaTilde(), or provide the " *
                        "in-control values with phase1 or stat_ic."))
  end
  if !isnothing(phase1)
    p_array = compute_p_array_sop_bp(phase1, w; chart_choice=chart_choice, refinement=refinement)
    p_mean = mean(p_array, dims=1)
    type_freq_init = permutedims(p_mean, (2, 1, 3))
    stat_ic = [chart_stat_sop(view(p_mean, 1, :, j), chart_choice) for j in axes(p_mean, 3)]
  end
  # Without initial frequencies, the default of `stat_sop_bp` is used.
  init = isnothing(type_freq_init) ? (;) : (; type_freq_init)
  stats = stat_sop_bp(data, lam, w; chart_choice=chart_choice, refinement=refinement,
    add_noise=add_noise, noise_dist=noise_dist, stat_ic=stat_ic, init...)
  return _control_chart(:sop_bp, chart_choice, lam, cl, stats, 1, :upper; params=(; w))
end

"""
    monitor_sacf(data, lam, cl, d1, d2)

Monitor the image sequence `data` (a 3D array, rows × columns × time) with the EWMA control
chart based on the spatial autocorrelation (SACF) and return a [`ControlChartResult`](@ref)
with the chart statistics, the control limit and the first alarm.

The statistics are those of `stat_sacf(data, lam, d1, d2)`. The chart signals when
`abs(stat) > cl`.

- `data::Array{<:Real,3}`: the image sequence.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_sacf`](@ref).
- `d1::Int`, `d2::Int`: row and column delays.

```julia
cl = cl_sacf(ICSTS(11, 11, Normal(0, 1)), 0.1, 200.0, 0.05, 1, 1)
res = monitor_sacf(randn(11, 11, 40), 0.1, cl, 1, 1)
```
"""
function monitor_sacf(data::Array{<:Real,3}, lam, cl, d1::Int, d2::Int)
  stats = stat_sacf(data, lam, d1, d2)
  return _control_chart(:sacf, nothing, lam, cl, stats, 1, :two_sided)
end

"""
    monitor_sacf_bp(data, lam, cl, w)

Monitor the image sequence `data` (a 3D array, rows × columns × time) with the EWMA control
chart based on the Box-Pierce type statistic for the spatial autocorrelation (SACF) and return
a [`ControlChartResult`](@ref) with the chart statistics, the control limit and the first
alarm.

The statistics are those of `stat_sacf_bp(data, lam, w)`. The chart signals when the statistic
exceeds `cl`.

- `data::Array{<:Real,3}`: the image sequence.
- `lam::Float64`: EWMA smoothing parameter.
- `cl::Float64`: control limit, typically obtained from [`cl_sacf_bp`](@ref).
- `w::Int`: maximal lag.

```julia
cl = 0.0286   # in-control ARL of about 200, see the example of cl_sacf_bp
res = monitor_sacf_bp(randn(11, 11, 40), 0.1, cl, 3)
```
"""
function monitor_sacf_bp(data::Array{<:Real,3}, lam, cl, w::Int)
  stats = stat_sacf_bp(data, lam, w)
  return _control_chart(:sacf_bp, nothing, lam, cl, stats, 1, :upper; params=(; w))
end
