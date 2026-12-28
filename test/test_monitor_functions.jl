@testset "monitor_op" begin
  n, m, d, lam = 300, 3, 1, 0.1
  x = ar1_series(n, 0.6, 1)

  for chart in (Persistence(), DistanceToWhiteNoise(), Shannon())
    cl = chart isa Shannon ? 1.6 : 0.2
    res = monitor_op(x, lam, cl; chart_choice=chart, m=m, d=d)
    stats, _ = stat_op(x, lam; chart_choice=chart, m=m, d=d)

    @test res isa ControlChartResult
    @test res.family === :op
    @test res.chart === chart
    @test res.lam == lam
    @test res.cl == cl
    @test res.stats == stats
    # Statistic i covers observations i, …, i + (m - 1) d and is available at the last one.
    @test res.time == ((m - 1) * d + 1):n
    @test length(res.time) == length(res.stats)
    @test res.tail === StatsOrdinalPatterns._tail_op(chart)
    # The recorded alarm is the first violation of the chart's own alarm rule.
    expected = findfirst(s -> StatsOrdinalPatterns.abort_criterium_op(s, cl, chart), stats)
    @test res.alarm == expected
    if !isnothing(res.alarm)
      @test !any(s -> StatsOrdinalPatterns.abort_criterium_op(s, cl, chart), stats[1:res.alarm-1])
    end
  end

  # An unreachable limit gives no alarm; delays shift the time index.
  res = monitor_op(x, lam, 10.0; chart_choice=Persistence(), m=3, d=2)
  @test isnothing(res.alarm)
  @test first(res.time) == 5
  @test occursin("none", sprint(show, res))

  res = monitor_op(x, lam, 0.0; chart_choice=Persistence())
  @test res.alarm == 1
  @test occursin("First alarm", sprint(show, res))
end

@testset "monitor_sop" begin
  M, N, T, lam, cl = 11, 11, 30, 0.1, 0.03
  rng = MersenneTwister(2)
  images = randn(rng, M, N, T)

  res = monitor_sop(images, lam, cl, 1, 1; chart_choice=TauTilde())
  stats = stat_sop(images, lam, 1, 1; chart_choice=TauTilde())
  @test res isa ControlChartResult
  @test res.family === :sop
  @test res.stats == stats
  @test res.time == 1:T
  @test res.tail === :two_sided
  @test res.alarm == findfirst(s -> abs(s) > cl, stats)

  # Refined classifications: the EWMA vector must have one entry per refined type.
  for rf in (RotationType(), DirectionType(), DiagonalType())
    res_rf = monitor_sop(images, lam, cl, 1, 1; chart_choice=TauTilde(), refinement=rf)
    @test length(res_rf.stats) == T
    @test all(isfinite, res_rf.stats)
  end

  # The entropy charts are not monitoring statistics.
  @test_throws ArgumentError monitor_sop(images, lam, cl, 1, 1; chart_choice=Shannon())
end

# ── All families ─────────────────────────────────────────────────────────────
# Average first alarm of a monitoring function on simulated in-control data from `series()`.
# A series without an alarm counts as one more than the number of statistics, just like a
# simulated run that reaches `rl_max`. Both sides are truncated in the same way, so short
# series are enough.
function _mean_first_alarm(monitor, series, reps)
  alarms = [(res = monitor(series()); something(res.alarm, length(res.stats) + 1)) for _ in 1:reps]
  return mean(alarms), std(alarms) / sqrt(reps)
end

# The limits are chosen for ARLs of about 10 to 25. The difference must be within four
# standard errors.
function _same_arl((a, se_a), (b, se_b))
  return abs(a - b) < 4 * sqrt(se_a^2 + se_b^2)
end

const _IC_NORMAL = ContinuousDGPIC(Normal(0, 1))
const _IC_POISSON = DiscreteDGPIC(Poisson(2.5), false)
const _IC_IMAGE = ICSTS(8, 8, Normal(0, 1))

@testset "first alarm agrees with the simulated in-control ARL" begin
  lam, reps, image_reps, arl_reps = 0.1, 1500, 400, 5000
  normal() = randn(101)
  poisson() = rand(Poisson(2.5), 101)
  images() = randn(8, 8, 50)

  Random.seed!(1)
  for (chart, cl) in ((Persistence(), 0.12), (Shannon(), 2.4), (DistanceToWhiteNoise(), 0.05))
    @test _same_arl(
      _mean_first_alarm(x -> monitor_op(x, lam, cl; chart_choice=chart), normal, reps),
      arl_op_ic(_IC_NORMAL, lam, cl, arl_reps; chart_choice=chart, rl_max=99))
  end
  for (chart, cl) in ((D_Chart(), 0.05), (Persistence(), 0.025)), d in (1, 2)
    @test _same_arl(
      _mean_first_alarm(x -> monitor_gop(x, lam, cl, Poisson(2.5); chart_choice=chart, d), poisson, reps),
      arl_gop_ic(_IC_POISSON, lam, cl, arl_reps; chart_choice=chart, d, rl_max=101 - 2d))
  end
  for acf_version in 1:3
    @test _same_arl(
      _mean_first_alarm(x -> monitor_acf(x, lam, 0.25, Normal(0, 1); acf_version), normal, reps),
      arl_acf_ic(_IC_NORMAL, lam, 0.25, arl_reps; acf_version, rl_max=100))
  end
  for chart in (KappaN1(), KappaN2(), KappaO1(), KappaO2())
    @test _same_arl(
      _mean_first_alarm(x -> monitor_kappa(x, lam, 0.15, Poisson(2.5); chart_choice=chart), poisson, reps),
      arl_kappa_ic(_IC_POISSON, lam, 0.15, arl_reps; chart_choice=chart, rl_max=100))
  end
  @test _same_arl(
    _mean_first_alarm(x -> monitor_sop(x, lam, 0.025, 1, 1), images, image_reps),
    arl_sop_ic(_IC_IMAGE, lam, 0.025, 1, 1, arl_reps; rl_max=50))
  @test _same_arl(
    _mean_first_alarm(x -> monitor_sacf(x, lam, 0.03, 1, 1), images, image_reps),
    arl_sacf_ic(_IC_IMAGE, lam, 0.03, 1, 1, arl_reps; rl_max=50))
  @test _same_arl(
    _mean_first_alarm(x -> monitor_sacf_bp(x, lam, 0.02, 2), images, image_reps),
    arl_sacf_bp_ic(_IC_IMAGE, lam, 0.02, 2, arl_reps; rl_max=50))
  for (chart, rf, cl) in ((TauTilde(), OrdinaryType(), 0.0015), (KappaTilde(), RotationType(), 0.0015))
    @test _same_arl(
      _mean_first_alarm(x -> monitor_sop_bp(x, lam, cl, 2; chart_choice=chart, refinement=rf), images, image_reps),
      arl_sop_bp_ic(_IC_IMAGE, lam, cl, 2, arl_reps; chart_choice=chart, refinement=rf, rl_max=50))
  end
end

@testset "first alarm agrees with the ARL of a bootstrap limit" begin
  # Dependent images: the in-control statistic is far from 0, so a chart that starts at the
  # uniform type frequencies and is centered at 0 signals almost at once.
  Random.seed!(2)
  smooth(T) = (x = randn(9, 9, T); (x[1:8, 1:8, :] .+ x[2:9, 1:8, :] .+ x[1:8, 2:9, :] .+ x[2:9, 2:9, :]))
  phase1 = smooth(2000)
  lam, reps, arl_reps = 0.1, 400, 5000
  for (chart, rf, cl, cl_bp) in ((TauTilde(), OrdinaryType(), 0.013, 0.0015),
    (TauTilde(), RotationType(), 0.01, 0.0005), (KappaTilde(), DirectionType(), 0.03, 0.003))
    kwargs = (chart_choice=chart, refinement=rf)

    p_mat = compute_p_array_sop(phase1, 1, 1; kwargs...)
    first_alarm = _mean_first_alarm(x -> monitor_sop(x, lam, cl, 1, 1; phase1, kwargs...), () -> smooth(50), reps)
    @test _same_arl(first_alarm, arl_sop_bootstrap(p_mat, lam, cl, arl_reps; kwargs..., rl_max=50))

    p_array = compute_p_array_sop_bp(phase1, 2; kwargs...)
    first_alarm = _mean_first_alarm(x -> monitor_sop_bp(x, lam, cl_bp, 2; phase1, kwargs...), () -> smooth(50), reps)
    @test _same_arl(first_alarm, arl_sop_bp_bootstrap(p_array, lam, cl_bp, 2, arl_reps; chart_choice=chart, rl_max=50))
  end

  # `phase1` is a shortcut for the two other keywords
  data = smooth(30)
  p_mean = vec(mean(compute_p_array_sop(phase1, 1, 1), dims=1))
  center = chart_stat_sop(p_mean, TauTilde())
  res = monitor_sop(data, lam, 0.03, 1, 1; phase1)
  res2 = monitor_sop(data, lam, 0.03, 1, 1; type_freq_init=p_mean, stat_ic=center)
  @test abs(center) > 0.01
  @test res.center == res2.center == center
  @test res.stats == res2.stats == stat_sop(data, lam, 1, 1; type_freq_init=p_mean)
  @test res.alarm == findfirst(s -> abs(s - center) > 0.03, res.stats)
  @test StatsOrdinalPatterns._chart_limits(res) == [center - 0.03, center + 0.03]
  text = sprint(show, res)
  @test occursin("Center:", text) && occursin("|stat - center| > cl", text)

  p_bp = permutedims(mean(compute_p_array_sop_bp(phase1, 2; chart_choice=TauTilde(), refinement=OrdinaryType()), dims=1), (2, 1, 3))
  centers = [chart_stat_sop(p_bp[:, 1, j], TauTilde()) for j in 1:4]
  @test monitor_sop_bp(data, lam, 0.004, 2; phase1).stats ==
        monitor_sop_bp(data, lam, 0.004, 2; type_freq_init=p_bp, stat_ic=centers).stats

  # Without Phase I values, nothing changes
  @test monitor_sop(data, lam, 0.03, 1, 1).stats == stat_sop(data, lam, 1, 1)
  @test monitor_sop(data, lam, 0.03, 1, 1).center == 0
  for f in (monitor_sop, monitor_sop_bp)
    args = f === monitor_sop ? (data, lam, 0.03, 1, 1) : (data, lam, 0.004, 2)
    @test_throws ArgumentError f(args...; phase1, stat_ic=0.1)
    @test_throws ArgumentError f(args...; phase1, type_freq_init=f === monitor_sop ? p_mean : p_bp)
  end
end

@testset "monitor_* return the statistics of stat_*" begin
  lam = 0.1
  x = rand(Xoshiro(1), Poisson(2.5), 100)
  z = randn(Xoshiro(1), 100)
  images = randn(Xoshiro(1), 8, 8, 25)
  dist = Poisson(2.5)
  cases = [
    # result, statistics, family, first time, tail, settings
    (monitor_gop(x, lam, 0.05, dist), stat_gop(x, dist, lam; chart_choice=D_Chart()), :gop, 3, :upper, (;)),
    (monitor_gop(x, lam, 0.05, dist; chart_choice=Persistence(), d=2),
      stat_gop(x, dist, lam; chart_choice=Persistence(), d=2), :gop, 5, :upper, (;)),
    (monitor_acf(z, lam, 0.3, Normal(0, 1)), stat_acf(z, lam, Normal(0, 1)), :acf, 2, :two_sided, (; acf_version=1)),
    (monitor_acf(x, lam, 0.3, dist; acf_version=2), stat_acf(x, lam, dist; acf_version=2), :acf, 2, :two_sided, (; acf_version=2)),
    (monitor_kappa(x, lam, 0.2, dist; chart_choice=KappaO1()), stat_kappa(x, lam, dist; chart_choice=KappaO1()), :kappa, 2, :two_sided, (;)),
    (monitor_sop_bp(images, lam, 0.003, 2), stat_sop_bp(images, lam, 2), :sop_bp, 1, :upper, (; w=2)),
    (monitor_sacf(images, lam, 0.04, 1, 1), stat_sacf(images, lam, 1, 1), :sacf, 1, :two_sided, (;)),
    (monitor_sacf_bp(images, lam, 0.03, 2), stat_sacf_bp(images, lam, 2), :sacf_bp, 1, :upper, (; w=2)),
  ]
  for (res, stats, family, first_time, tail, params) in cases
    @test res isa ControlChartResult
    @test res.stats == stats
    @test res.family === family && res.tail === tail && res.params == params
    @test res.time == first_time:(first_time+length(stats)-1)
    @test last(res.time) == (family in (:gop, :acf, :kappa) ? 100 : 25)
    @test res.alarm == findfirst(s -> tail === :upper ? s > res.cl : abs(s) > res.cl, stats)
    text = sprint(show, res)
    @test occursin(family in (:gop, :acf, :kappa) ? "observations" : "images", text)
    @test !occursin("nothing", text)
    @test all(occursin("$key:", text) for key in keys(params))
  end

  # Same noise with the same seed
  Random.seed!(3)
  res = monitor_sop_bp(images, lam, 0.003, 2; add_noise=true)
  Random.seed!(3)
  @test res.stats == stat_sop_bp(images, lam, 2; add_noise=true)

  # Small limits are printed with significant digits
  res = monitor_sop_bp(images, lam, 0.000568, 2)
  @test occursin("0.000568", sprint(show, res))
  # The constructor without the two new fields
  old = ControlChartResult(:sop_bp, TauTilde(), 0.1, 0.000568, res.stats, res.time, res.alarm, :upper)
  @test old.center == 0 && old.params == (;)
  @test occursin("First alarm", sprint(show, old))
end

@testset "monitor_* check their arguments" begin
  x = rand(Xoshiro(1), Poisson(2.5), 60)
  images = randn(Xoshiro(1), 8, 8, 10)
  message(f) = try
    f()
    ""
  catch e
    e isa ArgumentError ? e.msg : rethrow()
  end

  for f in (monitor_gop, monitor_kappa), dist in (Normal(0, 1), 3, DiscreteNonParametric([0.5, 1.5], [0.5, 0.5]))
    @test occursin("integer support", message(() -> f(x, 0.1, 0.1, dist; chart_choice=f === monitor_gop ? D_Chart() : KappaN1())))
  end
  @test occursin("finite mean", message(() -> monitor_acf(x, 0.1, 0.1, Cauchy())))
  @test occursin("finite mean", message(() -> monitor_acf(x, 0.1, 0.1, _IC_NORMAL)))
  @test occursin("acf_version", message(() -> monitor_acf(x, 0.1, 0.1, Poisson(2.5); acf_version=4)))
  @test occursin("D_Chart()", message(() -> monitor_gop(x, 0.1, 0.1, Poisson(2.5); chart_choice=Shannon())))
  @test occursin("KappaN1()", message(() -> monitor_kappa(x, 0.1, 0.1, Poisson(2.5); chart_choice=D_Chart())))
  @test occursin("TauHat()", message(() -> monitor_sop_bp(images, 0.1, 0.1, 2; chart_choice=Shannon())))

  # Not centered at 0 for refined types
  for chart in (TauHat(), TauTilde())
    f(; kwargs...) = monitor_sop_bp(images, 0.1, 0.1, 2; chart_choice=chart, refinement=RotationType(), kwargs...)
    @test occursin("phase1", message(f))
    @test f(; phase1=images) isa ControlChartResult
  end
  @test monitor_sop_bp(images, 0.1, 0.1, 2; chart_choice=KappaTilde(), refinement=RotationType()) isa ControlChartResult

  # Relative frequencies of Phase I data
  dist = DiscreteNonParametric([0, 1, 3], [0.5, 0.3, 0.2])
  y = rand(Xoshiro(1), dist, 60)
  @test monitor_gop(y, 0.1, 0.1, dist).stats == stat_gop(y, dist, 0.1; chart_choice=D_Chart())
  @test_logs monitor_kappa(y, 0.1, 0.1, dist; chart_choice=KappaN1())
  # Values without a category
  @test_logs (:warn, r"1 of 61 values are outside the support 0:3") monitor_kappa([y; 7], 0.1, 0.1, dist; chart_choice=KappaN1())

  # NaN statistics (0 / 0 here) give a warning and no alarm
  res = @test_logs (:warn, r"NaN") monitor_acf(zeros(20), 1.0, 0.1, Normal(0, 1))
  @test any(isnan, res.stats) && isnothing(res.alarm)

  # A limit above the maximum entropy is an alarm at every time
  z = randn(Xoshiro(1), 60)
  for chart in (Shannon(base=exp(1)), ShannonExtropy(base=exp(1)))
    max_stat = chart_stat_op(fill(1 / 6, 6), chart)
    @test_logs (:warn, r"logarithm base") monitor_op(z, 0.1, max_stat + 0.1; chart_choice=chart)
    @test_logs monitor_op(z, 0.1, max_stat - 0.1; chart_choice=chart)
  end
end

@testset "a statistic equal to the limit is no alarm" begin
  signals, in_control = StatsOrdinalPatterns._signals, StatsOrdinalPatterns._in_control
  for (tail, inside, beyond) in ((:lower, 0.3, 0.1), (:upper, 0.1, 0.3), (:two_sided, -0.1, -0.3))
    @test !signals(0.2, 0.2, tail) && in_control(0.2, 0.2, tail)
    @test !signals(inside, 0.2, tail) && in_control(inside, 0.2, tail)
    @test signals(beyond, 0.2, tail) && !in_control(beyond, 0.2, tail)
    # A simulation must end if the statistic is NaN
    @test !signals(NaN, 0.2, tail) && !in_control(NaN, 0.2, tail)
  end

  # The simulations used to stop at `stat >= cl`. ACF version 2 often gives exactly 0.2 for
  # counts, so the simulated ARL was 2.66 and the average first alarm 2.88.
  Random.seed!(4)
  arl = arl_acf_ic(_IC_POISSON, 0.1, 0.2, 40_000; acf_version=2)
  alarm = _mean_first_alarm(x -> monitor_acf(x, 0.1, 0.2, Poisson(2.5); acf_version=2),
    () -> rand(Poisson(2.5), 200), 40_000)
  @test _same_arl(arl, alarm)
  @test arl[1] > 2.8

  # Identical images: every statistic is equal to its in-control value, so with the limit 0
  # every run goes on until `rl_max`.
  p_mat = repeat([0.5 0.3 0.2], 5)
  @test arl_sop_bootstrap(p_mat, 0.1, 0.0, 10; rl_max=20) == (21.0, 0.0)
  @test arl_sop_bp_bootstrap(repeat(p_mat, 1, 1, 4), 0.1, 0.0, 2, 10; rl_max=20) == (21.0, 0.0)
end
