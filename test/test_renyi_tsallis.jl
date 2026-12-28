# The Rényi and the Tsallis entropy as statistics for one time series.
#
# Both types come from ComplexityMeasures.jl. They work in every function that only needs
# `chart_stat_op` and `_tail_op`. No asymptotic test is available, so `test_op` and the
# Box-Pierce functions must raise an error.

using ComplexityMeasures: information, Probabilities
using TimeseriesSurrogates: RandomShuffle

const _RT_CHARTS = (Renyi(0.5), Renyi(2), Renyi(3.0, exp(1)), Tsallis(0.5), Tsallis(2),
  Tsallis(1.5; k=2.0))

@testset "Rényi and Tsallis match ComplexityMeasures" begin
  p_all = ([0.30, 0.20, 0.15, 0.15, 0.10, 0.10], [0.5, 0.0, 0.3, 0.0, 0.2, 0.0], fill(1 / 24, 24),
    [1.0, 0.0])
  for p in p_all, q in (1 / 3, 0.5, 1, 1.5, 2, 5)
    for chart in (Renyi(q), Renyi(q, exp(1)), Renyi(q, 10), Tsallis(q), Tsallis(q; k=2.5),
      Tsallis(q; base=3))
      @test chart_stat_op(p, chart) ≈ information(chart, Probabilities(p)) atol = 1e-14
    end
  end
end

@testset "special values of Rényi and Tsallis" begin
  p = [0.30, 0.20, 0.15, 0.15, 0.10, 0.10]
  # Order 1 is the Shannon entropy, and the entropies are continuous in q
  @test chart_stat_op(p, Renyi(1, 3)) == chart_stat_op(p, Shannon(base=3))
  @test chart_stat_op(p, Tsallis(1; base=3)) == chart_stat_op(p, Shannon(base=3))
  for q in (1 - 1e-6, 1 + 1e-6)
    @test chart_stat_op(p, Renyi(q, exp(1))) ≈ chart_stat_op(p, Shannon(base=exp(1))) atol = 1e-5
    @test chart_stat_op(p, Tsallis(q)) ≈ chart_stat_op(p, Shannon(base=exp(1))) atol = 1e-5
  end
  # Order 2 by hand
  @test chart_stat_op(p, Renyi(2, exp(1))) ≈ -log(sum(abs2, p))
  @test chart_stat_op(p, Tsallis(2)) ≈ 1 - sum(abs2, p)
  # The largest value belongs to the uniform distribution
  u = fill(1 / 6, 6)
  for q in (0.5, 2, 5)
    @test chart_stat_op(u, Renyi(q, 6)) ≈ 1
    @test chart_stat_op(u, Tsallis(q; k=(q - 1) / (1 - 6.0^(1 - q)))) ≈ 1
    @test chart_stat_op(p, Renyi(q, 6)) < 1
  end
  # Regression: p^q is rounded to zero for a large order, and the entropy was infinite
  @test chart_stat_op(p, Renyi(1_000, exp(1))) ≈ -1_000 / 999 * log(0.3)
end

@testset "Rényi and Tsallis in the functions for one series" begin
  iid, dependent = randn(Xoshiro(1), 300), ar1_series(300, 0.9, 2)
  # TimeseriesSurrogates exports the name `AR1` as well
  ic, ar1 = ContinuousDGPIC(Normal(0, 1)), StatsOrdinalPatterns.AR1(0.8, Normal(0, 1))
  for chart_choice in _RT_CHARTS
    for m in 2:4, d in 1:2
      stat, p = stat_op(iid; chart_choice, m, d)
      @test stat == chart_stat_op(p, chart_choice)
    end
    stats = stat_op(iid, 0.1; chart_choice)[1]
    @test length(stats) == 298 && all(isfinite, stats)

    Random.seed!(3)
    boot = bootstrap_op(iid, 200; chart_choice)
    Random.seed!(3)
    res = test_op_bootstrap(iid, 200; chart_choice)
    @test res.boot_dist == boot
    # Dependence lowers the entropy
    strong = test_op_bootstrap(dependent, 200; chart_choice)
    @test strong.boot_reject && strong.stat < strong.boot_crit
    @test test_op_surrogate(dependent, RandomShuffle(), 200; chart_choice, rng=Xoshiro(4)).surr_reject

    # Control charts signal below the limit
    max_stat = chart_stat_op(fill(1 / 6, 6), chart_choice)
    start = 0.93 * max_stat
    cl = cl_op(ic, 0.1, 20, start; chart_choice, reps_final=300, reps_bracket=200,
      bracket_step=0.02 * max_stat, seed=5)
    @test 0 < cl < max_stat
    Random.seed!(6)
    arl_ic = arl_op_ic(ic, 0.1, cl, 2_000; chart_choice)[1]
    Random.seed!(6)
    arl_oc = arl_op_oc(ar1, 0.1, cl, 2_000; chart_choice)[1]
    @test 15 < arl_ic < 25
    @test arl_oc < arl_ic
    chart = monitor_op(dependent, 0.1, cl; chart_choice)
    @test chart.alarm == findfirst(<(cl), chart.stats)
    @test_logs (:warn, r"another entropy") monitor_op(iid, 0.1, max_stat + 0.1; chart_choice)
  end
end

@testset "test decisions do not depend on the base of Rényi and the factor of Tsallis" begin
  x = ar1_series(300, 0.3, 7)
  run(chart_choice) = (Random.seed!(8); test_op_bootstrap(x, 500; chart_choice))
  for (a, b, factor) in ((Renyi(2), Renyi(2, 10), log(2) / log(10)),
    (Tsallis(0.5), Tsallis(0.5; k=3), 3))
    ra, rb = run(a), run(b)
    @test rb.stat ≈ factor * ra.stat
    @test rb.boot_crit ≈ factor * ra.boot_crit
    @test rb.boot_pval ≈ ra.boot_pval atol = 0.01
  end
end

@testset "the bootstrap test with Rényi and Tsallis keeps its level" begin
  for chart_choice in (Renyi(0.5), Tsallis(2))
    Random.seed!(9)
    rate = mean(test_op_bootstrap(randn(200), 200; chart_choice).boot_reject for _ in 1:500)
    @test 0.01 < rate < 0.10
  end
end

@testset "Rényi and Tsallis: errors" begin
  x = randn(Xoshiro(10), 100)
  ic = ContinuousDGPIC(Normal(0, 1))
  for chart_choice in (Renyi(0), Renyi(-1), Renyi(Inf), Renyi(NaN), Renyi(2, 1), Renyi(2, 0.5),
    Tsallis(0), Tsallis(-1), Tsallis(Inf), Tsallis(2; k=0), Tsallis(2; k=-1), Tsallis(1; base=0.5))
    @test_throws ArgumentError stat_op(x; chart_choice)
    @test_throws ArgumentError test_op_bootstrap(x, 20; chart_choice)
    @test_throws ArgumentError arl_op_ic(ic, 0.1, 1.0, 20; chart_choice)
  end
  @test_throws r"Renyi\(2, exp\(1\)\)" stat_op(x; chart_choice=Renyi(2, 0.5))
  for chart_choice in _RT_CHARTS
    @test_throws r"test_op_bootstrap" test_op(x; chart_choice)
    @test_throws ArgumentError crit_val_op(98; chart_choice)
    @test_throws ArgumentError stat_op_bp(x, 3; chart_choice)
    @test_throws ArgumentError crit_val_op_bp(3; chart_choice)
    @test_throws ArgumentError test_op_bp(x, 3; chart_choice)
    @test_throws ArgumentError test_op_bp_bootstrap(x, 20, 3; chart_choice)
    @test_throws MethodError stat_sop(rand(Xoshiro(11), 10, 10), 1, 1; chart_choice)
  end
end
