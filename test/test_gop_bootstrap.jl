# Bootstrap test based on generalized ordinal patterns, Weiß and Schnurr (2024), Scheme 3.

# Weekly syphilis cases in Nevada, 2007 to 2010 (Section 5.2 of the paper, data set `syph`
# of the R package ZIM).
const _NEVADA = [
  0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 1, 1, 0, 0, 2, 0, 2, 1,
  4, 1, 6, 0, 0, 0, 1, 0, 6, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 3, 0, 1, 1, 2, 1, 5, 0, 2, 5, 0, 2, 0, 0, 0, 2, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 0, 1, 0, 1, 0, 0, 0, 3, 1, 4, 3, 0, 1, 2, 3, 4, 2,
  1, 1, 0, 4, 1, 0, 4, 6, 0, 1, 3, 1, 2, 0, 1, 1, 0, 3, 1, 1, 1, 10, 3, 3, 1, 0, 0, 0, 0, 0,
  0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 9, 0, 3, 1, 2, 1, 1, 3, 4, 0, 0, 4,
  1, 1, 1, 0, 2, 2, 0, 0, 0, 7, 4, 0, 0, 1, 4, 0, 1, 0, 1, 0, 0, 0, 0, 4, 0, 6, 0, 0, 0
]

const _GOP_DISTANCES = (L1Distance(), L2Distance(), HellingerDistance())

# Relative pattern frequencies and their expectation under independence, computed without
# the functions of the package. A pattern is the tuple of competition ranks.
_ranks(t) = Tuple(1 + count(<(x), t) for x in t)
function _pattern_distributions(x, d=1)
  n = length(x) - 2d
  observed = Dict{NTuple{3,Int},Float64}()
  for i in 1:n
    key = _ranks((x[i], x[i+d], x[i+2d]))
    observed[key] = get(observed, key, 0.0) + 1 / n
  end
  values = unique(x)
  prob = Dict(v => count(==(v), x) / length(x) for v in values)
  expected = Dict{NTuple{3,Int},Float64}()
  for a in values, b in values, c in values
    key = _ranks((a, b, c))
    expected[key] = get(expected, key, 0.0) + prob[a] * prob[b] * prob[c]
  end
  return observed, expected
end

function _reference_stat(x, distance, grouped, d=1)
  observed, expected = _pattern_distributions(x, d)
  up, down = [(1, 2, 3), (1, 2, 2), (1, 1, 3)], [(3, 2, 1), (2, 2, 1), (3, 1, 1)]
  patterns = collect(keys(expected))
  p, q = if grouped
    rest = setdiff(patterns, up, down)
    ([sum(get(f, k, 0.0) for k in g; init=0.0) for g in (up, down, rest)] for f in (observed, expected))
  else
    ([get(f, k, 0.0) for k in patterns] for f in (observed, expected))
  end
  distance isa L1Distance && return sum(abs.(p .- q))
  distance isa L2Distance && return sqrt(sum((p .- q) .^ 2))
  return sum((sqrt.(p) .- sqrt.(q)) .^ 2)
end

@testset "statistics and critical values of the Nevada data" begin
  # Statistics: the published values rounded to three digits are 0.315, 0.148, 0.034 and
  # 0.165, 0.102, 0.007. The paper prints 0.083 for the last one, which is a typo.
  stats = (
    (0.3145241818209768, 0.1481275308768496, 0.034211693677523684),
    (0.16500006667738742, 0.10247490104992975, 0.007407470589599026),
  )
  # Critical values from Tables of the paper. The paper prints 0.007 for the grouped L2
  # distance, which is a typo for a value of about 0.08.
  crits = ((0.257, 0.095, 0.029), (0.135, 0.082, 0.005))
  Random.seed!(1)
  for (g, grouped) in enumerate((false, true)), (k, distance) in enumerate(_GOP_DISTANCES)
    res = test_gop_bootstrap(_NEVADA, 4000; chart_choice=distance, grouped)
    @test res.stat ≈ stats[g][k] rtol = 1e-12
    @test res.boot_crit ≈ crits[g][k] rtol = 0.12
    @test res.boot_reject
    @test res.boot_pval < 0.05
  end
end

@testset "statistic agrees with a direct computation" begin
  rng = Xoshiro(1)
  series = (rand(rng, 0:3, 80), rand(rng, [0, 1, 7, 12], 80), rand(rng, -2:2, 81), repeat([1, 2, 3, 9], 20))
  for x in series, distance in _GOP_DISTANCES, grouped in (false, true), d in (1, 2)
    res = test_gop_bootstrap(x, 5; chart_choice=distance, grouped, d)
    @test res.stat ≈ _reference_stat(x, distance, grouped, d) atol = 1e-12
  end
  # Only the order of the values matters
  x = series[1]
  @test test_gop_bootstrap(x, 5).stat == test_gop_bootstrap(10 .* x .- 7, 5).stat
  # Integer-valued floats
  @test test_gop_bootstrap(Float64.(x), 5).stat == test_gop_bootstrap(x, 5).stat
end

@testset "result, defaults, and bootstrap distribution" begin
  x = rand(Xoshiro(2), Poisson(2), 150)
  Random.seed!(5)
  res = test_gop_bootstrap(x, 200; alpha=0.1)
  Random.seed!(5)
  @test bootstrap_gop(x, 200) == res.boot_dist
  @test res isa GOPTestResultBoot
  @test res.chart === L2Distance() && !res.grouped && res.n_boot == 200
  @test res.boot_crit == quantile(res.boot_dist, 0.9)
  @test res.boot_pval == count(>=(res.stat), res.boot_dist) / 200
  @test res.boot_reject == (res.stat > res.boot_crit)
  text = sprint(show, res)
  @test occursin("L2Distance()", text) && occursin("p-value", text)
  @test occursin("3 groups", sprint(show, test_gop_bootstrap(x, 10; grouped=true)))

  # A resampled statistic is the distance to the expected distribution of the observed series,
  # not of the resampled one. With blocks of the length of the data, nothing is resampled.
  @test all(bootstrap_gop(x, 5; block_size=150) .== res.stat)

  # Size under independence and power for a dependent series
  Random.seed!(6)
  rejections = [test_gop_bootstrap(rand(Poisson(2), 100), 99).boot_reject for _ in 1:400]
  @test 0.01 < mean(rejections) < 0.1
  y = [5; zeros(Int, 199)]
  for t in 2:200
    y[t] = rand(Binomial(y[t-1], 0.7)) + rand(Poisson(1))
  end
  for distance in _GOP_DISTANCES
    @test test_gop_bootstrap(y, 200; chart_choice=distance).boot_reject
  end
end

@testset "arguments" begin
  x = rand(Xoshiro(3), 0:3, 50)
  for f in (bootstrap_gop, test_gop_bootstrap)
    @test_throws ArgumentError f([0.5; x], 10)
    @test_throws ArgumentError f([NaN; x], 10)
    @test_throws ArgumentError f(x, 10; chart_choice=D_Chart())
    @test_throws ArgumentError f(x, 10; m=4)
    @test_throws ArgumentError f(x, 10; d=0)
    @test_throws ArgumentError f(x, 10; block_size=51)
    @test_throws ArgumentError f(x, 0)
    @test_throws ArgumentError f(x[1:2], 10)
  end
  # The distances are not chart statistics
  dgp = DiscreteDGPIC(Poisson(2), false)
  inar1 = StatsOrdinalPatterns.INAR1(0.5, Poisson(2), false)
  for distance in _GOP_DISTANCES
    for call in (
      () -> stat_gop(x, Poisson(2); chart_choice=distance),
      () -> stat_gop(x, Poisson(2), 0.1; chart_choice=distance),
      () -> cl_gop(dgp, 0.1, 20.0, 0.1; chart_choice=distance),
      () -> arl_gop_ic(dgp, 0.1, 0.1, 10; chart_choice=distance),
      () -> arl_gop_oc(inar1, Poisson(2), 0.1, 0.1, 10; chart_choice=distance),
      () -> monitor_gop(x, 0.1, 0.1, Poisson(2); chart_choice=distance),
    )
      @test_throws ArgumentError call()
    end
  end
end
