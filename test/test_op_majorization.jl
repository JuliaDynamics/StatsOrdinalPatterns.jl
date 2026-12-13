# Tests for the bootstrap majorization test and its helpers in
# src/op/op_majorization_functions.jl, and for `_op_codes` in src/op/op_help_functions.jl.
#
# Assertions come in the two forms used throughout this suite (see test_helpers.jl):
#
#   * Exact identities that hold for EVERY draw: the Lorenz curves, the pattern codes,
#     the structure of the result, and the sign of the statistic, which only depends on
#     the observed gaps and not on the bootstrap.
#
#   * Aggregate rejection rates over many seeds for the reject decision. The test is
#     calibrated at the boundary of H₀ (equal distributions), so the size checks use
#     two series from the same process. Away from the boundary it is conservative.
#
# The fixed-input cases with `p = [0.5, 0.3, 0.2]` and `q = [0.4, 0.35, 0.25]` come from
# the test suite of NoisyCE.jl. Their studentised gaps are far enough from the critical
# value that the decision is the same for every bootstrap draw.

const _MAJ_N = 500
const _MAJ_BOOT = 499
const _MAJ_POWER_REPS = 200

# A clean, strongly dependent series and a noisy copy of it. The additive noise acts on
# the pattern distribution through a doubly stochastic map, so the patterns of `x`
# majorize those of `y`.
function _clean_noisy_pair(seed)
  x = ar1_series(_MAJ_N, 0.9, seed)
  rng = MersenneTwister(seed + 2_000_000)
  return (x, x .+ randn(rng, _MAJ_N))
end

@testset "Majorization: helpers" begin
  # Lorenz curve: partial sums of the decreasingly sorted probabilities
  p = [0.2, 0.5, 0.3]
  @test StatsOrdinalPatterns._lorenz_curve(p) ≈ [0.5, 0.8, 1.0]
  S = zeros(3)
  @test StatsOrdinalPatterns._lorenz_curve!(S, p) ≈ [0.5, 0.8, 1.0]
  @test p == [0.2, 0.5, 0.3]   # input not modified

  # Pattern codes agree with the counts of `count_uv_op`, for several m and d
  x = randn(MersenneTwister(1), 300)
  for (m, d) in ((2, 1), (3, 1), (3, 2), (4, 3))
    codes = StatsOrdinalPatterns._op_codes(x, m, d)
    @test length(codes) == length(x) - (m - 1) * d
    @test all(1 .<= codes .<= factorial(m))
    @test [count(==(k), codes) for k in 1:factorial(m)] == count_uv_op(x; m=m, d=d)[2]
  end
  # Increasing and decreasing series carry a single pattern each
  @test allequal(StatsOrdinalPatterns._op_codes(collect(1.0:50.0), 3, 1))
  @test allequal(StatsOrdinalPatterns._op_codes(collect(50.0:-1.0:1.0), 3, 1))
  @test_throws ArgumentError StatsOrdinalPatterns._op_codes(randn(4), 3, 2)

  # Block resampling
  Random.seed!(2)
  data = collect(1:100)
  out = similar(data)
  StatsOrdinalPatterns._block_resample!(out, data, 1)
  @test all(in(data), out)
  StatsOrdinalPatterns._block_resample!(out, data, 100)
  @test out == data   # one block of full length: the only start is 1
  StatsOrdinalPatterns._block_resample!(out, data, 10)
  @test all(i -> out[i+1] == out[i] + 1, 1:9)   # first block is consecutive
  @test all(b -> all(i -> out[i+1] == out[i] + 1, (10b+1):(10b+9)), 0:9)
end

@testset "Majorization: fixed distributions (from NoisyCE.jl)" begin
  p = [0.5, 0.3, 0.2]
  q = [0.4, 0.35, 0.25]

  # p ≻ q: H₀ holds, not rejected
  Random.seed!(42)
  r = test_op_majorization(p, q, 500, 500, 999)
  @test r isa OPMajorizationTestResult
  @test r.stat >= 0
  @test !r.boot_reject
  @test length(r.gaps) == length(p) - 1
  @test r.gaps ≈ [0.1, 0.05]
  @test length(r.selected) >= 1
  @test all(1 .<= r.selected .<= length(p) - 1)
  @test 0 <= r.boot_pval <= 1
  @test r.n_eff ≈ 250
  @test r.block_size == 1

  # q ≻ p, so p does not majorize q: rejected
  r = test_op_majorization(q, p, 500, 500, 999)
  @test r.stat < 0
  @test r.boot_reject

  # Equal distributions: boundary of H₀, statistic exactly zero
  u = fill(1 / 3, 3)
  r = test_op_majorization(u, u, 200, 200, 999)
  @test r.stat == 0
  @test !r.boot_reject

  # Any real `c`; a larger threshold never selects fewer constraints
  p6 = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
  q6 = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05]
  r1 = test_op_majorization(p6, q6, 500, 500, 199; c=0.1)
  r2 = test_op_majorization(p6, q6, 500, 500, 199; c=5)
  @test length(r1.selected) <= length(r2.selected)
end

@testset "Majorization: structure of the result" begin
  x, y = _clean_noisy_pair(3)
  for (m, d, block_size) in ((3, 1, 1), (3, 2, 1), (4, 1, 1), (3, 1, 10), (4, 2, 25))
    Random.seed!(4)
    r = test_op_majorization(x, y, 199; m=m, d=d, block_size=block_size)
    n_pat = length(x) - (m - 1) * d
    @test length(r.boot_dist) == r.n_boot == 199
    @test length(r.gaps) == length(r.sigma) == factorial(m) - 1
    @test all(r.sigma .> 0)
    @test all(1 .<= r.selected .<= factorial(m) - 1)
    @test r.boot_reject == (r.stat < r.boot_crit)
    @test 0 <= r.boot_pval <= 1
    @test r.boot_pval ≈ count(<=(r.stat), r.boot_dist) / r.n_boot
    @test r.n_eff ≈ n_pat / 2
    @test r.block_size == block_size
    @test occursin("block_size = $block_size", sprint(show, r))
  end

  # Series of different lengths
  r = test_op_majorization(x, y[1:300], 99)
  n_x, n_y = length(x) - 2, 300 - 2
  @test r.n_eff ≈ n_x * n_y / (n_x + n_y)

  # With i.i.d. resampling the series form is the pattern-distribution form applied to
  # the observed frequencies: identical results from the same random stream.
  p, _ = count_uv_op(x); p = p[1]
  q, _ = count_uv_op(y); q = q[1]
  n_p = n_q = length(x) - 2
  Random.seed!(5)
  r1 = test_op_majorization(x, y, 199)
  Random.seed!(5)
  r2 = test_op_majorization(p, q, n_p, n_q, 199)
  @test r1.stat == r2.stat
  @test r1.boot_dist == r2.boot_dist
  @test r1.boot_reject == r2.boot_reject

  # The statistic is invariant to strictly increasing transformations of the series
  Random.seed!(6)
  r_a = test_op_majorization(x, y, 199)
  Random.seed!(6)
  r_b = test_op_majorization(exp.(x), 3 .* y .+ 1, 199)
  @test r_a.stat ≈ r_b.stat

  # Monotone series: both distributions are degenerate, nothing to test
  r = test_op_majorization(collect(1.0:100.0), collect(1.0:100.0), 99)
  @test isempty(r.selected)
  @test r.stat == 0
  @test r.boot_pval == 1
  @test !r.boot_reject
end

@testset "Majorization: size at the boundary of H₀" begin
  # i.i.d. noise: both pattern distributions are uniform
  rate = rejection_rate(SIZE_REPS) do s
    rng = MersenneTwister(s)
    Random.seed!(s)
    test_op_majorization(randn(rng, _MAJ_N), randn(rng, _MAJ_N), _MAJ_BOOT).boot_reject
  end
  @test SIZE_LOWER <= rate <= SIZE_UPPER

  # Two independent AR(1) series, block bootstrap
  rate = rejection_rate(SIZE_REPS) do s
    Random.seed!(s)
    x = ar1_series(_MAJ_N, 0.5, s)
    y = ar1_series(_MAJ_N, 0.5, s + 1_000_000)
    test_op_majorization(x, y, _MAJ_BOOT; block_size=10).boot_reject
  end
  @test SIZE_LOWER <= rate <= SIZE_UPPER

  # Two independent multinomial estimates of the same non-uniform distribution
  p = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
  rate = rejection_rate(SIZE_REPS) do s
    rng = MersenneTwister(s)
    Random.seed!(s)
    p_hat = rand(rng, Multinomial(_MAJ_N, p)) ./ _MAJ_N
    q_hat = rand(rng, Multinomial(_MAJ_N, p)) ./ _MAJ_N
    test_op_majorization(p_hat, q_hat, _MAJ_N, _MAJ_N, _MAJ_BOOT).boot_reject
  end
  @test SIZE_LOWER <= rate <= SIZE_UPPER
end

@testset "Majorization: clean versus noisy series" begin
  # H₀ true (clean ≻ noisy), far from the boundary: essentially never rejected
  rate = rejection_rate(_MAJ_POWER_REPS) do s
    Random.seed!(s)
    x, y = _clean_noisy_pair(s)
    test_op_majorization(x, y, _MAJ_BOOT).boot_reject
  end
  @test rate <= SIZE_UPPER

  # H₀ false (noisy ⊁ clean): rejected in the large majority of draws, with both
  # resampling schemes. The observed power is about 0.9 for both.
  for block_size in (1, 10)
    rate = rejection_rate(_MAJ_POWER_REPS) do s
      Random.seed!(s)
      x, y = _clean_noisy_pair(s)
      test_op_majorization(y, x, _MAJ_BOOT; block_size=block_size).boot_reject
    end
    @test rate >= 0.75
  end
end

@testset "Majorization: argument checks" begin
  x, y = randn(100), randn(100)
  @test_throws ArgumentError test_op_majorization(x, y, 0)
  @test_throws ArgumentError test_op_majorization(x, y, 99; block_size=0)
  @test_throws ArgumentError test_op_majorization(x, y, 99; block_size=99)   # 98 patterns
  @test_throws ArgumentError test_op_majorization(x, randn(2), 99)

  p = [0.5, 0.3, 0.2]
  q = [0.4, 0.35, 0.25]
  @test_throws ArgumentError test_op_majorization(p, q, 100, 100, 0)
  @test_throws ArgumentError test_op_majorization(p, [0.5, 0.5], 100, 100, 99)
  @test_throws ArgumentError test_op_majorization([1.0], [1.0], 100, 100, 99)
  @test_throws ArgumentError test_op_majorization(p, [0.4, 0.4, 0.4], 100, 100, 99)
  @test_throws ArgumentError test_op_majorization(p, q, 0, 100, 99)
end
