# The `bootstrap_*` functions split the replications into chunks that run in parallel, see
# `src/other/parallel.jl`. `test_seeds.jl` compares seeded results for several numbers of
# threads.

const _PB_X = randn(Xoshiro(1), 60)
const _PB_COUNTS = rand(Xoshiro(2), Poisson(3), 60)
const _PB_IMAGE = randn(Xoshiro(3), 10, 9)

const _PB_FUNCTIONS = (
  (n; kw...) -> bootstrap_op(_PB_X, n; chart_choice=Persistence(), kw...),
  (n; kw...) -> bootstrap_op_bp(_PB_X, n, 2; chart_choice=Persistence(), kw...),
  (n; kw...) -> bootstrap_gop(_PB_COUNTS, n; kw...),
  (n; kw...) -> bootstrap_sop(_PB_IMAGE, n, 1, 1; kw...),
  (n; kw...) -> bootstrap_sop_bp(_PB_IMAGE, n, 2; kw...),
  (n; kw...) -> bootstrap_acf(_PB_X, n, 1; kw...),
  (n; kw...) -> bootstrap_sacf(_PB_IMAGE, n, 1, 1; kw...),
  (n; kw...) -> bootstrap_sacf_bp(_PB_IMAGE, n, 2; kw...))

@testset "chunks of the bootstrap replications" begin
  # Every replication is computed once and ends up in its own place
  for n_boot in (0, 1, 2, 111, 112, 113, 500, 1000)
    @test StatsOrdinalPatterns._simulate_boot(collect, n_boot) == 1:n_boot
  end
  # The same chunks as for the run lengths
  seen = Channel{UnitRange{Int}}(500)
  StatsOrdinalPatterns._simulate_boot(r -> (put!(seen, r); collect(r)), 500)
  close(seen)
  @test sort(collect(seen), by=first) == collect(Iterators.partition(1:500, 4))
end

@testset "numbers of replications" begin
  for (i, f) in enumerate(_PB_FUNCTIONS), block_size in (1, 4)
    for n_boot in (1, 2, 111, 112, 113)
      boot = f(n_boot; block_size)
      @test boot isa Vector{Float64}
      @test length(boot) == n_boot && all(isfinite, boot)
    end
    if i == 3  # only `bootstrap_gop` does not accept 0
      @test_throws ArgumentError f(0; block_size)
    else
      @test f(0; block_size) == Float64[]
    end
    @test_throws ArgumentError f(-1; block_size)
  end
end

@testset "chunks have different random numbers" begin
  # The ACF of continuous data takes a different value for every resampled series
  @test allunique(bootstrap_acf(_PB_X, 1000, 1))
  @test allunique(bootstrap_sacf(_PB_IMAGE, 1000, 1, 1))
  # Two calls in a row differ, and the seed reproduces both of them
  for f in _PB_FUNCTIONS
    Random.seed!(1)
    first_call, second_call = f(200), f(200)
    @test first_call != second_call
    Random.seed!(1)
    @test f(200) == first_call && f(200) == second_call
  end
end

@testset "the data are not changed" begin
  data = (copy(_PB_X), copy(_PB_COUNTS), copy(_PB_IMAGE))
  foreach(f -> f(150; block_size=3), _PB_FUNCTIONS)
  @test (_PB_X, _PB_COUNTS, _PB_IMAGE) == data
end

@testset "errors are not wrapped in a TaskFailedException" begin
  for f in _PB_FUNCTIONS, block_size in (0, 61)
    @test_throws ArgumentError f(5; block_size)
  end
  @test_throws ArgumentError bootstrap_op(_PB_X, 5; chart_choice=RotationalAsymmetry(), m=4)
  @test_throws MethodError bootstrap_op(_PB_X, 5; chart_choice=TauTilde())
end

@testset "distribution agrees with a serial loop" begin
  # Draws the resampled series in one loop and computes the statistic with the public function.
  n_boot = 4000
  Random.seed!(1)
  serial_acf = [stat_acf(rand(_PB_X, 60), 1) for _ in 1:n_boot]
  serial_sacf = [stat_sacf(rand(_PB_IMAGE, 10, 9), 1, 1) for _ in 1:n_boot]
  # Two-sample Kolmogorov-Smirnov distance. The bound has a p-value of about 1e-6.
  ks(a, b) = maximum(abs(count(<=(x), a) - count(<=(x), b)) for x in [a; b]) / n_boot
  bound = 2.7 * sqrt(2 / n_boot)
  @test ks(bootstrap_acf(_PB_X, n_boot, 1), serial_acf) < bound
  @test ks(bootstrap_sacf(_PB_IMAGE, n_boot, 1, 1), serial_sacf) < bound
end
