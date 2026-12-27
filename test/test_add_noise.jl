# The keyword `add_noise` of the tests: Y = X + U with U uniform on (0, 1) breaks the ties of
# integer data, and the test is then applied to Y.

# All fields of two results are equal, `NaN` included
_same_result(a::Real, b::Real) = isequal(a, b)
_same_result(a, b) = all(isequal(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)))

const _NOISE_CHARTS = (Shannon(), ShannonExtropy(), DistanceToWhiteNoise(), UpDownBalance(),
  Persistence(), RotationalAsymmetry(), UpDownScaling())

@testset "add_noise — same result as noise added by hand" begin
  counts = rand(MersenneTwister(1), 0:3, 150)
  image = rand(MersenneTwister(2), 0:3, 12, 15)

  # `f` with the keyword and `f` applied to the noisy data, both with the same seed
  function agrees(f, x)
    Random.seed!(11)
    a = f(x; add_noise=true)
    Random.seed!(11)
    b = f(x .+ rand(size(x)...))
    return _same_result(a, b)
  end

  for cc in _NOISE_CHARTS
    @test agrees((x; kw...) -> test_op(x; chart_choice=cc, d=2, kw...), counts)
    @test agrees((x; kw...) -> stat_op_bp(x, 3; chart_choice=cc, kw...), counts)
    @test agrees((x; kw...) -> test_op_bp(x, 3; chart_choice=cc, ljung_box=true, kw...), counts)
    for block_size in (1, 4)
      @test agrees((x; kw...) -> test_op_bp_bootstrap(x, 50, 2; chart_choice=cc, block_size, kw...), counts)
      @test agrees((x; kw...) -> test_op_bootstrap(x, 50; chart_choice=cc, block_size, kw...), counts)
    end
  end
  for (cc, refinement) in ((TauTilde(), OrdinaryType()), (KappaHat(), OrdinaryType()),
    (Shannon(), DirectionType())), block_size in (1, 3)
    @test agrees((x; kw...) -> test_sop_bootstrap(x, 50, 1, 2; chart_choice=cc, refinement,
        block_size, kw...), image)
  end
  for cc in (TauTilde(), KappaHat()), block_size in (1, 3)
    @test agrees((x; kw...) -> test_sop_bp_bootstrap(x, 50, 2; chart_choice=cc, block_size, kw...), image)
  end
end

@testset "add_noise — off by default, and the data are not changed" begin
  counts = rand(MersenneTwister(3), 0:3, 150)
  image = rand(MersenneTwister(4), 0:3, 12, 15)
  counts_before, image_before = copy(counts), copy(image)

  for f in (kw -> test_op(counts; chart_choice=Persistence(), kw...),
    kw -> test_op_bp(counts, 3; chart_choice=UpDownBalance(), kw...),
    kw -> stat_op_bp(counts, 3; chart_choice=Shannon(), kw...),
    kw -> test_op_bootstrap(counts, 50; chart_choice=Persistence(), kw...),
    kw -> test_op_bp_bootstrap(counts, 50, 2; chart_choice=Persistence(), kw...),
    kw -> test_sop_bootstrap(image, 50, 1, 1; kw...),
    kw -> test_sop_bp_bootstrap(image, 50, 2; kw...))
    Random.seed!(5)
    default = f((;))
    Random.seed!(5)
    @test _same_result(default, f((; add_noise=false)))
    f((; add_noise=true))
  end
  @test counts == counts_before
  @test image == image_before
end

@testset "bootstrap tests — accept integer data and views" begin
  counts = rand(MersenneTwister(6), 0:9, 100)
  for f in (x -> test_op_bootstrap(x, 50; chart_choice=Shannon()),
    x -> test_op_bp_bootstrap(x, 50, 2; chart_choice=Shannon()))
    results = map((counts, Float64.(counts), view(counts, :))) do x
      Random.seed!(7)
      f(x)
    end
    @test _same_result(results[1], results[2])
    @test _same_result(results[1], results[3])
  end
end

@testset "add_noise — keeps the level for i.i.d. counts" begin
  # Without noise, ties count as increasing, so that the asymptotic tests reject far too often
  Random.seed!(8)
  R = 1000
  poisson_counts() = rand(Poisson(1), 200)
  rate(f) = count(_ -> f(), 1:R) / R

  # Three standard errors around 5% are about 0.02
  @test rate(() -> test_op(poisson_counts(); chart_choice=Persistence(), add_noise=true).asymp_reject) < 0.08
  @test rate(() -> test_op(poisson_counts(); chart_choice=Persistence()).asymp_reject) > 0.3
  @test rate(() -> test_op_bp(poisson_counts(), 3; chart_choice=UpDownBalance(), add_noise=true).asymp_reject) < 0.08
  @test rate(() -> test_op_bootstrap(poisson_counts(), 200; chart_choice=Persistence(), add_noise=true).boot_reject) < 0.08
  @test rate(() -> test_sop_bootstrap(rand(Poisson(1), 12, 12), 200, 1, 1; add_noise=true).boot_reject) < 0.08
end
