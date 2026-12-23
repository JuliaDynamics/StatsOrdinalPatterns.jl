# Printed p-values. A small p-value used to be printed as 0.0.

using TimeseriesSurrogates: RandomShuffle

@testset "_fmt_pval" begin
  fmt = StatsOrdinalPatterns._fmt_pval
  # Unchanged for p-values of at least 1e-4
  for p in (1.0, 0.5, 0.05, 0.12345, 0.0104, 0.0003, 1e-4)
    @test fmt(p) == string(round(p, digits=4))
    @test fmt(p, 200) == string(round(p, digits=4))
  end
  @test fmt(1.15849e-10) == "1.16e-10"
  @test fmt(4.4e-5) == "4.4e-5"
  @test fmt(NaN) == "NaN"
  @test fmt(0.0) == "< 1.0e-300"
  # Resampling: 0 only means that no resample was as extreme
  @test fmt(0.0, 200) == "< 0.005"
  @test fmt(0.0, 1000) == "< 0.001"
  @test fmt(0.0, 30_000) == "< 3.33e-5"
end

@testset "printed p-values of all test results" begin
  printed(r) = strip(split(only(filter(l -> occursin("p-value", l), split(sprint(show, r), "\n"))), ":")[2])
  x = cumsum(randn(Xoshiro(1), 400))
  img = [i + 2.0j for i in 1:20, j in 1:20] .+ 0.1 .* randn(Xoshiro(2), 20, 20)

  asymptotic = [
    test_op(x; chart_choice=Persistence()), test_op_bp(x, 2; chart_choice=UpDownBalance()),
    test_acf(x, 1), test_sop(img, 1, 1; chart_choice=TauTilde()), test_sacf(img, 1, 1),
    test_sacf_bp(img, 1),
  ]
  for r in asymptotic
    @test r.asymp_pval < 0.05
    @test printed(r) != "0.0"
    if r.asymp_pval > 0
      value = parse(Float64, printed(r))
      @test value ≈ r.asymp_pval atol = max(5e-5 * (r.asymp_pval >= 1e-4), 0.01 * r.asymp_pval)
    end
  end
  @test startswith(printed(test_op_bp(x, 2; chart_choice=Shannon())), "not available")

  resampled = [
    test_op_bootstrap(x, 50; chart_choice=Shannon()), test_op_bp_bootstrap(x, 50, 2; chart_choice=Shannon()),
    test_acf_bootstrap(x, 50, 1), test_sop_bootstrap(img, 50, 1, 1), test_sop_bp_bootstrap(img, 50, 2),
    test_sacf_bootstrap(img, 50, 1, 1), test_sacf_bp_bootstrap(img, 50, 2),
    test_op_surrogate(x, RandomShuffle(), 50; chart_choice=Shannon(), rng=Xoshiro(1)),
  ]
  for r in resampled
    pval = r isa OPTestResultSurrogate ? r.surr_pval : r.boot_pval
    @test pval == 0   # the stored value does not change
    @test printed(r) == "< 0.02"
  end
end
