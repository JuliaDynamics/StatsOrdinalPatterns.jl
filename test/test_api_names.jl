# Names and arguments of the public functions.
#
# Every function is called `operation_family_variant`, for example `test_op_bootstrap`. Some
# functions had other names or another order of the arguments before version 0.4. An old call
# must raise an error. It must never return a number, because `lam` and `cl` changed places
# with the process in the `arl_acf_*` functions.

@testset "function names start with an operation and name the family" begin
  operations = ("arl", "bootstrap", "chart_stat", "cl", "compute_lookup_array", "compute_p_array",
    "count", "crit_val", "monitor", "rl", "stat", "test")
  pattern = Regex("^($(join(operations, '|')))_(op|gop|sop|acf|sacf|kappa)(_[a-z]+)*\$")
  functions = filter(names(StatsOrdinalPatterns)) do name
    f = getfield(StatsOrdinalPatterns, name)
    f isa Function && parentmodule(f) === StatsOrdinalPatterns
  end
  @test length(functions) > 80
  # `sacf` is the low-level function behind `stat_sacf`
  @test filter(f -> !occursin(pattern, string(f)), functions) == [:sacf]
end

@testset "old names are gone" begin
  for name in (:dependence_op, :changepoint_op, :chart_stat_qual, :count_uv_op, :count_mv_op,
    :compute_p_array, :compute_p_array_bp, :confint_op, :test_op_twosample_bootstrap)
    @test !isdefined(StatsOrdinalPatterns, name)
  end
end

@testset "calls with the old arguments raise an error" begin
  x = randn(Xoshiro(1), 100)
  counts = rand(Xoshiro(2), Poisson(2), 100)
  null, normal = Poisson(2), Normal(0, 1)
  ic = ContinuousDGPIC(normal)
  for old_call in (
    () -> stat_gop(counts, null, D_Chart()),
    () -> stat_gop(counts, null, D_Chart(), 3, 1),
    () -> stat_gop(counts, null, 0.1, D_Chart()),
    () -> stat_kappa(counts, 0.1, null, KappaN1()),
    () -> stat_acf(x, 0.1, normal, 1),
    () -> arl_acf_ic(0.1, 0.3, ic, 10),
    () -> arl_acf_ic(0.1, 0.3, ic, 10, 1),
    () -> arl_acf_oc(0.1, 0.3, AR1(0.5, normal), normal, 10, 1),
    () -> crit_val_op(Persistence(), 3, 98),
    () -> test_op_changepoint(x, x; conf_level=0.95),
  )
    @test_throws Union{MethodError,UndefKeywordError} old_call()
  end
end
