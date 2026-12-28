# Precompile the user-facing entry points of every family (OP, ACF, GOP, SOP,
# SACF, kappa). Inputs are deliberately tiny: only the compiled signatures are
# cached, the results are discarded.
#
# Names here must not collide with anything StatsOrdinalPatterns imports (`counts`, `sample`,
# `params`, ... from StatsBase/Distributions). PrecompileTools < 1.3 expands the
# workload at module scope, where assigning to an imported binding is an error on
# Julia 1.10 — so a colliding name breaks precompilation on the oldest supported
# release only.
#
# The workload runs in every installation, also on slow computers. New calls are worth it if
# they make the first call in a new session at least about 0.05 s faster. Methods are compiled
# for the types of the arguments, so `L0 = 20` would not cover a call with `L0 = 370.0`.
# Nothing here may print, warn, or write files.

PrecompileTools.@setup_workload begin

  lam = 0.1
  reps = 8
  n_boot = 10
  rl_max = 20
  L0 = 20.0

  ts = randn(120)
  ts2 = randn(120)
  count_ts = Float64.(rand(Poisson(5), 120))
  int_ts = rand(Poisson(5), 120)
  img = randn(11, 11)
  int_img = rand(Poisson(5), 11, 11)
  imgs = randn(11, 11, 3)
  int_imgs = rand(Poisson(5), 11, 11, 3)

  # In-control and out-of-control DGPs
  ic_cont = ContinuousDGPIC(Normal(0, 1))
  ic_disc = DiscreteDGPIC(Poisson(5), false)
  ic_spat = ICSTS(11, 11, Normal(0, 1))
  ic_spat_unif = ICSTS(11, 11, Uniform(0, 1))
  ar1 = AR1(0.5, Normal(0, 1))
  inar1 = INAR1(0.5, Poisson(2), false)
  sar11 = SAR11((0.4, 0.3, 0.2), 11, 11, Normal(0, 1), nothing, 20)

  # The docs use the natural logarithm. `Shannon(base=exp(1))` is another type than `Shannon()`.
  shannon_e, extropy_e = Shannon(base=exp(1)), ShannonExtropy(base=exp(1))
  # `RotationalAsymmetry()` and `UpDownScaling()` need the default pattern length m = 3.
  op_charts = (Shannon(), shannon_e, ShannonExtropy(), extropy_e, DistanceToWhiteNoise(),
    UpDownBalance(), Persistence(), RotationalAsymmetry(), UpDownScaling())
  entropy_charts = (Shannon(), shannon_e, ShannonExtropy(), extropy_e, DistanceToWhiteNoise())
  refinements = (RotationType(), DirectionType(), DiagonalType())
  sop_charts = (TauTilde(), KappaTilde(), TauHat(), KappaHat())
  kappa_charts = (KappaN1(), KappaN2(), KappaO1(), KappaO2())

  PrecompileTools.@compile_workload begin

    # --- Ordinal patterns (OP) ---
    for cc in op_charts
      stat_op(ts; chart_choice=cc)
      stat_op(ts, lam; chart_choice=cc)
      test_op(ts; chart_choice=cc)
      stat_op_bp(ts, 3; chart_choice=cc)
      test_op_bp(ts, 3; chart_choice=cc)
      arl_op_ic(ic_cont, lam, 1.5, reps; chart_choice=cc, rl_max=rl_max)
      arl_op_oc(ar1, lam, 1.5, reps; chart_choice=cc, rl_max=rl_max)
      # A limit above the largest entropy, 0.91 for `extropy_e`, would give a warning
      monitor_op(ts, lam, 0.9; chart_choice=cc)
      test_op_bootstrap(ts, n_boot; chart_choice=cc)
    end
    for cc in (Shannon(), shannon_e, Persistence())
      test_op_bp_bootstrap(ts, n_boot, 3; chart_choice=cc)
    end
    # Rényi and Tsallis entropy with an integer and a decimal order
    for cc in (Renyi(2), Renyi(0.5), Tsallis(2), Tsallis(0.5))
      stat_op(ts; chart_choice=cc)
      test_op_bootstrap(ts, n_boot; chart_choice=cc)
      monitor_op(ts, lam, 0.4; chart_choice=cc)
      arl_op_ic(ic_cont, lam, 0.4, reps; chart_choice=cc, rl_max=rl_max)
    end
    # The start values are close to the limits. Otherwise, the search simulates for seconds.
    for (cc, cl_init) in ((Shannon(), 2.3), (shannon_e, 1.6), (Persistence(), 0.1))
      cl_op(ic_cont, lam, L0, cl_init; chart_choice=cc,
        reps_final=reps, reps_bracket=reps, bracket_step=0.1)
    end
    cl_op(ic_disc, lam, L0, 0.1; chart_choice=Persistence(),
      reps_final=reps, reps_bracket=reps, bracket_step=0.1)
    # Two time series and confidence intervals
    for cc in (Shannon(), shannon_e, ShannonExtropy(), DistanceToWhiteNoise(), Persistence(),
      UpDownBalance(), Renyi(2), Renyi(0.5), Tsallis(2), Tsallis(0.5))
      test_op_twosample(ts, ts2; chart_choice=cc)
      confint_op(ts; chart_choice=cc)
      test_op_twosample_bootstrap(ts, ts2, n_boot; chart_choice=cc, block_size=5)
    end
    stat_op_dependence(ts, ts2)
    test_op_changepoint(ts, ts2)
    count_op(ts)
    # Integer data
    for cc in (shannon_e, Persistence())
      test_op(int_ts; chart_choice=cc, add_noise=true)
      monitor_op(int_ts, lam, 0.9; chart_choice=cc, add_noise=true)
    end
    test_op_bootstrap(int_ts, n_boot; chart_choice=Persistence(), add_noise=true)
    # Interface of ComplexityMeasures.jl
    ComplexityMeasures.complexity(Persistence(), ts)

    # --- Autocorrelation (ACF) ---
    stat_acf(ts, 1)
    test_acf(ts, 1)
    test_acf_bootstrap(ts, n_boot, 1)
    arl_acf_ic(ic_cont, lam, 0.3, reps; rl_max=rl_max)
    arl_acf_oc(ar1, Normal(0, 1), lam, 0.3, reps; rl_max=rl_max)
    monitor_acf(ts, lam, 0.3, Normal(0, 1))
    monitor_acf(int_ts, lam, 0.3, Poisson(5))
    cl_acf(ic_cont, lam, L0, 0.253;
      reps_final=reps, reps_bracket=reps, bracket_step=0.15)

    # --- Generalized ordinal patterns (GOP) ---
    for cc in (D_Chart(), Persistence())
      stat_gop(count_ts, Poisson(5); chart_choice=cc)
      stat_gop(count_ts, Poisson(5), lam; chart_choice=cc)
      arl_gop_ic(ic_disc, lam, 0.1, reps; chart_choice=cc, rl_max=rl_max)
      arl_gop_oc(inar1, Poisson(5), lam, 0.1, reps; chart_choice=cc, rl_max=rl_max)
    end
    for cc in (L1Distance(), L2Distance(), HellingerDistance())
      test_gop_bootstrap(count_ts, n_boot; chart_choice=cc)
      test_gop_bootstrap(int_ts, n_boot; chart_choice=cc)
    end
    monitor_gop(count_ts, lam, 0.1, Poisson(5))
    monitor_gop(int_ts, lam, 0.1, Poisson(5))
    # Relative frequencies of Phase I data as in-control distribution
    freq_dist = DiscreteNonParametric(collect(0:30), fill(1 / 31, 31))
    monitor_gop(int_ts, lam, 0.1, freq_dist)
    for dgp in (ic_disc, DiscreteDGPIC(freq_dist, false))
      cl_gop(dgp, lam, L0, 0.057; chart_choice=D_Chart(),
        reps_final=reps, reps_bracket=reps, bracket_step=0.03)
    end

    # --- Spatial ordinal patterns (SOP) ---
    for cc in sop_charts
      stat_sop(img, 1, 1; chart_choice=cc)
      stat_sop(imgs, lam, 1, 1; chart_choice=cc)
      stat_sop_bp(img, 3; chart_choice=cc)
      stat_sop_bp(imgs, lam, 3; chart_choice=cc)
      test_sop(img, 1, 1; chart_choice=cc)
      monitor_sop(imgs, lam, 0.02, 1, 1; chart_choice=cc)
      monitor_sop_bp(imgs, lam, 0.001, 3; chart_choice=cc)
      arl_sop_ic(ic_spat, lam, 0.02, 1, 1, reps; chart_choice=cc, rl_max=rl_max)
      arl_sop_oc(sar11, lam, 0.02, 1, 1, reps; chart_choice=cc, rl_max=rl_max)
    end
    # Entropy charts
    for cc in entropy_charts
      test_sop(img, 1, 1; chart_choice=cc)
      test_sop_bootstrap(img, n_boot, 1, 1; chart_choice=cc)
    end
    # Refined SOP classification
    for rf in refinements
      for cc in entropy_charts
        test_sop(img, 1, 1; chart_choice=cc, refinement=rf)
      end
      stat_sop(img, 1, 1; chart_choice=Shannon(), refinement=rf)
      monitor_sop(imgs, lam, 0.02, 1, 1; chart_choice=TauTilde(), refinement=rf)
      arl_sop_ic(ic_spat, lam, 0.02, 1, 1, reps;
        chart_choice=TauTilde(), refinement=rf, rl_max=rl_max)
    end
    arl_sop_ic(ic_spat_unif, lam, 0.02, 1, 1, reps; rl_max=rl_max)
    # Integer data
    test_sop(int_img, 1, 1; chart_choice=TauTilde(), add_noise=true)
    monitor_sop(int_imgs, lam, 0.02, 1, 1; add_noise=true)
    monitor_sop_bp(int_imgs, lam, 0.001, 3; add_noise=true)
    # Box-Pierce ARLs
    arl_sop_bp_ic(ic_spat, lam, 0.001, 3, reps; rl_max=rl_max)
    arl_sop_bp_oc(sar11, lam, 0.001, 3, reps; rl_max=rl_max)
    # Tests and control limits
    test_sop_bootstrap(img, n_boot, 1, 1)
    test_sop_bp_bootstrap(img, n_boot, 3)
    cl_sop(ic_spat, lam, L0, 0.018, 1, 1;
      reps_final=reps, reps_bracket=reps, bracket_step=0.008)
    cl_sop_bp(ic_spat, lam, L0, 0.0007, 3;
      reps_final=reps, reps_bracket=reps, bracket_step=0.0004)
    # Bootstrap ARL path (p_mat / p_array are the user-supplied inputs)
    p_mat = compute_p_array_sop(imgs, 1, 1)
    arl_sop_bootstrap(p_mat, lam, 0.02, reps; rl_max=rl_max)
    p_array = compute_p_array_sop_bp(imgs, 3; chart_choice=TauTilde(), refinement=OrdinaryType())
    arl_sop_bp_bootstrap(p_array, lam, 0.001, 3, reps; rl_max=rl_max)
    monitor_sop(imgs, lam, 0.02, 1, 1; phase1=imgs)

    # --- Spatial autocorrelation (SACF) ---
    stat_sacf(img, 1, 1)
    stat_sacf(imgs, lam, 1, 1)
    stat_sacf_bp(img, 3)
    stat_sacf_bp(imgs, lam, 3)
    test_sacf(img, 1, 1)
    test_sacf(int_img, 1, 1)
    test_sacf_bp(img, 3)
    test_sacf_bootstrap(img, n_boot, 1, 1)
    test_sacf_bp_bootstrap(img, n_boot, 3)
    arl_sacf_ic(ic_spat, lam, 0.03, 1, 1, reps; rl_max=rl_max)
    arl_sacf_oc(sar11, lam, 0.03, 1, 1, reps; rl_max=rl_max)
    arl_sacf_bp_ic(ic_spat, lam, 0.018, 3, reps; rl_max=rl_max)
    arl_sacf_bp_oc(sar11, lam, 0.018, 3, reps; rl_max=rl_max)
    monitor_sacf(imgs, lam, 0.03, 1, 1)
    monitor_sacf(int_imgs, lam, 0.03, 1, 1)
    monitor_sacf_bp(imgs, lam, 0.018, 3)
    cl_sacf(ic_spat, lam, L0, 0.028, 1, 1;
      reps_final=reps, reps_bracket=reps, bracket_step=0.016)
    cl_sacf_bp(ic_spat, lam, L0, 0.0175, 3;
      reps_final=reps, reps_bracket=reps, bracket_step=0.01)

    # --- Kappa charts for qualitative processes ---
    for cc in kappa_charts
      stat_kappa(count_ts, lam, Poisson(5); chart_choice=cc)
      monitor_kappa(count_ts, lam, 0.1, Poisson(5); chart_choice=cc)
      monitor_kappa(int_ts, lam, 0.1, Poisson(5); chart_choice=cc)
      arl_kappa_ic(ic_disc, lam, 0.1, reps; chart_choice=cc, rl_max=rl_max)
      arl_kappa_oc(inar1, Poisson(5), lam, 0.1, reps; chart_choice=cc, rl_max=rl_max)
    end
    monitor_kappa(int_ts, lam, 0.1, freq_dist; chart_choice=KappaN2())
    cl_kappa(ic_disc, lam, L0, 0.106; chart_choice=KappaN1(),
      reps_final=reps, reps_bracket=reps, bracket_step=0.09)

    # --- Printing, as in `string(result)` and as in a notebook ---
    for result in (
      test_op(ts; chart_choice=Shannon()), test_op(ts; chart_choice=Persistence()),
      test_op_bootstrap(ts, n_boot; chart_choice=Persistence()),
      test_op_bp(ts, 3; chart_choice=Persistence()),
      test_op_twosample(ts, ts2; chart_choice=Shannon()), confint_op(ts; chart_choice=Shannon()),
      test_op_twosample_bootstrap(ts, ts2, n_boot; chart_choice=Shannon(), block_size=5),
      test_op_changepoint(ts, ts2),
      test_sop(img, 1, 1; chart_choice=TauTilde()),
      test_sop_bootstrap(img, n_boot, 1, 1),
      test_acf(ts, 1), test_sacf(img, 1, 1), test_gop_bootstrap(int_ts, n_boot),
      monitor_op(ts, lam, 0.9; chart_choice=Persistence()), monitor_sop(imgs, lam, 0.02, 1, 1)
    )
      show(IOBuffer(), MIME("text/plain"), result)
      show(IOContext(IOBuffer(), :limit => true), MIME("text/plain"), result)
    end

  end
end
