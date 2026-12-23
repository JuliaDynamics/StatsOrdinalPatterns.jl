# Prints the seeded result of every simulation function, one per line. `test_seeds.jl` runs
# this file with different numbers of threads and compares the output.

using Random
using StatsOrdinalPatterns

let
  reps, rl_max = 300, 60
  cont = ContinuousDGPIC(Normal(0, 1))
  ar1 = AR1(0.5, Normal(0, 1))
  disc = DiscreteDGPIC(Poisson(2.5), false)
  inar1 = INAR1(0.5, Poisson(2), false)
  icsts = ICSTS(8, 8, Normal(0, 1))
  sar11 = SAR11((0.4, 0.3, 0.2), 8, 8, Normal(0, 1), nothing, 5)
  images = randn(Xoshiro(1), 8, 8, 20)
  p_mat = compute_p_array(images, 1, 1)
  p_array = compute_p_array_bp(images, 2; chart_choice=TauTilde(), refinement=OrdinaryType())

  results = [
    "arl_op_ic" => () -> arl_op_ic(cont, 0.1, 0.25, reps; chart_choice=Persistence(), rl_max),
    "arl_op_oc" => () -> arl_op_oc(ar1, 0.1, 0.25, reps; chart_choice=Persistence(), rl_max),
    "arl_gop_ic" => () -> arl_gop_ic(disc, 0.1, 0.06, reps; chart_choice=D_Chart(), rl_max),
    "arl_gop_oc" => () -> arl_gop_oc(inar1, Poisson(4), 0.1, 0.06, reps; chart_choice=D_Chart(), rl_max),
    "arl_acf_ic" => () -> arl_acf_ic(0.1, 0.3, cont, reps, 1; rl_max),
    "arl_acf_oc" => () -> arl_acf_oc(0.1, 0.3, ar1, Normal(0, 1), reps, 1; rl_max),
    "arl_kappa_ic" => () -> arl_kappa_ic(disc, 0.1, 0.2, reps; chart_choice=KappaN1(), rl_max),
    "arl_kappa_oc" => () -> arl_kappa_oc(inar1, Poisson(4), 0.1, 0.2, reps; chart_choice=KappaN1(), rl_max),
    "arl_sop_ic" => () -> arl_sop_ic(icsts, 0.1, 0.03, 1, 1, reps; rl_max),
    "arl_sop_oc" => () -> arl_sop_oc(sar11, 0.1, 0.03, 1, 1, reps; rl_max),
    "arl_sop_bp_ic" => () -> arl_sop_bp_ic(icsts, 0.1, 0.005, 2, reps; rl_max),
    "arl_sop_bp_oc" => () -> arl_sop_bp_oc(sar11, 0.1, 0.005, 2, reps; rl_max),
    "arl_sop_bootstrap" => () -> arl_sop_bootstrap(p_mat, 0.1, 0.03, reps; rl_max),
    "arl_sop_bp_bootstrap" => () -> arl_sop_bp_bootstrap(p_array, 0.1, 0.005, 2, reps; rl_max),
    "arl_sacf_ic" => () -> arl_sacf_ic(icsts, 0.1, 0.05, 1, 1, reps; rl_max),
    "arl_sacf_oc" => () -> arl_sacf_oc(sar11, 0.1, 0.05, 1, 1, reps; rl_max),
    "arl_sacf_bp_ic" => () -> arl_sacf_bp_ic(icsts, 0.1, 0.03, 2, reps; rl_max),
    "arl_sacf_bp_oc" => () -> arl_sacf_bp_oc(sar11, 0.1, 0.03, 2, reps; rl_max),
    "cl_op" => () -> cl_op(cont, 0.1, 20.0, 0.12; chart_choice=Persistence(),
      reps_bracket=reps, reps_final=reps, bracket_step=0.03, seed=1),
  ]

  println("threads ", Threads.nthreads())
  for (name, f) in results
    Random.seed!(42)
    println(name, " ", f())
  end
end
