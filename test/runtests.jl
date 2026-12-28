using Combinatorics
using StatsOrdinalPatterns
using Test
using Random

# Shared DGPs and helpers for randomised (statistical) assertions.
include("test_helpers.jl")

my_tests = ["test_api_names.jl",
  "test_frequencies.jl",
  "test_p_values.jl",
  "test_formatting.jl",
  "test_seeds.jl",
  "test_parallel_bootstrap.jl",
  "test_cl_search.jl",
  "test_log_base.jl",
  "test_renyi_tsallis.jl",
  "test_complexitymeasures_api.jl",
  "test_op_test_functions.jl",
  "test_pattern_length.jl",
  "test_add_noise.jl",
  "test_op_surrogate.jl",
  "test_op_twosample.jl",
  "test_new_chart_type.jl",
  "test_cl_functions.jl",
  "test_arl_functions.jl",
  "test_op_dependence.jl",
  "test_fill_p_hat.jl",
  "test_sop.jl",
  "test_stat_sop_bp.jl",
  "test_acf_test_functions.jl",
  "test_acf_bootstrap_functions.jl",
  "test_op_bp_functions.jl",
  "test_sop_bp_bootstrap_functions.jl",
  "test_monitor_functions.jl",
  "test_gop_bootstrap.jl",
  "test_makie_ext.jl",
  "test_code_structure.jl"]

println("Running tests:")

anyerrors = false
fatalerrors = false
quiet = false

# Approach taken from: https://github.com/JuliaData/DataFrames.jl/blob/main/test/runtests.jl
for my_test in my_tests
  try
    include(my_test)
    println("\t\033[1m\033[32mPASSED\033[0m: $(my_test)")
  catch e
    global anyerrors = true
    println("$(my_test) failed")
    if fatalerrors
      rethrow(e)
    elseif !quiet
      showerror(stdout, e, backtrace())
      println()
    end
  end
end

if anyerrors
  throw("Tests failed")
end