# Seeded simulation results must not depend on the number of threads.
#
# The `arl_*` functions used to split the replications into `4 * Threads.nthreads()` chunks.
# Every chunk has its own random number stream, so the same seed gave different run lengths
# and control limits on different machines.
# The `bootstrap_*` functions use the same chunks.

@testset "seeded results are the same for 1, 4 and 28 threads" begin
  script = joinpath(@__DIR__, "seeded_results.jl")
  project = dirname(Base.active_project())
  outputs = asyncmap((1, 4, 28)) do n_threads
    # The last `--threads` wins if the tests themselves run with this option.
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=$n_threads $script`
    lines = readlines(cmd)
    @test lines[1] == "threads $n_threads"
    lines[2:end]
  end
  @test length(outputs[1]) == 32
  for (one, four, many) in zip(outputs...)
    @test one == four == many
  end
end

@testset "chunks" begin
  # 4 * 28 chunks reproduce the results computed with 28 threads before version 0.3.
  # Changing the constant changes every seeded result.
  @test StatsOrdinalPatterns._N_CHUNKS == 112

  ranges(reps) = begin
    seen = Channel{UnitRange{Int}}(reps)
    StatsOrdinalPatterns._simulate_arl(r -> (put!(seen, r); collect(r)), reps)
    close(seen)
    sort(collect(seen), by=first)
  end
  for reps in (112, 113, 500, 2000, 10_000)
    @test ranges(reps) == collect(Iterators.partition(1:reps, div(reps, 112)))
  end
  # Fewer replications than chunks: one replication per chunk
  for reps in (1, 2, 40, 111)
    @test ranges(reps) == [i:i for i in 1:reps]
  end
  @test StatsOrdinalPatterns._simulate_arl(collect, 500) == (mean(1:500), std(1:500) / sqrt(500))

  dgp = ContinuousDGPIC(Normal(0, 1))
  @test arl_op_ic(dgp, 0.1, 0.25, 5; chart_choice=Persistence(), rl_max=50)[1] > 0
  @test arl_sop_ic(ICSTS(8, 8, Normal(0, 1)), 0.1, 0.03, 1, 1, 5; rl_max=50)[1] > 0
  @test_throws ArgumentError arl_op_ic(dgp, 0.1, 0.25, 0; chart_choice=Persistence())
end
