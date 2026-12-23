# Parallel simulation of run lengths, shared by all `arl_*` functions.

# Number of chunks the replications are split into. Every chunk runs in its own task, and
# every task has its own random number stream. The result for a given seed therefore depends
# on the number of chunks, which must not depend on the number of threads.
#
# The value is 4 * 28. Earlier versions used `4 * Threads.nthreads()` chunks, so results that
# were computed with 28 threads stay reproducible. Changing the constant changes every
# seeded control limit and run length.
const _N_CHUNKS = 112

# Split the replications `1:reps` into chunks, call `rl_chunk(range)` for each of them in a
# separate task and return `(ARL, standard error)`. `rl_chunk` returns the run lengths of the
# replications in `range`.
#
# With the same `Random.seed!` before the call, the result does not depend on the number of
# threads.
function _simulate_arl(rl_chunk, reps::Integer)
  reps >= 1 || throw(ArgumentError("the number of replications must be at least 1, got $reps."))

  # With fewer replications than chunks, every replication is a chunk of its own.
  chunks = Iterators.partition(1:reps, max(1, div(reps, _N_CHUNKS)))
  tasks = map(chunks) do range
    Threads.@spawn rl_chunk(range)
  end

  rls = reduce(vcat, fetch.(tasks))
  return (mean(rls), std(rls) / sqrt(reps))
end
