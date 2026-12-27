# Parallel simulation of run lengths, shared by all `arl_*` functions, and parallel resampling,
# shared by all `bootstrap_*` functions.

# Number of chunks the replications are split into. Every chunk runs in its own task, and
# every task has its own random number stream. The result for a given seed therefore depends
# on the number of chunks, which must not depend on the number of threads.
#
# The value is 4 * 28. Earlier versions used `4 * Threads.nthreads()` chunks, so results that
# were computed with 28 threads stay reproducible. Changing the constant changes every
# seeded control limit, run length, and bootstrap result.
const _N_CHUNKS = 112

# Split `1:reps` into chunks. With fewer replications than chunks, every replication is a chunk
# of its own.
_chunks(reps::Integer) = Iterators.partition(1:reps, max(1, div(reps, _N_CHUNKS)))

# Split the replications `1:reps` into chunks, call `rl_chunk(range)` for each of them in a
# separate task and return `(ARL, standard error)`. `rl_chunk` returns the run lengths of the
# replications in `range`.
#
# With the same `Random.seed!` before the call, the result does not depend on the number of
# threads.
function _simulate_arl(rl_chunk, reps::Integer)
  reps >= 1 || throw(ArgumentError("the number of replications must be at least 1, got $reps."))

  tasks = map(_chunks(reps)) do range
    Threads.@spawn rl_chunk(range)
  end

  rls = reduce(vcat, fetch.(tasks))
  return (mean(rls), std(rls) / sqrt(reps))
end

# Split the bootstrap replications `1:n_boot` into the same chunks, call `boot_chunk(range)` for
# each of them in a separate task and return the vector of the `n_boot` statistics.
# `boot_chunk` returns the statistics of the replications in `range`. It has to create its own
# buffers and its own resampled data, because several chunks run at the same time. For
# `n_boot = 0`, the vector is empty.
#
# With the same `Random.seed!` before the call, the result does not depend on the number of
# threads.
function _simulate_boot(boot_chunk, n_boot::Integer)
  results = zeros(Float64, n_boot)
  tasks = map(_chunks(n_boot)) do range
    Threads.@spawn results[range] = boot_chunk(range)
  end

  for task in tasks
    try
      wait(task)
    catch e
      # Throw the error of the chunk itself, e.g. an `ArgumentError` for a wrong argument
      throw(e isa TaskFailedException ? e.task.result : e)
    end
  end
  return results
end
