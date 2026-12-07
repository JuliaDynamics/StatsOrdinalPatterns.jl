

# --- Function to select abort criterium --- #
# see Equation (6), page 342, Weiss and Testik (2023)
function abort_criterium_op(stat, cl, ::Union{Shannon,ShannonExtropy})
  # Permutation Entropy-H chart: Equation (3), page 342, Weiss and Testik (2023)
  return stat < cl

end

function abort_criterium_op(stat, cl, ::DistanceToWhiteNoise)
  # Permutation Entropy-H chart: Equation (3), page 342, Weiss and Testik (2023)
  return stat > cl

end

function abort_criterium_op(stat, cl, ::Union{UpDownBalance,Persistence,RotationalAsymmetry,UpDownScaling})
  # Permutation Entropy-H chart: Equation (3), page 342, Weiss and Testik (2023)
  return abs(stat) > cl

end

# Side of the rejection region of an OP chart, as a symbol: `:lower` (signal when the
# statistic falls below the limit), `:upper` (above) or `:two_sided` (absolute value
# above). This is the same rule as `abort_criterium_op` and `reject`, in a form the
# plotting code can read off without evaluating it.
_tail_op(::Union{Shannon,ShannonExtropy}) = :lower
_tail_op(::DistanceToWhiteNoise) = :upper
_tail_op(::Union{UpDownBalance,Persistence,RotationalAsymmetry,UpDownScaling}) = :two_sided

"""
    add_noise!(vec, dist)

Add standard-uniform noise to each element of `vec` in-place if `dist` is a
`DiscreteDistribution`, in order to break ties before computing ordinal patterns. If
`dist` is a `ContinuousDistribution`, `vec` is returned unchanged.
"""
function add_noise!(vec, ::DiscreteDistribution)
  for i in axes(vec, 1)
    vec[i] += rand()
  end
end

# Method for continous distribution -> do nothing
function add_noise!(vec, ::ContinuousDistribution)
  return vec
end

# Lehmer codes of the ordinal patterns of `data` with pattern length `m` and delay `d`,
# one code in `1:factorial(m)` per pattern, in the order of the series.
function _op_codes(data::AbstractVector{<:Real}, m::Int, d::Int)
  n_patterns = length(data) - (m - 1) * d
  n_patterns >= 1 || throw(ArgumentError(
    "the series has $(length(data)) observations, too few for patterns of length " *
    "$m with delay $d."
  ))
  codes = Vector{Int}(undef, n_patterns)
  win = zeros(Int, m)
  idx_used = zeros(Int, m)
  for i in 1:n_patterns
    sortperm!(win, view(data, i:d:(i+(m-1)*d)))
    fill!(idx_used, 0)
    codes[i] = perm_to_lehm_idx!(win, idx_used)
  end
  return codes
end
