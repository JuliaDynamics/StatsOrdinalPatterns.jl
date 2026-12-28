

# --- Function to select abort criterium --- #
# see Equations (3) and (6), page 342, Weiss and Testik (2023)
abort_criterium_op(stat, cl, chart_choice) = _signals(stat, cl, _tail_op(chart_choice))

# Number of consecutive observations covered by one ordinal pattern of length `m` and delay `d`
_op_window_length(m::Int, d::Int) = 1 + (m - 1) * d

# Side of the rejection region of an OP chart, as a symbol: `:lower` (signal when the
# statistic falls below the limit), `:upper` (above) or `:two_sided` (absolute value
# above). This is the only place that defines the side. The control charts
# (`abort_criterium_op`, `cl_op`), the tests (`reject`, `_op_boot_crit`, `_op_boot_pval`),
# and the plots all use it. A chart type without a method raises a `MethodError`.
_tail_op(::Union{Shannon,ShannonExtropy,Renyi,Tsallis}) = :lower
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
