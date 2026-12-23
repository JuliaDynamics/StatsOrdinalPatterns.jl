# The alarm rule of all control charts. A chart signals only when the statistic is beyond the
# limit. A statistic equal to the limit is no alarm. The simulated run lengths (`arl_*`),
# the control limits (`cl_*`), `monitor_*`, and the plots all use the functions below.
#
# `tail` is the side of the rejection region: `:lower` (signal when `stat < cl`), `:upper`
# (`stat > cl`), or `:two_sided` (`abs(stat) > cl`).

# Return `true` if the chart signals. A `NaN` statistic gives no signal.
_signals(stat, cl, tail::Symbol) =
  tail === :lower ? stat < cl :
  tail === :upper ? stat > cl : abs(stat) > cl

# Return `true` if a simulated run goes on. This is the opposite of `_signals`, except
# that it is also `false` for a `NaN` statistic, so a simulation cannot run forever.
_in_control(stat, cl, tail::Symbol) =
  tail === :lower ? stat >= cl :
  tail === :upper ? stat <= cl : abs(stat) <= cl
