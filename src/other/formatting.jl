# Number formatting shared by the `show` methods and the Makie extension.

# A p-value for printing. Values of at least 1e-4 are rounded to four digits, smaller ones
# are printed in scientific notation, so a small p-value never appears as 0.0.
#
# `n_resamples` is the number of bootstrap or surrogate statistics the p-value was computed
# from. A resampled p-value of 0 only means that none of them was as extreme as the
# observed statistic, so it is printed as less than `1 / n_resamples`.
function _fmt_pval(p::Real, n_resamples::Union{Int,Nothing}=nothing)
  if iszero(p)
    # An asymptotic p-value is 0 only if it is too small for a Float64.
    return isnothing(n_resamples) ? "< 1.0e-300" :
           "< " * string(round(1 / n_resamples, sigdigits=3))
  end
  return string(p < 1e-4 ? round(p, sigdigits=3) : round(p, digits=4))
end

# A control limit or chart statistic for printing. Significant digits are used because
# the limits of the Box-Pierce charts are often below 0.001.
_fmt_sig(x::Real) = string(round(x, sigdigits=4))
