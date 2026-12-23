# Upper tail probability of the generalized chi-squared null distributions.
#
# The vendored package computes the cdf by numerical integration with an absolute error
# of about 1e-6. The complement `1 - cdf` is therefore numerical noise for small p-values
# and can even be negative. The function below computes the upper tail directly, with a
# small relative error. It is kept outside `src/vendor/`, whose files are verbatim copies.

# Upper tail probability `P(X > x)` of a positive linear combination of independent central
# chi-squared variables, `X = sum(w[i] * Y[i])` with `Y[i] ~ Chisq(ν[i])`.
#
# `d` is the vendored `GeneralizedChisq` with positive weights, zero noncentrality and no
# normal component. This covers all null distributions of the package.
#
# The tail is the inverse Laplace transform of `M(s) / s`, where `M` is the moment generating
# function of `X`. The integration path is the parabola `s = c + t^2 + im * t`. It crosses
# the real axis at `c` close to the saddle point, so the integrand does not oscillate
# and `exp(-c * x)` carries the size of the result. This is why the relative error stays small
# however small the probability is.
function _gchisq_ccdf(d::_GChisqDist, x::Real)
  (all(>(0), d.w) && all(iszero, d.λ) && iszero(d.μ) && iszero(d.σ)) || throw(ArgumentError(
    "_gchisq_ccdf requires positive weights, zero noncentrality and no normal component."
  ))
  isnan(x) && return NaN
  x <= 0 && return 1.0
  x == Inf && return 0.0

  # The moment generating function exists left of 1 / (2 max(w)).
  c = 1 / (2 * maximum(d.w))
  c -= min(c / 2, 1 / x)

  # Too small for a Float64. Stopping here also avoids an expensive integral, because the
  # integrand becomes very narrow for large x.
  scale = exp(-c * x)
  iszero(scale) && return 0.0

  function integrand(t)
    s = complex(c + t^2, t)
    mgf = one(s)
    for i in eachindex(d.w)
      mgf *= (1 - 2 * d.w[i] * s)^(-d.ν[i] / 2)
    end
    return real(complex(2t, 1.0) / im * exp(-(s - c) * x) * mgf / s)
  end

  value, _ = quadgk(integrand, 0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, Inf; rtol=1e-10)
  # Only rounding can push the result above 1, namely for x close to 0.
  return min(scale / π * value, 1.0)
end

# Upper tail probability of a null distribution, whichever type it has.
_upper_tail(d::_GChisqDist, x) = _gchisq_ccdf(d, x)
_upper_tail(d::UnivariateDistribution, x) = ccdf(d, x)
