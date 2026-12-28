
"""
    stat_kappa(data, lam, null_dist; chart_choice)

Compute the sequence of EWMA-smoothed κ chart statistics for the discrete-valued time
series `data`; see [`chart_stat_kappa`](@ref).

- `data::Vector{<:Real}`: discrete-valued time series.
- `lam::Float64`: smoothing parameter of the EWMA statistic.
- `null_dist`: in-control (null) distribution; its support and probabilities initialize
  the recursion.
- `chart_choice`: one of [`KappaN1`](@ref)`()`, [`KappaN2`](@ref)`()`,
  [`KappaO1`](@ref)`()`, [`KappaO2`](@ref)`()`.

Returns a vector with one chart statistic per time step.
"""
function stat_kappa(data::Vector{<:Real}, lam, null_dist; chart_choice)
  return _stat_kappa(data, lam, null_dist, chart_choice)
end

function _stat_kappa(
  data::Vector{T}, lam, null_dist, chart_choice::KappaN1
) where T<:Real

  # Pre-allocate variables
  # Compute support
  stat_all = zeros(length(data) - 1)
  sup_lb, sup_ub = get_bounds(null_dist)
  sup = collect(sup_lb:sup_ub)
  Bₜ = zeros(Int, length(sup))
  Bₜ₋₁ = similar(Bₜ)

  # Initialize at t = 0
  qₜ = pdf.(null_dist, sup)
  Qₜ = sum(qₜ .^ 2)

  for r in 2:length(data)

    # Set match counts
    @. Bₜ = (sup == data[r])
    @. Bₜ₋₁ = (sup == data[r-1])
    dot_Bₜ_Bₜ₋₁ = dot(Bₜ, Bₜ₋₁)

    # Compute EWMA statistic
    @. qₜ = lam * Bₜ + (1 - lam) * qₜ
    Qₜ = lam * dot_Bₜ_Bₜ₋₁ + (1 - lam) * Qₜ
    stat_all[r-1] = chart_stat_kappa(qₜ, Qₜ, chart_choice)

    # reset match counts
    fill!(Bₜ, 0)
    fill!(Bₜ₋₁, 0)

  end
  return stat_all

end

function _stat_kappa(
  data::Vector{T}, lam, null_dist, chart_choice::KappaN2
) where T<:Real

  # Pre-allocate variables
  # Compute support
  stat_all = zeros(length(data) - 1)
  sup_lb, sup_ub = get_bounds(null_dist)
  sup = collect(sup_lb:sup_ub)
  Bₜ = zeros(Int, length(sup))
  Bₜ₋₁ = similar(Bₜ)

  # Initialize at t = 0
  p₀ = pdf.(null_dist, sup)
  Qₜ = sum(p₀ .^ 2)

  for r in 2:length(data)

    # Set match counts
    @. Bₜ = (sup == data[r])
    @. Bₜ₋₁ = (sup == data[r-1])
    dot_Bₜ_Bₜ₋₁ = dot(Bₜ, Bₜ₋₁)

    # Compute EWMA statistic
    Qₜ = lam * dot_Bₜ_Bₜ₋₁ + (1 - lam) * Qₜ
    stat_all[r-1] = chart_stat_kappa(p₀, Qₜ, chart_choice)

    # reset match counts
    fill!(Bₜ, 0)
    fill!(Bₜ₋₁, 0)

  end
  return stat_all

end


function _stat_kappa(
  data::Vector{T}, lam, null_dist, chart_choice::KappaO1
) where T<:Real

  # Pre-allocate variables
  # Compute support
  stat_all = zeros(length(data) - 1)
  sup_lb, sup_ub = get_bounds(null_dist)
  sup = collect(sup_lb:sup_ub)
  Bₜ = zeros(Int, length(sup))
  Bₜ₋₁ = similar(Bₜ)

  # Initialize at t = 0
  qₜ = cdf.(null_dist, sup)
  Qₜ = sum(qₜ .^ 2)

  for r in 2:length(data)

    # Set match counts
    @. Bₜ = (sup >= data[r])
    @. Bₜ₋₁ = (sup >= data[r-1])
    dot_Bₜ_Bₜ₋₁ = dot(Bₜ, Bₜ₋₁)

    # Compute EWMA statistic
    @. qₜ = lam * Bₜ + (1 - lam) * qₜ
    Qₜ = lam * dot_Bₜ_Bₜ₋₁ + (1 - lam) * Qₜ
    stat_all[r-1] = chart_stat_kappa(qₜ, Qₜ, chart_choice)

    # reset match counts
    fill!(Bₜ, 0)
    fill!(Bₜ₋₁, 0)

  end
  return stat_all

end

function _stat_kappa(
  data::Vector{T}, lam, null_dist, chart_choice::KappaO2
) where T<:Real

  # Pre-allocate variables
  # Compute support
  stat_all = zeros(length(data) - 1)
  sup_lb, sup_ub = get_bounds(null_dist)
  sup = collect(sup_lb:sup_ub)
  Bₜ = zeros(Int, length(sup))
  Bₜ₋₁ = similar(Bₜ)

  # Initialize at t = 0
  f₀ = cdf.(null_dist, sup)
  Qₜ = sum(f₀ .^ 2)

  for r in 2:length(data)

    # Set match counts
    @. Bₜ = (sup >= data[r])
    @. Bₜ₋₁ = (sup >= data[r-1])
    dot_Bₜ_Bₜ₋₁ = dot(Bₜ, Bₜ₋₁)

    # Compute EWMA statistic
    Qₜ = lam * dot_Bₜ_Bₜ₋₁ + (1 - lam) * Qₜ
    stat_all[r-1] = chart_stat_kappa(f₀, Qₜ, chart_choice)

    # reset match counts
    fill!(Bₜ, 0)
    fill!(Bₜ₋₁, 0)

  end
  return stat_all

end
