<a ><img src='docs/op_logo.svg' align="left" height="80" /></a>

#  StatsOrdinalPatterns.jl 

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliadynamics.github.io/StatsOrdinalPatterns.jl/)
[![CI](https://github.com/JuliaDynamics/StatsOrdinalPatterns.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaDynamics/StatsOrdinalPatterns.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/JuliaDynamics/StatsOrdinalPatterns.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaDynamics/StatsOrdinalPatterns.jl)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

StatsOrdinalPatterns.jl provides (sequential) tests and control charts for time series and spatial data based on ordinal patterns, building on the seminal work of Bandt and Pompe (2002). It covers:

- **Ordinal patterns (OP)** — tests, control charts, and confidence intervals for univariate time series, and the comparison of two series (dependence, changepoints, and equality of entropies and other statistics).
- **Generalized ordinal patterns (GOP)** — extends OP to account for ties, for discrete-valued (count) series.
- **Spatial ordinal patterns (SOP)** — the 2D analogue of OP, for image-like / spatial lattice data.
- **Autocorrelation (ACF), spatial autocorrelation (SACF), and kappa statistics** — complementary tools for time series, spatial data, and qualitative processes.

For most tests, three variants are available: an asymptotic test, a bootstrap test, and (for OP) a surrogate-data test — see the [documentation](https://juliadynamics.github.io/StatsOrdinalPatterns.jl/) for details and worked examples.

With Makie loaded, control chart results and bootstrap null distributions can be plotted with `plot(res)`; the plotting code is a package extension, so Makie is not a dependency.

## Installation

Install the latest release from the General registry:

```julia
using Pkg
Pkg.add("StatsOrdinalPatterns")
```

The development version can be installed directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaDynamics/StatsOrdinalPatterns.jl")
```

## Contributing

The page [Code structure](https://juliadynamics.github.io/StatsOrdinalPatterns.jl/page_files/code_structure.html) explains how the source code is organized and how to add a chart type or a data process.

## Citation

If you use this package, please cite this repository. The BibTeX entry is in [`CITATION.bib`](CITATION.bib).

## Authors

Philipp Adämmer, Philipp Wittenberg, Christian Weiß

