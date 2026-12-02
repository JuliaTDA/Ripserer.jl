# TDARipserer.jl

Experimental persistent homology for the [JuliaTDA](https://github.com/JuliaTDA)
ecosystem, derived from [Ripserer.jl](https://github.com/mtsch/Ripserer.jl)
by Matija Čufar and contributors. The fork is maintained by G. Vituri and
JuliaTDA contributors and starts its own version series at `0.1.0`.

Package UUID: `d8d97730-eb17-4b7a-9fb6-200f7d8ece7d`.
The GitHub repository currently retains its original `JuliaTDA/Ripserer.jl`
slug; the Julia package and local checkout are named `TDARipserer` and
`TDARipserer.jl`. This fork is not registered.

[![Build Status](https://github.com/JuliaTDA/Ripserer.jl/actions/workflows/Test.yml/badge.svg?branch=master)](https://github.com/JuliaTDA/Ripserer.jl/actions/workflows/Test.yml)

## Find a loop in an image

[![EHT image and three brightness thresholds showing the M87* ring open, closed, and filled](docs/src/assets/m87-thresholds.png)](docs/src/examples/m87.jl)

The dark region enclosed by the bright ring in the M87* image gives one
persistent H₁ interval. Follow the [Julia example](docs/src/examples/m87.jl)
from pixels to a cycle drawn over the image. Image by the
[EHT Collaboration](https://www.eso.org/public/images/eso1907a/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Square crop with
derived false-color threshold panels.

## Quick start

Develop the sibling checkouts together from your Julia project (adjust the
paths to your workspace):

```julia
using Pkg
Pkg.develop([
    PackageSpec(path = "../TDAPersistenceDiagrams.jl"),
    PackageSpec(path = "../TDARipserer.jl"),
])
```

A unit square has one loop born at edge length 1. It fills in when the
√2 diagonals enter the Rips filtration.

```julia
using TDARipserer

points = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
h0, h1 = ripserer(points)
loop = only(h1)
(birth(loop), death(loop))  # (1.0, 1.4142135623730951)
```

- [Usage guide source](docs/src/examples/basics.jl) covers point clouds,
  distance matrices, filtration types, and plotting.
- [API source](docs/src/api.md) covers filtration and backend options.
- [Benchmarks](docs/src/benchmarks.md) link the comparison protocol.
- [TDAPersistenceDiagrams.jl](https://github.com/JuliaTDA/PersistenceDiagrams.jl)
  provides diagram distances, kernels, and feature vectors.
- [TDAplots.jl](https://github.com/JuliaTDA/TDAplots.jl) provides Makie visualizations.

## GPU persistent homology

On Julia 1.9 or newer with a CUDA-capable NVIDIA GPU, add `CUDA` 5 to your
environment and select the optional backend.

```julia
using TDARipserer, CUDA

points = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
rips = ripserer(points; alg=:cuda_cohomology, dim_max=1)
cubical = ripserer(Cubical, [1 0 0; 0 2 0; 0 0 0]; alg=:cuda_cohomology)
```

The GPU finds apparent pairs over F₂ for dense and sparse Vietoris–Rips,
edge-collapsed Rips, and vertex lower-star cubical filtrations in 2D and 3D.
Filtration construction, H₀, and the remaining reduction run on the CPU.
Results use the usual diagrams, including essential intervals, birth and
death cells, and optional representative cocycles. The backend copies
the graph or cubemap to device memory and processes columns in batches.
Sparse graphs stay sparse during transfer. Transfer and compilation costs
can dominate small problems.

To run the optional GPU parity tests from this checkout, use
`julia --project=/path/to/environment test/cuda.jl` with this package and CUDA
in the environment.

## Fork scope and compatibility

This is an independent home for experimental filtrations, algorithms and
JuliaTDA integration. Its starting point is upstream Ripserer `0.16.14`
(commit `9583a3b`). No new homology algorithm is introduced by the rename.
The functions and types such as `ripserer`, `Rips` and `Cubical` keep their names.

TDARipserer depends on **TDAPersistenceDiagrams**, so its output uses that
fork's `PersistenceDiagram` type. Types from the original packages and these
forks are distinct; downstream code must import the corresponding fork.
API compatibility is experimental and breaking changes increment the minor
version before `1.0`. See [CHANGELOG.md](CHANGELOG.md).

## Tracking upstream

The Git history and upstream citations are preserved. Inherited Git tags
describe upstream releases, rather than releases of this independent fork. A local `upstream`
remote points to `https://github.com/mtsch/Ripserer.jl.git`. Fresh clones can
add it with `git remote add upstream https://github.com/mtsch/Ripserer.jl.git`.
Use `git fetch --no-tags upstream` to inspect changes, then selectively merge
or cherry-pick relevant fixes. Preserve the fork's name, UUID, dependency
identity and MLJ metadata, and port changes to the renamed entry point
`src/TDARipserer.jl`. Run tests against TDAPersistenceDiagrams after syncing.

## Attribution and license

The original MIT copyright and license are retained in [LICENSE](LICENSE),
with an additional copyright notice for JuliaTDA contributions. For the
underlying Ripserer algorithms, retain the upstream citations in
[CITATION.bib](CITATION.bib); those publications describe upstream work.


When publishing the first tagged VitePress build, migrate the old GitHub Pages
version symlinks using the [deployment guide](https://luxdl.github.io/DocumenterVitepress.jl/stable/manual/get_started#_5-update-your-deployment).
