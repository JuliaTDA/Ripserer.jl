```@raw html
---
layout: home
title: "TDARipserer.jl"
description: "Compute persistent homology for point clouds, images and volumes. Follow components, loops and cavities as a filtration grows."
landing: {"heading": "Track topology across scales", "summary": "Compute persistent homology for point clouds, images and volumes. Follow components, loops and cavities as a filtration grows.", "actions": [{"text": "Start the guide", "link": "/generated/basics.html"}, {"text": "API reference", "link": "/api.html"}], "figure": {"text": "How long does the ring last?", "link": "/generated/m87.html", "alt": "The EHT image of M87* and three thresholded views of its ring."}, "guides": [{"text": "Differentiable persistence", "link": "/differentiable.html", "detail": "Use the optional differentiable persistence interface."}, {"text": "Cubical complexes", "link": "/generated/cubical.html", "detail": "Compute persistence for grid-based image and volume data."}, {"text": "Witness and dynamic persistence", "link": "/dynamic.html", "detail": "Build landmark complexes and follow changing filtrations."}]}
---
```

Compute persistent homology for point clouds, images, and volumes in Julia.
Persistent homology tracks when components, loops, and cavities appear and
disappear as a filtration grows. For an image, the filtration can sweep
through brightness values. For a point cloud, it can grow a distance
threshold.


**[How long does the ring last?](generated/m87.md)** Trace a loop on the image
of M87* to its persistent homology interval. Image by the
[EHT Collaboration](https://www.eso.org/public/images/eso1907a/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Square crop with
derived false-color threshold panels.

## Your first loop

The edges of a unit square appear at distance 1 and close a loop. At
distance √2, the diagonals enter and triangles fill it. In the result,
`diagrams[2]` contains H₁.

```@example square
using TDARipserer
square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
diagrams = ripserer(square)
loop = only(diagrams[2])
(birth=birth(loop), death=death(loop))
```

The Rips filtration uses edge lengths as its scale. Reducing the computation
threshold to 1 keeps the loop alive at the last computed scale, so its
reported death becomes `Inf`. The full calculation above shows that the
loop has a finite death.

## Choose an example

| I want to… | Start here |
|:---|:---|
| Compute persistent homology from coordinates or distances | [Usage Guide](generated/basics.md) |
| Connect a diagram interval to the data | [M87* cycle](generated/m87.md) and [cocycles](generated/cocycles.md) |
| Work with image intensities or signals | [Cubical persistent homology](generated/cubical.md) |
| Work with landmarks or changing complexes | [Witness and dynamic persistence](dynamic.md) |
| Compute gradients or use persistence in a learning pipeline | [Differentiable persistence](differentiable.md) |
| Choose a filtration, backend, or output option | [API](api.md) and [Benchmarks](benchmarks.md) |
| Compare or vectorize diagrams | [TDAPersistenceDiagrams.jl](https://github.com/JuliaTDA/PersistenceDiagrams.jl) |

Plots.jl recipes draw diagrams, barcodes, and representatives.
[TDAplots.jl](https://github.com/JuliaTDA/TDAplots.jl) provides Makie
visualizations for the ecosystem.

## Installation

This fork is not registered. For local development from a sibling package
environment, develop both checkouts together:

```julia
using Pkg
Pkg.develop([
    PackageSpec(path = "../TDAPersistenceDiagrams.jl"),
    PackageSpec(path = "../TDARipserer.jl"),
])
using TDARipserer
```

Julia 1.6 or later is supported. The public functions keep their upstream
names, but types from the forks are distinct from the original packages.

## Extending

TDARipserer is designed to be easily extended with new simplex or filtration types. See the
[Abstract Types and Interfaces](@ref) API section for more information.

If you have written an extension or are having trouble implementing one, please feel free to
open a pull request or an issue in the [JuliaTDA fork](https://github.com/JuliaTDA/Ripserer.jl).

## Contributing

Contributions and experimental ideas are welcome in the
[JuliaTDA fork](https://github.com/JuliaTDA/Ripserer.jl).
Upstream improvements can be ported selectively while preserving this fork's
name, UUID and dependency identities. The original MIT license and credits
are retained.

## Citing

The underlying upstream Ripserer implementation is described in the [JOSS
paper](https://joss.theoj.org/papers/10.21105/joss.02614).

A bibtex entry is provided in
[CITATION.bib](https://github.com/mtsch/Ripserer.jl/blob/master/CITATION.bib).
