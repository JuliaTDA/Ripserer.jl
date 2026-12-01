# API

## TDARipserer

```@docs
ripserer
```

For exact Euclidean barcodes through degree one, pass coordinates directly to
`ripserer`:

```julia
points = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
h0, h1 = ripserer(points; alg=:reduced_rips)
h0, h1 = ripserer(points; alg=:reduced_rips, threshold=1.0)
```

The second call returns the square's loop with an infinite endpoint because the
diagonals lie above the threshold. For H₁ in two or three dimensions, the backend
uses a KD-tree and the relative neighborhood graph to bound the number of remaining
pairs. H₀ alone supports points with 1 to 16 coordinates:

```julia
points4 = [(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 1.0)]
h0, = ripserer(points4; alg=:reduced_rips, dim_max=0)
```

The H₀ path computes a minimum spanning forest with pointwise Float64 distances.
Large clouds in two to five dimensions can use a dual-tree Borůvka search with
bounding-box pruning, including when a finite threshold is given. Prim's
algorithm handles the other dense inputs. From 16,384 points in six to sixteen
dimensions, Prim can scan in blocks and use coordinate projections as distance
bounds. A bounded KD-tree search can establish the automatic radius before the
scan. In two or three dimensions, the remaining cases with finite thresholds
use the KD-tree radius search.
The default threshold is the usual Rips radius computed with the same pointwise
distances. The backend returns birth and death simplices and supports modulus 2
and `reps=false`.

For a tight explicit threshold, `ripserer(points; threshold=1.0, radius_graph=true)`
uses the standard cohomology backend with a sparse Euclidean radius graph built
directly from the coordinates. This also supports higher degrees and
representatives. See [the benchmark script](https://github.com/JuliaTDA/Ripserer.jl/blob/master/benchmark/reduced_rips.jl)
for a comparison with the existing Rips paths.

## Filtrations

```@docs
Rips
```

```@docs
Cubical
```

```@docs
Custom
```

```@docs
Alpha
```

```@docs
EdgeCollapsedRips
```

## Persistence Diagrams

Persistence diagrams live in a separate package,
[TDAPersistenceDiagrams.jl](https://github.com/JuliaTDA/PersistenceDiagrams.jl).
See its [documentation source](https://github.com/JuliaTDA/PersistenceDiagrams.jl/blob/master/docs/src/index.md)
for examples and conventions specific to the fork.

If you are looking for
Wasserstein or bottleneck distances, persistence images, betti curves, landscapes, and
similar, you will need to run `using TDAPersistenceDiagrams`.

For convenience, the following basic functionality is reexported by TDARipserer:

```@docs
TDAPersistenceDiagrams.PersistenceDiagram
```

```@docs
TDAPersistenceDiagrams.PersistenceInterval
```

```@docs
birth(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
death(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
persistence(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
midlife
```

```@docs
representative(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
birth_simplex(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
death_simplex(::TDAPersistenceDiagrams.PersistenceInterval)
```

```@docs
barcode
```

## Simplices and Representatives

```@docs
TDARipserer.Simplex
```

```@docs
TDARipserer.Cube
```

```@docs
TDARipserer.dim(::TDARipserer.AbstractCell)
```

```@docs
TDARipserer.birth(::TDARipserer.AbstractCell)
```

```@docs
TDARipserer.index(::TDARipserer.AbstractCell)
```

```@docs
TDARipserer.vertices(::TDARipserer.AbstractCell)
```

```@docs
TDARipserer.Chain
```

```@docs
Mod
```

## MLJ.jl Interface

```@docs
TDARipserer.RipsPersistentHomology
```

```@docs
TDARipserer.AlphaPersistentHomology
```

```@docs
TDARipserer.CubicalPersistentHomology
```

## Experimental Features

```@docs
TDARipserer.reconstruct_cycle
```

```@docs
TDARipserer.Partition
```

```@docs
TDARipserer.CircularCoordinates
```

## Abstract Types and Interfaces

```@docs
TDARipserer.AbstractFiltration
```

```@docs
TDARipserer.nv(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.births(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.vertices(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.edges(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.simplex_type
```

```@docs
TDARipserer.simplex
```

```@docs
TDARipserer.unsafe_simplex
```

```@docs
TDARipserer.unsafe_cofacet
```

```@docs
TDARipserer.threshold(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.columns_to_reduce
```

```@docs
TDARipserer.emergent_pairs
```

```@docs
TDARipserer.postprocess_diagram
```

```@docs
TDARipserer.distance_matrix
```

```@docs
TDARipserer.AbstractRipsFiltration
```

```@docs
TDARipserer.adjacency_matrix(::TDARipserer.AbstractFiltration)
```

```@docs
TDARipserer.AbstractCustomFiltration
```

```@docs
TDARipserer.simplex_dicts
```

```@docs
TDARipserer.AbstractCell
```

```@docs
TDARipserer.AbstractSimplex
```

```@docs
Base.sign(::TDARipserer.AbstractCell)
```

```@docs
Base.:-(::TDARipserer.AbstractCell)
```

```@docs
TDARipserer.coboundary
```

```@docs
TDARipserer.boundary
```
