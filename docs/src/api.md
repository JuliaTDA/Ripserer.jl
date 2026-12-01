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

## Planar H₁ from coordinates

```@docs
planar_rips_h1
```

```julia
points = [(0, 0), (10, 0), (10, 11), (0, 9)]
planar_rips_h1(points; squared=true)  # [(121//1, 181//1)]
```

The returned pair describes a loop born at distance 11 and dying at √181. Use the
default output for plotting and the squared option for exact endpoint comparisons.
On strictly convex clouds the method checks whether chord lengths are nondecreasing
along both half-circuits from every site. When this holds it recovers the entire
diagram using O(n log n) exact operations and O(n) storage, including recognition.

For the remaining inputs with distinct edge lengths it uses the faces of the
relative-neighborhood graph.
The code sorts all interpoint distances in O(n² log n) comparisons and uses O(n²)
global storage. For a face with h incident sites the local calculation takes O(h³)
geometric comparisons and at most O(h³) binary additions on O(h)-bit vectors.
Quadrilateral faces have a direct diagonal formula. Equal distances use the existing
cohomology reducer on integer distance ranks for simultaneous simplex insertions.
Arbitrary-precision arithmetic costs depend on the input numbers' bit lengths.

For the general implicit-distance backend, select it explicitly:

```julia
planar_rips_h1(points; backend=:subquadratic, squared=true)
```

This mode builds the relative-neighborhood graph using blocks of radial distance
orders and empty-lune queries. On large faces it tests the Rips shadow on grid lines
and searches implicit distance rows for the first filling grade. It handles tied
distances by a small exact perturbation of the integer lattice and maps the resulting
intervals back to the original grades. It also handles walks that traverse a bridge
twice. The global distance matrix is unnecessary.

For n distinct sites the general bound after exact lattice normalization is
O(n^(2−1/384) log^15(2+n)) arithmetic and comparison operations. Rational bit
complexity and Julia wall time depend on coordinate representation. The large
constants in the geometric construction make `backend=:auto` the practical default.

To compute face filling and pair events at the original, simultaneous distance grades:

```julia
planar_rips_h1(points; backend=:real, squared=true)
```

This backend uses the same exact lattice refinement to choose the
relative-neighborhood graph and trace its face boundaries. It uses the unperturbed
coordinates for the face tests, with closed cutoffs and a search over original
distance grades. A bounded-size graph scan uses the lattice coordinates and
compares perturbation coefficients to break ties. It accepts the same integer,
rational, and floating-point inputs, including collinear and cocircular sites.

The original-grade path reuses the block and grid-shadow queries above, within
the same arithmetic-operation bound after lattice normalization. The stronger
O(n^(15/8) log²(2+n)) exact-real bound uses different circle-cutting and
nearest-neighbor algorithms. The practical default selects `:real` for complete
axis-aligned square grids with side lengths of 8 through 16 sites when normalized
coordinates fit the bounded integer lattice. Other inputs follow the existing
convex or general route.

Run `julia --project benchmark/planar_rips_h1.jl` from the repository root to
compare timings and allocated bytes. The script checks exact squared barcodes
against ordinary Rips reduction. The sample in `benchmark/planar_rips_h1.csv`
uses Julia 1.12.5 on a single thread of an Intel Core i9-13980HX. Across six
clouds it matched 312 positive bars, counting each cloud once. Automatic
dispatch reduced the 64-site grid from 1.20 to 0.63 ms and 0.79 to 0.74 MiB.
For the 256-site grid it reduced 35.07 to 2.90 ms and 11.91 to 3.47 MiB. The
explicit `:real` path was slower than the default on the measured contours
and irregular clouds.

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
