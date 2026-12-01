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
diagonals lie above the threshold. The backend uses Float64 pointwise distances,
a KD-tree, and the relative neighborhood graph to bound the number of remaining
pairs. The default threshold is the usual Rips radius computed with those
pointwise distances. Finding the relative neighborhood graph at that default
scale can still require a quadratic pair scan. The backend returns birth and
death simplices and supports `dim_max=0` or `1`, modulus 2, and `reps=false`.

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

## Planar edge events

```@docs
planar_edge_link
```

## Planar two-cycle supports

```@docs
planar_h2_generators
```

Pass `selection=:births` for a generating family of at most one sphere per pair
of site labels. The default returns all six-site octahedral spheres.

## Wedge decisions for components with one loop

```@docs
planar_one_loop_type
```

```julia
using AbstractAlgebra, TDARipserer
square = [(0, 0), (1, 0), (1, 1), (0, 1)]
only(planar_one_loop_type(square; squared_cutoff=1)).decomposition
# (circles=1, two_spheres=0, three_spheres=0)
```

## Planar H₂ persistence

```@docs
planar_rips_h2
planar_h2_integral
planar_h2_integral_barcode
```

```julia
hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
planar_rips_h2(hexagon; squared=true)                  # [(324//1, 400//1)]
planar_rips_h2(vcat(hexagon, [(8, 3)]); squared=true)  # [(324//1, 333//1)]
```

The default `backend=:edge_links` uses a filtered chain complex with at most one
degree-two row per pair of sites and O(n³) degree-three relations. The optional
`backend=:octahedral` uses explicit generators. The seventh site fills the sphere
before an opposite edge appears in the original hexagon. The returned intervals include fillings and dependencies from all input sites.

## Moore decompositions at a fixed planar cutoff

```@docs
planar_moore_type
```

```julia
points = [(0, 0), (1, 0), (1, 1), (0, 1)]
loop = only(planar_moore_type(points; squared_cutoff=1))
loop.first_betti  # 1, outside the simply connected class
filled = only(planar_moore_type(points; squared_cutoff=2))
filled.decomposition  # (two_spheres=0, three_spheres=0, moore_orders=BigInt[])
```

## Wedge types at a fixed planar cutoff

```@docs
planar_wedge_type
planar_small_wedge_type
planar_marked_wedge_type
planar_concentric_wedge_type
planar_concentric_homology
```

```julia
square = [(0, 0), (1, 0), (1, 1), (0, 1)]
planar_wedge_type(square; squared_cutoff=1).induced_square  # (1, 2, 3, 4)
c = only(planar_wedge_type(square; squared_cutoff=1, transversal=[1]).components)
(c.circles, c.two_spheres)  # (1, 0)

hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
c = only(planar_wedge_type(hexagon; squared_cutoff=324,
                           obstruction=:octahedron, transversal=[1]).components)
(c.circles, c.two_spheres)  # (0, 1)

c = only(planar_marked_wedge_type(hexagon; squared_cutoff=324))
only(c.decomposition.marked_spheres).opposite_pairs  # ((1, 4), (2, 5), (3, 6))
```

For a cloud on concentric circles, use the exact center and either cutoff
convention. The radial-gap certificate also lets you compute higher integral
homology using only the innermost layer.

```julia
inner = [(5, 0), (3, 4), (-3, 4), (-5, 0), (-3, -4), (3, -4)]
points = vcat(inner, [(9, 0), (0, 9), (15, 0)])
planar_concentric_wedge_type(points; squared_cutoff=99).criterion  # :radial_gap
planar_concentric_homology(points; squared_cutoff=99, degree=2)    # ℤ
```

## Paths between cliques on horizontal rows

```@docs
planar_row_path
```

```julia
rows = [[0, 2], [0, 2]]
path = planar_row_path(rows, [0, 1], [1, 1], [2, 2]; squared_cutoff=5)
path.moves  # [(1, 1), (2, 1)]
cut = planar_row_path(rows, [0, 1], [1, 1], [2, 2]; squared_cutoff=4)
cut.obstruction  # (kind=:row_pair, rows=(1, 2), left=(1, 1))
```

At squared cutoff 4, either first move would put the sites at squared distance 5.
At cutoff 5, both moves fit.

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
