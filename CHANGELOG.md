# Unreleased

* Add `planar_rips_h1` for exact planar barcodes from coordinates, with a fast
  path for convex clouds and measured square grids.
* Prune simplices, observations, and their cofaces from a Vineyard with SiRUP.
  Read current representative cycles from the updated factorization.

* Prune paired radius searches in higher dimensions using tight subtree bounds.
* Use paired KD-tree traversal and ordered sparse assembly for large, low-dimensional
  Euclidean Rips radius graphs.
* Copy static floating-point coordinates directly when building point matrices.
* Precompile the 3D cubical backend on Julia 1.9 and later using small
  deterministic inputs, including the large ranked kernels.
* Sort continuous 3D cubical vertex grades in buckets and reuse the sort
  workspace to reduce allocation while preserving exact grades and ties.
* Extend the cubical pivot tree with a fifth level for large 3D volumes that
  previously used heap reduction.
* Store cubical links in six bits per word, so more ranked 3D volumes can
  reuse the working cubemap for the links and square ranks.
* Store ordered square IDs in unused cubemap slots during large ranked
  reductions on one thread. Scan uncleared squares by bitset word.
* Assign pivot slots only to active rows of large ranked cubical volumes.
  Keep interval records compact during reduction and materialize located
  intervals when the working arrays can be released. Use byte masks for
  reduced tails when the compact tree uses four levels.
* Sort the compact ranked pair records by persistence before constructing
  located intervals. Retain H₁ grades with the pair records at zero cutoff
  so interval construction can release the rank cubemap.
* Add backward edge collapse and iterative collapse passes for exact flag
  persistence on moderate graphs. Jump to the next grade that invalidates the
  current dominator without sorting the common neighbors. Reuse component ranks
  and neighborhoods across passes, and sort large Float32 edge lists with
  packed integer keys. Keep the active grade's neighborhoods in a bitset during
  each backward sweep to test initial dominance without reading edge ranks.
  Vectorize that subset test and pack surviving edge endpoints and grades
  for later sweeps, keeping the ordering compact on large components.
  Assemble sparse output directly from packed neighborhoods and use compact
  endpoint arrays when relabeling components.
  Reuse common-neighbor arrival ranks when an edge shifts in a dense
  component. Read starting ranks from packed keys in later sweeps.
  Pack grades and endpoints directly from dense Float32 matrices.
  Allocate sorted edge lists once per disconnected component and skip
  grouping when the input graph is connected.
  Vectorize the intersection for later common neighbors and skip their
  rank checks when the intersection is empty.
* Use linear strides and compact candidate IDs in the 3D cubical H₀ and H₂
  forests for large Float32 and Float64 volumes, preserving the grade tie order.
* Store empty and singleton reduced tails in cubical H₁ pivot entries.
  Select the pivot tree by square count to cover larger 3D volumes.
* Reuse the temporary ranked cubemap for H₁ square ranks on very large
  3D volumes. Single-threaded reductions also store links in the spare
  bits of each working word and share counting-sort positions.
* Rank continuous grades exactly in large 3D cubical volumes. Use integer
  ranks for the forests and H₁, retain original endpoints and cell locations,
  and materialize the original cubemap on demand.
* Order packed-grade cubical H₁ columns by counting sort and assign pivot
  slots only to square rows retained after apparent-pair projection.
* Bucket 3D cubical primal edges and dual faces by grade after resolving
  the local forests. Use wide cell keys for byte volumes that exceed the
  24-bit ID range.
* Construct persistence intervals directly in the original grade type
  for packed 3D byte volumes. Select the packed H₁ pivot tree using the
  active square count after projection.
* Group neighboring rows of packed cubical H₁ tails into byte masks and
  order byte intervals by exact persistence length. Account for dual
  forest clearing when selecting continuous grade ranks.
* Retain encoded vertices in lazy cubical results. Reconstruct the full
  cubemap on access and continue to read previously serialized maps.
* Count 3D primal and dual candidates by continuous grade rank using
  32-bit cell identifiers. Use stable rank buckets for H₁ columns.
* Validate dense Float32 and Float64 Rips distances in cache-sized tiles.
  Read dense edges in column order during collapse and avoid copying the
  input matrix when constructing a collapsed filtration directly.
* Advance sparse cofacet cursors with scalar searches and stop restricted
  enumeration at the largest vertex of the simplex.
* Use packed cofacet enumeration and implicit apparent pairs in the terminal
  dimension of dense-enough sparse Rips and edge-collapsed filtrations over F₂.
* Speed up cubical filtration construction and the 2D/3D union-find backend.
  Clear primal and dual forest pairs before reducing the remaining 3D H₁
  cohomology with compact cofacet masks, implicit apparent pairs, and cached
  reduced columns. Pack small ranges of integer grades and cell IDs into
  32-bit keys for forest sorting and middle-dimensional reduction. On medium
  to large volumes, eliminate apparent pivots whose substitution contains at
  most one row, and reduce the working column with a hierarchical bitset.
* Write 2D and 3D cubemap lines in one pass. Sort precomputed packed H₁ keys
  and reuse the projected two- or three-row supports of apparent pairs.
* Use local lower-star tables for paired 2D cubical sweeps and sort only
  events with multiple earlier components. Pack normalized 8-bit levels
  when their original floating-point grades round-trip exactly.
* Speed up 2D cubical persistence with padded dual indices, primal pruning
  after the reverse sweep, and scalar keys for event and interval sorting.
* Use linear strides and compact parents in the packed 3D dual forest,
  specialize H₁ column assembly by axis, and sort continuous grades with
  integer prefixes. Overlap independent forest and matrix preparations on
  large volumes when multiple Julia threads are available.
* Use linear strides and 32-bit parents in the packed 3D primal forest.
  Store cubical H₁ square ranks in half the slots and share storage for
  edge cofacet masks and square apparent partners.
* Use byte-valued cubemaps internally when computing 3D cubical persistence
  directly from floating-point volumes with a lossless integer encoding.
* Compute low-dimensional Float64 alpha grades with fixed-size circumcenter
  formulas and prune distance scans for the default alpha threshold.
* Retain cocircular tetrahedra produced by 3D Delaunay triangulation and check
  ambiguous alpha sphere comparisons exactly. Retry with scaled lifted
  coordinates when the triangulation omits distinct sites.
* Speed up dense Rips barcodes with a spanning forest for H₀-only requests and
  indexed apparent pairs in the highest dimension of implicit F₂ cohomology.
* Fix repeated vertices in sparse Rips cofacets with a partially stored diagonal.
* Add opt-in automatic radius-graph selection for large, sparse Euclidean clouds.
* Prototype parallel apparent-pair discovery ahead of H₂/H₃ pivot reduction.
* Reuse edge positions during backward collapse scans.
* Preserve vertex birth times and the source threshold in edge collapse. Handle
  graphs without edges and use edge-indexed storage. Respect finite thresholds
  for vertices in dense and sparse Rips filtrations.
* Add direct Euclidean radius-graph construction with `radius_graph=true`.
* Add `alg=:reduced_rips` for exact Euclidean H₀/H₁ barcodes over F₂ using
  streamed edges and lune reduction.
* Add opt-in RedZeD and cubical union-find algorithms.
* Track compatible cycle histories along zigzag intervals with `reps=true`.

# TDARipserer v0.1.0 — 5 November 2026

* Accept DataStructures 0.19 while retaining 0.17/0.18 for older supported stacks.
* Resolve the unregistered persistence forks together in the optional AD CI environment.
* Grant documentation deployment permission and explicitly request the Pages build.

* Add differentiable finite Rips H0/H1 endpoints over F₂, topological losses,
  optional ChainRulesCore/Enzyme extensions, finite-difference tests and executed
  seeded Flux/Lux training examples.
* Add recommended MLJ PH hyperparameter ranges and recursive pipeline tuning.

* Add solver-certified F₂ optimal homologous cycles and filling volumes on
  Rips/Custom through an optional JuMP/HiGHS extension, with deterministic tie handling.
* Add DelayEmbeddings adapters, sliding-window PH and finite-threshold image pipelines.

* Add relaxed weak and lazy witness filtrations, including zero-valued lazy witness edges and landmark provenance.
* Add online sparse F2 zigzag persistence for simplex insertion/deletion streams in arbitrary homology dimensions.
* Add fixed-complex vineyards, incremental boundary-reduction updates, chronological adjacent transpositions and continuous vine identities.

* Establishes an independent experimental JuliaTDA fork of Ripserer.jl with its own package name and UUID.
* Preserves the public function/type names; updates imports, MLJ metadata, tests and documentation to the new package identity.

## Inherited upstream release history

# v0.16.13

Fix performance issues with high-dimensional `Custom` filtrations.

# v0.16.9

Replace LightGraps with Graphs.

# v0.16.4

Add [MLJ.jl](https://github.com/alan-turing-institute/MLJ.jl) support.

# v0.16.3

New function: `midlife`.

# v0.16.0

External changes:

* `progress` keyword argument renamed to `verbose`, `field_type` keyword argument renamed to
  `field`.
* New interface: `ripserer(::Type{AbstractFiltration}, args...; kwargs...)`.
* Added `CircularCoordinates`.

Interface changes:

* All filtration constructors now have to take `verbose` as a keyword argument.
* Replaced vectors of `ChainElement`s with `Chain`s.
* Added `AbstractCell`.
* `Cube` is now an `AbstractCell`, `AbstractSimplex` is reserved for actual simplices.
* Simplices are no longer `Array`s.
* `simplex`, `unsafe_simplex`, and `unsafe_cofacet` no longer take a `sign` argument.

# v0.15.4

* Use `PersistenceDiagrams` v0.8.

# v0.15.3

* Fix type instability in zeroth interval generation.

# v0.15.2

* Update compat with Distances.jl.

# v0.15.1

* Representative cocycles are computed for infinite intervals.

# v0.15.0

* `SparseRips(...)` is deprecated. Use `Rips(...; sparse=true)`.
* `AbstractFiltration`s now need to define `births` instead of `birth`.
* Results are now sorted by persistence instead of birth time.
* Homology is now computed with the `alg=:homology` keyword argument.
* Involuted homology can be computed with the `alg=:involuted` keyword argument.
* The `reps` keyword argument can be set to a collection of integers, finding
  representatives only for specified dimensions.
* Implicit or explicit reduction can be set with the `implicit` keyword argument.
* Improved progress printing.
* New function: `find_apparent_pairs`.
