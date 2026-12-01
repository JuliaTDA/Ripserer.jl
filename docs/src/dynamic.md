# Witness complexes and dynamic persistence

## Witness filtrations

Select landmarks from a large point cloud, then use all points as witnesses.
`Witness` implements a relaxed weak witness complex: every face must have a
weak witness. `LazyWitness` uses witnessed edge values and their flag closure,
which permits implicit PH without materializing every higher simplex. These
are different constructions; neither promises the exact original Rips barcode.

Matrix inputs have witnesses in rows and landmarks in columns. Filtration
vertex labels are positions in the landmark list, and `flt.landmarks` maps them
back to original data indices. The exact weak witness constructor has a
combinatorial landmark cost; limit `max_dimension` and use a threshold.

```julia
points = [[cos(t), sin(t)] for t in range(0, 2π; length=513)[1:512]]
landmarks = collect(1:32:512)
diagrams = ripserer(LazyWitness(points, landmarks; threshold=0.8))
```

## Zigzag persistence

Insert and remove simplices using an online `ZigzagPersistence` state. This
maintains actual homological maps under inclusions, rather than matching
separate diagrams. Coefficients are F2; arbitrary requested homology dimensions
are supported. A deletion must remove a maximal simplex, and an insertion must
follow its faces. Invalid events are rejected before advancing the stream.

State index zero is the initial complex. Each event advances the index by one.
An interval `[b,d)` is active at indices `b` through `d-1`. Infinite deaths are
right-censored by the stream end. Initial maximal simplices are expanded to
their face closure at index zero.

```julia
state = ZigzagPersistence(initial=[(1, 2, 3)])
push!(state, :remove => (1, 2, 3))
push!(state, :remove => (1, 2))
zigzag_diagrams(state)[2] # H1 is [1,2)
```

The sparse bases retain cycles, boundaries, and filling chains; operations
only change the affected chain degrees. The right-filtration ordering
determines which generator closes. The independent test oracle constructs
homology from dense boundary matrices and compares the limit-to-colimit rank
of every subinterval. This distinguishes correct interval pairings from merely
correct Betti numbers.

## Vineyards and incremental persistence

`Vineyard` retains the factorization `R = D*V` of a simplicial filtration.
`update_vineyard!` follows affine changes of its filtration values. Each order
crossing conjugates and repairs the existing factorization through an adjacent
transposition. Order-preserving changes require no column additions.

Vine identity follows the unchanged endpoint when birth or death coordinates
cross; it is not obtained by matching newly recomputed diagrams. The knot
sequences in `state.vines` include diagonal crossings. At simultaneous ties,
continuation can be nonunique; the implementation chooses the leftmost
available swap deterministically. Updates validate the final face inequalities
before mutating the state; affine interpolation then also satisfies them.

Supply partial simplex-value updates or a full value vector in the current
`state.simplices` order. A large permutation can involve quadratically many
crossings and may be slower than computing one final diagram.

Use `remove_simplex!` or `remove_simplices!` to remove simplices together with
their cofaces. `remove_observations!` removes vertices by their original labels,
along with all simplices containing those vertices. The remaining order,
including ties, and filtration values stay the same. The removal advances
vineyard time by one by default. Vines keep their IDs when both defining
simplices survive as a pair. Vines whose pairs change end at the removal time
and the new pairs start new vines. Use zigzag to track class continuation
through insertions or deletions.

```julia
state = Vineyard([(1, 2, 3) => 2, (1, 2) => 1, (1, 3) => 1, (2, 3) => 1])
remove_simplex!(state, (1, 2, 3))
loop = only(vineyard_diagrams(state; reps=true)[2])
representative(loop)  # [(1, 2), (1, 3), (2, 3)]
```

The loop becomes an infinite bar after removal of the triangle. Request
`reps=true` to get a snapshot of each current cycle as vertex tuples over
`F₂`. The cycle is present at its birth and, for a finite bar, becomes a
boundary at its death. Use `include_zero=true` to include simplex-wise
pairs whose filtration values coincide.

Run `examples/p3_algorithms.jl` for all three workflows, and `benchmark/p3.jl`
for reproducible timings, allocation measurements and operation counters.
Run `julia --project=. benchmark/sirup.jl` from the package directory to
compare pruning and fresh construction at several removal fractions. The
benchmark uses 180 seeded points in the unit square and a Rips threshold of
0.20, yielding 8,749 simplices. These timings are the best of five warmed
runs on an Intel Core i9-13980HX with Julia 1.12.5. SiRUP starts with the
original factorization, and fresh construction starts with the filtered list
of surviving simplices. Input preparation is outside both timings.

| Requested observation removal | Simplices removed | SiRUP (ms) | Fresh construction (ms) | SiRUP column additions | Fresh column additions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 3.5% | 22.63 | 73.90 | 293 | 42,876 |
| 5% | 11.9% | 23.65 | 75.99 | 2,238 | 37,935 |
| 10% | 25.4% | 27.01 | 50.11 | 6,144 | 31,846 |
| 25% | 54.8% | 23.55 | 28.60 | 6,655 | 16,707 |
| 50% | 84.2% | 24.13 | 9.29 | 3,425 | 4,545 |

References:

- de Silva and Carlsson, [Topological estimation using witness complexes](https://doi.org/10.2312/SPBG/SPBG04/157-166).
- Carlsson and de Silva, [Zigzag Persistence](https://arxiv.org/abs/0812.0197).
- Cohen-Steiner, Edelsbrunner and Morozov, [Vines and vineyards](https://mrzv.org/publications/vineyards/).
- Giunti and Lazovskis, [Pruning vineyards](https://doi.org/10.3934/fods.2026007) and its [software and datasets](https://zenodo.org/records/15481043).

```@docs
Witness
LazyWitness
ZigzagEvent
ZigzagPersistence
zigzag_persistence
zigzag_diagrams
VinePoint
Vineyard
update_vineyard!
remove_simplex!
remove_simplices!
remove_observations!
vineyard_diagrams
```
