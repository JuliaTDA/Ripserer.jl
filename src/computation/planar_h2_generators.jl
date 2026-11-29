# The three opposite edges must be strictly longer than the twelve cross edges.
# At each site its mate is therefore its unique farthest neighbor in the subset.
function _planar_h2_support!(out, sites, ranks, values, partners, pairs)
    birth = 0
    death = typemax(Int)
    for i in 1:6
        farthest = second = 0
        for j in 1:6
            i == j && continue
            rank = ranks[sites[i], sites[j]]
            if rank > farthest
                second = farthest
                farthest = rank
                partners[i] = j
            elseif rank > second
                second = rank
            end
        end
        birth = max(birth, second)
        death = min(death, farthest)
        birth < death || return nothing
    end

    # Every farthest edge has rank >= death at both endpoints, since every
    # nonfarthest edge has rank <= birth. The six choices therefore pair up.
    k = 0
    for i in 1:6
        j = partners[i]
        if i < j
            k += 1
            pairs[k] = (sites[i], sites[j])
        end
    end
    push!(
        out,
        (;
            opposite_pairs=(pairs[1], pairs[2], pairs[3]),
            squared_birth=values[birth],
            squared_death=values[death],
        ),
    )
    return nothing
end

function _planar_h2_generators(ranks, values::AbstractVector{T}) where {T}
    record = NamedTuple{
        (:opposite_pairs, :squared_birth, :squared_death),
        Tuple{NTuple{3,Tuple{Int,Int}},T,T},
    }
    out = record[]
    partners = zeros(Int, 6)
    pairs = Vector{Tuple{Int,Int}}(undef, 3)
    n = size(ranks, 1)
    for a in 1:(n - 5),
        b in (a + 1):(n - 4),
        c in (b + 1):(n - 3),
        d in (c + 1):(n - 2),
        e in (d + 1):(n - 1),
        f in (e + 1):n

        _planar_h2_support!(out, (a, b, c, d, e, f), ranks, values, partners, pairs)
    end
    return out
end

"""
    planar_h2_generators(points)

Enumerate oriented octahedral two-cycles in the closed Euclidean planar Rips
filtration. Supply a vector of points with two finite integer, rational, or
floating-point coordinates each. Floating-point coordinates are interpreted as
their exact stored values. Coincident input labels retain separate positions.

At each squared cutoff the active cycles generate the integral second homology
of the full planar Rips complex. Each record contains three sorted, disjoint `opposite_pairs` of original
one-based positions, and exact rational `squared_birth` and `squared_death`.
On these six sites, the flag complex is the octahedral sphere at precisely the
squared cutoffs `squared_birth <= t < squared_death`. At the right endpoint
an opposite edge appears and fills the sphere on the six sites. Other sites
can fill it earlier, and the classes of different records can be dependent.
The intervals describe individual six-site supports. Ambient persistence
multiplicities require those filling relations.

To read off the integral cycle, take a triangle with one endpoint from each
pair, in pair order. Its coefficient is `(-1)^k`, where `k` is the number of
second endpoints chosen. This gives eight signed, oriented triangles. Sorting
a triangle's vertices multiplies its coefficient by the sign of the sorting
permutation.

The algorithm ranks all pair distances once and checks each six-site subset
in constant time. For `n` input sites the work is `O(n² log n + binomial(n,6))`
exact comparisons or rank operations, with `O(n²)` space plus the output.

# Examples

```julia
julia> pts = [(10,0), (5,9), (-5,9), (-10,0), (-5,-9), (5,-9)];

julia> g = only(planar_h2_generators(pts));

julia> (g.opposite_pairs, g.squared_birth, g.squared_death)
(((1, 4), (2, 5), (3, 6)), 324//1, 400//1)
```
"""
function planar_h2_generators(points::AbstractVector)
    sites = _planar_exact_sites(points)
    ranks, values, _ = _planar_grades(sites)
    return _planar_h2_generators(ranks, values)
end
