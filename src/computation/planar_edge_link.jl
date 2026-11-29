# Ordered cross-neighborhoods are encoded by positive BigInt masks. The least bit
# is the leftmost upper site in the coordinate system of the distinguished edge.
_edge_link_first_bit(s) = s & -s
_edge_link_subset(a, b) = (a & b) == a

function _edge_link_facets(traces)
    distinct = unique(filter(!iszero, traces))
    return sort!([
        s for s in distinct if all(t -> t == s || !_edge_link_subset(s, t), distinct)
    ])
end

function _edge_link_component_pairs(facets)
    groups = BigInt[]
    for facet in facets
        intersecting = filter(group -> !iszero(group & facet), groups)
        filter!(group -> iszero(group & facet), groups)
        push!(groups, foldl(|, intersecting; init=facet))
    end
    isempty(groups) && return BigInt[]
    representatives = sort!(_edge_link_first_bit.(groups))
    return [first(representatives) | v for v in Iterators.drop(representatives, 1)]
end

function _edge_link_leftmost(facets)
    # Strong separation orders the private parts of any two incomparable facets.
    precedes(s, t) = s == t || (s & ~t) < _edge_link_first_bit(t & ~s)
    return first(s for s in facets if all(t -> precedes(s, t), facets))
end

function _edge_link_positive_basis(facets)
    length(facets) <= 1 && return BigInt[]
    # A common vertex cones the incidence complex, including after a recursive split.
    !iszero(foldl(&, facets)) && return BigInt[]
    first_facet = _edge_link_leftmost(facets)
    remaining = filter(!=(first_facet), facets)
    last_bit = big(1) << (ndigits(first_facet; base=2) - 1)
    interior_gaps = ((2 * last_bit - 1) & ~first_facet) & foldl(|, remaining)
    if !iszero(interior_gaps)
        # Each site in a gap is dominated by the last site of the first facet.
        return _edge_link_positive_basis(
            _edge_link_facets([f & ~interior_gaps for f in facets])
        )
    end
    generators = _edge_link_positive_basis(remaining)
    overlap = _edge_link_facets([f & first_facet for f in remaining])
    isempty(overlap) && return generators
    # Maximal traces on the first facet all have witnesses containing one common
    # exterior vertex. Gluing this facet splits off a suspension of the overlap.
    witnesses = [first(f for f in remaining if (f & first_facet) == s) for s in overlap]
    apex = _edge_link_first_bit(_edge_link_leftmost(witnesses) & ~first_facet)
    suspended = vcat(
        _edge_link_component_pairs(overlap), _edge_link_positive_basis(overlap)
    )
    append!(generators, (s | apex for s in suspended))
    return generators
end

"""
    planar_edge_link(points, a, b)

Describe the planar diameter-Rips inclusion from distances strictly below the
length of edge `(a,b)` to distances at most that length. The edge must be the
unique unordered pair with its length. Other grades can have ties.

Pass distinct planar sites with finite integer, rational or floating-point
coordinates. Each coordinate is interpreted exactly as supplied. The endpoints
are one-based positions in the input vector. The result has three fields:

* `squared_distance` is the exact squared edge length.
* `homotopy_equivalence` reports whether this inclusion is a homotopy equivalence.
* `generators` describes a basis of the free integral relative homology. Each
  entry has `relative_degree` and `opposite_pairs`. The latter give the cycles
  in the earlier complex as a join of two-point sets, one for each pair. The
  first pair is the entering edge. For relative degree one this is its endpoints.

A generator identifies the boundary of a relative class. Determining which
absolute persistence classes are born or die requires the earlier complex.
The calculation enumerates pairs to check uniqueness and recurses on the
cross-neighborhoods inside the edge lens, without listing flag simplices.

# Examples

```julia
julia> c = planar_edge_link([(0,0), (4,0), (2,1)], 1, 2);

julia> (c.squared_distance, c.homotopy_equivalence, length(c.generators))
(16//1, true, 0)
```
"""
function planar_edge_link(input::AbstractVector, a::Integer, b::Integer)
    n = length(input)
    (1 <= a <= n && 1 <= b <= n && a != b) ||
        throw(ArgumentError("expected two distinct site indices"))
    points = NTuple{2,Rational{BigInt}}[]
    for site in input
        length(site) == 2 || throw(ArgumentError("expected two coordinates per site"))
        all(x -> x isa Union{Integer,Rational,AbstractFloat} && isfinite(x), site) || throw(
            ArgumentError("expected finite integer, rational, or floating coordinates")
        )
        push!(points, (Rational{BigInt}(site[1]), Rational{BigInt}(site[2])))
    end
    allunique(points) || throw(ArgumentError("planar_edge_link requires distinct sites"))
    edge = minmax(Int(a), Int(b))
    first_site, last_site = points[edge[1]], points[edge[2]]
    grade = _planar_dist2(first_site, last_site)
    for j in eachindex(points), i in 1:(j - 1)
        if (i, j) != edge && _planar_dist2(points[i], points[j]) == grade
            throw(ArgumentError("the specified edge length is attained by another pair"))
        end
    end
    entry = NamedTuple{
        (:relative_degree, :opposite_pairs),Tuple{Int,Vector{Tuple{Int,Int}}}
    }
    generators = entry[]
    result() =
        (; squared_distance=grade, homotopy_equivalence=isempty(generators), generators)
    common = [
        i for i in eachindex(points) if i != a &&
            i != b &&
            _planar_dist2(points[i], first_site) < grade &&
            _planar_dist2(points[i], last_site) < grade
    ]
    if isempty(common)
        push!(generators, (; relative_degree=1, opposite_pairs=[edge]))
        return result()
    end
    side(i) = _planar_turn(first_site, last_site, points[i])
    any(i -> iszero(side(i)), common) && return result()
    upper = filter(i -> side(i) > 0, common)
    lower = filter(i -> side(i) < 0, common)
    (isempty(upper) || isempty(lower)) && return result()
    axis = last_site .- first_site
    projection(i) =
        axis[1] * (points[i][1] - first_site[1]) + axis[2] * (points[i][2] - first_site[2])
    sort!(upper; by=i -> (projection(i), i))
    traces = map(lower) do v
        mask = big(0)
        for (j, u) in enumerate(upper)
            _planar_dist2(points[u], points[v]) < grade && (mask |= big(1) << (j - 1))
        end
        return mask
    end
    facets = _edge_link_facets(traces)
    if isempty(facets)
        push!(
            generators,
            (; relative_degree=2, opposite_pairs=[edge, (first(upper), first(lower))]),
        )
    else
        for support in
            vcat(_edge_link_component_pairs(facets), _edge_link_positive_basis(facets))
            pairs = [edge]
            remaining = support
            while !iszero(remaining)
                bit = _edge_link_first_bit(remaining)
                upper_site = upper[ndigits(bit; base=2)]
                witness = findfirst(s -> (s & support) == (support ⊻ bit), traces)
                push!(pairs, (upper_site, lower[witness]))
                remaining ⊻= bit
            end
            push!(generators, (; relative_degree=length(pairs), opposite_pairs=pairs))
        end
    end
    return result()
end
