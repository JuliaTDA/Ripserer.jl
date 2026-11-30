# Tags record the birth rank of a generator; tag zero denotes a tetrahedron boundary.
# On a pivot collision both columns belong to the span at all tags >= the later tag.
# Keep the earlier column, adding it only to the later one, to preserve every prefix.
function _h2_insert!(basis, column, tag)
    scratch = empty(column)
    while !isempty(column)
        pivot = last(column)
        entry = get(basis, pivot, nothing)
        if isnothing(entry)
            basis[pivot] = (tag, column)
            return nothing
        end
        other_tag, other = entry
        if tag < other_tag
            basis[pivot] = (tag, column)
            tag = other_tag
            column, other = other, column
        end
        _xor_edges!(scratch, column, other)
        column, scratch = scratch, column
    end
    return tag
end

function _h2_octahedron_cycle(pairs)
    triangles = [
        TupleTools.sort((a, b, c)) for a in pairs[1] for b in pairs[2] for c in pairs[3]
    ]
    return sort!(triangles)
end

# Insert each tetrahedron when the last of its six edges enters. Edges of the same
# length have a fixed local order, and all their boundaries precede births at that grade.
function _h2_add_edge!(basis, result, neighbors, adjacency, common, u, v, grade)
    first_site, second_site = if length(neighbors[u]) <= length(neighbors[v])
        (u, v)
    else
        (v, u)
    end
    empty!(common)
    for w in neighbors[first_site]
        adjacency[second_site, w] && push!(common, w)
    end
    deaths = 0
    for j in eachindex(common), i in 1:(j - 1)
        w, x = common[i], common[j]
        adjacency[w, x] || continue
        a, b, c, d = TupleTools.sort((u, v, w, x))
        boundary = [(a, b, c), (a, b, d), (a, c, d), (b, c, d)]
        retired = _h2_insert!(basis, boundary, 0)
        if !isnothing(retired) && !iszero(retired)
            push!(result, (retired, grade))
            deaths += 1
        end
    end
    push!(neighbors[u], v)
    push!(neighbors[v], u)
    adjacency[u, v] = adjacency[v, u] = true
    return deaths
end

function _planar_h2_pairs(ranks, values, generators)
    result = Tuple{Int,Int}[]
    isempty(generators) && return result
    # At the earliest grade with a universal vertex the entire complex is a cone,
    # and stays a cone. Later candidates never represent an ambient class.
    cone_grade = minimum(maximum(column) for column in eachcol(ranks))
    filter!(g -> g.squared_birth < values[cone_grade], generators)
    isempty(generators) && return result
    sort!(generators; by=g -> g.squared_birth, alg=Base.Sort.MergeSort)
    n = size(ranks, 1)
    last_local_death = searchsortedfirst(values, maximum(g -> g.squared_death, generators))
    last_grade = min(cone_grade, last_local_death)
    edges = sort!([
        (ranks[u, v], u, v) for v in 2:n for u in 1:(v - 1) if ranks[u, v] < last_grade
    ])
    basis = Dict{NTuple{3,Int},Tuple{Int,Vector{NTuple{3,Int}}}}()
    neighbors = [Int[] for _ in 1:n]
    adjacency = falses(n, n)
    common = Int[]
    edge_index = generator_index = 1
    live = 0
    for grade in 1:(last_grade - 1)
        while edge_index <= length(edges) && edges[edge_index][1] == grade
            _, u, v = edges[edge_index]
            live -= _h2_add_edge!(basis, result, neighbors, adjacency, common, u, v, grade)
            edge_index += 1
        end
        while generator_index <= length(generators) &&
              generators[generator_index].squared_birth == values[grade]
            cycle = _h2_octahedron_cycle(generators[generator_index].opposite_pairs)
            isnothing(_h2_insert!(basis, cycle, grade)) && (live += 1)
            generator_index += 1
        end
        iszero(live) && generator_index > length(generators) && break
    end
    # All candidates have now filled on their six sites or the full cloud is a cone.
    # Every remaining positive pivot therefore has its death at this grade.
    if live > 0
        for (tag, _) in Base.values(basis)
            !iszero(tag) && push!(result, (tag, last_grade))
        end
    end
    return sort!(result)
end

"""
    planar_rips_h2(points; squared=false, backend=:edge_links)

Compute all positive-length Euclidean diameter-Rips H₂ persistence intervals over F₂
from a finite vector of planar points. Return a degree-two `PersistenceDiagram` with
Float64 distances, or set `squared=true` to return a sorted vector of pairs of exact
squared rational endpoints. Coordinates may be finite integers, rationals or floats
and retain their exact supplied values. Repeated locations are coalesced.

The default `backend=:edge_links` processes the edges in increasing distance order.
In each edge link it reduces two cliques and keeps one cross edge from each
connected component of their bipartite incidence graph. Cancellation within each
grade leaves at most one degree-two row per edge and O(n³) tetrahedron relations
overall. Binary matrix reduction and the search for these relations incur additional
cost. Equal distances use a realizable infinitesimal order and the output endpoints
are reported at the original grades.

Use `backend=:octahedral` to compute the same barcode from six-site cycle generators
and ambient tetrahedron boundaries. Both methods return immediately on a collinear cloud.
"""
function planar_rips_h2(input::AbstractVector; squared::Bool=false, backend::Symbol=:edge_links)
    backend in (:edge_links, :octahedral) || throw(ArgumentError("unknown planar H₂ backend: $backend"))
    points, scale = _planar_lattice(input)
    result = Tuple{Rational{BigInt},Rational{BigInt}}[]
    # Within a collinear component the leftmost site folds onto its next neighbor.
    if length(points) >= 6 &&
        any(p -> !iszero(_planar_turn(first(points), last(points), p)), points)
        ranks, values, ties = _planar_grades(points)
        pairs = if backend === :edge_links
            _h2_compressed_pairs(points, ranks, ties)
        else
            _planar_h2_pairs(ranks, values, _planar_h2_generators(ranks, values))
        end
        denominator2 = scale^2
        for (birth, death) in pairs
            push!(
                result,
                (big(values[birth]) // denominator2, big(values[death]) // denominator2),
            )
        end
    end
    return squared ? result : _planar_distance_diagram(result, 2)
end
