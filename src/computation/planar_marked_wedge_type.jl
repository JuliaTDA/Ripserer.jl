# Extend an induced matching of nonedges. Only retain larger first endpoints, so
# each set of three opposite pairs reaches visit exactly once, in label order.
function _marked_visit_octahedra(visit, adjacency, sites, pairs=())
    needed = 3 - length(pairs)
    for i in 1:(length(sites) - 2 * needed + 1)
        a = sites[i]
        later = @view sites[(i + 1):end]
        for b in later
            adjacency[a, b] && continue
            extended = (pairs..., (a, b))
            witness = if needed == 1
                visit(extended)
            else
                common = filter(v -> adjacency[a, v] && adjacency[b, v], later)
                _marked_visit_octahedra(visit, adjacency, common, extended)
            end
            isnothing(witness) || return witness
        end
    end
    return nothing
end

function _marked_facets(pairs)
    a, b, c = pairs
    return [TupleTools.sort((i, j, k)) for i in a for j in b for k in c]
end

function _marked_component(adjacency, vertices)
    octahedra = NTuple{3,Tuple{Int,Int}}[]
    capped = Bool[]
    eligible = Vector{NTuple{3,Int}}[]
    owners = Dict{NTuple{3,Int},Vector{Int}}()
    cross_polytope = _marked_visit_octahedra(adjacency, vertices) do pairs
        cappers = filter(vertices) do v
            return all(p -> adjacency[v, p[1]] && adjacency[v, p[2]], pairs)
        end
        for j in eachindex(cappers), i in 1:(j - 1)
            u, v = cappers[i], cappers[j]
            adjacency[u, v] || return TupleTools.sort((pairs..., (u, v)))
        end

        push!(octahedra, pairs)
        push!(capped, !isempty(cappers))
        # A facet can be exposed after all of this sphere's cappers disappear
        # precisely when no other vertex completes it to a tetrahedron.
        others = setdiff(vertices, cappers)
        choices = NTuple{3,Int}[]
        for triangle in _marked_facets(pairs)
            push!(get!(Vector{Int}, owners, triangle), length(octahedra))
            if !any(v -> all(u -> adjacency[v, u], triangle), others)
                push!(choices, triangle)
            end
        end
        push!(eligible, choices)
        return nothing
    end
    if !isnothing(cross_polytope)
        obstruction = (kind=:induced_cross_polytope, opposite_pairs=cross_polytope)
        return (; vertices, decomposition=nothing, obstruction)
    end

    counts = Dict(f => length(ids) for (f, ids) in owners)
    pending = Tuple{Int,NTuple{3,Int}}[]
    for (i, choices) in enumerate(eligible), triangle in choices
        counts[triangle] == 1 && push!(pending, (i, triangle))
    end
    remaining = trues(length(octahedra))
    sphere_type = NamedTuple{
        (:opposite_pairs, :removable_triangle),Tuple{NTuple{3,Tuple{Int,Int}},NTuple{3,Int}}
    }
    marked_spheres = sphere_type[]
    next = 1
    while next <= length(pending)
        i, triangle = pending[next]
        next += 1
        remaining[i] || continue
        remaining[i] = false
        if !capped[i]
            push!(
                marked_spheres, (opposite_pairs=octahedra[i], removable_triangle=triangle)
            )
        end
        # Privacy counts all octahedra containing the face, including those for
        # which it was ineligible. Each owner list is rescanned at most once.
        for f in _marked_facets(octahedra[i])
            counts[f] -= 1
            if counts[f] == 1
                j = only(id for id in owners[f] if remaining[id])
                f in eligible[j] && push!(pending, (j, f))
            end
        end
    end
    if any(remaining)
        obstruction = (kind=:blocked_octahedra, octahedra=octahedra[remaining])
        return (; vertices, decomposition=nothing, obstruction)
    end
    _, circles = _wedge_h01(adjacency, vertices)
    decomposition = (; circles, two_spheres=length(marked_spheres), marked_spheres)
    return (; vertices, decomposition, obstruction=nothing)
end

"""
    planar_marked_wedge_type(points; squared_cutoff)

Certify which components of a planar Rips complex split as a graph wedged with
their actual uncapped octahedral spheres. Use the closed squared Euclidean
distance threshold. Finite integer, rational and floating-point coordinates
are interpreted exactly. Coincident points retain their distinct input labels.

Return one record per connected component with original 1-based `vertices`.
On success, `decomposition.circles` and `decomposition.two_spheres` give the
wedge multiplicities. Each entry of `decomposition.marked_spheres` identifies
one sphere by three `opposite_pairs` and a `removable_triangle`. Deleting these
open triangles in the listed order leaves a complex homotopy equivalent to the
graph. An octahedron is capped when one other site is adjacent to all six of
its vertices. Capped octahedra contribute no marked sphere.

The test excludes an induced complete graph on eight vertices minus four
disjoint pairs. It then orders the induced octahedra by repeatedly taking one
with a triangle belonging to no remaining competitor and whose common
neighbors are all cappers of that octahedron. Capped octahedra participate in
this test. On failure `decomposition === nothing` and `obstruction` gives either
`kind=:induced_cross_polytope` with its four `opposite_pairs`, or
`kind=:blocked_octahedra` with the remaining octahedra, each represented by
three opposite pairs. In that family every eligible triangle is shared.
A rejection leaves the component's homotopy type undecided. Components are
tested separately. An empty input returns an empty vector.

# Examples

```julia
julia> pts = [(10,0), (5,9), (-5,9), (-10,0), (-5,-9), (5,-9)];

julia> c = only(planar_marked_wedge_type(pts; squared_cutoff=324));

julia> only(c.decomposition.marked_spheres).opposite_pairs
((1, 4), (2, 5), (3, 6))
```
"""
function planar_marked_wedge_type(points::AbstractVector; squared_cutoff)
    adjacency = _planar_closed_graph(points, squared_cutoff)
    components =
        isempty(points) ? Vector{Int}[] : connected_components(SimpleGraph(adjacency))
    return [_marked_component(adjacency, sort!(sites)) for sites in components]
end
