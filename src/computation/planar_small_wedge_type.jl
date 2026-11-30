function _small_wedge_spheres(adjacency, vertices)
    length(vertices) > 12 && return nothing
    core = _moore_core(adjacency, vertices)
    length(core) == 1 && return Int[]
    graph = SimpleGraph(adjacency[core, core])
    dimension = maximum(length, maximal_cliques(graph)) - 1
    # All edges enter at 1, so the positive-degree intervals at this cutoff
    # are precisely the homology of the fixed flag complex.
    filtration = Rips(adjacency_matrix(graph); threshold=1)
    diagrams = ripserer(filtration; dim_max=dimension, modulus=2)
    counts = length.(diagrams[2:end])
    last_degree = findlast(!iszero, counts)
    return isnothing(last_degree) ? Int[] : counts[1:last_degree]
end

"""
    planar_small_wedge_type(points; squared_cutoff)

Classify the homotopy type of each component on at most twelve labeled sites
of a closed Euclidean planar Rips complex. Such a component is homotopy
equivalent to a wedge of spheres. Its binary Betti number in each positive
degree gives the number of spheres of that dimension.

Return a vector of records with the sorted original one-based `vertices` and
a vector `sphere_counts`. The entry `sphere_counts[d]` counts copies of the
sphere of dimension `d`. Trailing zero counts are omitted, and an empty
vector means the component is contractible. A component containing more than
twelve input labels has `sphere_counts=nothing`. Other components of the same
cloud are still classified. Coincident sites retain their labels and each
counts toward the twelve-site bound.

The squared cutoff must be finite and nonnegative. Coordinates and cutoff
accept integers, rationals and finite floating-point values. Edges at the
cutoff are included using the exact supplied values. The empty cloud returns
an empty vector.

# Examples

```julia
julia> square = [(0, 0), (1, 0), (1, 1), (0, 1)];

julia> only(planar_small_wedge_type(square; squared_cutoff=1)).sphere_counts
1-element Vector{Int64}:
 1
```
"""
function planar_small_wedge_type(points::AbstractVector; squared_cutoff)
    adjacency = _planar_closed_graph(points, squared_cutoff)
    components =
        isempty(points) ? Vector{Int}[] : connected_components(SimpleGraph(adjacency))
    return map(components) do vertices
        sort!(vertices)
        return (; vertices, sphere_counts=_small_wedge_spheres(adjacency, vertices))
    end
end
