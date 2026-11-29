# An opposite pair in an induced octahedron has an induced square in its common link.
function _planar_octahedron(adjacency, sites)
    for j in eachindex(sites), i in 1:(j - 1)
        u, v = sites[i], sites[j]
        adjacency[u, v] && continue
        common = filter(w -> adjacency[u, w] && adjacency[v, w], sites)
        length(common) < 4 && continue
        square = _wedge_square(adjacency, common)
        if !isnothing(square)
            a, b, c, d = square
            return ((u, v), (a, c), (b, d))
        end
    end
    return nothing
end

# A vertex whose closed neighborhood is contained in its neighbor's can be folded
# onto that neighbor. The identity and the fold send every simplex into a single clique.
function _moore_core(adjacency, vertices)
    sites = copy(vertices)
    while length(sites) > 1
        cone = findfirst(u -> all(w -> u == w || adjacency[u, w], sites), sites)
        !isnothing(cone) && return [sites[cone]]
        dominated = findfirst(sites) do u
            return any(
                v ->
                    adjacency[u, v] &&
                    all(w -> w == v || !adjacency[u, w] || adjacency[v, w], sites),
                sites,
            )
        end
        isnothing(dominated) && break
        deleteat!(sites, dominated)
    end
    return sites
end

# Extend sorted cliques by a larger common neighbor, building only the next degree.
function _moore_extend(adjacency, cliques::Vector{NTuple{N,Int}}) where {N}
    extended = NTuple{N + 1,Int}[]
    for clique in cliques, v in (last(clique) + 1):size(adjacency, 1)
        all(u -> adjacency[u, v], clique) && push!(extended, (clique..., v))
    end
    return extended
end

function _moore_decomposition(triangles, tetrahedra, four_simplices, rank_two)
    rank_three, orders = _integral_boundary(triangles, tetrahedra; smith=true)
    rank_four, _ = _integral_boundary(tetrahedra, four_simplices)
    return (
        two_spheres=length(triangles) - rank_two - rank_three,
        three_spheres=length(tetrahedra) - rank_three - rank_four,
        moore_orders=orders,
    )
end

function _planar_moore_component(adjacency, vertices)
    octahedron = _planar_octahedron(adjacency, vertices)
    # A planar Rips component has free fundamental group, hence its binary and
    # rational first Betti numbers coincide and vanish precisely in the simply connected case.
    _, first_betti = _wedge_h01(adjacency, vertices)
    decomposition = if !isnothing(octahedron) || first_betti > 0
        nothing
    else
        core = _moore_core(adjacency, vertices)
        if length(core) == 1
            (two_spheres=0, three_spheres=0, moore_orders=BigInt[])
        else
            graph = adjacency[core, core]
            edges = _moore_extend(graph, [(i,) for i in eachindex(core)])
            triangles = _moore_extend(graph, edges)
            tetrahedra = _moore_extend(graph, triangles)
            four_simplices = _moore_extend(graph, tetrahedra)
            # The core remains connected with zero first Betti number, so its triangle
            # boundary has rank equal to the dimension of the graph cycle space.
            rank_two = length(edges) - length(core) + 1
            _moore_decomposition(triangles, tetrahedra, four_simplices, rank_two)
        end
    end
    return (; vertices, first_betti, induced_octahedron=octahedron, decomposition)
end

"""
    planar_moore_type(points; squared_cutoff)

Classify each component of a finite planar Rips complex with zero first Betti number
and no induced octahedral graph, at a single closed squared diameter cutoff.
Coordinates and cutoff may be finite integers, rationals, or floating-point values.
Comparisons use the exact supplied values. Coincident sites retain their input indices.
The empty input returns an empty vector.

Each component record includes `vertices` (original 1-based indices), `first_betti`,
`induced_octahedron`, and `decomposition`. An octahedron is given by its three opposite
pairs: sites within a pair are nonadjacent, and all edges between pairs are present.
A positive first Betti number or an induced octahedron gives `decomposition=nothing`.
The record retains both diagnostics when both apply.

For a classified component, `decomposition.two_spheres` and `decomposition.three_spheres`
count sphere summands. Each entry `d` in `decomposition.moore_orders` contributes a
Moore space formed by attaching a 3-cell to a 2-sphere by a map of degree `d`.
The component is homotopy equivalent to the wedge of these spaces. An empty wedge
is a point.

The hypotheses are checked on the original component. For eligible components the
algorithm folds dominated vertices, enumerates cliques up to five sites in the remaining
graph, and uses signed integer boundaries. The third boundary gives the torsion orders
by Smith reduction, and the fourth is needed for the free third Betti number. The
integer matrices can grow large on dense components that survive folding.
"""
function planar_moore_type(points::AbstractVector; squared_cutoff)
    adjacency = _planar_closed_graph(points, squared_cutoff)
    components =
        isempty(points) ? Vector{Int}[] : connected_components(SimpleGraph(adjacency))
    return [_planar_moore_component(adjacency, vertices) for vertices in components]
end

"""
    planar_one_loop_type(points; squared_cutoff)

Decide whether a planar Rips component with one independent loop and a certified
three-dimensional homotopy model is homotopy equivalent to a wedge of spheres.
Load both `TDARipserer` and `AbstractAlgebra` on Julia 1.10 or later. The input
and closed squared distance convention agree with `planar_moore_type`.

Each component record gives its original `vertices`, `first_betti` and
`induced_octahedron` (three opposite pairs of original sites, when present).
A `dimension_certificate` of `:octahedron_free` applies directly to the input.
With an induced octahedron, `:folded_dimension` means that after dominated
vertices were removed the remaining graph has no five-vertex clique.

For a component with first Betti number one and either dimension certificate,
`is_wedge` is a Boolean. When true, `decomposition` counts circles, two-spheres
and three-spheres. When false, `obstruction.characteristic` and
`obstruction.coefficients` describe a common factor of maximal twisted boundary
minors over the rationals (characteristic zero) or a finite prime field. Coefficients
are in increasing degree order. An empty coefficient vector means all these minors
vanish in that characteristic. With either hypothesis missing, `is_wedge`,
`obstruction` and `decomposition` are `nothing`.

The method constructs a primitive integral cocycle, reduces the third simplicial
boundary of the cyclic cover over the integral Laurent ring, and tests its maximal-rank
minor ideal. The number of minors and trial division of integer denominators can be
expensive even on finite inputs.
"""
function planar_one_loop_type end
