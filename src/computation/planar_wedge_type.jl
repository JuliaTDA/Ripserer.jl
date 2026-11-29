# Opposite vertices of a chordless four-cycle have two nonadjacent common neighbors.
function _wedge_square(adjacency, sites)
    for j in eachindex(sites), i in 1:(j - 1)
        u, v = sites[i], sites[j]
        adjacency[u, v] && continue
        common = filter(w -> adjacency[u, w] && adjacency[v, w], sites)
        for b in eachindex(common), a in 1:(b - 1)
            adjacency[common[a], common[b]] || return (u, common[a], v, common[b])
        end
    end
    return nothing
end

# Project triangle boundaries to the non-tree edges, coordinates for the graph cycle space.
function _wedge_h01(adjacency, sites)
    n = length(sites)
    n == 0 && return (0, 0)
    any(u -> all(v -> u == v || adjacency[u, v], sites), sites) && return (1, 0)
    forest = IntDisjointSets(n)
    components, cycles = n, 0
    labels = zeros(Int, n, n)
    for j in 1:n, i in 1:(j - 1)
        adjacency[sites[i], sites[j]] || continue
        if find_root!(forest, i) == find_root!(forest, j)
            cycles += 1
            labels[i, j] = cycles
        else
            union!(forest, i, j)
            components -= 1
        end
    end
    iszero(cycles) && return (components, 0)
    basis = Dict{Int,Tuple{BigInt,Int}}()
    for k in 3:n, j in 2:(k - 1)
        adjacency[sites[j], sites[k]] || continue
        for i in 1:(j - 1)
            adjacency[sites[i], sites[j]] && adjacency[sites[i], sites[k]] || continue
            boundary = big(0)
            for label in (labels[i, j], labels[i, k], labels[j, k])
                label > 0 && (boundary |= big(1) << (label - 1))
            end
            _planar_insert!(basis, boundary, 0)
            length(basis) == cycles && return (components, 0)
        end
    end
    return (components, cycles - length(basis))
end

function _wedge_transversal(transversal, adjacency)
    transversal isa Union{Tuple,AbstractVector,AbstractSet} ||
        throw(ArgumentError("transversal must be a collection of site indices"))
    marked = falses(size(adjacency, 1))
    for site in transversal
        site isa Integer && !(site isa Bool) && 1 <= site <= length(marked) ||
            throw(ArgumentError("invalid site index in transversal"))
        marked[site] && throw(ArgumentError("repeated site $site in transversal"))
        marked[site] = true
    end
    selected = findall(marked)
    for j in eachindex(selected), i in 1:(j - 1)
        u, v = selected[i], selected[j]
        adjacency[u, v] && throw(ArgumentError("transversal sites $u and $v are adjacent"))
    end
    return marked
end

# Euler characteristic changes by 1 − χ(link) for each independent cone vertex.
function _wedge_component(adjacency, vertices, marked, use_transversal)
    _, circles = _wedge_h01(adjacency, vertices)
    spheres = 0
    if use_transversal && any(i -> marked[i], vertices)
        base = filter(i -> !marked[i], vertices)
        b0, b1 = _wedge_h01(adjacency, base)
        euler = b0 - b1
        for v in vertices
            marked[v] || continue
            link = filter(i -> adjacency[v, i], base)
            link_b0, link_b1 = _wedge_h01(adjacency, link)
            euler += 1 - link_b0 + link_b1
        end
        spheres = euler - 1 + circles
    end
    return (vertices=vertices, circles=circles, two_spheres=spheres)
end

"""
    planar_wedge_type(points; squared_cutoff, transversal=(), obstruction=:square)

Certify the homotopy type of each component of a finite planar Rips complex at the
closed squared diameter cutoff. Coordinates and cutoff may be finite integers,
rationals or floating-point values and are interpreted exactly. Input positions
are the 1-based site labels. Coincident sites remain separate labels.

Supply an independent collection of site indices as `transversal`. With the default
`obstruction=:square`, deleting these sites must leave a graph without an induced
four-cycle. Set `obstruction=:octahedron` to use the stronger planar criterion:
deleting the sites must leave a graph without an induced six-vertex octahedron.
The empty transversal tests the whole graph.

On success, each entry of `result.components` gives the original `vertices` and
the numbers `circles` and `two_spheres` in a wedge homotopy equivalent to the
component. Two zero multiplicities mean a contractible component. An empty input
has no components.

When the criterion fails, `components=nothing`. The square test returns the four
site indices in cyclic order in `induced_square`. The octahedron test returns three
pairs of opposite site indices in `induced_octahedron`. All indices refer to the
original input and avoid the transversal. On success the corresponding witness is
`nothing`. An invalid criterion, invalid indices or adjacent transversal sites
raise an `ArgumentError`.

Both tests take polynomial time. They search common neighborhoods in the distance
graph and reduce binary triangle boundaries in the base and links as needed.
"""
function planar_wedge_type(
    points::AbstractVector; squared_cutoff, transversal=(), obstruction=:square
)
    (obstruction === :square || obstruction === :octahedron) ||
        throw(ArgumentError("obstruction must be :square or :octahedron"))
    adjacency = _planar_closed_graph(points, squared_cutoff)
    marked = _wedge_transversal(transversal, adjacency)
    unmarked = findall(!, marked)
    witness = if obstruction === :square
        (induced_square=_wedge_square(adjacency, unmarked),)
    else
        (induced_octahedron=_planar_octahedron(adjacency, unmarked),)
    end
    isnothing(only(witness)) || return (; components=nothing, witness...)

    component_type = NamedTuple{
        (:vertices, :circles, :two_spheres),Tuple{Vector{Int},Int,Int}
    }
    components = component_type[]
    if !isempty(points)
        use_transversal = any(marked)
        for vertices in connected_components(SimpleGraph(adjacency))
            push!(components, _wedge_component(adjacency, vertices, marked, use_transversal))
        end
    end
    return (; components, witness...)
end
