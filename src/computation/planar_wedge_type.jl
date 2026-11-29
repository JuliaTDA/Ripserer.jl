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
function _wedge_component(adjacency, vertices, marked, has_square)
    _, circles = _wedge_h01(adjacency, vertices)
    spheres = 0
    if has_square && any(i -> marked[i], vertices)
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
    planar_wedge_type(points; squared_cutoff, transversal=())

Certify the homotopy type of each component of a finite planar Rips complex at the
closed squared diameter cutoff. Coordinates and cutoff may be finite integers,
rationals or floating-point values and are interpreted exactly. Input positions
are the 1-based site labels. Coincident sites remain separate labels.

Supply an independent collection of site indices as `transversal`. The criterion
holds when deleting those sites leaves a graph without a chordless four-cycle.
The default empty transversal tests the entire graph for this condition.

On success, `result.induced_square === nothing` and each entry of `result.components`
gives the original `vertices` and the numbers `circles` and `two_spheres` in a wedge
homotopy equivalent to that component. Two zero multiplicities mean a contractible
component. An empty input has no components.

An inapplicable criterion gives `components=nothing` and `induced_square=(a,b,c,d)`,
a chordless cycle in the remaining graph in cyclic order. This outcome leaves the
complex's homotopy type undetermined. Invalid indices and adjacent transversal
sites raise an `ArgumentError`.

The method builds the distance graph, checks common neighborhoods for chordless
four-cycles, and computes binary triangle-boundary ranks on the required induced
subgraphs. A square-free graph has graph homotopy type. For a certified transversal,
the base graph complex and the links of its vertices have graph homotopy type, and
adding their cones gives the Euler characteristic of the full complex. The wedge
criterion then determines the integral multiplicities. These calculations take
polynomial time in the number of sites and only use simplices through dimension two.
"""
function planar_wedge_type(points::AbstractVector; squared_cutoff, transversal=())
    squared_cutoff isa Union{Integer,Rational,AbstractFloat} &&
    isfinite(squared_cutoff) &&
    squared_cutoff >= 0 ||
        throw(ArgumentError("expected a finite nonnegative squared_cutoff"))
    cutoff = Rational{BigInt}(squared_cutoff)
    coordinates = _planar_exact_sites(points)
    adjacency = falses(length(points), length(points))
    for j in eachindex(coordinates), i in 1:(j - 1)
        if _planar_dist2(coordinates[i], coordinates[j]) <= cutoff
            adjacency[i, j] = adjacency[j, i] = true
        end
    end
    marked = _wedge_transversal(transversal, adjacency)
    sites = collect(eachindex(coordinates))
    square = _wedge_square(adjacency, sites)
    has_square = !isnothing(square)
    if has_square
        if any(i -> marked[i], square)
            square = _wedge_square(adjacency, filter(i -> !marked[i], sites))
            isnothing(square) || return (components=nothing, induced_square=square)
        else
            return (components=nothing, induced_square=square)
        end
    end

    component_type = NamedTuple{
        (:vertices, :circles, :two_spheres),Tuple{Vector{Int},Int,Int}
    }
    components = component_type[]
    isempty(sites) && return (components=components, induced_square=nothing)
    for vertices in connected_components(SimpleGraph(adjacency))
        push!(components, _wedge_component(adjacency, vertices, marked, has_square))
    end
    return (components=components, induced_square=nothing)
end
