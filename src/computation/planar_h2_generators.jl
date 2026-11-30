# Return the nonisolated vertices of the two sides of the lens complement.
# A shortest opposite pair bounds two open disks; each half of their overlap
# is a clique, so nonedges in the overlap have a bipartite graph.
function _h2_lens_sides!(left, right, queue, side, component, lens, ranks, death)
    empty!(left)
    empty!(right)
    for v in lens
        side[v] = 0
    end
    for root in lens
        iszero(side[root]) || continue
        empty!(queue)
        push!(queue, root)
        side[root] = 1
        i = 1
        while i <= length(queue)
            v = queue[i]
            i += 1
            for w in lens
                if iszero(side[w]) && ranks[v, w] >= death
                    side[w] = -side[v]
                    push!(queue, w)
                end
            end
        end
        length(queue) == 1 && continue
        for v in queue
            component[v] = root
            push!(side[v] > 0 ? left : right, v)
        end
    end
    # Scan pairs on the smaller side.
    return length(left) <= length(right) ? (left, right) : (right, left)
end

# Stable counting passes keep the original lexicographic six-site output order
# in linear time in the number of labels and returned supports.
function _h2_sort_supports(records, n)
    length(records) <= 1 && return records
    sites = map(records) do g
        p, q, r = g.opposite_pairs
        return TupleTools.sort((p..., q..., r...))
    end
    order = collect(eachindex(records))
    next = similar(order)
    positions = zeros(Int, n)
    for digit in 6:-1:1
        fill!(positions, 0)
        for s in sites
            positions[s[digit]] += 1
        end
        cumsum!(positions, positions)
        for i in Iterators.reverse(order)
            label = sites[i][digit]
            next[positions[label]] = i
            positions[label] -= 1
        end
        order, next = next, order
    end
    return records[order]
end

# Stable bucket sorting ranks binary rows in forward or reverse lexicographic order.
function _h2_lex_rows(rows, column_order, ranks, death)
    order = copy(rows)
    buffer = similar(order)
    for z in column_order
        zero_position = 1
        one_position = 1 + count(v -> ranks[v, z] < death, order)
        for v in order
            if ranks[v, z] < death
                buffer[zero_position] = v
                zero_position += 1
            else
                buffer[one_position] = v
                one_position += 1
            end
        end
        order, buffer = buffer, order
    end
    return order
end

function _h2_emit_support!(out, anchor, i, j, p, q, ranks, values, death, anchor_cross)
    birth = max(
        ranks[i, j], ranks[p, q], ranks[i, q], ranks[j, p],
        anchor_cross[i], anchor_cross[j], anchor_cross[p], anchor_cross[q],
    )
    pairs = TupleTools.sort((anchor, minmax(i, p), minmax(j, q)))
    push!(out, (;
        opposite_pairs=pairs, squared_birth=values[birth], squared_death=values[death]
    ))
end

# Order columns by component and projection on the anchor. On each opposite
# half-lens, two disk boundaries change order at most once. Incomparable
# rows are therefore exactly the inversions between first and last mismatch.
# At each column, two lists in forward order allow prefix reporting and deletion.
function _h2_inverted_pairs!(
    out, upper, lower, ranks, values, death, anchor, anchor_cross, component, workspace
)
    previous, following, forward_rank, first_private, stored, links = workspace
    a, b = anchor
    sort!(lower; by=z -> (component[z], values[ranks[a, z]] - values[ranks[b, z]]))
    forward = _h2_lex_rows(upper, Iterators.reverse(lower), ranks, death)
    backward = _h2_lex_rows(upper, lower, ranks, death)
    for (position, i) in enumerate(forward)
        forward_rank[i] = position
    end
    fill!(first_private, 0)
    empty!(stored)
    empty!(links)
    heads, tails = zeros(Int, 2), zeros(Int, 2)
    for z in lower
        fill!(heads, 0)
        fill!(tails, 0)
        for v in forward
            group = 1 + (ranks[v, z] >= death)
            previous[v] = tails[group]
            following[v] = 0
            if tails[group] == 0
                heads[group] = v
            else
                following[tails[group]] = v
            end
            tails[group] = v
        end
        for j in backward
            group = 1 + (ranks[j, z] >= death)
            i = heads[3 - group]
            while i != 0 && forward_rank[i] < forward_rank[j]
                if group == 2
                    if ranks[j, z] > death || anchor < minmax(j, z)
                        push!(stored, z)
                        push!(links, first_private[i, j])
                        first_private[i, j] = length(stored)
                    end
                elseif ranks[i, z] > death || anchor < minmax(i, z)
                    # All j-private columns precede this i-private column.
                    slot = first_private[i, j]
                    while slot != 0
                        _h2_emit_support!(
                            out, anchor, i, j, z, stored[slot], ranks, values, death, anchor_cross
                        )
                        slot = links[slot]
                    end
                end
                i = following[i]
            end
            if previous[j] == 0
                heads[group] = following[j]
            else
                following[previous[j]] = following[j]
            end
            if following[j] != 0
                previous[following[j]] = previous[j]
            end
        end
    end
    return nothing
end

function _planar_h2_generators(ranks, values::AbstractVector{T}, direct_limit::Int=16) where {T}
    record = NamedTuple{
        (:opposite_pairs, :squared_birth, :squared_death),
        Tuple{NTuple{3,Tuple{Int,Int}},T,T},
    }
    out = record[]
    n = size(ranks, 1)
    n < 6 && return out
    lens, left, right, queue = Int[], Int[], Int[], Int[]
    # Only vertices joined to exactly one of x and y can complete their square.
    x_only, y_only = Int[], Int[]
    side = zeros(Int8, n)
    component = zeros(Int, n)
    workspace = nothing
    anchor_cross = zeros(Int, n)
    for b in 2:n, a in 1:(b - 1)
        anchor = (a, b)
        death = ranks[a, b]
        empty!(lens)
        for v in 1:n
            k = max(ranks[v, a], ranks[v, b])
            if k < death
                push!(lens, v)
                anchor_cross[v] = k
            end
        end
        length(lens) < 4 && continue
        upper, lower = _h2_lens_sides!(left, right, queue, side, component, lens, ranks, death)
        length(upper) < 2 && continue
        # A fixed-size first side has a cheaper direct scan.
        if length(upper) > direct_limit
            if isnothing(workspace)
                workspace = (zeros(Int, n), zeros(Int, n), zeros(Int, n),
                             zeros(Int, n, n), Int[], Int[])
            end
            _h2_inverted_pairs!(
                out, upper, lower, ranks, values, death, anchor, anchor_cross,
                component, workspace,
            )
            continue
        end
        for j in 2:length(upper), i in 1:(j - 1)
            x, y = upper[i], upper[j]
            empty!(x_only)
            empty!(y_only)
            for z in lower
                xz, yz = ranks[x, z], ranks[y, z]
                if xz >= death && yz < death
                    # Tied shortest opposite pairs belong to the first label pair.
                    (xz > death || anchor < minmax(x, z)) && push!(x_only, z)
                elseif yz >= death && xz < death
                    (yz > death || anchor < minmax(y, z)) && push!(y_only, z)
                end
            end
            for p in x_only, q in y_only
                _h2_emit_support!(out, anchor, x, y, p, q, ranks, values, death, anchor_cross)
            end
        end
    end
    return _h2_sort_supports(out, n)
end

"""
    planar_h2_generators(points; selection=:all)

Enumerate oriented octahedral two-cycles in the closed Euclidean planar Rips
filtration. Supply a vector of points with two finite integer, rational, or
floating-point coordinates each. Floating-point coordinates are interpreted as
their exact stored values. Coincident input labels retain separate positions.

At each squared cutoff the active cycles generate the integral second homology
of the full planar Rips complex. Each record contains three sorted, disjoint
`opposite_pairs` of original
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

With `selection=:births` the result has at most one cycle per unordered pair of sites
and still generates integral second persistence at every grade. The choice uses a
realizable refinement of equal distances. Its O(n⁵) search preserves the original
squared endpoints and drops zero-length supports when reassembling a tie.

The default `selection=:all` groups supports by their shortest opposite pair and searches the common
open lens of that pair. For `n` sites and `K` returned supports it uses `O(n⁴ + K)`
arithmetic and rank operations and `O(n² + K)` storage, including the output.

# Examples

```julia
julia> pts = [(10,0), (5,9), (-5,9), (-10,0), (-5,-9), (5,-9)];

julia> g = only(planar_h2_generators(pts));

julia> (g.opposite_pairs, g.squared_birth, g.squared_death)
(((1, 4), (2, 5), (3, 6)), 324//1, 400//1)
```
"""
function planar_h2_generators(points::AbstractVector; selection::Symbol=:all)
    selection in (:all, :births) || throw(ArgumentError("selection must be :all or :births"))
    sites = _planar_exact_sites(points)
    ranks, values, ties = _planar_grades(sites)
    return selection === :all ? _planar_h2_generators(ranks, values) :
           _h2_selected_generators(sites, ranks, values, ties)
end
