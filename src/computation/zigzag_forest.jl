# In a coned graph the triangle columns reduce by exchanging edges in
# a spanning forest. A link-cut tree stores paths without expanding them
# into chain supports. Edge nodes have their original filtration index as
# weight and vertex nodes have weight zero.
struct _ZigzagLinkCut
    left::Vector{Int}
    right::Vector{Int}
    parent::Vector{Int}
    reverse::BitVector
    weight::Vector{Int}
    largest::Vector{Int}
    path::Vector{Int}
end

function _ZigzagLinkCut(dims, n)
    weight = [dims[i] == 1 ? i : 0 for i in 1:n]
    return _ZigzagLinkCut(zeros(Int, n), zeros(Int, n), zeros(Int, n),
                         falses(n), weight, copy(weight), Int[])
end

@inline function _zz_link_aux_root(tree, x)
    p = @inbounds tree.parent[x]
    return iszero(p) || @inbounds(tree.left[p] != x && tree.right[p] != x)
end

@inline function _zz_link_pull!(tree, x)
    @inbounds begin
        l, r = tree.left[x], tree.right[x]
        left = iszero(l) ? 0 : tree.largest[l]
        right = iszero(r) ? 0 : tree.largest[r]
        tree.largest[x] = max(tree.weight[x], left, right)
    end
    return nothing
end

@inline function _zz_link_push!(tree, x)
    @inbounds tree.reverse[x] || return nothing
    @inbounds begin
        l, r = tree.left[x], tree.right[x]
        tree.left[x], tree.right[x] = r, l
        iszero(l) || (tree.reverse[l] = !tree.reverse[l])
        iszero(r) || (tree.reverse[r] = !tree.reverse[r])
        tree.reverse[x] = false
    end
    return nothing
end

@inline function _zz_link_rotate!(tree, x)
    @inbounds begin
        p = tree.parent[x]
        g = tree.parent[p]
        if !_zz_link_aux_root(tree, p)
            if tree.left[g] == p
                tree.left[g] = x
            else
                tree.right[g] = x
            end
        end
        tree.parent[x] = g
        if tree.left[p] == x
            child = tree.right[x]
            tree.right[x] = p
            tree.left[p] = child
        else
            child = tree.left[x]
            tree.left[x] = p
            tree.right[p] = child
        end
        iszero(child) || (tree.parent[child] = p)
        tree.parent[p] = x
    end
    _zz_link_pull!(tree, p)
    _zz_link_pull!(tree, x)
    return nothing
end

function _zz_link_splay!(tree, x)
    path = tree.path
    empty!(path)
    push!(path, x)
    @inbounds while !_zz_link_aux_root(tree, last(path))
        push!(path, tree.parent[last(path)])
    end
    for v in Iterators.reverse(path)
        _zz_link_push!(tree, v)
    end
    @inbounds while !_zz_link_aux_root(tree, x)
        p = tree.parent[x]
        if !_zz_link_aux_root(tree, p)
            g = tree.parent[p]
            same_side = (tree.left[g] == p) == (tree.left[p] == x)
            _zz_link_rotate!(tree, same_side ? p : x)
        end
        _zz_link_rotate!(tree, x)
    end
    return nothing
end

function _zz_link_access!(tree, x)
    v = x
    last = 0
    @inbounds while !iszero(v)
        _zz_link_splay!(tree, v)
        tree.right[v] = last
        _zz_link_pull!(tree, v)
        last = v
        v = tree.parent[v]
    end
    _zz_link_splay!(tree, x)
    return nothing
end

@inline function _zz_link_reroot!(tree, x)
    _zz_link_access!(tree, x)
    @inbounds tree.reverse[x] = !tree.reverse[x]
    return nothing
end

function _zz_link_connect!(tree, edge, u, v)
    _zz_link_reroot!(tree, u)
    _zz_link_reroot!(tree, v)
    @inbounds tree.parent[u] = tree.parent[v] = edge
    return nothing
end

function _zz_link_cut!(tree, edge, vertex)
    _zz_link_reroot!(tree, vertex)
    _zz_link_access!(tree, edge)
    @inbounds begin
        tree.left[edge] = 0
        tree.parent[vertex] = 0
    end
    _zz_link_pull!(tree, edge)
    return nothing
end

@inline function _zz_link_path_max!(tree, u, v)
    _zz_link_reroot!(tree, u)
    _zz_link_access!(tree, v)
    return @inbounds tree.largest[v]
end

@inline function _zz_graph_root!(parents, v)
    @inbounds while parents[v] != v
        parents[v] = parents[parents[v]]
        v = parents[v]
    end
    return v
end

function _zz_graph_cones!(intervals, batch, original, steps, pivots)
    boundary, dimension = batch.boundary, batch.dimension
    spokes = zeros(Int, original)
    @inbounds for column in (original + 1):length(boundary)
        dimension[column] == 1 && (spokes[last(boundary[column])] = column)
    end

    # In the projection onto cone spokes, the smallest spoke is the
    # surviving pivot candidate in each component.
    parents = collect(1:original)
    forest = _ZigzagLinkCut(dimension, original)
    @inbounds for column in (original + 1):length(boundary)
        dimension[column] == 2 || continue
        edge = first(boundary[column])
        u, v = boundary[edge]
        a, b = _zz_graph_root!(parents, u), _zz_graph_root!(parents, v)
        if a != b
            spokes[a] < spokes[b] && ((a, b) = (b, a))
            parents[a] = b
            pivot = spokes[a]
            _zz_link_connect!(forest, edge, u, v)
        else
            # The original edges still free of pivots form the minimum
            # spanning forest by insertion index. A new cycle eliminates
            # its largest edge and replaces it when that edge is on the path.
            largest = _zz_link_path_max!(forest, u, v)
            pivot = max(edge, largest)
            if pivot != edge
                x, y = boundary[pivot]
                _zz_link_cut!(forest, pivot, x)
                _zz_link_cut!(forest, pivot, y)
                _zz_link_connect!(forest, edge, u, v)
            end
        end
        pivots[pivot] = column
        _zz_batch_pair!(intervals, batch, original, pivot, column, steps)
    end
    return nothing
end

function _zz_graph_reduce!(intervals, batch, original, steps, max_dimension)
    boundary, dimension = batch.boundary, batch.dimension
    pivots = zeros(Int, length(boundary))
    max_dimension >= 2 && _zz_graph_cones!(intervals, batch, original, steps, pivots)

    parents = collect(eachindex(boundary))
    @inbounds for column in eachindex(boundary)
        dimension[column] == 1 && iszero(pivots[column]) || continue
        u, v = boundary[column]
        a, b = _zz_graph_root!(parents, u), _zz_graph_root!(parents, v)
        a == b && continue
        root, pivot = minmax(a, b)
        parents[pivot] = root
        _zz_batch_pair!(intervals, batch, original, pivot, column, steps)
    end
    return nothing
end
