# Bounding boxes for the reordered KD-tree. Leaves address contiguous points.
struct _RipsSpatialBoxes{D,T}
    points::Vector{SVector{D,T}}
    labels::Vector{Int}
    lower::Vector{SVector{D,T}}
    upper::Vector{SVector{D,T}}
    diameter::Vector{T}
    ranges::Vector{UnitRange{Int}}
    internal::Int
end

function _RipsSpatialBoxes(points::Vector{SVector{D,Float64}}) where {D}
    return _RipsSpatialBoxes(KDTree(points; leafsize=8))
end

function _RipsSpatialBoxes(tree::KDTree{SVector{D,T}}) where {D,T}
    internal = tree.tree_data.n_internal_nodes
    nodes = 2internal + 1
    lower = Vector{SVector{D,T}}(undef, nodes)
    upper = similar(lower)
    diameter = Vector{T}(undef, nodes)
    ranges = Vector{UnitRange{Int}}(undef, nodes)
    @inbounds for node in (internal + 1):nodes
        positions = get_leaf_range(tree.tree_data, node)
        ranges[node] = positions
        lo = hi = tree.data[first(positions)]
        for i in positions
            p = tree.data[i]
            lo, hi = min.(lo, p), max.(hi, p)
        end
        lower[node], upper[node] = lo, hi
        diameter[node] = maximum(hi - lo)
    end
    @inbounds for node in internal:-1:1
        lower[node] = min.(lower[2node], lower[2node + 1])
        upper[node] = max.(upper[2node], upper[2node + 1])
        diameter[node] = maximum(upper[node] - lower[node])
    end
    return _RipsSpatialBoxes(tree.data, tree.indices, lower, upper, diameter, ranges, internal)
end

@inline function _rips_box_gap(boxes::_RipsSpatialBoxes{D,T}, a, b) where {D,T}
    @inbounds delta = max.(max.(boxes.lower[a] - boxes.upper[b],
                                boxes.lower[b] - boxes.upper[a]), zero(T))
    return sum(abs2, delta)
end

@inline function _rips_point_gap(boxes::_RipsSpatialBoxes{D,T}, point, node) where {D,T}
    @inbounds delta = max.(max.(boxes.lower[node] - point, point - boxes.upper[node]), zero(T))
    return sum(abs2, delta)
end

mutable struct _RipsBoruvkaSearch
    roots::Vector{Int}
    homogeneous::Vector{Int}
    bounds::Vector{Float64}
    squared::Vector{Float64}
    best::Vector{_ReducedEdge}
    remaining::Int
end

# A square root that rounds to weight can come from above weight^2.
# Round an upper bound outward so that pruning keeps every possible tie.
@inline _rips_squared_upper(weight) = nextfloat(abs2(nextfloat(weight)))

function _rips_boruvka_start!(search, boxes, groups, level)
    @inbounds for i in eachindex(boxes.labels)
        search.roots[i] = find_root!(groups, boxes.labels[i])
    end
    @inbounds for node in (boxes.internal + 1):length(search.homogeneous)
        positions = boxes.ranges[node]
        component = search.roots[first(positions)]
        for i in positions
            if search.roots[i] != component
                component = 0
                break
            end
        end
        search.homogeneous[node] = component
    end
    @inbounds for node in boxes.internal:-1:1
        left, right = search.homogeneous[2node], search.homogeneous[2node + 1]
        search.homogeneous[node] = left == right ? left : 0
    end
    upper = _rips_squared_upper(level)
    fill!(search.bounds, upper)
    fill!(search.squared, upper)
    fill!(search.best, (level, 0, 0))
    return nothing
end

@inline function _rips_leaf_bound(search, positions)
    farthest = 0.0
    @inbounds for i in positions
        farthest = max(farthest, search.squared[search.roots[i]])
    end
    return farthest
end

function _rips_leaf_pair!(search, boxes::_RipsSpatialBoxes{D}, a, b) where {D}
    @inbounds a_range, b_range = boxes.ranges[a], boxes.ranges[b]
    work = D >= 4 ? length(a_range) : length(a_range) * length(b_range)
    search.remaining >= work || return false
    bound = @inbounds search.bounds[b]
    @inbounds for i in a_range
        u, p, component = boxes.labels[i], boxes.points[i], search.roots[i]
        best, upper = search.best[component], search.squared[component]
        if D >= 4 && a != b && _rips_point_gap(boxes, p, b) > max(upper, bound)
            continue
        end
        for j in (a == b ? i + 1 : first(b_range)):last(b_range)
            other = search.roots[j]
            component == other && continue
            D >= 4 && (work += 1)
            squared = sum(abs2, p - boxes.points[j])
            squared > max(upper, search.squared[other]) && continue
            v = boxes.labels[j]
            edge = (Core.Intrinsics.sqrt_llvm(squared), -max(u, v), -min(u, v))
            if edge < best
                best, upper = edge, _rips_squared_upper(edge[1])
            end
            if edge < search.best[other]
                search.best[other] = edge
                search.squared[other] = _rips_squared_upper(edge[1])
            end
        end
        search.best[component], search.squared[component] = best, upper
    end
    search.remaining -= work
    search.remaining >= 0 || return false
    @inbounds search.bounds[a] = _rips_leaf_bound(search, a_range)
    a == b || (@inbounds search.bounds[b] = _rips_leaf_bound(search, b_range))
    return true
end

function _rips_box_pair!(search, boxes, a, b, gap)
    search.remaining -= 1
    search.remaining >= 0 || return false
    @inbounds component = search.homogeneous[a]
    component != 0 && component == @inbounds(search.homogeneous[b]) && return true
    # Bounds may be stale within a round. Best edges only get smaller, so a
    # stale bound still covers every component in the node. Keep equal grades.
    @inbounds gap > max(search.bounds[a], search.bounds[b]) && return true
    if a > boxes.internal && b > boxes.internal
        return _rips_leaf_pair!(search, boxes, a, b)
    elseif a == b
        left, right = 2a, 2a + 1
        _rips_box_pair!(search, boxes, left, left, 0.0) || return false
        _rips_box_pair!(search, boxes, right, right, 0.0) || return false
        _rips_box_pair!(search, boxes, left, right, _rips_box_gap(boxes, left, right)) || return false
    else
        if b <= boxes.internal && (a > boxes.internal || @inbounds(boxes.diameter[b] > boxes.diameter[a]))
            a, b = b, a
        end
        left, right = 2a, 2a + 1
        near, far = _rips_box_gap(boxes, left, b), _rips_box_gap(boxes, right, b)
        if far < near
            left, right = right, left
            near, far = far, near
        end
        _rips_box_pair!(search, boxes, left, b, near) || return false
        _rips_box_pair!(search, boxes, right, b, far) || return false
    end
    @inbounds search.bounds[a] = max(search.bounds[left], search.bounds[right])
    return true
end

@inline function _rips_box_farthest(boxes, p, node)
    @inbounds delta = max.(abs.(p - boxes.lower[node]), abs.(p - boxes.upper[node]))
    return Core.Intrinsics.sqrt_llvm(sum(abs2, delta))
end

function _rips_farthest_point(search, boxes, p, node, upper, limit, grade, witness)
    search.remaining -= 1
    (search.remaining < 0 || upper <= grade) && return grade, witness
    if node > boxes.internal
        @inbounds positions = boxes.ranges[node]
        search.remaining -= length(positions)
        search.remaining >= 0 || return grade, witness
        @inbounds for i in positions
            weight = Core.Intrinsics.sqrt_llvm(sum(abs2, p - boxes.points[i]))
            if weight > grade
                grade, witness = weight, i
                grade >= limit && break
            end
        end
    else
        left, right = 2node, 2node + 1
        far, near = _rips_box_farthest(boxes, p, left), _rips_box_farthest(boxes, p, right)
        if far < near
            left, right = right, left
            far, near = near, far
        end
        grade, witness = _rips_farthest_point(search, boxes, p, left, far, limit, grade, witness)
        if grade < limit && search.remaining >= 0
            grade, witness = _rips_farthest_point(search, boxes, p, right, near, limit, grade, witness)
        end
    end
    return grade, witness
end

function _rips_spatial_radius(search, boxes)
    middle = (first(boxes.lower) + first(boxes.upper)) / 2
    start, nearest = 1, Inf
    @inbounds for i in eachindex(boxes.points)
        distance = sum(abs2, boxes.points[i] - middle)
        if distance < nearest
            start, nearest = i, distance
        end
    end
    @inbounds p = boxes.points[start]
    radius, witness = _rips_farthest_point(search, boxes, p, 1, Inf, Inf, 0.0, start)
    search.remaining >= 0 || return nothing
    @inbounds for i in eachindex(boxes.points)
        i == start && continue
        p = boxes.points[i]
        # A witness for the best current center often rules out this point.
        seed = Core.Intrinsics.sqrt_llvm(sum(abs2, p - boxes.points[witness]))
        seed >= radius && continue
        grade, farthest = _rips_farthest_point(search, boxes, p, 1, Inf, radius, seed, witness)
        search.remaining >= 0 || return nothing
        if grade < radius
            radius, witness = grade, farthest
        end
    end
    return radius
end

function _rips_spatial_budget(n, dimension)
    # Near the dispatch threshold, the quadratic term alone can stop the
    # spatial search even when it is already cheaper than a Prim scan.
    divisor = dimension == 5 ? 32 : 64
    return max(1 << 18, Int(min(widemul(n, max(512, n ÷ divisor)), typemax(Int))))
end

function _rips_spatial_forest(
    ::Type{I}, points::Vector{SVector{D,Float64}}, threshold,
    budget=_rips_spatial_budget(length(points), D)
) where {I,D}
    n = length(points)
    boxes = _RipsSpatialBoxes(points)
    nodes = length(boxes.lower)
    search = _RipsBoruvkaSearch(zeros(Int, n), zeros(Int, nodes), zeros(nodes), zeros(n),
        Vector{_ReducedEdge}(undef, n), budget)
    level = isnothing(threshold) ? _rips_spatial_radius(search, boxes) : threshold
    isnothing(level) && return nothing
    groups = IntDisjointSets(n)
    forest = Simplex{1,Float64,I}[]
    sizehint!(forest, n - 1)
    while length(forest) < n - 1
        _rips_boruvka_start!(search, boxes, groups, level)
        _rips_box_pair!(search, boxes, 1, 1, 0.0) || return nothing
        start = length(forest)
        for edge in search.best
            iszero(edge[2]) && continue
            u, v = _edge_endpoints(edge)
            a, b = find_root!(groups, u), find_root!(groups, v)
            if a != b
                root_union!(groups, a, b)
                push!(forest, _edge_simplex(I, edge))
            end
        end
        length(forest) == start && break
    end
    return sort!(forest), level
end
