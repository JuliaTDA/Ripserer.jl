# Recognize convex clouds whose squared chord lengths increase in each direction
# for half a turn. Their boundary is the only possible persistent H₁ generator.
function _planar_strict_hull(points)
    function chain(ordered)
        half = eltype(points)[]
        for p in ordered
            while length(half) >= 2 && _planar_turn(half[end - 1], half[end], p) <= 0
                pop!(half)
            end
            push!(half, p)
        end
        return half
    end
    ordered = sort(points)
    lower = chain(ordered)
    upper = chain(Iterators.reverse(ordered))
    pop!(lower)
    pop!(upper)
    return append!(lower, upper)
end

function _planar_polar_less(u, v)
    first_half(x) = x[2] > 0 || (iszero(x[2]) && x[1] >= 0)
    a, b = first_half(u), first_half(v)
    return a == b ? u[1] * v[2] > u[2] * v[1] : a
end

function _planar_half_arcs(hull)
    n = length(hull)
    h = n ÷ 2
    normals = map(eachindex(hull)) do j
        p, q = hull[j], hull[mod1(j+1, n)]
        return (q[2]-p[2], p[1]-q[1])
    end
    order = sortperm(normals; lt=_planar_polar_less)
    sorted_normals = normals[order]
    function support(direction, lo, hi)
        pos = searchsortedfirst(sorted_normals, direction; lt=_planar_polar_less)
        peak = order[mod1(pos, n)]
        mod(peak-lo, n) <= hi-lo && return hull[peak]
        # A circular subchain avoiding its global maximum peaks at an endpoint.
        a, b = hull[mod1(lo, n)], hull[mod1(hi, n)]
        delta = direction[1] * (b[1]-a[1]) + direction[2] * (b[2]-a[2])
        return delta > 0 ? b : a
    end
    for j in eachindex(hull)
        p, q = hull[j], hull[mod1(j+1, n)]
        dx, dy = q[1]-p[1], q[2]-p[2]
        far = support((dx, dy), j+1-h, j)
        _planar_dist2(far, p) <= _planar_dist2(far, q) || return false
        near = support((-dx, -dy), j+1, j+h)
        _planar_dist2(near, p) >= _planar_dist2(near, q) || return false
    end
    return true
end

# Deterministic linear-time order statistic. The median of group medians
# discards a fixed fraction on either side, including on already sorted data.
function _planar_select(values, k)
    length(values) <= 24 && return sort(values)[k]
    medians = eltype(values)[]
    for start in 1:5:length(values)
        group = sort(values[start:min(start + 4, end)])
        push!(medians, group[cld(length(group), 2)])
    end
    pivot = _planar_select(medians, cld(length(medians), 2))
    below = count(x -> x < pivot, values)
    k <= below && return _planar_select(filter(x -> x < pivot, values), k)
    at_most = below + count(==(pivot), values)
    k <= at_most && return pivot
    return _planar_select(filter(x -> x > pivot, values), k-at_most)
end

function _planar_weighted_median(values, weights)
    live = collect(eachindex(values))
    # The total number of represented chords can exceed a machine integer.
    rank = cld(sum(Int128, weights), 2)
    while true
        pivot = _planar_select(values[live], cld(length(live), 2))
        below = at_most = Int128(0)
        for i in live
            values[i] < pivot && (below += weights[i])
            values[i] <= pivot && (at_most += weights[i])
        end
        if rank <= below
            filter!(i -> values[i] < pivot, live)
        elseif rank > at_most
            rank -= at_most
            filter!(i -> values[i] > pivot, live)
        else
            return pivot
        end
    end
end

function _planar_winds(hull, threshold, reach)
    n = length(hull)
    last = 1
    for i in eachindex(hull)
        last = max(i, last)
        while last < i + n ÷ 2 && _planar_dist2(hull[i], hull[mod1(last+1, n)]) <= threshold
            last += 1
        end
        reach[i] = last - i
    end
    for i in eachindex(hull)
        j = i + reach[i]
        k = j + reach[mod1(j, n)]
        k + reach[mod1(k, n)] >= i+n && return true
    end
    return false
end

# Return nothing when the hypotheses fail, and exact lattice squared endpoints
# otherwise. Each sorted chord row is represented just by its live index range.
function _planar_convex_pairs(points::Vector{NTuple{2,T}}) where {T}
    n = length(points)
    hull = _planar_strict_hull(points)
    length(hull) == n && _planar_half_arcs(hull) || return nothing
    birth = maximum(_planar_dist2(hull[i], hull[mod1(i+1, n)]) for i in 1:n)
    lo, hi = ones(Int, n), fill(n ÷ 2, n)
    centers, weights, rows = T[], Int[], Int[]
    reach = zeros(Int, n)
    death = nothing
    while true
        empty!(centers)
        empty!(weights)
        empty!(rows)
        for i in 1:n
            lo[i] <= hi[i] || continue
            mid = lo[i] + (hi[i]-lo[i]) ÷ 2
            push!(centers, _planar_dist2(hull[i], hull[mod1(i+mid, n)]))
            push!(weights, hi[i]-lo[i]+1)
            push!(rows, i)
        end
        isempty(rows) && break
        pivot = _planar_weighted_median(centers, weights)
        winds = _planar_winds(hull, pivot, reach)
        winds && (death = isnothing(death) ? pivot : min(death, pivot))
        for (j, i) in enumerate(rows)
            mid = lo[i] + (hi[i]-lo[i]) ÷ 2
            if winds && centers[j] >= pivot
                hi[i] = mid-1
            elseif !winds && centers[j] <= pivot
                lo[i] = mid+1
            end
        end
    end
    return birth < death ? [(birth, death)] : Tuple{T,T}[]
end
