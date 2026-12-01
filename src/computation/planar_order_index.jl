module _PlanarOrder

# Compact a sorted list without hash tables or assumptions on input distribution.
function compact_sorted!(values)
    n = 0
    for value in values
        if n == 0 || value != values[n]
            n += 1
            values[n] = value
        end
    end
    return resize!(values, n)
end

const Q = Rational{BigInt}
const Point = NTuple{2,Q}
const Line = NTuple{2,Q} # y = slope * x + intercept
point(p) = (Q(p[1]), Q(p[2]))
difference(a, b) = (a[1] - b[1], a[2] - b[2])
dot_product(a, b) = a[1] * b[1] + a[2] * b[2]
squared_norm(a) = dot_product(a, a)
squared_distance(a, b) = squared_norm(difference(a, b))
cross(a, b) = a[1] * b[2] - a[2] * b[1]
turn(a, b, c) = cross(difference(b, a), difference(c, a))
height(l, x) = l[1] * x + l[2]

function octant(v)
    x, y = v
    if y >= 0
        x >= 0 && return x >= y ? 1 : 2
        return y >= -x ? 3 : 4
    end
    x < 0 && return -x >= -y ? 5 : 6
    return -y >= x ? 7 : 8
end

function angle_less(a, b)
    upper(v) = v[2] > 0 || (iszero(v[2]) && v[1] >= 0)
    return upper(a) == upper(b) ? cross(a, b) > 0 : upper(a)
end

# Return first index for which predicate is false in a true-prefix array.
function first_failure(len, pred)
    lo, hi = 1, len + 1
    while lo < hi
        mid = lo + (hi - lo) ÷ 2
        if pred(mid)
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo
end

struct PrefixHull
    rays::Vector{Point}
    sites::Vector{Int}
    lower::Vector{Int}
    upper::Vector{Int}
end

# Store each radial prefix’s support vertices and its two abscissa-monotone chains.
function support_hull(p, ids)
    order = sort(ids; alg=Base.Sort.MergeSort, by=i -> p[i])
    bottom = Int[]
    top = Int[]
    for i in order
        if isempty(bottom) || p[last(bottom)][1] != p[i][1]
            push!(bottom, i)
            push!(top, i)
        else
            top[end] = i
        end
    end
    function chain(order)
        part = Int[]
        for i in order
            while length(part) >= 2 && turn(p[part[end - 1]], p[part[end]], p[i]) <= 0
                pop!(part)
            end
            push!(part, i)
        end
        return part
    end
    lower, upper = chain(order), chain(reverse(order))
    bottom = chain(bottom)
    top = reverse!(chain(reverse(top)))
    length(order) <= 2 && return PrefixHull(Point[], order, bottom, top)
    poly = vcat(lower[1:(end - 1)], upper[1:(end - 1)])
    length(poly) <= 2 && return PrefixHull(Point[], poly, bottom, top)
    rays = Point[]
    for j in eachindex(poly)
        x, y = difference(p[poly[mod1(j + 1, length(poly))]], p[poly[j]])
        push!(rays, (y, -x))
    end
    idx = sortperm(rays; alg=Base.Sort.MergeSort, lt=angle_less)
    return PrefixHull(rays[idx], poly[idx], bottom, top)
end

function extreme(p, hull, v)
    if length(hull.sites) <= 2
        return maximum(i -> dot_product(p[i], v), hull.sites)
    end
    k = first_failure(length(hull.rays), i -> angle_less(hull.rays[i], v))
    i = hull.sites[mod1(k, length(hull.sites))]
    return dot_product(p[i], v)
end

struct RadialRow
    order::Vector{Int}
    octants::NTuple{8,Int}
    hulls::Vector{PrefixHull}
end

function build_row(p, ids, q)
    order = sort(ids; alg=Base.Sort.MergeSort, by=i -> (squared_distance(q, p[i]), i))
    nearest = zeros(Int, 8)
    for i in order
        p[i] == q && continue
        c = octant(difference(p[i], q))
        nearest[c] == 0 && (nearest[c] = i)
    end
    return RadialRow(
        order, Tuple(nearest), [support_hull(p, order[1:k]) for k in eachindex(order)]
    )
end

# Query ids with equal cell labels share a single row. Critical abscissas and
# height ties are handled as their own strata, including vertical and coincident lines.
function block_rows(points, ids)
    vertical = Q[]
    lines = Line[]
    for i in ids
        x, y = points[i]
        push!(vertical, x)
        append!(lines, [(0, y), (1, y - x), (-1, y + x)])
    end
    for j in eachindex(ids), i in 1:(j - 1)
        a, b = points[ids[i]], points[ids[j]]
        delta_x, delta_y = difference(b, a)
        constant = (squared_norm(b) - squared_norm(a)) / 2
        if iszero(delta_y)
            push!(vertical, constant / delta_x)
        else
            push!(lines, (-delta_x / delta_y, constant / delta_y))
        end
    end
    sort!(lines; alg=Base.Sort.MergeSort)
    compact_sorted!(lines)
    critical_x = copy(vertical)
    for j in eachindex(lines), i in 1:(j - 1)
        a, b = lines[i], lines[j]
        a[1] == b[1] || push!(critical_x, (b[2] - a[2]) / (a[1] - b[1]))
    end
    sort!(critical_x; alg=Base.Sort.MergeSort)
    compact_sorted!(critical_x)
    slab = map(points) do query
        k = searchsortedfirst(critical_x, query[1])
        return 2k - Int(k > length(critical_x) || critical_x[k] != query[1])
    end
    queries = sortperm(slab; alg=Base.Sort.MergeSort)
    key = Vector{NTuple{3,Int}}(undef, length(points))
    height_order = Line[]
    for (j, i) in enumerate(queries)
        x, y = points[i]
        if j == 1 || slab[i] != slab[queries[j - 1]]
            height_order = sort(lines; alg=Base.Sort.MergeSort, by=l -> (height(l, x), l))
        end
        below = first_failure(length(height_order), k -> height(height_order[k], x) < y)
        after = first_failure(length(height_order), k -> height(height_order[k], x) <= y)
        key[i] = (slab[i], below, after)
    end
    queryorder = sortperm(key; alg=Base.Sort.MergeSort)
    rows = RadialRow[]
    which = zeros(Int, length(points))
    for (j, i) in enumerate(queryorder)
        if j == 1 || key[i] != key[queryorder[j - 1]]
            push!(rows, build_row(points, ids, points[i]))
        end
        which[i] = length(rows)
    end
    return rows, which
end

struct OrderIndex
    sites::Vector{Point}
    blocks::Vector{Tuple{Vector{RadialRow},Vector{Int}}}
end

# Build the shared radial orders for every query site against each site block.
function order_index(points, block_size)
    block_size >= 1 || throw(ArgumentError("positive block size required"))
    sites = point.(points)
    return OrderIndex(
        sites,
        [
            block_rows(sites, collect(i:min(i + block_size - 1, length(sites)))) for
            i in 1:block_size:length(sites)
        ],
    )
end

radial_row(index, j, i) = index.blocks[j][1][index.blocks[j][2][i]]

function disk_prefix(index, row, i, t; closed=false)
    p = index.sites
    return first_failure(
        length(row.order), k -> begin
            v = squared_distance(p[i], p[row.order[k]])
            return closed ? v <= t : v < t
        end
    ) - 1
end

# Inside open disk centered at v and on the side of the bisector nearer u.
function half_lune(index, block, u, v, radius_squared)
    points = index.sites
    row = radial_row(index, block, v)
    inside_count = disk_prefix(index, row, v, radius_squared)
    inside_count == 0 && return false
    direction = difference(points[u], points[v])
    return 2 * extreme(points, row.hulls[inside_count], direction) >=
           squared_norm(points[u]) - squared_norm(points[v])
end

# An RNG neighbor must be nearest in its octant. Certify the surviving candidates
# by testing the strict lune against each block's two radial-prefix hulls.
function rng_edges(index)
    points = index.sites
    result = Tuple{Int,Int}[]
    for i in eachindex(points)
        nearest = zeros(Int, 8)
        for j in eachindex(index.blocks)
            candidates = radial_row(index, j, i).octants
            for c in 1:8
                candidate = candidates[c]
                candidate == 0 && continue
                current = nearest[c]
                if current == 0 ||
                    squared_distance(points[i], points[candidate]) <
                   squared_distance(points[i], points[current])
                    nearest[c] = candidate
                end
            end
        end
        for candidate in nearest
            i < candidate || continue
            radius_squared = squared_distance(points[i], points[candidate])
            if !any(
                j ->
                    half_lune(index, j, i, candidate, radius_squared) ||
                    half_lune(index, j, candidate, i, radius_squared),
                eachindex(index.blocks),
            )
                push!(result, (i, candidate))
            end
        end
    end
    return sort!(result; alg=Base.Sort.MergeSort)
end

# Include each ordered pair and each diagonal zero. A row holds a pointer to its
# block's site ordering. Only endpoints/midpoints of surviving intervals are materialized.
function first_true(index, feasible)
    points = index.sites
    first_indices = ones(Int, length(points), length(index.blocks))
    last_indices = [
        length(radial_row(index, j, i).order) for
        i in eachindex(points), j in eachindex(index.blocks)
    ]
    answer = nothing
    while true
        weighted_pivots = Tuple{Q,Int,Int,Int}[]
        for j in eachindex(index.blocks), i in eachindex(points)
            first_index, last_index = first_indices[i, j], last_indices[i, j]
            first_index > last_index && continue
            k = first_index + (last_index - first_index) ÷ 2
            target = radial_row(index, j, i).order[k]
            push!(
                weighted_pivots,
                (
                    squared_distance(points[i], points[target]),
                    last_index - first_index + 1,
                    i,
                    target,
                ),
            )
        end
        isempty(weighted_pivots) && return answer
        sort!(weighted_pivots; alg=Base.Sort.MergeSort)
        threshold = (sum(m -> m[2], weighted_pivots) + 1) ÷ 2
        count = 0
        pivot = first(weighted_pivots)[1]
        pair = (0, 0)
        for (value, weight, i, j) in weighted_pivots
            count += weight
            if count >= threshold
                pivot = value
                pair = (i, j)
                break
            end
        end
        accepted = feasible(pivot, pair)
        accepted && (answer = pair)
        for j in eachindex(index.blocks), i in eachindex(points)
            if first_indices[i, j] <= last_indices[i, j]
                cutoff = disk_prefix(
                    index, radial_row(index, j, i), i, pivot; closed=(!accepted)
                )
                if accepted
                    last_indices[i, j] = min(last_indices[i, j], cutoff)
                else
                    first_indices[i, j] = max(first_indices[i, j], cutoff + 1)
                end
            end
        end
    end
end

end
