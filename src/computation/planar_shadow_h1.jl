const _ShadowQ = Rational{BigInt}
const _ShadowSpan = Tuple{_ShadowQ,_ShadowQ}

function _planar_root_size(n, degree)
    b = 1
    while big(b)^degree < n
        b += 1
    end
    return b
end

_planar_mark(i, n) = (2n^2 + 1) * i + i^2

# Small rational displacement realizing a strict order that refines every true
# squared distance, including ties. The original edge labels recover the endpoints.
# Differences of the marks recover both i-j and i+j. The expansion of a
# perturbed squared distance compares original grade, linear correction, then
# squared mark difference; the latter is unique to the unordered pair.
function _planar_refine(points)
    n = big(length(points))
    marks = [_planar_mark(big(i), n) for i in eachindex(points)]
    span = maximum(p -> max(p...), points)
    scale = 16 * (big(span) + 1) * (last(marks) + 1)^2
    return [(scale * p[1] + marks[i], scale * p[2]) for (i, p) in enumerate(points)]
end

# Shift grid lines off every site and return each site’s lower grid-line index.
function _planar_grid_axis(values, mesh)
    low, high = extrema(values)
    plain = [low]
    while last(plain) <= high
        push!(plain, last(plain) + mesh)
    end
    gap = mesh
    for x in values
        residue = x - plain[searchsortedlast(plain, x)]
        0 < residue < gap && (gap = residue)
    end
    origin = low - mesh + gap / 2
    lines = [origin]
    while last(lines) <= high
        push!(lines, last(lines) + mesh)
    end
    return lines, [searchsortedlast(lines, x) for x in values]
end

@inline function _planar_line_crossing(p, q, line)
    return p[2] + (line - p[1]) * (q[2] - p[2]) / (q[1] - p[1])
end

function _planar_odd_sections(crossings)
    sort!(crossings; alg=Base.Sort.MergeSort)
    toggles = _ShadowQ[]
    i = 1
    while i <= length(crossings)
        j = i + 1
        while j <= length(crossings) && crossings[j] == crossings[i]
            j += 1
        end
        isodd(j - i) && push!(toggles, crossings[i])
        i = j
    end
    return [(toggles[k], toggles[k + 1]) for k in 1:2:length(toggles)]
end

function _planar_update_span!(out, i, lo, hi)
    old = out[i]
    out[i] = isnothing(old) ? (lo, hi) : (min(old[1], lo), max(old[2], hi))
    return nothing
end

function _planar_prefix_crossing(points, p, hull, line)
    slope(i) = (points[i][2] - p[2]) / (points[i][1] - p[1])
    low, high = hull.lower, hull.upper
    k = _PlanarOrder.first_failure(length(low) - 1, j -> slope(low[j + 1]) < slope(low[j]))
    j = _PlanarOrder.first_failure(
        length(high) - 1, k -> slope(high[k + 1]) > slope(high[k])
    )
    return p[2] + (line - p[1]) * slope(low[k]), p[2] + (line - p[1]) * slope(high[j])
end

function _planar_group_spans(points, apices, targets, line, t, side)
    out = Vector{Union{Nothing,_ShadowSpan}}(nothing, length(apices))
    if min(length(apices), length(targets)) <= 24
        for (k, i) in enumerate(apices), j in targets
            if _planar_dist2(points[i], points[j]) <= t
                v = _planar_line_crossing(points[i], points[j], line)
                _planar_update_span!(out, k, v, v)
            end
        end
        return out
    end
    # Reflect so that all targets are strictly right of all apices. On the two
    # monotone hull chains the slopes from an apex attain single-sided extrema.
    coordinates = [
        (side * points[i][1], points[i][2]) for i in Iterators.flatten((apices, targets))
    ]
    a = length(apices)
    b = _planar_root_size(length(coordinates), 8)
    for k in (a + 1):b:length(coordinates)
        rows, lookup = _PlanarOrder.block_rows(
            coordinates, collect(k:min(k + b - 1, length(coordinates)))
        )
        for i in 1:a
            row = rows[lookup[i]]
            h =
                _PlanarOrder.first_failure(
                    length(row.order),
                    j -> _planar_dist2(coordinates[i], coordinates[row.order[j]]) <= t,
                ) - 1
            if h > 0
                lo, hi = _planar_prefix_crossing(
                    coordinates, coordinates[i], row.hulls[h], side * line
                )
                _planar_update_span!(out, i, lo, hi)
            end
        end
    end
    return out
end

function _planar_bridge_apices(points, apices, red, blue, radius_squared)
    apex_count, red_count = length(apices), length(red)
    total = apex_count + red_count + length(blue)
    if total <= 96
        close = [_planar_dist2(points[j], points[k]) <= radius_squared for j in red, k in blue]
        result = Int[]
        for i in eachindex(apices)
            apex = points[apices[i]]
            left = findall(j -> _planar_dist2(apex, points[j]) <= radius_squared, red)
            right = findall(j -> _planar_dist2(apex, points[j]) <= radius_squared, blue)
            any(close[j, k] for j in left for k in right) && push!(result, i)
        end
        return result
    end
    block_size = _planar_root_size(total, 16)
    divisor = _planar_root_size(block_size, 24)
    coordinates = [points[i] for i in Iterators.flatten((apices, red, blue))]
    return _PlanarTriangles.marked_triangles(
        coordinates,
        collect(1:apex_count),
        collect((apex_count + 1):(apex_count + red_count)),
        collect((apex_count + red_count + 1):total),
        radius_squared,
        block_size,
        divisor,
    )
end

# Add crossings from single clique cells and spans joined by a bridging triangle.
function _planar_section_group!(shadow, points, source, neighbors, side, line, t)
    apices = filter(i -> side * (points[i][1] - line) < 0, source)
    isempty(apices) && return nothing
    groups = Vector{Int}[]
    spans = Vector{Union{Nothing,_ShadowSpan}}[]
    for candidates in neighbors
        targets = filter(i -> side * (points[i][1] - line) > 0, candidates)
        isempty(targets) && continue
        row = _planar_group_spans(points, apices, targets, line, t, side)
        all(isnothing, row) && continue
        for v in row
            isnothing(v) || push!(shadow, v)
        end
        for (j, others) in enumerate(groups)
            for k in _planar_bridge_apices(points, apices, others, targets, t)
                left, right = spans[j][k], row[k]
                push!(shadow, (min(left[1], right[1]), max(left[2], right[2])))
            end
        end
        push!(groups, targets)
        push!(spans, row)
    end
    return nothing
end

function _planar_covers(desired, shadow)
    isempty(shadow) && return isempty(desired)
    sort!(shadow; alg=Base.Sort.MergeSort)
    merged = _ShadowSpan[]
    for (a, b) in shadow
        if !isempty(merged) && a <= merged[end][2]
            merged[end] = (merged[end][1], max(merged[end][2], b))
        else
            push!(merged, (a, b))
        end
    end
    j = 1
    for (a, b) in desired
        while j <= length(merged) && merged[j][2] < a
            j += 1
        end
        if j > length(merged) || merged[j][1] > a || merged[j][2] < b
            return false
        end
    end
    return true
end

function _planar_shadow_axis(points, walk, t, mesh)
    lines, xindex = _planar_grid_axis(first.(points), mesh)
    _, yindex = _planar_grid_axis(last.(points), mesh)
    crossings = [_ShadowQ[] for _ in lines]
    for k in eachindex(walk)
        u, v = walk[k], walk[mod1(k + 1, length(walk))]
        a, b = minmax(xindex[u], xindex[v])
        for i in (a + 1):b
            push!(crossings[i], _planar_line_crossing(points[u], points[v], lines[i]))
        end
    end
    wanted = _planar_odd_sections.(crossings)
    # Coarse cells consist of 16 by 16 fine-grid squares. Keep only occupied
    # cells and their O(1) nearby lines, never the product of all grid dimensions.
    keys = [((x - 1) ÷ 16, (y - 1) ÷ 16) for (x, y) in zip(xindex, yindex)]
    sorted = sortperm(keys; alg=Base.Sort.MergeSort)
    occupied = Tuple{Int,Int}[]
    members = Vector{Int}[]
    for i in sorted
        if isempty(occupied) || keys[i] != last(occupied)
            push!(occupied, keys[i])
            push!(members, Int[])
        end
        push!(last(members), i)
    end
    nearby = Vector{Vector{Int}}[]
    cells_at_line = [Int[] for _ in lines]
    for (k, (x, y)) in enumerate(occupied)
        groups = Vector{Int}[]
        for dx in -4:4, dy in -4:4
            neighbor = (x + dx, y + dy)
            j = searchsortedfirst(occupied, neighbor)
            j <= length(occupied) && occupied[j] == neighbor && push!(groups, members[j])
        end
        push!(nearby, groups)
        for j in max(1, 16 * (x - 4)):min(length(lines), 16 * (x + 5) + 1)
            isempty(wanted[j]) || push!(cells_at_line[j], k)
        end
    end
    for j in eachindex(lines)
        isempty(wanted[j]) && continue
        shadow = _ShadowSpan[]
        for k in cells_at_line[j], side in (1, -1)
            _planar_section_group!(shadow, points, members[k], nearby[k], side, lines[j], t)
        end
        _planar_covers(wanted[j], shadow) || return false
    end
    return true
end

# A bounded hole has circumradius at least (sqrt(2)-1)/(8sqrt(3)) in
# diameter-threshold units (Chambers, Erickson and Worah, Theorem 5.2).
# Our mesh is between s/(32sqrt(2)) and s/32, taken from a pivot edge.
function _planar_shadow_null(points, walk, t, pivot)
    a, b = points[pivot[1]], points[pivot[2]]
    unit = max(abs(a[1] - b[1]), abs(a[2] - b[2]))
    iszero(unit) && return false
    mesh = unit / 32
    _planar_shadow_axis(points, walk, t, mesh) || return false
    return _planar_shadow_axis([(y, x) for (x, y) in points], walk, t, mesh)
end

# Search the incident sites’ implicit grades for the first nullity of this face walk.
function _planar_implicit_face(original, refined, walk)
    # Sort and compact adjacent duplicates deterministically, retaining both sides
    # of bridge edges in the separately relabelled walk.
    nodes = _PlanarOrder.compact_sorted!(sort(walk; alg=Base.Sort.MergeSort))
    n = length(nodes)
    local_walk = [searchsortedfirst(nodes, id) for id in walk]
    if n <= 10
        ranks, values, _ = _planar_grades(refined[nodes])
        grade = _planar_face_grade(refined[nodes], ranks, local_walk)
        i, j = Tuple(findfirst(==(grade), ranks))
        return values[grade], big(_planar_dist2(original[nodes[i]], original[nodes[j]]))
    end
    index = _PlanarOrder.order_index(refined[nodes], _planar_root_size(n, 8))
    boundary_grade = maximum(
        _planar_dist2(refined[walk[k]], refined[walk[mod1(k + 1, length(walk))]]) for
        k in eachindex(walk)
    )
    pair = _PlanarOrder.first_true(
        index,
        (t, pair) ->
            t >= boundary_grade && _planar_shadow_null(index.sites, local_walk, t, pair),
    )
    isnothing(pair) && error("the final planar Rips simplex must fill every bounded face")
    i, j = nodes[pair[1]], nodes[pair[2]]
    return (
        _planar_dist2(refined[i], refined[j]), big(_planar_dist2(original[i], original[j]))
    )
end

# Test on unperturbed sites at the end of each tied grade. A row sorted by
# original distance suffices: first_true removes all occurrences of a tested grade.
# The section queries use closed disks, and the shifted grid lines miss every site.
function _planar_original_face(points, walk)
    nodes = _PlanarOrder.compact_sorted!(sort(walk; alg=Base.Sort.MergeSort))
    active = maximum(
        _planar_dist2(points[walk[k]], points[walk[mod1(k + 1, length(walk))]])
        for k in eachindex(walk)
    )
    length(nodes) <= 3 && return active
    if length(walk) == length(nodes) == 4
        return max(
            active,
            min(
                _planar_dist2(points[walk[1]], points[walk[3]]),
                _planar_dist2(points[walk[2]], points[walk[4]]),
            ),
        )
    end
    local_points = points[nodes]
    local_walk = [searchsortedfirst(nodes, v) for v in walk]
    length(nodes) <= 10 && return _planar_small_face_grade(local_points, local_walk, active)

    index = _PlanarOrder.order_index(local_points, _planar_root_size(length(nodes), 8))
    pair = _PlanarOrder.first_true(
        index,
        (t, pair) -> t >= active && _planar_shadow_null(index.sites, local_walk, t, pair),
    )
    isnothing(pair) && error("the final planar Rips simplex must fill every bounded face")
    return _planar_dist2(local_points[pair[1]], local_points[pair[2]])
end

# For at most ten sites the 45 edge coordinates fit in a single word. Insert
# triangle boundaries in original grade order, testing the walk after each insert.
function _planar_small_face_grade(points, walk, active)
    n = length(points)
    function bit(i, j)
        row, column = minmax(i, j)
        return UInt64(1) << ((column - 1) * (column - 2) ÷ 2 + row - 1)
    end
    boundary = UInt64(0)
    for k in eachindex(walk)
        boundary ⊻= bit(walk[k], walk[mod1(k + 1, length(walk))])
    end
    iszero(boundary) && return active

    distances = [_planar_dist2(x, y) for x in points, y in points]
    triangles = [
        (
            max(distances[i, j], distances[j, k], distances[i, k]),
            bit(i, j) ⊻ bit(j, k) ⊻ bit(i, k),
        ) for k in 1:n for j in 1:(k - 1) for i in 1:(j - 1)
    ]
    sort!(triangles)
    basis = zeros(UInt64, n * (n - 1) ÷ 2)
    for (grade, column) in triangles
        while !iszero(column)
            pivot = 64 - leading_zeros(column)
            if iszero(basis[pivot])
                basis[pivot] = column
                break
            end
            column ⊻= basis[pivot]
        end
        while !iszero(boundary)
            column = basis[64 - leading_zeros(boundary)]
            iszero(column) && break
            boundary ⊻= column
        end
        iszero(boundary) && return max(active, grade)
    end
    error("the final planar Rips simplex must fill every bounded face")
end

# Trace both banks of each undirected edge, retaining a face index per directed dart.
function _planar_dart_faces(points, edges)
    n = length(points)
    sources = Int[]
    destinations = Int[]
    outgoing = [Int[] for _ in 1:n]
    for (u, v) in edges
        push!(sources, u, v)
        push!(destinations, v, u)
        push!(outgoing[u], length(sources) - 1)
        push!(outgoing[v], length(sources))
    end
    opposite(d) = isodd(d) ? d + 1 : d - 1
    next_dart = zeros(Int, length(sources))
    for (u, incident_darts) in enumerate(outgoing)
        sort!(
            incident_darts;
            alg=Base.Sort.MergeSort,
            lt=(a, b) -> _PlanarOrder.angle_less(
                _PlanarOrder.difference(points[destinations[a]], points[u]),
                _PlanarOrder.difference(points[destinations[b]], points[u]),
            ),
        )
        for (k, d) in enumerate(incident_darts)
            next_dart[opposite(d)] = incident_darts[mod1(k - 1, length(incident_darts))]
        end
    end
    face = zeros(Int, length(sources))
    visited = falses(length(sources))
    walks = Vector{Int}[]
    for start in eachindex(sources)
        visited[start] && continue
        darts = Int[]
        d = start
        area = big(0)
        while !visited[d]
            visited[d] = true
            push!(darts, d)
            a, b = points[sources[d]], points[destinations[d]]
            area += a[1] * b[2] - a[2] * b[1]
            d = next_dart[d]
        end
        if area > 0
            push!(walks, sources[darts])
            face[darts] .= length(walks)
        end
    end
    return walks, face
end

# For modest clouds, a linear scan is cheaper than constructing a block order
# index. This bounded path uses the same perturbation as _planar_refine, with
# the integer coefficients of the squared distance compared in order.
function _planar_scan_rng(points)
    n = Int64(length(points))
    marks = [_planar_mark(i, n) for i in Int64(1):n]
    function shorter(i, j, k, l, left, right)
        left == right || return left < right
        a, b = marks[j] - marks[i], marks[l] - marks[k]
        # For n <= 512 and bounded Int64 lattice coordinates < 2^31, the
        # products fit in Int64. BigInt lattices retain exact arithmetic.
        first_order = a * (points[j][1] - points[i][1])
        second_order = b * (points[l][1] - points[k][1])
        return first_order == second_order ? abs(a) < abs(b) : first_order < second_order
    end
    edges = Tuple{Int,Int}[]
    nearest = zeros(Int, 8)
    distances = Vector{typeof(points[1][1])}(undef, length(points))
    for i in eachindex(points)
        fill!(nearest, 0)
        for j in eachindex(points)
            i == j && continue
            dx, dy = _PlanarOrder.difference(points[j], points[i])
            distances[j] = dx^2 + dy^2
            # Replace the subunit horizontal perturbation by half a unit
            # with the same sign. No octant boundary lies strictly between them.
            octant = _planar_octant(2dx + sign(j - i), 2dy)
            k = nearest[octant]
            if iszero(k) || shorter(i, j, i, k, distances[j], distances[k])
                nearest[octant] = j
            end
        end
        for j in nearest
            j > i || continue
            grade = distances[j]
            blocked = any(eachindex(points)) do k
                k != i && k != j && shorter(i, k, i, j, distances[k], grade) &&
                    shorter(j, k, i, j, _planar_dist2(points[j], points[k]), grade)
            end
            blocked || push!(edges, (i, j))
        end
    end
    return edges
end

# A maximum spanning tree in the reversed dual uses the edges omitted by the
# ascending primal sweep. Ties in original deaths are interchangeable once the
# refinement is coarsened back to the original filtration.
function _planar_subquadratic_pairs(points; original_grades=false)
    refined = _planar_refine(points)
    edges = if original_grades && length(points) <= 512
        _planar_scan_rng(points)
    else
        index = _PlanarOrder.order_index(refined, _planar_root_size(length(points), 8))
        _PlanarOrder.rng_edges(index)
    end
    sort!(
        edges; alg=Base.Sort.MergeSort, by=e -> _planar_dist2(refined[e[1]], refined[e[2]])
    )
    forest = IntDisjointSets(length(points))
    omitted = Int[]
    for (k, (a, b)) in enumerate(edges)
        if find_root!(forest, a) == find_root!(forest, b)
            push!(omitted, k)
        else
            union!(forest, a, b)
        end
    end
    result = Tuple{BigInt,BigInt}[]
    isempty(omitted) && return result
    walks, face = _planar_dart_faces(refined, edges)
    deaths = if original_grades
        [begin
            grade = big(_planar_original_face(points, walk))
            (grade, grade)
        end for walk in walks]
    else
        [_planar_implicit_face(points, refined, w) for w in walks]
    end
    pushfirst!(deaths, (maximum(first, deaths) + 1, big(0)))
    dual = IntDisjointSets(length(deaths))
    for k in Iterators.reverse(omitted)
        a, b = find_root!(dual, 1 + face[2k - 1]), find_root!(dual, 1 + face[2k])
        a != b || error("inconsistent planar dual tree")
        losing, keeping = minmax(deaths[a], deaths[b])
        u, v = edges[k]
        birth = big(_planar_dist2(points[u], points[v]))
        birth < losing[2] && push!(result, (birth, losing[2]))
        union!(dual, a, b)
        deaths[find_root!(dual, a)] = keeping
    end
    return sort!(result; alg=Base.Sort.MergeSort)
end
