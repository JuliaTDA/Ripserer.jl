"""
    circumcenter_radius2(pts)

Calculate circumcenter and circumradius squared from points.

Based on https://github.com/hirani/pydec/blob/master/pydec/math/circumcenter.py and
http://www.ics.uci.edu/~eppstein/junkyard/circumcenter.html
"""
function circumcenter_radius2(pts)
    if length(pts) == 1
        return pts[1], 0.0
    elseif length(pts) == 2
        return 0.5 * sum(pts), 0.25 * sum(abs2, pts[1] - pts[2])
    else
        P = to_matrix(pts)
        n = length(pts)

        A = ones(n + 1, n + 1)
        A[end, end] = 0.0
        A[1:(end - 1), 1:(end - 1)] .= 2 * P' * P

        b = vec(sum(abs2, P; dims=1))
        push!(b, 1.0)

        fact = lu(A; check=false)
        if issuccess(fact)
            x = fact \ b
            bary_coords = x[1:(end - 1)]

            center = P * bary_coords
            radius = P[:, 1] - center
            return center, sum(abs2, radius)
        else
            return fill(NaN, length(pts[1])), Inf
        end
    end
end

# In coordinates relative to the first vertex, the offset x obeys
# 2u⋅x = ‖u‖² for each displacement u. Use the pivoted solve for poorly
# conditioned simplices and for scales where the determinant may overflow.
function circumcenter_radius2(pts::SVector{3,SVector{2,Float64}})
    a, b, c = pts
    u, v = b - a, c - a
    uu, vv = sum(abs2, u), sum(abs2, v)
    det = u[1] * v[2] - u[2] * v[1]
    if abs2(det) > 64eps(Float64) * uu * vv
        offset = SVector(v[2] * uu - u[2] * vv, u[1] * vv - v[1] * uu) / (2det)
        r2 = sum(abs2, offset)
        0 < r2 < Inf && return a + offset, r2
    end
    return invoke(circumcenter_radius2, Tuple{Any}, pts)
end

function circumcenter_radius2(pts::SVector{3,SVector{3,Float64}})
    a, b, c = pts
    u, v = b - a, c - a
    uu, vv = sum(abs2, u), sum(abs2, v)
    normal = cross(u, v)
    det = sum(abs2, normal)
    # The numerator has degree five in the coordinates. Bound the squared
    # normal away from extreme scales before forming the degree-five terms.
    if 0x1p-768 <= det <= 0x1p768 && det > 64eps(Float64) * uu * vv
        offset = (uu * cross(v, normal) + vv * cross(normal, u)) / (2det)
        r2 = sum(abs2, offset)
        0 < r2 < Inf && return a + offset, r2
    end
    return invoke(circumcenter_radius2, Tuple{Any}, pts)
end

function circumcenter_radius2(pts::SVector{N,SVector{D,Float64}}) where {N,D}
    4 <= D <= 6 && 3 <= N <= D + 1 || return invoke(circumcenter_radius2, Tuple{Any}, pts)
    # Solve in the affine span using displacements from the first vertex.
    a = first(pts)
    m = N - 1
    displacements = SMatrix{D,m}(ntuple(Val(D * m)) do i
        vertex, axis = divrem(i - 1, D)
        pts[vertex + 2][axis + 1] - a[axis + 1]
    end)
    gram = transpose(displacements) * displacements
    scale = maximum(abs, gram)
    if 0x1p-450 <= scale <= 0x1p450
        fact = lu(gram; check=false)
        if minimum(abs, diag(fact.U)) > sqrt(eps(Float64)) * scale
            offset = displacements * (fact \ (diag(gram) / 2))
            r2 = sum(abs2, offset)
            0 < r2 < Inf && return a + offset, r2
        end
    end
    return invoke(circumcenter_radius2, Tuple{Any}, pts)
end

function circumcenter_radius2(pts::SVector{4,SVector{3,Float64}})
    sphere = _alpha_tetra_sphere(pts)
    isnothing(sphere) && return invoke(circumcenter_radius2, Tuple{Any}, pts)
    offset, r2 = sphere
    return first(pts) + offset, r2
end

@inline function _alpha_tetra_sphere(pts)
    a, b, c, d = pts
    u, v, w = b - a, c - a, d - a
    uv, vw, wu = cross(u, v), cross(v, w), cross(w, u)
    uu, vv, ww = sum(abs2, u), sum(abs2, v), sum(abs2, w)
    det = dot(u, vw)
    if abs2(det) > 64eps(Float64) * uu * vv * ww
        offset = (uu * vw + vv * wu + ww * uv) / (2det)
        r2 = sum(abs2, offset)
        0 < r2 < Inf && return offset, r2
    end
    return nothing
end

_alpha_exact_point(point) = Rational{BigInt}.(point)

# A common power of two is exact in Float64. With coordinates bounded by
# 2^18, even the degree-six sphere comparison fits in a signed Int128.
@inline function _alpha_integer_points(points)
    largest = maximum(p -> maximum(abs, p), points)
    largest <= 0x1p18 || return nothing
    shift = iszero(largest) ? 0 : clamp(17 - exponent(largest), 0, 1000)
    scale = ldexp(1.0, shift)
    scaled = map(p -> p * scale, points)
    all(p -> all(isinteger, p), scaled) || return nothing
    return map(p -> Int128.(p), scaled), shift
end

@noinline function _alpha_exact_tetra_grade(pts)
    all(p -> all(isfinite, p), pts) || return Inf, false
    integers = _alpha_integer_points(Tuple(pts))
    isnothing(integers) || return _alpha_tetra_exact_geometry(integers...)
    return _alpha_tetra_exact_geometry(map(_alpha_exact_point, Tuple(pts)), 0)
end

_alpha_squared_ratio(numerator, divisor::Rational{BigInt}, _) =
    Float64(sum(abs2, numerator / divisor))

function _alpha_squared_ratio(numerator, divisor::Int128, shift)
    offset = SVector{3,Float64}(numerator) / Float64(divisor)
    return ldexp(sum(abs2, offset), -2shift)
end

function _alpha_tetra_exact_geometry(points, shift)
    a, b, c, d = points
    u, v, w = b - a, c - a, d - a
    uv, vw, wu = cross(u, v), cross(v, w), cross(w, u)
    uu, vv, ww = sum(abs2, u), sum(abs2, v), sum(abs2, w)
    det = dot(u, vw)
    if !iszero(det)
        return _alpha_squared_ratio(uu * vw + vv * wu + ww * uv, 2det, shift), false
    end

    # Qhull's triangulation of a non-simplicial face may include a flat
    # tetrahedron. All four vertices must lie on the same circle.
    nn = sum(abs2, uv)
    numerator = uu * cross(v, uv) + vv * cross(uv, u)
    if !iszero(nn) && dot(w, numerator) == ww * nn
        return _alpha_squared_ratio(numerator, 2nn, shift), true
    end
    return Inf, false
end

function _alpha_inside(pts, point)
    center, r2 = circumcenter_radius2(pts)
    return sum(abs2, center - point) < r2
end

@inline function _alpha_inside(pts::SVector{2,SVector{D,Float64}}, point) where {D}
    D in (2, 3) || return invoke(_alpha_inside, Tuple{Any,Any}, pts, point)
    a, b = pts
    u, v = point - a, point - b
    residual = dot(u, v)
    error = 16eps(Float64) * maximum(abs, u) * maximum(abs, v)
    if error >= floatmin(Float64) && isfinite(residual) && abs(residual) > error
        return residual < 0
    end
    return _alpha_exact_edge_inside(a, b, point)
end

@noinline function _alpha_exact_edge_inside(a, b, point)
    all(isfinite, a) && all(isfinite, b) && all(isfinite, point) || return false
    integers = _alpha_integer_points((a, b, point))
    if !isnothing(integers)
        u, v, p = first(integers)
        return dot(p - u, p - v) < 0
    end
    a, b, p = _alpha_exact_point(a), _alpha_exact_point(b), _alpha_exact_point(point)
    return dot(p - a, p - b) < 0
end

# The circle comparison is scaled by the squared normal to avoid dividing
# by the area. Its terms have total degree six in the relative coordinates.
@inline function _alpha_circle_test(u, v, w)
    normal = cross(u, v)
    numerator = sum(abs2, u) * cross(v, normal) + sum(abs2, v) * cross(normal, u)
    return sum(abs2, normal) * sum(abs2, w) - dot(w, numerator)
end

@inline function _alpha_inside(pts::SVector{3,SVector{3,Float64}}, point)
    a, b, c = pts
    u, v, w = b - a, c - a, point - a
    residual = _alpha_circle_test(u, v, w)
    u_max, v_max, w_max = maximum(abs, u), maximum(abs, v), maximum(abs, w)
    scale = u_max * v_max
    error = 4096eps(Float64) * scale * w_max * (scale * (u_max + v_max + w_max))
    if error >= floatmin(Float64) && isfinite(residual) && abs(residual) > error
        return residual < 0
    end
    return _alpha_exact_circle_inside(a, b, c, point)
end

@noinline function _alpha_exact_circle_inside(a, b, c, point)
    all(p -> all(isfinite, p), (a, b, c, point)) || return false
    integers = _alpha_integer_points((a, b, c, point))
    if !isnothing(integers)
        u, v, w, p = first(integers)
        return _alpha_circle_test(v - u, w - u, p - u) < 0
    end
    a, b, c, p = map(_alpha_exact_point, (a, b, c, point))
    return _alpha_circle_test(b - a, c - a, p - a) < 0
end

@inline function _alpha_propagate_facets!(facets, points, σ::NTuple{N}, r2) where {N}
    for i in 1:N
        τ = TupleTools.deleteat(σ, i)
        id = index(τ)
        previous = get(facets, id, Inf)
        if isfinite(previous) || _alpha_inside(points[SVector(τ)], points[σ[i]])
            facets[id] = min(r2, previous)
        end
    end
    return nothing
end

function _build_dims!(dicts, triangulation, points, ::Val{D}, verbose) where {D}
    verbose && (progbar = Progress(size(triangulation, 2); desc="Collecting $D-simplices... "))
    grades, facets = dicts[D + 1], dicts[D]
    # A proper face can occur in multiple maximal simplices. Mark its first
    # visit in the sign bit and restore the grades before the descending pass.
    deduplicate = 1 < D < size(triangulation, 1) - 1
    for face in eachcol(triangulation)
        for vertices in IterTools.subsets(face, Val(D + 1))
            σ = keytype(grades).(vertices)
            id = index(σ)
            r2 = get(grades, id, Inf)
            deduplicate && signbit(r2) && continue
            if !isfinite(r2)
                _, r2 = circumcenter_radius2(points[SVector(σ)])
                isfinite(r2) || continue
                grades[id] = deduplicate ? -r2 : r2
            elseif deduplicate
                grades[id] = -r2
            end
            D > 1 && _alpha_propagate_facets!(facets, points, σ, r2)
        end
        verbose && next!(progbar)
    end
    if deduplicate
        for (id, value) in grades
            grades[id] = abs(value)
        end
    end
    return nothing
end

@inline function _alpha_upper_inverse_bound(upper, ::Val{N}) where {N}
    sums = zero(SVector{N,Float64})
    @inbounds for i in N:-1:1
        entry = 1.0
        for j in (i + 1):N
            entry += abs(upper[i, j]) * sums[j]
        end
        sums = Base.setindex(sums, entry / abs(upper[i, i]), i)
    end
    return maximum(sums)
end

@inline function _alpha_barycentric_mask(a, coefficients, upper, scale, ::Val{M}) where {M}
    # The pivoted unit lower factor has an inverse row sum at most 2^(M - 1).
    inverse_bound = (1 << (M - 1)) * _alpha_upper_inverse_bound(upper, Val(M))
    magnitude = sum(abs, coefficients)
    # Include cancellation when the face predicate forms an absolute center.
    translation = 1 + maximum(abs, a) / sqrt(scale)
    roundoff = 0x1p-35 * scale * inverse_bound * translation
    roundoff < 0.125 || return UInt8(0), UInt8(0)
    tolerance = roundoff * (1 + magnitude)
    barycentric = (1 - sum(coefficients), Tuple(coefficients)...)
    known = blocked = UInt8(0)
    @inbounds for i in eachindex(barycentric)
        v = barycentric[i]
        known |= UInt8(abs(v) > tolerance) << (i - 1)
        blocked |= UInt8(v < 0) << (i - 1)
    end
    return known, blocked
end

# The coface center projects onto the face center. For its opposite vertex,
# squared distance to the face center minus the face radius squared is 2λh²,
# where λ is its coface barycentric coordinate and h is its altitude.
@inline function _alpha_coface_signs(pts::SVector{N,SVector{D,Float64}}) where {N,D}
    a = first(pts)
    m = N - 1
    displacements = SMatrix{D,m}(ntuple(Val(D * m)) do i
        vertex, axis = divrem(i - 1, D)
        pts[vertex + 2][axis + 1] - a[axis + 1]
    end)
    gram = transpose(displacements) * displacements
    scale = maximum(abs, gram)
    # Leave headroom for the scale changes of the lower-dimensional faces.
    if 0x1p-400 <= scale <= 0x1p400
        fact = lu(gram; check=false)
        if minimum(abs, diag(fact.U)) > sqrt(eps(Float64)) * scale
            coefficients = fact \ (diag(gram) / 2)
            return _alpha_barycentric_mask(a, coefficients, fact.U, scale, Val(m))
        end
    end
    return UInt8(0), UInt8(0)
end

# Store the smallest squared grade of the immediate cofaces. A negative sign
# records that an opposite vertex blocks the face's circumsphere.
@inline function _alpha_record_facets!(facets, points, simplex::NTuple{N}, r2) where {N}
    if N >= 4
        return _alpha_record_barycentric_facets!(facets, points, simplex, r2)
    end
    for i in 1:N
        face = TupleTools.deleteat(simplex, i)
        id = index(face)
        previous = get(facets, id, Inf)
        blocked = signbit(previous) || _alpha_inside(points[SVector(face)], points[simplex[i]])
        bound = min(r2, abs(previous))
        facets[id] = blocked ? -bound : bound
    end
    return nothing
end

@inline function _alpha_record_barycentric_facets!(facets, points, simplex::NTuple{N}, r2) where {N}
    ids = _alpha_facet_ids(simplex)
    bounds = map(id -> get(facets, id, Inf), ids)
    known, blocked_mask = if count(!signbit, bounds) >= 2
        _alpha_coface_signs(points[SVector(simplex)])
    else
        UInt8(0), UInt8(0)
    end
    @inbounds for i in 1:N
        previous = bounds[i]
        blocked = signbit(previous)
        if !blocked
            bit = UInt8(1) << (i - 1)
            if iszero(known & bit)
                face = TupleTools.deleteat(simplex, i)
                blocked = _alpha_inside(points[SVector(face)], points[simplex[i]])
            else
                blocked = !iszero(blocked_mask & bit)
            end
        end
        bound = min(r2, abs(previous))
        facets[ids[i]] = blocked ? -bound : bound
    end
    return nothing
end

_alpha_finish_faces!(dicts, points, ::Val{1}) = true
function _alpha_finish_faces!(dicts, points, ::Val{N}) where {N}
    grades = dicts[N]
    for (id, bound) in grades
        simplex = _vertices(id, Val(N))
        r2 = abs(bound)
        # Coface grades are already final. A blocked face inherits their
        # minimum, while a Gabriel face can enter at its own radius.
        if !signbit(bound)
            _, own = circumcenter_radius2(points[SVector(simplex)])
            isfinite(own) || return false
            r2 = min(r2, own)
        end
        grades[id] = 2 * sqrt(r2)
        N > 2 && _alpha_record_facets!(dicts[N - 1], points, simplex, r2)
    end
    return _alpha_finish_faces!(dicts, points, Val(N - 1))
end

function _alpha_maximal_grades!(dicts, triangulation, points, ::Val{N}) where {N}
    grades = dicts[N]
    sizehint!(grades, size(triangulation, 2))
    I = keytype(grades)
    for face in eachcol(triangulation)
        simplex = ntuple(i -> I(face[i]), Val(N))
        _, r2 = circumcenter_radius2(points[SVector(simplex)])
        isfinite(r2) || return false
        grades[index(simplex)] = 2 * sqrt(r2)
        _alpha_record_facets!(dicts[N - 1], points, simplex, r2)
    end
    return true
end

_alpha_highdim_grades!(dicts, triangulation, points) = false
function _alpha_highdim_grades!(dicts, triangulation, points::Vector{SVector{D,Float64}}) where {D}
    4 <= D <= 6 && size(triangulation, 1) == D + 1 || return false
    # Each maximal simplex contributes D + 1 facets, and each facet is shared by at most two.
    sizehint!(dicts[D], cld((D + 1) * size(triangulation, 2), 2))
    if _alpha_maximal_grades!(dicts, triangulation, points, Val(D + 1)) &&
            _alpha_finish_faces!(dicts, points, Val(D))
        return true
    end
    # Discard partial grades before the general construction handles degeneracy.
    for i in 2:length(dicts)
        empty!(dicts[i])
    end
    return false
end

function _alpha_tetrahedra!(dicts, triangulation, points, verbose)
    verbose && (progbar = Progress(size(triangulation, 2); desc="Collecting tetrahedra... "))
    tetrahedra, triangles = dicts[4], dicts[3]
    I = keytype(tetrahedra)
    flat = Tuple{NTuple{4,I},Float64}[]
    for face in eachcol(triangulation)
        σ = NTuple{4,I}(face)
        pts = points[SVector(σ)]
        sphere = _alpha_tetra_sphere(pts)
        r2, coplanar = isnothing(sphere) ? _alpha_exact_tetra_grade(pts) : (sphere[2], false)
        if isfinite(r2)
            if coplanar
                push!(flat, (σ, r2))
            else
                tetrahedra[index(σ)] = r2
                _alpha_propagate_facets!(triangles, points, σ, r2)
            end
        end
        verbose && next!(progbar)
    end
    return flat
end

function _alpha_flat_grades!(dicts, flat)
    # Tetrahedra sharing a triangular face have the same plane and circle.
    # The full-dimensional cofaces on either side constrain the whole group.
    triangles, tetrahedra = dicts[3], dicts[4]
    group_of_face = Dict{keytype(triangles),Int}()
    groups = IntDisjointSets(length(flat))
    for (i, (σ, _)) in enumerate(flat)
        for j in 1:4
            id = index(TupleTools.deleteat(σ, j))
            union!(groups, i, get!(group_of_face, id, i))
        end
    end

    grades = fill(Inf, length(flat))
    for (id, i) in group_of_face
        group = find_root!(groups, i)
        grades[group] = min(grades[group], get(triangles, id, Inf))
    end
    for (i, (σ, r2)) in enumerate(flat)
        group = find_root!(groups, i)
        grade = isfinite(grades[group]) ? grades[group] : r2
        tetrahedra[index(σ)] = grade
        for j in 1:4
            triangles[index(TupleTools.deleteat(σ, j))] = grade
        end
    end
    return nothing
end

_alpha_adjacency_matrix(dicts) = _adjacency_matrix(dicts)

function _alpha_adjacency_matrix(dicts::Vector{Dict{Int,Float64}})
    n = length(dicts[1])
    n >= 1024 || return _adjacency_matrix(dicts)
    # Colexicographic edge IDs group by the larger vertex. This order
    # emits smaller neighbors first and then larger neighbors in order.
    edges = sort!(collect(keys(dicts[2])))
    offsets = zeros(Int, n + 1)
    _alpha_walk_edges(edges) do a, b
        @inbounds begin
            offsets[a + 1] += 1
            offsets[b + 1] += 1
        end
    end
    offsets[1] = 1
    cumsum!(offsets, offsets)
    positions = copy(offsets)
    rows = Vector{Int}(undef, 2length(edges))
    _alpha_walk_edges(edges) do a, b
        @inbounds begin
            rows[positions[a]] = b
            rows[positions[b]] = a
            positions[a] += 1
            positions[b] += 1
        end
    end
    return SparseMatrixCSC(n, n, offsets, rows, fill(true, length(rows)))
end

function _alpha_walk_edges(visit, edges)
    a, start, stop = 2, 0, 1
    for id in edges
        while id > stop
            a += 1
            start = stop
            stop += a - 1
        end
        visit(a, id - start)
    end
    return nothing
end

function _alpha_cartesian_grid(points::Vector{SVector{D,T}}) where {D,T}
    n = length(points)
    axes = ntuple(_ -> Set{T}(), Val(D))
    for p in points
        for d in 1:D
            # Treat signed zeros as the same geometric coordinate.
            push!(axes[d], iszero(p[d]) ? zero(T) : p[d])
        end
        prod(length, axes) <= n || return nothing
    end
    shape = map(length, axes)
    prod(shape) == n || return nothing
    coordinates = map(axis -> sort!(collect(axis)), axes)
    codes = map(coordinates) do axis
        Dict(value => i for (i, value) in enumerate(axis))
    end
    ranks = Vector{SVector{D,Int}}(undef, n)
    occupied = falses(n)
    grid = LinearIndices(shape)
    @inbounds for i in eachindex(points)
        p = points[i]
        rank = ntuple(d -> codes[d][iszero(p[d]) ? zero(T) : p[d]], Val(D))
        slot = grid[rank...]
        occupied[slot] && return nothing
        occupied[slot] = true
        ranks[i] = SVector(rank)
    end
    return ranks, shape, coordinates
end

function _alpha_cartesian_ranks(points)
    grid = _alpha_cartesian_grid(points)
    return grid === nothing ? nothing : first(grid)
end

function _alpha_cartesian_edge_grades!(edges, points, ranks)
    for id in keys(edges)
        a, b = _vertices(id, Val(2))
        # All other sites are at least as far from the midpoint when
        # both endpoints are adjacent along every Cartesian axis.
        any(>(1), abs.(ranks[a] - ranks[b])) && return false
        edges[id] = 0.25 * sum(abs2, points[a] - points[b])
    end
    return true
end

function _alpha_flat_edge_grades!(dicts, points)
    if length(points) >= 1024
        ranks = _alpha_cartesian_ranks(points)
        ranks !== nothing && _alpha_cartesian_edge_grades!(dicts[2], points, ranks) && return nothing
    end
    # The midpoint of an edge can be blocked by a vertex across a flat
    # tetrahedron. Its Delaunay neighbors suffice to test Voronoi membership.
    graph = _alpha_adjacency_matrix(dicts)
    neighbors = rowvals(graph)
    for id in keys(dicts[2])
        i, j = _vertices(id, Val(2))
        near_i, near_j = nzrange(graph, i), nzrange(graph, j)
        candidates, other = length(near_i) <= length(near_j) ? (near_i, j) : (near_j, i)
        pts = SVector(points[i], points[j])
        blocked = any(k -> neighbors[k] != other && _alpha_inside(pts, points[neighbors[k]]), candidates)
        # The descending grade pass will supply a blocked edge's minimum coface grade.
        dicts[2][id] = blocked ? Inf : 0.25 * sum(abs2, pts[1] - pts[2])
    end
    return nothing
end

function _alpha_build_grades!(dicts, triangulation, points, verbose)
    for d in (size(triangulation, 1) - 1):-1:1
        _build_dims!(dicts, triangulation, points, Val(d), verbose)
    end
    return nothing
end

function _alpha_build_grades!(dicts, triangulation, points::Vector{SVector{3,Float64}}, verbose)
    flat = _alpha_tetrahedra!(dicts, triangulation, points, verbose)
    isempty(flat) || _alpha_flat_grades!(dicts, flat)
    _build_dims!(dicts, triangulation, points, Val(2), verbose)
    _build_dims!(dicts, triangulation, points, Val(1), verbose)
    isempty(flat) || _alpha_flat_edge_grades!(dicts, points)
    return nothing
end

@inline function _alpha_facet_bounds!(grades, points, simplex::NTuple{N}, radius) where {N}
    @inbounds for i in 1:N
        face = TupleTools.deleteat(simplex, i)
        id = index(face)
        previous = get(grades, id, -Inf)
        constrained = !signbit(previous) ||
            _alpha_inside(points[SVector(face)], points[simplex[i]])
        bound = min(abs(previous), radius)
        grades[id] = constrained ? bound : -bound
    end
    return nothing
end

function _alpha_dyadic_steps(coordinates, shape)
    lo = SVector(map(first, coordinates))
    hi = SVector(map(last, coordinates))
    steps = (hi - lo) ./ (SVector(shape) .- 1)
    finest, coarsest = extrema(steps)
    # Keep local differences, circumcenters and the old exact predicate
    # scaling within the binary64 and Int128 ranges.
    0x1p-20 <= finest && coarsest <= 8finest || return nothing
    all(step -> first(frexp(step)) == 0.5, steps) || return nothing
    maximum(abs, lo) <= 0x1p18 && maximum(abs, hi) <= 0x1p18 || return nothing
    all(isinteger, lo / finest) && maximum(abs, hi / finest) <= 0x1p17 &&
        maximum(abs, lo / finest) <= 0x1p17 || return nothing
    @inbounds for d in eachindex(coordinates), i in eachindex(coordinates[d])
        coordinates[d][i] == lo[d] + steps[d] * (i - 1) || return nothing
    end
    return steps
end

function _alpha_dyadic_grid(points)
    grid = _alpha_cartesian_grid(points)
    grid === nothing && return nothing
    ranks, shape, coordinates = grid
    all(>(1), shape) || return nothing
    steps = _alpha_dyadic_steps(coordinates, shape)
    steps === nothing && return nothing
    return ranks, steps, shape
end

@inline function _alpha_corner_index(position, low)
    x, y, z = position - low
    return x | (y << 1) | (z << 2)
end

@inline function _alpha_cartesian_grade(grades, corners::NTuple{N}) where {N}
    a = first(corners)
    axes = mapreduce(b -> xor(a, b), |, Base.tail(corners))
    return @inbounds grades[axes + 1]
end

function _alpha_grid_diameters(steps)
    return ntuple(Val(8)) do index
        mask = index - 1
        offset = SVector(ntuple(d -> isodd(mask >>> (d - 1)) ? steps[d] : 0.0, Val(3)))
        2 * sqrt(0.25 * sum(abs2, offset))
    end
end

function _alpha_cartesian_grades!(
    dicts::Vector{Dict{I,Float64}}, triangulation, points::Vector{SVector{3,Float64}}
) where {I}
    size(triangulation, 1) == 4 || return false
    grid = _alpha_dyadic_grid(points)
    grid === nothing && return false
    ranks, steps, _ = grid
    radii = _alpha_grid_diameters(steps)
    edges, triangles, tetrahedra = dicts[2], dicts[3], dicts[4]
    # In a Cartesian Delaunay cell, every varying axis fixes the nearest
    # common Voronoi point at that axis's midpoint. Retain Qhull's exact
    # local simplices, including flat tetrahedra.
    @inbounds for face in eachcol(triangulation)
        simplex = NTuple{4,I}(face)
        positions = ntuple(i -> ranks[simplex[i]], Val(4))
        low = reduce((a, b) -> min.(a, b), positions)
        high = reduce((a, b) -> max.(a, b), positions)
        any(>(1), high - low) && return _alpha_discard_partial_grades!(edges, triangles, tetrahedra)
        corners = map(position -> _alpha_corner_index(position, low), positions)
        tetrahedra[index(simplex)] = _alpha_cartesian_grade(radii, corners)
        for i in 1:4
            vertices = TupleTools.deleteat(simplex, i)
            local_corners = TupleTools.deleteat(corners, i)
            get!(triangles, index(vertices), _alpha_cartesian_grade(radii, local_corners))
            for j in (i + 1):4
                grade = radii[(corners[i] ⊻ corners[j]) + 1]
                get!(edges, index((simplex[i], simplex[j])), grade)
            end
        end
    end
    return true
end

_alpha_cartesian_grades!(dicts, triangulation, points) = false

const _ALPHA_GRID_TRIANGLES = ((1, 2), (1, 4), (2, 4), (1, 2, 3, 4, 5, 6))
const _ALPHA_GRID_PATHS = ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6))

@inline _alpha_grid_id(ids) = index(TupleTools.sort(ids; rev=true))

@inline _alpha_grid_diameter(diameters::NTuple{8,Float64}, site, mask) = diameters[mask + 1]

@inline function _alpha_grid_diameter(gaps::NTuple{3,Vector{Float64}}, site, mask)
    edges = SVector(ntuple(Val(3)) do d
        @inbounds return isodd(mask >>> (d - 1)) ? gaps[d][site[d]] : 0.0
    end)
    squared = sum(abs2, edges)
    return floatmin(Float64) <= squared < Inf ? sqrt(squared) : hypot(edges...)
end

function _alpha_rectilinear_gaps(coordinates)
    all(axis -> all(isfinite, axis), coordinates) ||
        throw(ArgumentError("cartesian Alpha requires finite grid coordinates"))
    gaps = map(diff, coordinates)
    isfinite(hypot(map(maximum, gaps)...)) ||
        throw(ArgumentError("cartesian Alpha cell diameters must be finite"))
    return gaps
end

function _alpha_grid_simplices(points::Vector{SVector{3,Float64}}, ::Type{I}) where {I}
    grid = _alpha_cartesian_grid(points)
    grid === nothing && throw(ArgumentError("cartesian Alpha requires a complete 3D grid"))
    ranks, shape, coordinates = grid
    all(>(1), shape) || throw(ArgumentError("cartesian Alpha requires two or more coordinates per axis"))
    steps = _alpha_dyadic_steps(coordinates, shape)
    diameters = steps === nothing ? _alpha_rectilinear_gaps(coordinates) : _alpha_grid_diameters(steps)
    return _alpha_grid_simplices(ranks, shape, diameters, I)
end

function _alpha_grid_simplices(ranks, shape, diameters, ::Type{I}) where {I}
    n = length(ranks)
    index_overflow_check(ntuple(i -> I(n - i + 1), Val(4)))
    sites = Array{I,3}(undef, shape)
    @inbounds for i in eachindex(ranks)
        sites[ranks[i]...] = I(i)
    end
    dicts = [Dict{I,Float64}() for _ in 1:4]
    vertices, edges, triangles, tetrahedra = dicts
    sizehint!(vertices, n)
    for v in I(1):I(n)
        vertices[v] = 0.0
    end

    # Every simplex in the Freudenthal triangulation is a chain of corners.
    # Its minimum corner and the axes varied by its maximum corner determine
    # a unique grid face. The sphere with that diagonal as its diameter is
    # empty because no other coordinate level lies between adjacent levels.
    offsets = ntuple(Val(8)) do i
        mask = i - 1
        CartesianIndex(mask & 1, (mask >> 1) & 1, mask >> 2)
    end
    counts = map(delta -> prod(shape .- Tuple(delta)), offsets)
    sizehint!(edges, sum(Base.tail(counts)))
    sizehint!(triangles, 2 * (counts[4] + counts[6] + counts[7]) + 6counts[8])
    sizehint!(tetrahedra, 6counts[8])
    @inbounds for mask in 1:7
        delta = offsets[mask + 1]
        for site in CartesianIndices(shape .- Tuple(delta))
            endpoints = (sites[site], sites[site + delta])
            edges[_alpha_grid_id(endpoints)] = _alpha_grid_diameter(diameters, site, mask)
        end
    end
    @inbounds for (mask, middle) in zip((3, 5, 6, 7), _ALPHA_GRID_TRIANGLES)
        delta = offsets[mask + 1]
        for site in CartesianIndices(shape .- Tuple(delta))
            a, b = sites[site], sites[site + delta]
            grade = _alpha_grid_diameter(diameters, site, mask)
            for mid in middle
                triangles[_alpha_grid_id((a, sites[site + offsets[mid + 1]], b))] = grade
            end
        end
    end
    @inbounds for site in CartesianIndices(shape .- 1)
        a, b = sites[site], sites[site + offsets[8]]
        grade = _alpha_grid_diameter(diameters, site, 7)
        for (first, second) in _ALPHA_GRID_PATHS
            c, d = sites[site + offsets[first + 1]], sites[site + offsets[second + 1]]
            tetrahedra[_alpha_grid_id((a, c, d, b))] = grade
        end
    end
    return dicts
end

_alpha_grid_simplices(_, _) =
    throw(ArgumentError("cartesian Alpha requires a complete 3D grid"))


function _alpha_fused_grades!(
    dicts::Vector{Dict{I,Float64}}, triangulation, points::Vector{SVector{3,Float64}}
) where {I}
    size(triangulation, 1) == 4 || return false
    radii = Vector{Float64}(undef, size(triangulation, 2))
    # Flat and ill-conditioned cells still need the general closure rules.
    @inbounds for (i, face) in enumerate(eachcol(triangulation))
        simplex = NTuple{4,I}(face)
        sphere = _alpha_tetra_sphere(points[SVector(simplex)])
        sphere === nothing && return false
        radii[i] = sphere[2]
    end
    edges, triangles, tetrahedra = dicts[2], dicts[3], dicts[4]
    @inbounds for (i, face) in enumerate(eachcol(triangulation))
        simplex = NTuple{4,I}(face)
        radius = radii[i]
        tetrahedra[index(simplex)] = 2 * sqrt(radius)
        _alpha_facet_bounds!(triangles, points, simplex, radius)
    end
    # Keep the smallest cofacet bound for every face. A negative sign
    # means no cofacet has blocked the face's own circumcenter.
    for (id, bound) in triangles
        simplex = _vertices(id, Val(3))
        radius = abs(bound)
        if signbit(bound)
            _, intrinsic = circumcenter_radius2(points[SVector(simplex)])
            isfinite(intrinsic) || return _alpha_discard_partial_grades!(edges, triangles, tetrahedra)
            radius = min(radius, intrinsic)
        end
        _alpha_facet_bounds!(edges, points, simplex, radius)
        triangles[id] = 2 * sqrt(radius)
    end
    for (id, bound) in edges
        radius = abs(bound)
        if signbit(bound)
            a, b = _vertices(id, Val(2))
            intrinsic = 0.25 * sum(abs2, points[a] - points[b])
            isfinite(intrinsic) || return _alpha_discard_partial_grades!(edges, triangles, tetrahedra)
            radius = min(radius, intrinsic)
        end
        edges[id] = 2 * sqrt(radius)
    end
    return true
end

_alpha_fused_grades!(dicts, triangulation, points) = false

function _alpha_discard_partial_grades!(edges, triangles, tetrahedra)
    empty!(edges)
    empty!(triangles)
    empty!(tetrahedra)
    return false
end

_alpha_geometry(points) = points
_alpha_geometry(points::Vector{SVector{3,T}}) where {T<:Union{Float16,Float32}} =
    SVector{3,Float64}.(points)

function _alpha_geometry(points::Vector{SVector{3,T}}) where {T<:Integer}
    return all(p -> all(x -> Float64(x) == x, p), points) ? SVector{3,Float64}.(points) : points
end

_alpha_intrinsic_geometry(points) = points

function _alpha_intrinsic_geometry(points::Vector{SVector{3,Float64}})
    isempty(points) && return points
    for axis in 1:3
        fixed = first(points)[axis]
        isfinite(fixed) && all(p -> p[axis] == fixed, points) || continue
        a, b = axis == 1 ? (2, 3) : axis == 2 ? (1, 3) : (1, 2)
        return [SVector(p[a], p[b]) for p in points]
    end
    return points
end

_alpha_triangulation(points) = delaunay(to_matrix(points))

function _alpha_has_missing_sites(points, triangulation)
    present = falses(length(points))
    for i in triangulation
        present[i] = true
    end
    all(present) && return false
    represented = Set(points[i] for i in eachindex(points) if present[i])
    return any(p -> p ∉ represented, points)
end

function _alpha_triangulation(points::Vector{SVector{3,Float64}})
    isempty(points) && return delaunay(to_matrix(points))
    triangulation = delaunay(points)
    _alpha_has_missing_sites(points, triangulation) || return triangulation
    # QbB rescales the lifted coordinates, preserving the Delaunay problem
    # while improving the precision of the hull on thin clouds.
    scaled = try
        delaunay(points, "qhull d Qt QbB Qc Qz")
    catch e
        e isa ErrorException || rethrow()
        return triangulation
    end
    return _alpha_has_missing_sites(points, scaled) ? triangulation : scaled
end

# Normalize Qhull's columns and find the largest cell in one pass.
# The fixed-size tuples avoid a view and a dynamic sort for every cell.
function _alpha_sort_connectivity!(triangulation, ::Val{D}) where {D}
    if D in (3,4) && !isempty(triangulation)
        largest = ntuple(_ -> typemin(eltype(triangulation)), Val(D))
        @inbounds for j in axes(triangulation, 2)
            vertices = TupleTools.sort(ntuple(i -> triangulation[i,j], Val(D)); rev=true)
            for i in 1:D
                triangulation[i,j] = vertices[i]
            end
            largest = max(largest, vertices)
        end
        return largest
    end
    for simplex in eachcol(triangulation)
        sort!(simplex; rev=true, alg=InsertionSort)
    end
    return Tuple(maximum(eachcol(triangulation)))
end

function _fix_dim!(dicts, threshold, ::Val{D}, verbose) where {D}
    for (idx, birth) in dicts[D + 1]
        if D > 1
            σ = _vertices(idx, Val(D + 1))
            for i in 1:(D + 1)
                τ = TupleTools.deleteat(σ, i)
                τ_idx = index(τ)
                dicts[D][τ_idx] = min(dicts[D][τ_idx], birth)
            end
        end
        dicts[D + 1][idx] = 2 * √birth
    end
end

_alpha_radius(points) = radius(points)

function _alpha_box_radius(points::Vector{SVector{D,Float64}}, metric) where {D}
    lo = hi = first(points)
    @inbounds for p in points
        lo = min.(lo, p)
        hi = max.(hi, p)
    end
    varying = 0
    for d in 1:D
        lo[d] == hi[d] || (varying |= 1 << (d - 1))
    end
    required = 0
    for code in 0:(1 << D)-1
        iszero(code & ~varying) && (required |= 1 << code)
    end
    corners = 0
    for p in points
        code = _alpha_box_corner(p, lo, hi)
        code < 0 && continue
        corners |= 1 << code
        corners == required && break
    end
    corners == required || return nothing
    # The observed opposite corner is farthest in every coordinate.
    # Its computed distance bounds that to every site in the box.
    best = Inf
    for p in points
        farthest = ifelse.(abs.(p - lo) .>= abs.(p - hi), lo, hi)
        best = min(best, metric(p, farthest))
    end
    return best
end

@inline function _alpha_box_corner(point, lo, hi)
    code = 0
    @inbounds for d in eachindex(point)
        point[d] == lo[d] && continue
        point[d] == hi[d] || return -1
        code |= 1 << (d - 1)
    end
    return code
end

function _alpha_radius(points::Vector{SVector{D,Float64}}) where {D}
    (isempty(points) || !all(p -> all(isfinite, p), points)) && return radius(points)
    metric = Euclidean(1e-12)
    if D in (2, 3) && length(points) >= 1024
        boxed = _alpha_box_radius(points, metric)
        boxed === nothing || return boxed
    end
    best = Inf
    witness = first(points)
    for p in points
        # A single point at least as far as best rules out a smaller radius.
        # The last farthest point often rules out the next center as well.
        farthest = metric(p, witness)
        farthest >= best && continue
        for q in points
            distance = metric(p, q)
            if distance > farthest
                farthest = distance
                witness = q
                distance >= best && break
            end
        end
        best = min(best, farthest)
    end
    return best
end

"""
    alpha_simplices(points[, verbose])

Collect all simplices and their birth times in alpha filtration.

Based on https://github.com/scikit-tda/cechmate/blob/master/cechmate/filtrations/alpha.py
"""
function alpha_simplices(points, threshold, verbose, ::Type{I}) where {I}
    @prog_print verbose "Building triangulation... "
    geometry = _alpha_intrinsic_geometry(_alpha_geometry(points))
    triangulation = _alpha_triangulation(geometry)
    largest = _alpha_sort_connectivity!(triangulation, Val(size(triangulation, 1)))
    @prog_println verbose "done."

    largest_face = I.(largest)
    index_overflow_check(largest_face)

    dim = length(points[1])
    dicts = [Dict{I,Float64}() for _ in 0:dim]
    sizehint!(dicts[1], length(points))
    if size(triangulation, 1) == 4
        # Interior faces appear twice, while Euler incidence bounds put
        # the edges near the tetrahedron count plus the number of vertices.
        cells = size(triangulation, 2)
        sizehint!(dicts[2], cells + length(points))
        sizehint!(dicts[3], 2cells)
        sizehint!(dicts[4], cells)
    end

    # Build the filtration
    for i in 1:length(points)
        dicts[1][i] = 0.0
    end
    if !verbose && length(points) >= 8192
        _alpha_cartesian_grades!(dicts, triangulation, geometry) && return dicts
        _alpha_fused_grades!(dicts, triangulation, geometry) && return dicts
    end
    !verbose && _alpha_highdim_grades!(dicts, triangulation, geometry) && return dicts
    _alpha_build_grades!(dicts, triangulation, geometry, verbose)
    if verbose
        progbar = Progress(dim; desc="Fixing birth times...     ")
    end
    # Make sure all simplices are born after their facets and sqrt the birth times.
    for d in dim:-1:1
        _fix_dim!(dicts, threshold, Val(d), verbose)
        verbose && next!(progbar)
    end

    return dicts
end

"""
    Alpha{I, P<:SVector} <: AbstractFiltration{I, Float64}

`Alpha` filtrations are filtrations of the Delaunay complex.

They have much fewer simplices than `Rips`, so they are efficient even with large datasets,
as long as their dimensionality is low.  What "low" means depends on the data, but this is
definitely a good choice for 3D or lower. For high dimensional data, filtration construction
may take a long time.

!!! note
    Unlike most implementations, this one uses circumdiameters instead of
    circumradii. This makes the scale of the results comparable to `Rips`. If you need
    radius based values, divide your data or the resulting interval endpoints by 2.

!!! warning
    This filtration uses [MiniQhull.jl](https://github.com/gridap/MiniQhull.jl). Please see
    the installation instructions if constructions cause errors. MiniQhull currently has
    problems running on Windows. See [this
    issue](https://github.com/gridap/MiniQhull.jl/issues/5) for more info.

# Constructors

* `Alpha(points; threshold, verbose, triangulation=:qhull)`: `points` should be a vector of
  `Tuple`s, `SVector`s or similar. For a complete, axis-aligned 3D grid, pass
  `triangulation=:cartesian` to build its Freudenthal triangulation directly. This requires
  at least two distinct finite coordinates per axis, complete occupancy, and finite
  cell diameters. Spacing may vary along and between axes. The two triangulations can
  give different simplex locations and cycle representatives for the same intervals.
* `Alpha{I}(args...)`: `I` sets the size of integer used to represent simplices. Try using
  `I=Int128` if construction complains about overflow.

# Reference

Edelsbrunner, H. (1993, July). The union of balls and its dual shape. [In Proceedings of the
ninth annual symposium on Computational geometry
(pp. 218-231)](https://dl.acm.org/doi/abs/10.1145/160985.161139).

# Example

```jldoctest
julia> data = [(sin(t), cos(t), (t - π)^2) for t in range(0, 2π, length=101)[1:end-1]];

julia> alpha = Alpha(data)
Alpha{Int64, Float64}(nv=100)

julia> rips = Rips(data)
Rips{Int64, Float64}(nv=100, sparse=false)

julia> length(TDARipserer.edges(alpha))
197

julia> length(TDARipserer.edges(rips))
3613

julia> sort(ripserer(alpha)[2], by=persistence)[end]
[0.375, 2.01) with:
 birth_simplex: Simplex{1, Float64, Int64}
 death_simplex: Simplex{2, Float64, Int64}

julia> sort(ripserer(rips)[2], by=persistence)[end]
[0.375, 2.01) with:
 birth_simplex: Simplex{1, Float64, Int64}
 death_simplex: Simplex{2, Float64, Int64}
```
"""
struct Alpha{I,P<:SVector} <: AbstractCustomFiltration{I,Float64}
    dicts::Vector{Dict{I,Float64}}
    adj::SparseMatrixCSC{Bool,Int}
    threshold::Float64
    points::Vector{P}
end
function Alpha{I}(points; threshold=nothing, verbose=false, triangulation=:qhull) where {I}
    pts = SVector.(points)
    threshold = isnothing(threshold) ? 2 * _alpha_radius(pts) : threshold
    dicts = if triangulation === :qhull
        alpha_simplices(pts, threshold, verbose, I)
    elseif triangulation === :cartesian
        _alpha_grid_simplices(_alpha_geometry(pts), I)
    else
        throw(ArgumentError("triangulation must be :qhull or :cartesian"))
    end
    adj = _alpha_adjacency_matrix(dicts)
    return Alpha{I,eltype(pts)}(dicts, adj, threshold, pts)
end
function Alpha(points; kwargs...)
    return Alpha{Int}(points; kwargs...)
end

adjacency_matrix(alpha::Alpha) = alpha.adj
simplex_dicts(alpha::Alpha) = alpha.dicts
threshold(alpha::Alpha) = alpha.threshold

function _next_matrix_columns(alpha::Alpha, _, ::Type{S}) where {D,S<:Simplex{D}}
    D ≤ dim(alpha) || return S[]
    limit = threshold(alpha)
    # Stream columns into the reduced and cleared vectors in dictionary order.
    return (S(i, b) for (i, b) in simplex_dicts(alpha)[D + 1] if b ≤ limit)
end

struct AlphaDist{A} <: AbstractMatrix{Float64}
    alpha::A
end

Base.size(ad::AlphaDist) = (nv(ad.alpha), nv(ad.alpha))
function Base.getindex(ad::AlphaDist, i::Integer, j::Integer)
    return Euclidean()(ad.alpha.points[i], ad.alpha.points[j])
end

distance_matrix(alpha::Alpha) = AlphaDist(alpha)

struct _AlphaTriangleIncidence{I}
    slots::Dict{I,Int32}
    offsets::Vector{Int32}
    triangles::Vector{Simplex{2,Float64,I}}
    signed_rows::Vector{Int32}
end

@inline function _alpha_signed_triangle(incidence, row)
    @inbounds triangle = incidence.triangles[abs(row)]
    return row > 0 ? triangle : -triangle
end

_implicit_facet(::_AlphaTriangleIncidence, _) = nothing

function _indexed_coboundary(incidence::_AlphaTriangleIncidence, _, edge::Simplex{1})
    slot = incidence.slots[index(edge)]
    @inbounds begin
        first, last = incidence.offsets[slot], incidence.offsets[slot + 1] - 1
        return (_alpha_signed_triangle(incidence, incidence.signed_rows[i]) for i in first:last)
    end
end

struct _AlphaRankedIncidence{C<:AbstractVector{<:Simplex}}
    offsets::Vector{Int32}
    cofaces::C
    order::Vector{Int}
    rows::Vector{Int32}
end

struct _AlphaIncidenceWorkspace{I}
    sizes::Vector{Int}
    slots::Dict{I,Int32}
    counts::Vector{Int32}
    offsets::Vector{Int32}
    facets::Vector{Int32}
    rows::Vector{Int32}
    cofaces::Vector{Simplex{0,Float64,I}}
    keys::Vector{UInt64}
    order::Vector{Int}
end

function _AlphaIncidenceWorkspace(alpha::Alpha{I}, last_degree) where {I}
    limit = threshold(alpha)
    dicts = simplex_dicts(alpha)
    sizes = [limit == Inf ? length(dicts[d + 1]) : count(<=(limit), values(dicts[d + 1]))
             for d in 1:(last_degree + 1)]
    columns = maximum(view(sizes, 1:last_degree))
    cofaces = maximum(view(sizes, 2:(last_degree + 1)))
    incidences = maximum(d -> (d + 2) * sizes[d + 1], 1:last_degree)
    return _AlphaIncidenceWorkspace(
        sizes, sizehint!(Dict{I,Int32}(), columns), Vector{Int32}(undef, columns),
        Vector{Int32}(undef, columns + 1), Vector{Int32}(undef, incidences),
        Vector{Int32}(undef, incidences), Vector{Simplex{0,Float64,I}}(undef, cofaces),
        Vector{UInt64}(undef, cofaces), Vector{Int}(undef, cofaces),
    )
end

function _initial_alpha_context(alpha::Alpha{I}, columns, default) where {I<:Union{Int,Int128}}
    incidence = _alpha_triangle_incidence(alpha, columns, Val(false))
    return isnothing(incidence) ? default : incidence
end

function _alpha_coface_order(cofaces)
    n = length(cofaces)
    n < 32_768 && return sortperm(cofaces)
    return _alpha_coface_order!(cofaces, Vector{UInt64}(undef, n), Vector{Int}(undef, n))
end

function _alpha_coface_order!(cofaces, keys, order)
    n = length(cofaces)
    resize!(order, n)
    n < 32_768 && return sortperm!(order, cofaces)
    # Pack the grade prefix and the simplex position in one word.
    mask = UInt64(nextpow(2, n) - 1)
    sign_bit = UInt64(1) << 63
    resize!(keys, n)
    @inbounds for i in eachindex(cofaces)
        grade = birth(cofaces[i])
        bits = reinterpret(UInt64, iszero(grade) ? 0.0 : grade)
        ordered = iszero(bits & sign_bit) ? bits ⊻ sign_bit : ~bits
        keys[i] = (ordered & ~mask) | UInt64(i - 1)
    end
    sort!(keys)
    @inbounds for i in eachindex(keys)
        order[i] = Int(keys[i] & mask) + 1
    end
    # Refine every tied prefix using the full grade and the simplex ID.
    i = 1
    @inbounds while i <= n
        key = keys[i] & ~mask
        last = i
        while last < n && (keys[last + 1] & ~mask) == key
            last += 1
        end
        if i != last
            sort!(view(order, i:last); lt=(a, b) -> isless(cofaces[a], cofaces[b]))
        end
        i = last + 1
    end
    return order
end

function _alpha_triangle_incidence(alpha::Alpha{I}, columns::Vector{Simplex{1,Float64,I}}, ranked) where {I}
    nv(alpha) >= 8192 && length(simplex_dicts(alpha)) >= 3 && !isempty(columns) || return nothing
    return _alpha_cofacet_incidence(alpha, columns, ranked)
end

function _alpha_cofacet_incidence(
    alpha::Alpha{I}, columns::Vector{Simplex{D,Float64,I}}, ::Val{Ranked}, workspace=nothing,
) where {I,D,Ranked}
    by_id = simplex_dicts(alpha)[D + 2]
    length(columns) < typemax(Int32) && length(by_id) < typemax(Int32) ÷ (D + 2) || return nothing
    Ranked && length(by_id) >= _CUBICAL_PIVOT_TREE_LIMIT && return nothing
    slots = isnothing(workspace) ? sizehint!(Dict{I,Int32}(), length(columns)) : empty!(workspace.slots)
    if isnothing(workspace)
        counts = zeros(Int32, length(columns))
        offsets = Vector{Int32}(undef, length(columns) + 1)
        cofaces = sizehint!(Simplex{D + 1,Float64,I}[], length(by_id))
        incidence = sizehint!(NTuple{D + 2,Int32}[], length(by_id))
    else
        counts = fill!(resize!(workspace.counts, length(columns)), Int32(0))
        offsets = resize!(workspace.offsets, length(columns) + 1)
        capacity = workspace.sizes[D + 1]
        # Simplex dimensions have the same storage layout. Next-degree
        # columns and interval metadata hold values from the current view.
        cofaces = reinterpret(Simplex{D + 1,Float64,I}, resize!(workspace.cofaces, capacity))
        incidence = reinterpret(NTuple{D + 2,Int32}, resize!(workspace.facets, (D + 2) * capacity))
    end
    for (slot, column) in enumerate(columns)
        slots[index(column)] = slot
    end
    source = if Ranked
        by_id
    else
        # Decreasing cofacet IDs match the vertex order of SparseCoboundary.
        ids = sort!(collect(keys(by_id)); rev=true)
        ((id, by_id[id]) for id in ids)
    end
    limit = threshold(alpha)
    kept = 0
    @inbounds for (id, grade) in source
        grade <= limit || continue
        vertices = _vertices(id, Val(D + 2))
        facets = map(face -> get(slots, face, Int32(0)), _alpha_facet_ids(vertices))
        # Ranked cofaces also supply the columns for the next degree.
        !Ranked && all(iszero, facets) && continue
        coface = Simplex{D + 1,Float64,I}(id, grade)
        if isnothing(workspace)
            push!(cofaces, coface)
            push!(incidence, facets)
        else
            kept += 1
            cofaces[kept] = coface
            incidence[kept] = facets
        end
        for slot in facets
            iszero(slot) || (counts[slot] += 1)
        end
    end
    isnothing(workspace) || resize!(workspace.cofaces, kept)
    offset = Int32(1)
    @inbounds for i in eachindex(counts)
        offsets[i] = offset
        offset += counts[i]
        counts[i] = offsets[i]
    end
    offsets[end] = offset
    rows = isnothing(workspace) ? Vector{Int32}(undef, offset - 1) : resize!(workspace.rows, offset - 1)
    order = if !Ranked
        eachindex(cofaces)
    elseif isnothing(workspace)
        _alpha_coface_order(cofaces)
    else
        _alpha_coface_order!(cofaces, workspace.keys, workspace.order)
    end
    @inbounds for (row, coface) in enumerate(order)
        for (local_face, slot) in enumerate(incidence[coface])
            iszero(slot) && continue
            position = counts[slot]
            rows[position] = !Ranked && local_face == 2 ? -row : row
            counts[slot] = position + 1
        end
    end
    if Ranked
        return _AlphaRankedIncidence(offsets, cofaces, order, rows)
    else
        return _AlphaTriangleIncidence(slots, offsets, cofaces, rows)
    end
end

function _try_ranked_alpha_h1!(
    result, filtration::Alpha{I}, columns, cutoff, dim_max, reps,
) where {I<:Union{Int,Int128}}
    cutoff >= 0 && !_reps(reps, 1) || return false
    if dim_max != 1 && !(dim_max == 2 &&
            _can_reduce_alpha_dually(filtration, cutoff, false, _reps(reps, 2)))
        return false
    end
    incidence = _alpha_triangle_incidence(filtration, columns, Val(true))
    isnothing(incidence) && return false
    reduction = _reduce_ranked_alpha_columns(filtration, columns, incidence, cutoff)
    isnothing(reduction) && return false
    first, pivots = reduction
    if dim_max == 1
        push!(result, first)
    else
        remaining = _remaining_alpha_columns(incidence, pivots)
        top = _alpha_dual_diagram(filtration, cutoff, remaining)
        isnothing(top) && return false
        push!(result, first, top)
    end
    return true
end

function _remaining_alpha_columns(incidence, pivots)
    cofaces, order = incidence.cofaces, incidence.order
    return [cofaces[order[rank]] for rank in reverse(eachindex(order)) if iszero(pivots[rank])]
end

function _reduce_ranked_alpha_columns(filtration, columns, incidence, cutoff)
    cofaces, order = incidence.cofaces, incidence.order
    offsets, rows = incidence.offsets, incidence.rows
    pivots = zeros(Int32, length(order))
    tree = _CubicalPivotTree(length(order), Val(false))
    tails = UInt32[]
    starts = Int[1]
    intervals = PersistenceInterval[]
    @inbounds for (slot, column) in enumerate(columns)
        first, last = offsets[slot], offsets[slot + 1] - Int32(1)
        pivot = first <= last ? Int(rows[first]) : 0
        if !iszero(pivot)
            if iszero(pivots[pivot])
                # Keep a reference to the original support when it needs no reduction.
                pivots[pivot] = -slot
            else
                for i in first:last
                    _flip_cubical_row!(tree, Int(rows[i]))
                end
                while !iszero(pivot)
                    source = pivots[pivot]
                    _flip_cubical_row!(tree, pivot)
                    if iszero(source)
                        pivots[pivot] = _store_cubical_tail!(tails, starts, tree, pivot)
                        # Limit explicit fill-in and fall back to implicit chains if needed.
                        length(tails) <= length(rows) || return nothing
                        break
                    elseif source < 0
                        other = -source
                        for i in (offsets[other] + Int32(1)):(offsets[other + 1] - Int32(1))
                            _flip_cubical_row!(tree, Int(rows[i]))
                        end
                    elseif source < _CUBICAL_PIVOT_TREE_LIMIT
                        for i in starts[source]:(starts[source + 1] - 1)
                            _apply_cubical_tail_entry!(tree, tails[i])
                        end
                    elseif source > _CUBICAL_PIVOT_TREE_LIMIT
                        _flip_cubical_row!(tree, Int(source) - _CUBICAL_PIVOT_TREE_LIMIT)
                    end
                    pivot = _first_cubical_row(tree, pivot)
                end
            end
        end
        death_simplex = iszero(pivot) ? nothing : cofaces[order[pivot]]
        start = birth(column)
        stop = isnothing(death_simplex) ? Inf : birth(death_simplex)
        if stop - start > cutoff
            push!(intervals, PersistenceInterval(start, stop, (; birth_simplex=column, death_simplex)))
        end
    end
    diagram = _backend_diagram(filtration, Mod{2}, dim(eltype(columns)), intervals)
    return postprocess_diagram(filtration, diagram), pivots
end

function _try_ranked_alpha_highdim!(
    result, filtration::Alpha{I,<:SVector{N}}, columns, cutoff, dim_max, reps,
) where {I<:Union{Int,Int128},N}
    4 <= N <= 6 && 1 <= dim_max < N && cutoff >= 0 || return false
    any(d -> _reps(reps, d), 1:dim_max) && return false
    dicts = simplex_dicts(filtration)
    # Bound the number of stored incidences before reducing any degree.
    last_indexed = min(dim_max, N - 2)
    for d in 1:last_indexed
        length(dicts[d + 2]) < _CUBICAL_PIVOT_TREE_LIMIT ÷ (d + 2) || return false
    end
    workspace = last_indexed > 1 ? _AlphaIncidenceWorkspace(filtration, last_indexed) : nothing
    diagrams = PersistenceDiagram[]
    for d in 1:dim_max
        if d == N - 1
            top = _alpha_dual_diagram(filtration, cutoff, columns)
            isnothing(top) && return false
            push!(diagrams, top)
        else
            incidence = _alpha_cofacet_incidence(filtration, columns, Val(true), workspace)
            isnothing(incidence) && return false
            reduction = _reduce_ranked_alpha_columns(filtration, columns, incidence, cutoff)
            isnothing(reduction) && return false
            diagram, pivots = reduction
            push!(diagrams, diagram)
            d < dim_max && (columns = _remaining_alpha_columns(incidence, pivots))
        end
    end
    append!(result, diagrams)
    return true
end

@inline function _alpha_dual_root!(parents, cell)
    @inbounds while !iszero(cell) && parents[cell] != cell
        parent = parents[cell]
        if !iszero(parent)
            parents[cell] = parents[parent]
        end
        cell = parent
    end
    return cell
end

@inline _alpha_facet_ids(::Tuple{}) = ()

@inline function _alpha_facet_ids(vertices::Tuple{I,Vararg{I}}) where {I}
    n = length(vertices)
    if n >= 5
        terms = _alpha_facet_terms(Base.tail(vertices))
        rank = one(I) + +(terms...)
        return _alpha_adjacent_facet_ids(vertices, terms, rank)
    end
    return ntuple(i -> index(TupleTools.deleteat(vertices, i)), Val(n))
end

@inline _alpha_facet_terms(::Tuple{}) = ()

@inline function _alpha_facet_terms(vertices::Tuple{I,Vararg{I}}) where {I}
    term = _binomial(first(vertices) - one(I), Val(length(vertices)))
    return (term, _alpha_facet_terms(Base.tail(vertices))...)
end

@inline _alpha_adjacent_facet_ids(::Tuple{I}, ::Tuple{}, rank::I) where {I} = (rank,)

# Facets omitting consecutive vertices differ at only one position. Reuse the
# term from the initial facet for the vertex that leaves that position.
@inline function _alpha_adjacent_facet_ids(vertices::NTuple{N,I}, terms, rank::I) where {N,I}
    increment = _binomial(vertices[1] - one(I), Val(N - 1)) - first(terms)
    return (rank, _alpha_adjacent_facet_ids(Base.tail(vertices), Base.tail(terms), rank + increment)...)
end

@inline function _alpha_facet_ids(vertices::NTuple{3})
    a, b, c = vertices
    return (index((b, c)), index((a, c)), index((a, b)))
end

@inline function _alpha_facet_ids(vertices::NTuple{4})
    a, b, c, d = vertices
    return (index((b, c, d)), index((a, c, d)), index((a, b, d)), index((a, b, c)))
end

function _alpha_dual_incidence(
    filtration::Alpha{I}, columns::AbstractVector{Simplex{D,Float64,I}},
) where {I,D}
    cofaces = simplex_dicts(filtration)[D + 2]
    max(length(cofaces), length(columns)) < typemax(Int32) || return nothing
    ids = Dict{I,Int32}()
    sizehint!(ids, length(columns))
    for (i, column) in enumerate(columns)
        ids[index(column)] = i
    end
    rows = Simplex{D + 1,Float64,I}[]
    sizehint!(rows, length(cofaces))
    first, second = zeros(Int32, length(columns)), zeros(Int32, length(columns))
    limit = threshold(filtration)
    @inbounds for (id, grade) in cofaces
        grade <= limit || continue
        push!(rows, Simplex{D + 1,Float64,I}(id, grade))
        vertices = _vertices(id, Val(D + 2))
        for face in _alpha_facet_ids(vertices)
            i = get(ids, face, Int32(0))
            iszero(i) && continue
            if iszero(first[i])
                first[i] = length(rows)
            elseif iszero(second[i])
                second[i] = length(rows)
            else
                return nothing
            end
        end
    end
    return rows, first, second
end

function _can_reduce_alpha_dually(
    filtration::Alpha{I,<:SVector{3}}, cutoff, verbose, reps
) where {I<:Union{Int,Int128}}
    return !verbose && !reps && cutoff >= 0 && length(filtration.points) >= 8192 &&
           !isempty(simplex_dicts(filtration)[4])
end

function _terminal_alpha_diagram(
    matrix::CoboundaryMatrix{true,Mod{2},F}, cutoff, verbose, reps
) where {I<:Union{Int,Int128},N,F<:Alpha{I,<:SVector{N}}}
    3 <= N <= 6 && dim(matrix) == N - 2 || return nothing
    filtration = matrix.filtration
    eligible = if N == 3
        _can_reduce_alpha_dually(filtration, cutoff, verbose, reps)
    else
        !verbose && !reps && cutoff >= 0 && !isempty(simplex_dicts(filtration)[N + 1])
    end
    eligible || return nothing

    columns = [face for face in _next_matrix_columns(filtration, (), Simplex{N - 1,Float64,I})
               if !haskey(matrix.reduced, face)]
    sort!(columns; rev=true)
    diagram = _alpha_dual_diagram(filtration, cutoff, columns)
    if N == 3 && isnothing(diagram)
        # The fallback stores coefficient bits alongside tetrahedron indices.
        index_overflow_check(filtration, Mod{2}, 2)
    end
    return diagram
end

function _alpha_dual_diagram(filtration::Alpha, cutoff, columns)
    isempty(columns) && return nothing
    incidence = _alpha_dual_incidence(filtration, columns)
    isnothing(incidence) && return nothing
    rows, first, second = incidence
    # The reverse sweep pairs a face with the earlier surviving coface,
    # which is the pivot the column reducer would pick.
    parents = collect(Int32(1):Int32(length(rows)))
    intervals = PersistenceInterval[]
    @inbounds for (i, column) in enumerate(columns)
        a = _alpha_dual_root!(parents, first[i])
        b = _alpha_dual_root!(parents, second[i])
        death_simplex = if a == b
            nothing
        else
            # Keep the later row, or the exterior if the edge reaches it.
            if iszero(a) || (!iszero(b) && isless(rows[b], rows[a]))
                a, b = b, a
            end
            parents[a] = b
            rows[a]
        end
        start = birth(column)
        stop = isnothing(death_simplex) ? Inf : birth(death_simplex)
        if stop - start > cutoff
            push!(intervals, PersistenceInterval(start, stop, (; birth_simplex=column, death_simplex)))
        end
    end
    diagram = PersistenceDiagram(sort!(intervals; by=persistence);
        threshold=Float64(threshold(filtration)), dim=dim(eltype(columns)), field=Mod{2}, filtration)
    return postprocess_diagram(filtration, diagram)
end
