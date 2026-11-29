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
    # A triangle can occur in multiple tetrahedra. Mark its first visit in
    # the sign bit of its nonnegative squared radius and restore the grades
    # before the descending grade pass.
    deduplicate = D == 2 && size(triangulation, 1) > 3
    for face in eachcol(triangulation)
        for σ in IterTools.subsets(face, Val(D + 1))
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

function _alpha_tetrahedra!(dicts, triangulation, points, verbose)
    verbose && (progbar = Progress(size(triangulation, 2); desc="Collecting tetrahedra... "))
    I = eltype(triangulation)
    flat = Tuple{NTuple{4,I},Float64}[]
    tetrahedra, triangles = dicts[4], dicts[3]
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

function _alpha_flat_edge_grades!(dicts, points)
    # The midpoint of an edge can be blocked by a vertex across a flat
    # tetrahedron. Its Delaunay neighbors suffice to test Voronoi membership.
    graph = _adjacency_matrix(dicts)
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
    coordinates = to_matrix(points)
    triangulation = delaunay(coordinates)
    _alpha_has_missing_sites(points, triangulation) || return triangulation
    # QbB rescales the lifted coordinates, preserving the Delaunay problem
    # while improving the precision of the hull on thin clouds.
    scaled = try
        delaunay(coordinates, "qhull d Qt QbB Qc Qz")
    catch e
        e isa ErrorException || rethrow()
        return triangulation
    end
    return _alpha_has_missing_sites(points, scaled) ? triangulation : scaled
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

function _alpha_radius(points::Vector{SVector{D,Float64}}) where {D}
    (isempty(points) || !all(p -> all(isfinite, p), points)) && return radius(points)
    metric = Euclidean(1e-12)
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
    triangulation = I.(_alpha_triangulation(geometry))
    sort!.(eachcol(triangulation), rev=true, alg=InsertionSort)
    @prog_println verbose "done."

    largest_face = tuple(maximum(eachcol(triangulation))...)
    index_overflow_check(largest_face)

    dim = length(points[1])
    dicts = [Dict{I,Float64}() for _ in 0:dim]

    # Build the filtration
    for i in 1:length(points)
        dicts[1][i] = 0.0
    end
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

* `Alpha(points; threshold, verbose)`: `points` should be a vector of `Tuple`s, `SVector`s
  or similar.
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
function Alpha{I}(points; threshold=nothing, verbose=false) where {I}
    pts = SVector.(points)
    threshold = isnothing(threshold) ? 2 * _alpha_radius(pts) : threshold
    dicts = alpha_simplices(pts, threshold, verbose, I)
    adj = _adjacency_matrix(dicts)
    return Alpha{I,eltype(pts)}(dicts, adj, threshold, pts)
end
function Alpha(points; kwargs...)
    return Alpha{Int}(points; kwargs...)
end

adjacency_matrix(alpha::Alpha) = alpha.adj
simplex_dicts(alpha::Alpha) = alpha.dicts
threshold(alpha::Alpha) = alpha.threshold

struct AlphaDist{A} <: AbstractMatrix{Float64}
    alpha::A
end

Base.size(ad::AlphaDist) = (nv(ad.alpha), nv(ad.alpha))
function Base.getindex(ad::AlphaDist, i::Integer, j::Integer)
    return Euclidean()(ad.alpha.points[i], ad.alpha.points[j])
end

distance_matrix(alpha::Alpha) = AlphaDist(alpha)
