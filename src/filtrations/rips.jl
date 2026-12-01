"""
    AbstractRipsFiltration{I<:Signed, T} <: AbstractFiltration{I, T}

An abstract Vietoris-Rips filtration. Its subtypes can only overload
[`adjacency_matrix`](@ref) and get default implementations for the rest of the filtration
interface.

# Example

```jldoctest
julia> struct MyRips <: TDARipserer.AbstractRipsFiltration{Int, Float16} end

julia> TDARipserer.adjacency_matrix(::MyRips) = [0 1 1; 1 0 1; 1 1 0]

julia> ripserer(MyRips())
2-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 3-element 0-dimensional PersistenceDiagram
 0-element 1-dimensional PersistenceDiagram

```
"""
abstract type AbstractRipsFiltration{I<:Signed,T} <: AbstractFiltration{I,T} end

nv(rips::AbstractRipsFiltration) = size(adjacency_matrix(rips), 1)

function births(rips::AbstractRipsFiltration)
    adj = adjacency_matrix(rips)
    return view(adj, diagind(adj))
end

simplex_type(::Type{<:AbstractRipsFiltration{I,T}}, D) where {I,T} = Simplex{D,T,I}

function edges(rips::AbstractRipsFiltration)
    if issparse(adjacency_matrix(rips))
        _sparse_edges(rips)
    else
        _full_edges(rips)
    end
end

function _full_edges(rips::AbstractRipsFiltration)
    result = edge_type(rips)[]
    @inbounds for u in 1:nv(rips), v in (u + 1):nv(rips)
        sx = unsafe_simplex(rips, Val(1), (v, u))
        !isnothing(sx) && push!(result, sx)
    end
    return result
end

function _sparse_edges(rips::AbstractRipsFiltration)
    adj = adjacency_matrix(rips)
    result = edge_type(rips)[]
    rows = rowvals(adj)
    for u in 1:nv(rips)
        for i in nzrange(adj, u)
            v = rows[i]
            if v > u
                sx = unsafe_simplex(rips, Val(1), (v, u))
                !isnothing(sx) && push!(result, sx)
            end
        end
    end
    return result
end

@inline @propagate_inbounds function unsafe_simplex(
    ::Type{S}, rips::AbstractRipsFiltration{I,T}, vertices
) where {I,T,S<:Simplex}
    if dim(S) == 0
        vertex_birth = births(rips)[vertices[1]]
        return vertex_birth <= threshold(rips) ? S(vertices[1], vertex_birth) : nothing
    else
        adj = adjacency_matrix(rips)
        n = length(vertices)
        diameter = typemin(T)
        for i in 1:n, j in (i + 1):n
            e = adj[vertices[j], vertices[i]]
            (iszero(e) || e > threshold(rips)) && return nothing
            diameter = ifelse(e > diameter, e, diameter)
        end
        return S(index(vertices), diameter)
    end
end

@inline @propagate_inbounds function unsafe_cofacet(
    ::Type{S}, rips::AbstractRipsFiltration{I,T}, simplex, cofacet_vertices, new_vertex
) where {I,T,S<:Simplex}
    diameter = birth(simplex)
    adj = adjacency_matrix(rips)
    for v in cofacet_vertices
        v == new_vertex && continue
        # Even though this looks like a tight loop, v changes way more often than us, so
        # this is the faster order of indexing by new_vertex and v.
        e = adj[new_vertex, v]
        (iszero(e) || e > threshold(rips)) && return nothing
        diameter = ifelse(e > diameter, e, diameter)
    end
    return S(index(cofacet_vertices), diameter)
end

# This definition is used in SparseCoboundary
@inline @propagate_inbounds function unsafe_cofacet(
    ::Type{S}, rips::AbstractRipsFiltration{I}, simplex, cofacet_vertices, _, new_edges
) where {I,S<:Simplex}
    diameter = birth(simplex)
    for e in new_edges
        e > threshold(rips) && return nothing
        diameter = ifelse(e > diameter, e, diameter)
    end
    return S(index(cofacet_vertices), diameter)
end

function coboundary(
    rips::AbstractRipsFiltration, sx::AbstractSimplex, ::Val{A}=Val(true)
) where {A}
    if adjacency_matrix(rips) isa SparseMatrixCSC
        return SparseCoboundary{A}(rips, sx)
    else
        return Coboundary{A}(rips, sx)
    end
end

distance_matrix(rips::AbstractRipsFiltration) = adjacency_matrix(rips)

function _check_distance_matrix(dist::SparseMatrixCSC)
    n = LinearAlgebra.checksquare(dist)
    vals = nonzeros(dist)
    rows = rowvals(dist)
    for i in 1:n
        vertex_birth = dist[i, i]
        for j in nzrange(dist, i)
            i == rows[j] && continue
            edge_birth = vals[j]
            iszero(edge_birth) && throw(ArgumentError("zero edges in input matrix"))
            edge_birth < vertex_birth && throw(
                ArgumentError(
                    "edges with birth value lower than vertex births in input matrix"
                ),
            )
            edge_birth ≠ dist[i, rows[j]] &&
                throw(ArgumentError("input matrix not symmetric"))
        end
    end
end

function _check_distance_matrix(dist::AbstractMatrix)
    n = LinearAlgebra.checksquare(dist)
    for i in 1:n
        for j in (i + 1):n
            vertex_birth = max(dist[j, j], dist[i, i])
            edge_birth = dist[j, i]
            iszero(edge_birth) && throw(ArgumentError("zero edges in input matrix"))
            edge_birth < vertex_birth && throw(
                ArgumentError(
                    "edges with birth value lower than vertex births in input matrix"
                ),
            )
            edge_birth ≠ dist[i, j] && throw(ArgumentError("input matrix not symmetric"))
        end
    end
end

function _check_distance_matrix(dist::Matrix{T}) where {T<:Union{Float32,Float64}}
    n = LinearAlgebra.checksquare(dist)
    if all(i -> @inbounds(iszero(dist[i, i])), 1:n)
        _positive_symmetric_distances(dist, n) && return nothing
        return invoke(_check_distance_matrix, Tuple{AbstractMatrix}, dist)
    end
    # Keep both halves of each symmetric tile in cache.
    tile = 32
    @inbounds for j_start in 1:tile:n, i_start in 1:tile:j_start
        i_end = min(i_start + tile - 1, n)
        j_end = min(j_start + tile - 1, n)
        for j in j_start:j_end
            grade_j = dist[j, j]
            for i in i_start:min(i_end, j - 1)
                weight = dist[i, j]
                if iszero(weight) || weight < max(grade_j, dist[i, i]) || weight != dist[j, i]
                    # Use the original order to report the first invalid pair.
                    return invoke(_check_distance_matrix, Tuple{AbstractMatrix}, dist)
                end
            end
        end
    end
    return nothing
end

const _RIPS_DISTANCE_TILE_SIZE = 16
const _RIPS_DISTANCE_THREAD_COLUMNS = 32

function _positive_symmetric_distances(dist, n)
    if n < 4096 || Threads.nthreads() == 1
        return _positive_symmetric_distance_tiles(dist, n, 1, n)
    end
    columns = n < 8192 ? Val(_RIPS_DISTANCE_TILE_SIZE) : Val(_RIPS_DISTANCE_THREAD_COLUMNS)
    if n >= 8192 && Threads.nthreads() >= 4
        return _positive_symmetric_distance_quarters(dist, n, columns)
    end
    return _parallel_positive_symmetric_distances(dist, n, columns)
end

function _rips_triangle_quarters(entries, tile=1)
    # Each column adds one more pair, so split by area and align to whole tiles.
    area = entries ÷ 4
    return ntuple(i -> (isqrt(i * area) ÷ tile) * tile, Val(3))
end

function _positive_symmetric_distance_quarters(dist, n, columns::Val{ColumnTile}) where {ColumnTile}
    a, b, c = _rips_triangle_quarters(length(dist), ColumnTile)
    return @sync begin
        second = Threads.@spawn _positive_symmetric_distance_tiles(dist, n, a + 1, b, columns)
        third = Threads.@spawn _positive_symmetric_distance_tiles(dist, n, b + 1, c, columns)
        fourth = Threads.@spawn _positive_symmetric_distance_tiles(dist, n, c + 1, n, columns)
        first = _positive_symmetric_distance_tiles(dist, n, 1, a, columns)
        first & (fetch(second)::Bool) & (fetch(third)::Bool) & (fetch(fourth)::Bool)
    end
end

function _parallel_positive_symmetric_distances(dist, n, columns::Val{ColumnTile}) where {ColumnTile}
    # Each column checks the upper triangle, so equal column counts would
    # leave most of the work to the worker handling later columns.
    middle = (isqrt(length(dist) ÷ 2) ÷ ColumnTile) * ColumnTile
    right_task, left = @sync begin
        task = Threads.@spawn _positive_symmetric_distance_tiles(dist, n, middle + 1, n, columns)
        task, _positive_symmetric_distance_tiles(dist, n, 1, middle, columns)
    end
    return (fetch(right_task)::Bool) & left
end

# With zero vertex births, each upper-triangular distance must be positive
# and equal to its transpose. Accumulate failures across each tile so the
# inner loop can run without an early exit for each pair.
function _positive_symmetric_distance_tiles(
    dist, n, first_column, last_column, ::Val{ColumnTile}=Val(_RIPS_DISTANCE_TILE_SIZE)
) where {ColumnTile}
    row_tile = _RIPS_DISTANCE_TILE_SIZE
    @inbounds for j_start in first_column:ColumnTile:last_column
        j_end = min(j_start + ColumnTile - 1, last_column)
        for i_start in 1:row_tile:(j_end - 1)
            i_end = min(i_start + row_tile - 1, n)
            valid = true
            for j in j_start:j_end
                @simd for i in i_start:min(i_end, j - 1)
                    weight = dist[i, j]
                    valid &= (weight > 0) & (weight == dist[j, i])
                end
            end
            valid || return false
        end
    end
    return true
end

function _checked_rips_threshold(dists::AbstractMatrix{T}, threshold) where {T}
    _check_distance_matrix(dists)
    return isnothing(threshold) ? radius(dists) : T(threshold)
end

function _copy_rips_with_radius(dists::Matrix{T}, n) where {T}
    adj = similar(dists)
    level = T(Inf)
    @inbounds for j in 1:n
        largest = zero(T)
        @simd for i in 1:n
            weight = dists[i, j]
            adj[i, j] = weight
            largest = max(largest, abs(weight))
        end
        level = min(level, largest)
    end
    return adj, level
end

"""
    Rips{I, T} <: AbstractRipsFiltration{I, T}

This type represents a filtration of Vietoris-Rips complexes.

Diagonal items in the input matrix are treated as vertex birth times.

Zero values are not allowed due to how sparse matrices work in Julia. If you need zero birth
times, try offseting all values by a constant.

Threshold defaults to the radius of the input space. When using low `threshold`s, consider
using the `sparse=true` keyword argument. It will give the same result, but may be much
faster.

For Float32 and Float64 Euclidean point clouds (up to 16 dimensions) with an
explicit finite nonnegative threshold, set `radius_graph=true` to build the sparse
adjacency directly using a KD-tree. Large sparse clouds can use paired traversal
and direct sparse assembly, with tight subtree bounds in higher dimensions.
Edge weights are evaluated point by point and tested against the inclusive
threshold. Floating-point weights can differ from the matrix-based computation,
including when choosing a threshold from a previously computed distance matrix.
Set `radius_graph=:auto` to sample neighbour counts and use the KD-tree path
for sufficiently large, sparse clouds. `radius_graph=false` always uses the
pairwise path and is the default. If indexing is unavailable, the explicit
`true` mode uses the pairwise sparse path and `:auto` follows `sparse`.

# Constructors

* `Rips(distance_matrix; threshold=nothing)`
* `Rips(points; metric=Euclidean(1e-12), threshold=nothing, radius_graph=false)`
* `Rips{I}(args...)`: `I` sets the size of integer used to represent simplices.

# Examples

```jldoctest
julia> data = [(sin(t), cos(t)) for t in range(0, 2π, length=101)][1:end-1];

julia> ripserer(Rips(data))
2-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 100-element 0-dimensional PersistenceDiagram
 1-element 1-dimensional PersistenceDiagram

julia> ripserer(Rips(data, threshold=1.7))[2]
1-element 1-dimensional PersistenceDiagram:
 [0.0628, ∞)

julia> using Distances

julia> ripserer(Rips(data, metric=Cityblock()))[2]
1-element 1-dimensional PersistenceDiagram:
 [0.0888, 2.0)

```
"""
struct Rips{I,T,A<:AbstractMatrix{T}} <: AbstractRipsFiltration{I,T}
    adj::A
    threshold::T
end

function Rips{I}(
    dists::AbstractMatrix{T}; threshold=nothing, sparse=false, verbose=false
) where {I,T}
    if isnothing(threshold) && sparse === false && (T === Float32 || T === Float64) &&
            dists isa Matrix && size(dists, 1) >= 4096
        n = LinearAlgebra.checksquare(dists)
        if all(i -> @inbounds(iszero(dists[i, i])), 1:n)
            _check_distance_matrix(dists)
            adj, level = _copy_rips_with_radius(dists, n)
            return Rips{I,T,typeof(adj)}(adj, level)
        end
    end
    thresh = _checked_rips_threshold(dists, threshold)
    if sparse
        adj = SparseArrays.sparse(dists)
    else
        adj = copy(dists)
    end
    if issparse(adj)
        adj isa SparseMatrixCSC ||
            throw(ArgumentError("only SparseMatrixCSC sparse matrices supported"))
        SparseArrays.fkeep!(adj, (i, j, v) -> i == j || v ≤ thresh)
    end
    return Rips{I,T,typeof(adj)}(adj, thresh)
end
function Rips{I}(
    points::AbstractVector; metric=Euclidean(1e-12), threshold=nothing, sparse=false,
    radius_graph::Union{Bool,Symbol}=false, verbose=false
) where {I}
    if !allunique(points)
        @warn "points not unique"
        points = unique(points)
    end
    radius_graph in (false, true, :auto) ||
        throw(ArgumentError("radius_graph must be false, true, or :auto"))
    index_candidate = radius_graph === true || (radius_graph === :auto && length(points) >= 512)
    if index_candidate && metric isa Euclidean && !isnothing(threshold) &&
        isfinite(threshold) && threshold >= 0
        X = to_matrix(points)
        T = eltype(X)
        d, n = size(X)
        if T <: Union{Float32,Float64} && 0 < d <= 16
            radius = T(threshold)
            # Keep both the tree's squared bounds and pointwise evaluation in range.
            bound = sqrt(floatmax(T) / (8 * d))
            if radius <= bound && (iszero(radius) || radius >= sqrt(floatmin(T))) &&
                all(x -> abs(x) <= bound, X) &&
                (radius_graph === true || d <= 8 || n >= 2048)
                tree = KDTree(X)
                search_radius = _radius_search_bound(radius, d)
                if radius_graph === true || _sparse_radius_sample(tree, X, search_radius)
                    adj = if n >= 1024 && d <= 4 && !iszero(radius) &&
                            isdefined(NearestNeighbors, :inrange_pairs)
                        pairs = NearestNeighbors.inrange_pairs(tree, search_radius)
                        _radius_pair_adjacency(pairs, X, metric, radius)
                    elseif n >= 2048 && d > 4 && !iszero(radius) &&
                            (radius_graph === :auto || _sparse_radius_sample(tree, X, search_radius))
                        pairs = NTuple{2,Int}[]
                        boxes = _RipsSpatialBoxes(tree)
                        _radius_box_pairs!(pairs, boxes, 1, 1, abs2(search_radius))
                        _radius_pair_adjacency(pairs, X, metric, radius)
                    else
                        _radius_adjacency(tree, X, metric, radius, search_radius)
                    end
                    # Both builders own symmetric matrices with positive edges below the cutoff.
                    return Rips{I,T,typeof(adj)}(adj, radius)
                end
            end
        end
        return _owned_euclidean_rips(I, X, metric; threshold,
            sparse=sparse || radius_graph === true, verbose)
    end
    if metric isa Euclidean
        return _owned_euclidean_rips(I, to_matrix(points), metric; threshold,
            sparse=sparse || radius_graph === true, verbose)
    end
    return Rips{I}(distances(points, metric); threshold,
        sparse=sparse || radius_graph === true, verbose)
end

function _owned_euclidean_rips(
    ::Type{I}, X::Matrix{T}, metric::Euclidean; threshold, sparse, verbose=false
) where {I,T}
    if sparse || (T !== Float32 && T !== Float64)
        return Rips{I}(pairwise(metric, X; dims=2); threshold, sparse, verbose)
    end
    d, n = size(X)
    if n >= 1024 && 1 <= d <= 16
        dists, positive = _triangular_euclidean_distances(X, metric.thresh)
        # Symmetry and the diagonal are set by construction. If an edge was
        # invalid, use the usual validator to report the first invalid pair.
        positive || _check_distance_matrix(dists)
        level = isnothing(threshold) ? radius(dists) : T(threshold)
    else
        dists = pairwise(metric, X; dims=2)
        level = _checked_rips_threshold(dists, threshold)
    end
    return Rips{I,eltype(dists),typeof(dists)}(dists, level)
end

function _triangular_euclidean_distances(X::Matrix{T}, tolerance) where {T}
    n = size(X, 2)
    dists = Matrix{T}(undef, n, n)
    # Distances starts with X'X, which mirrors the upper triangle returned
    # by SYRK. Mirror the final distances once instead of mirroring the dots.
    BLAS.syrk!('U', 'T', one(T), X, zero(T), dists)
    norms = sum(abs2, X; dims=1)
    tile = 32
    scratch = Vector{T}(undef, tile)
    positive = true
    @inbounds for col in 1:tile:n
        last_col = min(n, col + tile - 1)
        for row in 1:tile:col
            last_row = min(n, row + tile - 1)
            for j in col:last_col
                count = min(last_row, j - 1) - row + 1
                norm = norms[j]
                recalculate = false
                @simd for k in 1:count
                    i = row + k - 1
                    self = norms[i] + norm
                    squared = max(self - 2 * dists[i, j], zero(T))
                    # The clamp guarantees the square root's real domain.
                    scratch[k] = Core.Intrinsics.sqrt_llvm(squared)
                    recalculate |= squared < tolerance * self
                end
                if recalculate
                    _recalculate_close_distances!(scratch, X, dists, norms, row, j, count, tolerance)
                end
                @simd for k in 1:count
                    grade = scratch[k]
                    dists[row + k - 1, j] = grade
                    positive &= grade > 0
                end
            end
            for i in row:last_row
                @simd for j in max(col, i + 1):last_col
                    dists[j, i] = dists[i, j]
                end
            end
        end
        for j in col:last_col
            dists[j, j] = zero(T)
        end
    end
    return dists, positive
end

@noinline function _recalculate_close_distances!(scratch, X, dots, norms, row, j, count, tolerance)
    # Use the same direct calculation as Distances when subtracting the
    # Gram terms would lose too much precision.
    norm = @inbounds norms[j]
    @inbounds for k in 1:count
        i = row + k - 1
        self = norms[i] + norm
        squared = max(self - 2 * dots[i, j], zero(eltype(X)))
        if squared < tolerance * self
            squared = zero(squared)
            for h in axes(X, 1)
                squared += abs2(X[h, j] - X[h, i])
            end
            scratch[k] = sqrt(squared)
        end
    end
    return nothing
end

function _sparse_radius_sample(tree, X, radius)
    d, n = size(X)
    samples = 32
    max_density = d <= 4 ? 0.04 : 0.01
    budget = samples * (n - 1) * max_density
    neighbors = Int[]
    found = 0
    for k in 0:(samples - 1)
        i = 1 + (k * n) ÷ samples
        empty!(neighbors)
        inrange!(neighbors, tree, view(X, :, i), radius)
        found += length(neighbors) - 1
        found > budget && return false
    end
    return true
end

function _radius_adjacency(tree, X::Matrix{T}, metric, radius::T, search_radius) where {T}
    rows, cols, weights = Int[], Int[], T[]
    neighbors = Int[]
    for i in axes(X, 2)
        p = view(X, :, i)
        empty!(neighbors)
        inrange!(neighbors, tree, p, search_radius)
        for j in neighbors
            j > i || continue
            d = evaluate(metric, p, view(X, :, j))
            d <= radius || continue
            iszero(d) && throw(ArgumentError("zero edges in input matrix"))
            push!(rows, i, j)
            push!(cols, j, i)
            push!(weights, d, d)
        end
    end
    return sparse(rows, cols, weights, size(X, 2), size(X, 2))
end

function _radius_leaf_pairs!(pairs, boxes, a, b, squared_radius)
    @inbounds left, right = boxes.ranges[a], boxes.ranges[b]
    same = a == b
    @inbounds for i in left
        point = boxes.points[i]
        !same && _rips_point_gap(boxes, point, b) > squared_radius && continue
        for j in (same ? i + 1 : first(right)):last(right)
            if sum(abs2, point - boxes.points[j]) <= squared_radius
                push!(pairs, minmax(boxes.labels[i], boxes.labels[j]))
            end
        end
    end
    return nothing
end

function _radius_box_pairs!(pairs, boxes, a, b, squared_radius)
    a != b && _rips_box_gap(boxes, a, b) > squared_radius && return nothing
    leaf_a, leaf_b = a > boxes.internal, b > boxes.internal
    if leaf_a && leaf_b
        _radius_leaf_pairs!(pairs, boxes, a, b, squared_radius)
    elseif a == b
        left, right = 2a, 2a + 1
        _radius_box_pairs!(pairs, boxes, left, left, squared_radius)
        _radius_box_pairs!(pairs, boxes, left, right, squared_radius)
        _radius_box_pairs!(pairs, boxes, right, right, squared_radius)
    elseif leaf_b || (!leaf_a && @inbounds(boxes.diameter[a] >= boxes.diameter[b]))
        _radius_box_pairs!(pairs, boxes, 2a, b, squared_radius)
        _radius_box_pairs!(pairs, boxes, 2a + 1, b, squared_radius)
    else
        _radius_box_pairs!(pairs, boxes, a, 2b, squared_radius)
        _radius_box_pairs!(pairs, boxes, a, 2b + 1, squared_radius)
    end
    return nothing
end

function _radius_pair_adjacency(pairs, X::Matrix{T}, metric, radius::T) where {T}
    n = size(X, 2)
    lower, upper = zeros(Int, n), zeros(Int, n)
    grades = Vector{T}(undef, length(pairs))
    retained = 0
    # The pair query reports each pair in increasing vertex order, exactly once.
    @inbounds for (i, j) in pairs
        weight = evaluate(metric, view(X, :, i), view(X, :, j))
        weight <= radius || continue
        iszero(weight) && throw(ArgumentError("zero edges in input matrix"))
        retained += 1
        pairs[retained] = (i, j)
        grades[retained] = weight
        lower[j] += 1
        upper[i] += 1
    end

    colptr = Vector{Int}(undef, n + 1)
    upper_start = Vector{Int}(undef, n)
    colptr[1] = 1
    @inbounds for i in 1:n
        upper_start[i] = colptr[i] + lower[i]
        colptr[i + 1] = upper_start[i] + upper[i]
        lower[i] = colptr[i]
        upper[i] = upper_start[i]
    end
    rows = Vector{Int}(undef, 2 * retained)
    weights = Vector{T}(undef, 2 * retained)
    @inbounds for k in 1:retained
        i, j = pairs[k]
        pos = upper[i]
        rows[pos] = j
        weights[pos] = grades[k]
        upper[i] += 1
    end

    # Visit sources in order so the lower half of each column arrives sorted.
    @inbounds for i in 1:n
        for forward in upper_start[i]:(colptr[i + 1] - 1)
            j = rows[forward]
            reverse = lower[j]
            rows[reverse] = i
            weights[reverse] = weights[forward]
            lower[j] += 1
        end
        upper[i] = upper_start[i]
    end
    # Visiting the sorted lower halves in column order sorts the upper halves.
    @inbounds for j in 1:n
        for reverse in colptr[j]:(upper_start[j] - 1)
            i = rows[reverse]
            forward = upper[i]
            rows[forward] = j
            weights[forward] = weights[reverse]
            upper[i] += 1
        end
    end
    return SparseMatrixCSC(n, n, colptr, rows, weights)
end

# Pad the tree's squared-distance bound for rounding and underflow. Callers
# filter the candidate points using the original threshold.
function _radius_search_bound(radius::T, dimension) where {T}
    return nextfloat(max(radius, sqrt(floatmin(T))) * (1 + 4 * dimension * eps(T)))
end

function Rips(dist_or_points; kwargs...)
    return Rips{Int}(dist_or_points; kwargs...)
end

function Base.show(io::IO, rips::Rips{I,T}) where {I,T}
    return print(io, "Rips{$I, $T}(nv=$(nv(rips)), sparse=$(issparse(rips.adj)))")
end

threshold(rips::Rips) = rips.threshold
adjacency_matrix(rips::Rips) = rips.adj
