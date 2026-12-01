struct _CubicalEdge{T}
    first::Int
    second::Int
    root::Int
    grade::T
end

struct _CubicalPackedKeys{Normalized,K<:Unsigned}
    shift::Int
    mask::K
    first_grade::Float64
end

_CubicalPackedKeys{Normalized}(shift, mask::K, first_grade) where {Normalized,K<:Unsigned} =
    _CubicalPackedKeys{Normalized,K}(shift, mask, first_grade)

struct _CubicalRankKeys{Scratch}
    levels::Int
    positions::Union{Nothing,Vector{Int32}}
end

_CubicalRankKeys(levels) = _CubicalRankKeys{false}(levels, nothing)

_cubical_positions(keys) = zeros(Int32, _cubical_level_count(keys))

function _cubical_positions(keys::_CubicalRankKeys)
    positions = keys.positions
    return isnothing(positions) ? zeros(Int32, keys.levels) : fill!(positions, 0)
end

struct _CubicalByteLevels{T}
    offset::T
    palette::Union{Nothing,Vector{T}}
end

_CubicalByteLevels(offset::T) where {T} = _CubicalByteLevels(offset, nothing)
_CubicalByteLevels(palette::Vector{T}) where {T} = _CubicalByteLevels(zero(T), palette)

# Keep cell IDs and exact grade ranks while the middle dimension is reduced.
struct _CubicalForestPairs{D}
    records::Vector{NTuple{4,UInt32}}
end

@inline function _push_cubical_pair!(records, birth_cell, death_cell, b, d, cutoff, levels)
    # The cell distinguishes essential bars from finite byte grade zero.
    if iszero(cutoff)
        (iszero(death_cell) || b < d) || return nothing
    else
        death_grade = iszero(death_cell) ? Inf : Float64(_cubical_decode_grade(levels, d))
        death_grade - Float64(_cubical_decode_grade(levels, b)) > cutoff || return nothing
    end
    push!(records, (UInt32(birth_cell), UInt32(death_cell), UInt32(b), UInt32(d)))
    return nothing
end

Base.eltype(::_CubicalByteLevels{T}) where {T} = T

_cubical_key_type(::Nothing) = UInt32
_cubical_key_type(::_CubicalPackedKeys{N,K}) where {N,K} = K
_cubical_key_type(::_CubicalRankKeys) = UInt64
_cubical_decode_grade(::Nothing, grade) = grade
@inline function _cubical_decode_grade(levels::_CubicalByteLevels, grade)
    palette = levels.palette
    return isnothing(palette) ? levels.offset + grade : (@inbounds palette[Int(grade) + 1])
end
@inline _cubical_decode_grade(levels, grade) = @inbounds levels[grade]

@inline _cubical_key(::_CubicalRankKeys, grades, cell) =
    @inbounds (UInt64(grades[cell]) << 32) | UInt64(~UInt32(cell))
@inline _cubical_cell(::_CubicalRankKeys, key) = Int(~(key % UInt32))
@inline _cubical_dual_key(::_CubicalRankKeys, grade, code) =
    (UInt64(~grade) << 32) | UInt64(code)

_cubical_face_ordinal(::Nothing, code) = code
_cubical_face_ordinal(keys::_CubicalPackedKeys, code) = code & keys.mask
_cubical_face_ordinal(::_CubicalRankKeys, code) = code % UInt32

_cubical_level_count(::_CubicalPackedKeys) = 256
_cubical_level_count(keys::_CubicalRankKeys) = keys.levels
@inline _cubical_grade_key(::_CubicalRankKeys, grade) = grade - UInt32(1)

function _cubical_packed_keys(
    filtration::Cubical{N,T}, largest_id=length(filtration.cubemap)
) where {N,T}
    # Reserve key zero for the empty heap. Store the grade above the cell ID.
    shift = 8sizeof(Int) - leading_zeros(largest_id + 1)
    if shift > 24
        N == 3 && T === UInt8 && shift <= 31 || return nothing
        mask = (UInt64(1) << shift) - UInt64(1)
        return _CubicalPackedKeys{false}(shift, mask, 0.0)
    end
    isbitstype(T) && T <: Union{Integer,AbstractFloat} || return nothing
    mask = (UInt32(1) << shift) - UInt32(1)
    data = filtration.data
    if T === UInt8 || all(x -> 0 <= x <= 255 && isinteger(x), data)
        return _CubicalPackedKeys{false}(shift, mask, 0.0)
    end
    if N == 2 && T <: Union{Float16,Float32,Float64} && all(_cubical_normalized_byte, data)
        return _CubicalPackedKeys{true}(shift, mask, 0.0)
    end
    all(isinteger, data) || return nothing
    lo, hi = Float64.(extrema(data))
    # Grades and their differences must be represented exactly.
    -2.0^52 <= lo <= hi <= 2.0^52 && hi - lo <= 255 || return nothing
    return _CubicalPackedKeys{false}(shift, mask, lo)
end

@inline _cubical_normalized_byte_code(value) =
    unsafe_trunc(UInt32, muladd(Float64(value), 255.0, 0.5))

@inline function _cubical_normalized_byte(value::T) where {T}
    0 <= value <= 1 || return false
    grade = _cubical_normalized_byte_code(value)
    return value == T(grade / 255)
end

_cubical_key(::Nothing, _, cell) = cell
_cubical_cell(::Nothing, key) = key

@inline _cubical_grade_key(keys::_CubicalPackedKeys{false}, grade) =
    unsafe_trunc(UInt32, Float64(grade) - keys.first_grade)

@inline _cubical_grade_key(::_CubicalPackedKeys{false}, grade::UInt8) = UInt32(grade)

@inline _cubical_grade_key(::_CubicalPackedKeys{true}, grade) =
    _cubical_normalized_byte_code(grade)

@inline function _cubical_key(keys::_CubicalPackedKeys{N,K}, grades, cell) where {N,K}
    @inbounds grade = _cubical_grade_key(keys, grades[cell])
    return (K(grade) << keys.shift) | (keys.mask - K(cell))
end

@inline _cubical_cell(keys::_CubicalPackedKeys, key) = Int(keys.mask - (key & keys.mask))

@inline function _cubical_root!(parent, vertex)
    @inbounds while parent[vertex] != vertex
        parent[vertex] = parent[parent[vertex]]
        vertex = parent[vertex]
    end
    return vertex
end

@inline _mark_cubical_pair!(::Nothing, _) = nothing
@inline _mark_cubical_pair!(forest, root) = @inbounds (forest[root] = true)

@inline _in_forest(::Nothing, _) = false
@inline _in_forest(forest, root) = @inbounds forest[root]

@inline function _older_vertex(data, u, v)
    return @inbounds data[u] < data[v] || (data[u] == data[v] && u < v)
end

function _use_linear_cubical_float(f::Cubical{3,T}, largest_id) where {T}
    return T <: Union{Float32,Float64} && length(f.data) >= 8192 &&
           largest_id <= typemax(UInt32) && length(f.data) < typemax(Int32)
end

function _cubical_h0(filtration::Cubical{N}, cutoff, forest=nothing) where {N}
    keys = N in (2, 3) && length(filtration.data) >= 8192 ? _cubical_packed_keys(filtration) : nothing
    if N == 3 && (!isnothing(keys) || _use_linear_cubical_float(filtration, length(filtration.cubemap)))
        return _cubical_h0_linear(filtration, cutoff, forest, keys)
    end
    return _cubical_h0(filtration, cutoff, forest, keys)
end

@inline function _decode_cubical_primal(code::Unsigned, keys, data::AbstractArray{T,N}, cells, grades, direction) where {T,N}
    root = _cubical_cell(keys, code)
    @inbounds cell = cells[root]
    x = CartesianIndex(ntuple(i -> (cell[i] + 1) >>> 1, Val(N)))
    axis = iseven(cell[1]) ? 1 : (iseven(cell[2]) ? 2 : 3)
    linear = LinearIndices(data)
    @inbounds return _CubicalEdge(linear[x], linear[x + direction[axis]], root, grades[root])
end

function _cubical_h0(filtration::Cubical{N,T}, cutoff, forest, keys) where {N,T}
    data = filtration.data
    grid = CartesianIndices(data)
    linear = LinearIndices(data)
    cells = CartesianIndices(filtration.cubemap)
    cell_ids = LinearIndices(filtration.cubemap)
    direction = ntuple(i -> _one_hot(i, Val(N)), N)
    one_vertex = oneunit(CartesianIndex{N})
    limit = threshold(filtration)
    parent = collect(1:length(data))

    # Every vertex can link to one older neighbour at its own birth grade.
    # These links form a forest of zero pairs, so no global sort is needed.
    @inbounds for x in grid
        data[x] <= limit || continue
        v = linear[x]
        for axis in direction, step in (-1, 1)
            y = x + step * axis
            checkbounds(Bool, data, y) || continue
            u = linear[y]
            if _older_vertex(data, u, v)
                parent[v] = u
                _mark_cubical_pair!(forest, cell_ids[x + y - one_vertex])
                break
            end
        end
    end

    edges = isnothing(keys) ? _CubicalEdge{T}[] : _cubical_key_type(keys)[]
    @inbounds for x in grid
        data[x] <= limit || continue
        u = _cubical_root!(parent, linear[x])
        for axis in direction
            y = x + axis
            checkbounds(Bool, data, y) && data[y] <= limit || continue
            v = _cubical_root!(parent, linear[y])
            u == v && continue
            root = cell_ids[x + y - one_vertex]
            if isnothing(keys)
                push!(edges, _CubicalEdge(u, v, root, max(data[x], data[y])))
            else
                push!(edges, _cubical_key(keys, filtration.cubemap, root))
            end
        end
    end
    if isnothing(keys)
        sort!(edges; lt=(a, b) -> a.grade == b.grade ? a.root > b.root : a.grade < b.grade)
    else
        sort!(edges)
    end
    intervals = PersistenceInterval[]
    @inbounds for candidate in edges
        edge = isnothing(keys) ? candidate :
            _decode_cubical_primal(candidate, keys, data, cells, filtration.cubemap, direction)
        u, v = _cubical_root!(parent, edge.first), _cubical_root!(parent, edge.second)
        u == v && continue
        old, young = _older_vertex(data, u, v) ? (u, v) : (v, u)
        parent[young] = old
        _mark_cubical_pair!(forest, edge.root)
        if Float64(edge.grade) - Float64(data[young]) > cutoff
            bs = Cube{0,T,N}(2 * grid[young] - one_vertex, data[young])
            ds = Cube{1,T,N}(cells[edge.root], edge.grade)
            push!(intervals, PersistenceInterval(birth(bs), birth(ds); birth_simplex=bs, death_simplex=ds))
        end
    end
    @inbounds for v in eachindex(parent)
        b = data[v]
        parent[v] == v && b <= limit || continue
        Inf - Float64(b) > cutoff || continue
        bs = Cube{0,T,N}(2 * grid[v] - one_vertex, b)
        push!(intervals, PersistenceInterval(b, Inf; birth_simplex=bs, death_simplex=nothing))
    end
    return intervals
end

@inline function _join_cubical_primal!(
    intervals, data, grades, parent, forest, grid, cells, u, v, root, cutoff, levels
)
    old, young = _older_vertex(data, u, v) ? (u, v) : (v, u)
    @inbounds parent[young] = old
    _mark_cubical_pair!(forest, root)
    return _record_cubical_primal!(intervals, data, grades, grid, cells, young, root, cutoff, levels)
end

@inline function _record_cubical_primal!(
    intervals, data, grades, grid, cells, young, root, cutoff, levels
)
    G = isnothing(levels) ? eltype(data) : eltype(levels)
    @inbounds begin
        !isnothing(levels) && data[young] == grades[root] && return nothing
        a_grade = _cubical_decode_grade(levels, data[young])
        b_grade = _cubical_decode_grade(levels, grades[root])
        b, e = Float64(a_grade), Float64(b_grade)
        e - b > cutoff || return nothing
        bs = Cube{0,G,3}(2 * grid[young] - oneunit(CartesianIndex{3}), a_grade)
        ds = Cube{1,G,3}(cells[root], b_grade)
        push!(intervals, PersistenceInterval(b, e, (birth_simplex=bs, death_simplex=ds)))
    end
    return nothing
end

@inline function _record_cubical_primal!(
    out::_CubicalForestPairs{0}, data, grades, grid, cells, young, root, cutoff, levels
)
    @inbounds return _push_cubical_pair!(out.records, young, root, data[young], grades[root], cutoff, levels)
end

function _append_cubical_primal_roots!(intervals, data, parent, grid, limit, cutoff, levels)
    G = isnothing(levels) ? eltype(data) : eltype(levels)
    one_vertex = oneunit(CartesianIndex{3})
    @inbounds for v in eachindex(parent)
        grade = data[v]
        parent[v] == v && grade <= limit || continue
        b = _cubical_decode_grade(levels, grade)
        Inf - Float64(b) > cutoff || continue
        bs = Cube{0,G,3}(2 * grid[v] - one_vertex, b)
        push!(intervals,PersistenceInterval(Float64(b), Inf, (birth_simplex=bs, death_simplex=nothing)))
    end
    return intervals
end

function _append_cubical_primal_roots!(out::_CubicalForestPairs{0}, data, parent, grid, limit, cutoff, levels)
    @inbounds for v in eachindex(parent)
        grade = data[v]
        parent[v] == v && grade <= limit || continue
        _push_cubical_pair!(out.records, v, 0, grade, UInt32(0), cutoff, levels)
    end
    return out
end

function _cubical_candidate_groups(scan::F, keys::_CubicalPackedKeys, ::Val{Descending}, scratch) where {F,Descending}
    buckets = isnothing(scratch) ? [UInt32[] for _ in 1:_cubical_level_count(keys)] :
              scratch.groups
    scratch === nothing || foreach(empty!, buckets)
    scan() do grade, code
        @inbounds push!(buckets[_cubical_grade_key(keys, grade) + 1], code)
    end
    return Descending ? Iterators.reverse(buckets) : buckets
end

function _cubical_candidate_groups(
    scan::F, keys::_CubicalRankKeys, ::Val{Descending}, scratch,
    ::Val{Capture}=Val(false)
) where {F,Descending,Capture}
    positions = _cubical_positions(keys)
    # Keeping up to 32 MiB of contacts avoids repeating the grid scan.
    limit = Capture ? min(keys.levels ÷ 4, 1 << 22) : 0
    records = Capture ? UInt64[] : nothing
    scan() do grade, code
        @inbounds positions[grade] += 1
        if Capture && length(records) <= limit
            push!(records, (UInt64(grade) << 32) | UInt64(code))
        end
    end
    order = Descending ? (keys.levels:-1:1) : (1:keys.levels)
    first = 1
    @inbounds for grade in order
        count = positions[grade]
        positions[grade] = first
        first += count
    end
    codes = Vector{UInt32}(undef, first - 1)
    if Capture && length(records) == length(codes)
        @inbounds for word in records
            grade = word >>> 32
            codes[positions[grade]] = word % UInt32
            positions[grade] += 1
        end
    else
        scan() do grade, code
            @inbounds begin
                codes[positions[grade]] = code
                positions[grade] += 1
            end
        end
    end
    return (codes,)
end

function _cubical_sparse_groups(scan, keys, order::Val{Descending}, scratch, roots, cells) where {Descending}
    if keys isa _CubicalPackedKeys && scratch isa _CubicalByteForestScratch
        # A mostly contracted forest can scan its contacts twice at low
        # cost. Keep the single-scan buckets for less contracted forests.
        if roots <= cells ÷ 64
            empty!(scratch.groups)
            return _cubical_counted_byte_groups(scan, keys, order, scratch)
        end
        isempty(scratch.codes) || (scratch.codes = UInt32[])
        if isempty(scratch.groups)
            scratch.groups = [UInt32[] for _ in 1:_cubical_level_count(keys)]
        end
    end
    # Few local roots often leave few contacts. Above 24 MiB of forest
    # parents, use the existing buckets to avoid the extra sort and storage.
    keys isa _CubicalRankKeys{true} && roots <= max(32, cells ÷ 2048) ||
        return _cubical_candidate_groups(scan, keys, order, scratch)
    if cells > (24 << 20) ÷ sizeof(Int32)
        # Keep contacts from the histogram pass when they fit in a bounded
        # buffer. The same stable buckets are used when it fills.
        return _cubical_candidate_groups(scan, keys, order, scratch, Val(true))
    end
    cap = min(keys.levels ÷ 8, 1 << 19)
    words = UInt64[]
    scan() do grade, code
        if length(words) <= cap
            key = Descending ? ~grade : grade
            push!(words, (UInt64(key) << 32) | UInt64(code))
        end
    end
    length(words) <= cap || return _cubical_candidate_groups(scan, keys, order, scratch)
    if length(words) > 1
        _sort_cubical_grade_bucket!(words, similar(words), zeros(Int, 256), 1, length(words), Val(8))
    end
    return ((word % UInt32 for word in words),)
end

function _cubical_primal_buckets!(
    f, data, grades, parent, forest, grid, cells, strides, cstrides, cutoff, keys, levels, intervals, scratch, roots
)
    nx = size(f.data, 1)
    sx, sy, sz = size(f.cubemap)
    limit = threshold(f)
    # As in the dual sweep, the local forest remains fixed throughout
    # bucket construction. Resolve its roots once for the edge scans.
    @inbounds for vertex in eachindex(parent)
        parent[vertex] = _cubical_root!(parent, Int32(vertex))
    end
    groups = _cubical_sparse_groups(keys, Val(false), scratch, roots, length(parent)) do visit
        # Visit all edges in descending linear cell order, the tie-break of
        # the primal sweep. Each bucket has that order on insertion.
        @inbounds for z in sz:-1:1, y in sy:-1:1
            iseven(y) && iseven(z) && continue
            axis = iseven(z) ? 3 : iseven(y) ? 2 : 1
            width = axis == 1 ? sx - 1 : sx
            base = (y - 1) * sx + (z - 1) * cstrides[3]
            vertex_base = ((y - 1) >>> 1) * nx + ((z - 1) >>> 1) * strides[3]
            neighbor_stride = strides[axis]
            direction = UInt32(axis - 1)
            for x in width:-2:1
                id = vertex_base + ((x + 1) >>> 1)
                parent[id] == parent[id + neighbor_stride] && continue
                grade = grades[base + x]
                grade <= limit || continue
                code = (UInt32(id) << 2) | direction
                visit(grade, code)
            end
        end
    end

    @inbounds for group in groups, code in group
        id = Int32(code >>> 2)
        axis = Int(code & UInt32(3)) + 1
        u = _cubical_root!(parent, id)
        v = _cubical_root!(parent, id + Int32(strides[axis]))
        u == v && continue
        x, y, z = Tuple(grid[id])
        root = 2x - 1 + 2(y - 1) * sx + 2(z - 1) * cstrides[3] + cstrides[axis]
        _join_cubical_primal!(intervals, data, grades, parent, forest, grid, cells,
            u, v, root, cutoff, levels)
    end
    return intervals
end

@inline function _pair_cubical_primal_axis!(parent, forest, data, id, grade, root,
                                          coordinate, width, stride, cell_stride)
    @inbounds begin
        before = id - stride
        if coordinate > 1 && data[before] <= grade
            parent[id] = before
            _mark_cubical_pair!(forest, root - cell_stride)
            return true
        end
        after = id + stride
        if coordinate < width && data[after] < grade
            parent[id] = after
            _mark_cubical_pair!(forest, root + cell_stride)
            return true
        end
    end
    return false
end

function _cubical_h0_linear(f::Cubical{3,T}, cutoff, forest, keys, levels=nothing, intervals=PersistenceInterval[], scratch=nothing) where {T}
    data = vec(f.data)
    grades = vec(f.cubemap)
    grid = CartesianIndices(f.data)
    cells = CartesianIndices(f.cubemap)
    nx, ny, nz = size(f.data)
    sx, sy, _ = size(f.cubemap)
    shape = size(f.data)
    strides = (1, nx, nx * ny)
    cstrides = (1, sx, sx * sy)
    limit = threshold(f)
    parent = _cubical_forest_parents(length(data), scratch)

    roots = 0
    # Preserve the axis and sign order for the local zero pairs.
    @inbounds for z in 1:nz, y in 1:ny, x in 1:nx
        id = Int32(x + (y - 1) * nx + (z - 1) * strides[3])
        grade = data[id]
        grade <= limit || continue
        root = 2x - 1 + 2(y - 1) * sx + 2(z - 1) * cstrides[3]
        paired = _pair_cubical_primal_axis!(parent, forest, data, id, grade, root, x, nx, Int32(1), 1) ||
        _pair_cubical_primal_axis!(parent, forest, data, id, grade, root, y, ny, Int32(nx), sx) ||
        _pair_cubical_primal_axis!(parent, forest, data, id, grade, root, z, nz, Int32(strides[3]), cstrides[3])
        roots += !paired
    end

    if roots <= 1
        return _append_cubical_primal_roots!(intervals, data, parent, grid, limit, cutoff, levels)
    end

    if keys isa Union{_CubicalPackedKeys,_CubicalRankKeys} && length(parent) <= (typemax(UInt32) >>> 2)
        intervals = _cubical_primal_buckets!(f, data, grades, parent, forest, grid, cells,
            strides, cstrides, cutoff, keys, levels, intervals, scratch, roots)
        return _append_cubical_primal_roots!(intervals, data, parent, grid, limit, cutoff, levels)
    end

    edges = _cubical_key_type(keys)[]
    @inbounds for z in 1:nz, y in 1:ny, x in 1:nx
        c = (x, y, z)
        id = x + (y - 1) * nx + (z - 1) * strides[3]
        data[id] <= limit || continue
        root = 2x - 1 + 2(y - 1) * sx + 2(z - 1) * cstrides[3]
        u = _cubical_root!(parent, Int32(id))
        for axis in 1:3
            c[axis] < shape[axis] || continue
            v = id + strides[axis]
            data[v] <= limit || continue
            if u != _cubical_root!(parent, Int32(v))
                push!(edges, _cubical_key(keys, grades, root + cstrides[axis]))
            end
        end
    end
    if isnothing(keys)
        length(edges) > 1 && _sort_cubical_float_indices!(edges, grades, Val(false), Val(true))
    else
        sort!(edges)
    end
    @inbounds for code in edges
        root = Int(_cubical_cell(keys, code))
        x, y, z = Tuple(cells[root])
        id = ((x + 1) >>> 1) + ((y - 1) >>> 1) * nx + ((z - 1) >>> 1) * strides[3]
        axis = iseven(x) ? 1 : (iseven(y) ? 2 : 3)
        u = _cubical_root!(parent, Int32(id))
        v = _cubical_root!(parent, Int32(id + strides[axis]))
        u == v && continue
        _join_cubical_primal!(intervals, data, grades, parent, forest, grid, cells,
            u, v, root, cutoff, levels)
    end
    return _append_cubical_primal_roots!(intervals, data, parent, grid, limit, cutoff, levels)
end

@inline function _older_dual(grades, exterior, u, v)
    return @inbounds u == exterior ||
        (v != exterior && (grades[u] > grades[v] || (grades[u] == grades[v] && u > v)))
end

function _cubical_dual(filtration::Cubical{N,T}, cutoff, forest=nothing, primal=nothing) where {N,T}
    sizes = size(filtration.data) .- 1
    any(<=(0), sizes) && return PersistenceInterval[]
    # Each top cell contributes up to two oriented faces per axis. Its
    # ordinal retains the insertion tie-break of the grade sort.
    codes = 2N * prod(sizes)
    keys = N in (2, 3) && length(filtration.data) >= 8192 ?
        _cubical_packed_keys(filtration, codes) : nothing
    if N == 3 && isnothing(primal) && (!isnothing(keys) || _use_linear_cubical_float(filtration, codes))
        return _cubical_dual_linear(filtration, cutoff, forest, sizes, keys)
    end
    return _cubical_dual(filtration, cutoff, forest, primal, sizes, keys)
end

@inline function _push_cubical_dual!(faces, keys, u, v, root, grade, code)
    if isnothing(keys)
        push!(faces, _CubicalEdge(u, v, root, grade))
    else
        push!(faces, _cubical_dual_key(keys, grade, code))
    end
    return nothing
end

@inline function _cubical_dual_key(keys::_CubicalPackedKeys{N,K}, grade, code) where {N,K}
    descending_grade = UInt32(255) - _cubical_grade_key(keys, grade)
    return (K(descending_grade) << keys.shift) | K(code)
end

@inline function _decode_cubical_dual(code::Unsigned, keys, top, cells, grades, direction::NTuple{N}) where {N}
    idx, orientation = divrem(Int(code & keys.mask) - 1, 2N)
    axis = (orientation >>> 1) + 1
    @inbounds x = top[idx + 1]
    forward = iseven(orientation)
    step = forward ? direction[axis] : -direction[axis]
    y = x + step
    linear = LinearIndices(top)
    v = checkbounds(Bool, top, y) ? @inbounds(linear[y]) : length(top) + 1
    root = LinearIndices(cells)[2 * x + step]
    @inbounds return _CubicalEdge(idx + 1, v, root, grades[root])
end

function _cubical_dual(filtration::Cubical{N,T}, cutoff, forest, primal, sizes, keys) where {N,T}
    intervals = PersistenceInterval[]
    top = CartesianIndices(sizes)
    linear = LinearIndices(top)
    cells = CartesianIndices(filtration.cubemap)
    cell_ids = LinearIndices(filtration.cubemap)
    direction = ntuple(i -> _one_hot(i, Val(N)), N)
    grades = [filtration.cubemap[2 * x] for x in top]
    exterior = length(top) + 1
    parent = collect(1:exterior)

    # Pair a top cell with an incident equal-grade face leading to an older
    # cell or to the exterior. Every pair is a zero bar and the strict age
    # order makes the chosen pairs a forest. Collapse it before sorting faces.
    @inbounds for x in top
        u = linear[x]
        for axis in direction, step in (-1, 1)
            y = x + step * axis
            v = checkbounds(Bool, top, y) ? linear[y] : exterior
            face = cell_ids[2 * x + step * axis]
            if !_in_forest(primal, face) && filtration.cubemap[face] == grades[u] &&
                _older_dual(grades, exterior, v, u)
                parent[u] = v
                _mark_cubical_pair!(forest, face)
                break
            end
        end
    end

    faces = isnothing(keys) ? _CubicalEdge{T}[] : _cubical_key_type(keys)[]
    @inbounds for x in top
        u = _cubical_root!(parent, linear[x])
        for (a, axis) in enumerate(direction)
            code = 2N * (linear[x] - 1) + 2a - 1
            y = x + axis
            v = checkbounds(Bool, top, y) ? _cubical_root!(parent, linear[y]) : exterior
            if u != v
                face = cell_ids[2 * x + axis]
                if !_in_forest(primal, face)
                    _push_cubical_dual!(faces, keys, u, v, face, filtration.cubemap[face], code)
                end
            end
            if u != exterior && !checkbounds(Bool, top, x - axis)
                face = cell_ids[2 * x - axis]
                if !_in_forest(primal, face)
                    _push_cubical_dual!(faces, keys, u, exterior, face, filtration.cubemap[face], code + 1)
                end
            end
        end
    end
    if isnothing(keys)
        sort!(faces; by=face -> face.grade, rev=true)
    else
        sort!(faces)
    end
    @inbounds for candidate in faces
        face = isnothing(keys) ? candidate :
            _decode_cubical_dual(candidate, keys, top, cells, filtration.cubemap, direction)
        u, v = _cubical_root!(parent, face.first), _cubical_root!(parent, face.second)
        u == v && continue
        old, young = _older_dual(grades, exterior, u, v) ? (u, v) : (v, u)
        parent[young] = old
        _mark_cubical_pair!(forest, face.root)
        _append_cubical_dual_interval!(intervals, filtration, cutoff, cells, top, grades, young, face.root, face.grade)
    end
    return intervals
end

@inline function _append_cubical_dual_interval!(
    intervals, f::Cubical{N,T}, cutoff, cells, top, grades, young, face, grade, levels=nothing
) where {N,T}
    limit = threshold(f)
    grade > limit && return nothing
    @inbounds d = grades[young]
    G = isnothing(levels) ? T : eltype(levels)
    b = _cubical_decode_grade(levels, grade)
    a = Float64(b)
    if d > limit
        Inf - a > cutoff || return nothing
        @inbounds bs = Cube{N - 1,G,N}(cells[face], b)
        push!(intervals, PersistenceInterval(a, Inf, (birth_simplex=bs, death_simplex=nothing)))
    else
        !isnothing(levels) && grade == d && return nothing
        d_grade = _cubical_decode_grade(levels, d)
        e = Float64(d_grade)
        e - a > cutoff || return nothing
        @inbounds bs = Cube{N - 1,G,N}(cells[face], b)
        @inbounds ds = Cube{N,G,N}(2 * top[young], d_grade)
        push!(intervals, PersistenceInterval(a, e, (birth_simplex=bs, death_simplex=ds)))
    end
    return nothing
end

@inline function _append_cubical_dual_interval!(
    out::_CubicalForestPairs{2}, f::Cubical{3}, cutoff, cells, top, grades, young, face, grade, levels
)
    limit = threshold(f)
    grade <= limit || return nothing
    @inbounds death_grade = grades[young]
    if death_grade > limit
        return _push_cubical_pair!(out.records, face, 0, grade, UInt32(0), cutoff, levels)
    end
    return _push_cubical_pair!(out.records, face, young, grade, death_grade, cutoff, levels)
end

@inline function _push_linear_cubical_dual!(faces, face_grades, keys, grade, code)
    if isnothing(keys)
        push!(faces, UInt32(code))
        push!(face_grades, grade)
    else
        push!(faces, _cubical_dual_key(keys, grade, code))
    end
    return nothing
end

@inline function _join_cubical_dual!(
    intervals, f, cutoff, forest, cells, top, cube, grades, parent, exterior, u, v, face, levels
)
    old, young = _older_dual(grades, exterior, u, v) ? (u, v) : (v, u)
    @inbounds parent[young] = old
    _mark_cubical_pair!(forest, face)
    @inbounds grade = cube[face]
    return _append_cubical_dual_interval!(
        intervals, f, cutoff, cells, top, grades, young, face, grade, levels
    )
end

function _cubical_dual_buckets!(
    f, cutoff, forest, top, cells, cube, grades, parent, exterior, dstride, cstride, keys, levels, intervals, scratch, roots
)
    shape = size(top)
    wx, wy, wz = shape
    sx, row = cstride[2], cstride[3]
    # No unions occur during candidate discovery. Resolve the local forest
    # once so each incident face only needs two direct parent reads.
    @inbounds for id in Int32(1):(exterior - Int32(1))
        parent[id] = _cubical_root!(parent, id)
    end
    groups = _cubical_sparse_groups(keys, Val(true), scratch, roots, length(top)) do visit
        @inbounds for z in 1:wz, y in 1:wy, x in 1:wx
            c = (x, y, z)
            id = x + (y - 1) * wx + (z - 1) * dstride[3]
            root = 2x + (2y - 1) * sx + (2z - 1) * row
            u = parent[id]
            # Append in original face order for ties. The low four bits store
            # the axis and whether the face leads to the exterior. The grade
            # comes from the group order and leaves the full top-cell ID in the key.
            for axis in 1:3
                interior = c[axis] < shape[axis]
                v = interior ? parent[id + dstride[axis]] : exterior
                code = (UInt32(id) << 4) | UInt32((axis - 1) << 2)
                if u != v
                    grade = cube[root + cstride[axis]]
                    visit(grade, code | UInt32(!interior))
                end
                if c[axis] == 1 && u != exterior
                    grade = cube[root - cstride[axis]]
                    visit(grade, code | UInt32(2))
                end
            end
        end
    end

    @inbounds for group in groups, code in group
        id = Int32(code >>> 4)
        axis = Int((code >>> 2) & UInt32(3)) + 1
        kind = code & UInt32(3)
        u = _cubical_root!(parent, id)
        v = iszero(kind) ? _cubical_root!(parent, id + Int32(dstride[axis])) : exterior
        u == v && continue
        # Coordinates are needed only when a candidate joins two components.
        x, y, z = Tuple(top[id])
        offset = kind == 2 ? -cstride[axis] : cstride[axis]
        face = 2x + (2y - 1) * sx + (2z - 1) * row + offset
        _join_cubical_dual!(intervals, f, cutoff, forest, cells, top, cube, grades,
            parent, exterior, u, v, face, levels)
    end
    return intervals
end

@inline function _pair_cubical_dual_axis!(parent, forest, grades, cube, id, grade, root,
                                        coordinate, width, stride, cell_stride, exterior)
    @inbounds begin
        face = root - cell_stride
        if cube[face] == grade
            before = coordinate == 1 ? exterior : id - stride
            if before == exterior || grades[before] > grade
                parent[id] = before
                _mark_cubical_pair!(forest, face)
                return true
            end
        end
        face = root + cell_stride
        if cube[face] == grade
            after = coordinate == width ? exterior : id + stride
            if after == exterior || grades[after] >= grade
                parent[id] = after
                _mark_cubical_pair!(forest, face)
                return true
            end
        end
    end
    return false
end

function _cubical_dual_linear(f::Cubical{3,T}, cutoff, forest, shape, keys, levels=nothing, intervals=PersistenceInterval[], scratch=nothing) where {T}
    wx, wy, wz = shape
    sx, sy, _ = size(f.cubemap)
    row = sx * sy
    dstride = (1, wx, wx * wy)
    cstride = (1, sx, row)
    top = CartesianIndices(shape)
    cells = CartesianIndices(f.cubemap)
    cube = vec(f.cubemap)
    grades = Vector{T}(undef, length(top))
    @inbounds for z in 1:wz, y in 1:wy
        first = (y - 1) * wx + (z - 1) * dstride[3]
        start = (2y - 1) * sx + (2z - 1) * row
        @simd for x in 1:wx
            grades[first + x] = cube[start + 2x]
        end
    end
    exterior = Int32(length(top) + 1)
    parent = _cubical_forest_parents(Int(exterior), scratch)

    roots = 0
    # Use linear strides in both scans. The packed face ordinal still
    # follows the top-cell traversal and the original directional order.
    @inbounds for z in 1:wz, y in 1:wy, x in 1:wx
        id = Int32(x + (y - 1) * wx + (z - 1) * dstride[3])
        root = 2x + (2y - 1) * sx + (2z - 1) * row
        g = grades[id]
        paired = _pair_cubical_dual_axis!(parent, forest, grades, cube, id, g, root, x, wx, Int32(1), 1, exterior) ||
        _pair_cubical_dual_axis!(parent, forest, grades, cube, id, g, root, y, wy, Int32(wx), sx, exterior) ||
        _pair_cubical_dual_axis!(parent, forest, grades, cube, id, g, root, z, wz, Int32(dstride[3]), row, exterior)
        roots += !paired
    end

    iszero(roots) && return intervals

    if keys isa Union{_CubicalPackedKeys,_CubicalRankKeys} && length(top) <= typemax(UInt32) >>> 4
        return _cubical_dual_buckets!(
            f, cutoff, forest, top, cells, cube, grades, parent, exterior, dstride, cstride, keys, levels, intervals, scratch, roots
        )
    end

    faces = _cubical_key_type(keys)[]
    face_grades = isnothing(keys) ? T[] : nothing
    @inbounds for z in 1:wz, y in 1:wy, x in 1:wx
        c = (x, y, z)
        id = x + (y - 1) * wx + (z - 1) * dstride[3]
        root = 2x + (2y - 1) * sx + (2z - 1) * row
        u = _cubical_root!(parent, Int32(id))
        for axis in 1:3
            code = 6 * (id - 1) + 2axis - 1
            v = c[axis] < shape[axis] ? _cubical_root!(parent, Int32(id + dstride[axis])) : exterior
            if u != v
                face = root + cstride[axis]
                _push_linear_cubical_dual!(faces, face_grades, keys, cube[face], code)
            end
            if c[axis] == 1 && u != exterior
                face = root - cstride[axis]
                _push_linear_cubical_dual!(faces, face_grades, keys, cube[face], code + 1)
            end
        end
    end

    if isnothing(keys)
        ids = collect(UInt32(1):UInt32(length(faces)))
        # The dual order distinguishes the signs of zero. The common float
        # key sorter treats them as one grade for the other sweeps.
        if any(g -> !isfinite(g) || (iszero(g) && signbit(g)), face_grades)
            sort!(ids; by=i -> face_grades[i], rev=true, alg=Base.Sort.MergeSort)
        elseif length(ids) > 1
            _sort_cubical_float_indices!(ids, face_grades, Val(true), Val(false))
        end
        faces = faces[ids]
    else
        sort!(faces)
    end
    @inbounds for code in faces
        ordinal = _cubical_face_ordinal(keys, code)
        id, orientation = divrem(Int(ordinal) - 1, 6)
        axis = (orientation >>> 1) + 1
        p = top[id + 1]
        forward = iseven(orientation)
        u = _cubical_root!(parent, Int32(id + 1))
        v = forward && p[axis] < shape[axis] ? _cubical_root!(parent, Int32(id + 1 + dstride[axis])) : exterior
        u == v && continue
        x, y, z = Tuple(p)
        face = 2x + (2y - 1) * sx + (2z - 1) * row + (forward ? cstride[axis] : -cstride[axis])
        _join_cubical_dual!(intervals, f, cutoff, forest, cells, top, cube, grades,
            parent, exterior, u, v, face, levels)
    end
    return intervals
end

_cubical_parallel_volume(f) = Threads.nthreads() > 1 && length(f.data) >= (1 << 19)

struct _CubicalForestScratch
    parent::Vector{Int32}
    groups::Vector{Vector{UInt32}}
end

mutable struct _CubicalByteForestScratch
    parent::Vector{Int32}
    groups::Vector{Vector{UInt32}}
    codes::Vector{UInt32}
end

function _cubical_forest_scratch(keys::_CubicalPackedKeys, cells::Int=0)
    if cells >= (1 << 18)
        return _CubicalByteForestScratch(Int32[], Vector{UInt32}[], UInt32[])
    end
    return _CubicalForestScratch(Int32[], [UInt32[] for _ in 1:_cubical_level_count(keys)])
end

_cubical_forest_scratch(::_CubicalRankKeys, ::Int=0) =
    _CubicalForestScratch(Int32[], Vector{UInt32}[])

_cubical_forest_parents(n, ::Nothing) = collect(Int32(1):Int32(n))

function _cubical_forest_parents(n, scratch::Union{_CubicalForestScratch,_CubicalByteForestScratch})
    parent = resize!(scratch.parent, n)
    @inbounds @simd for i in 1:n
        parent[i] = Int32(i)
    end
    return parent
end

function _cubical_counted_byte_groups(
    scan::F, keys::_CubicalPackedKeys, ::Val{Descending}, scratch::_CubicalByteForestScratch
) where {F,Descending}
    # The parents stay fixed during both scans. Visiting the same contacts
    # again preserves tie order while avoiding growth of 256 separate queues.
    positions = _cubical_positions(keys)
    scan() do grade, code
        @inbounds positions[Int(_cubical_grade_key(keys, grade)) + 1] += 1
    end
    order = Descending ? (length(positions):-1:1) : eachindex(positions)
    count = _cubical_bucket_starts!(positions, order)
    if length(scratch.codes) < count
        scratch.codes = Vector{UInt32}(undef, count)
    end
    codes = resize!(scratch.codes, count)
    scan() do grade, code
        @inbounds begin
            slot = Int(_cubical_grade_key(keys, grade)) + 1
            codes[positions[slot]] = code
            positions[slot] += 1
        end
    end
    return (codes,)
end

function _cubical_forests!(f::Cubical{3}, cutoff, dual_cutoff, primal, dual, parallel,
                           keys=nothing, levels=nothing,
                           buffers=(PersistenceInterval[], PersistenceInterval[]))
    intervals0, intervals2 = buffers
    # The serial forests can reuse parent storage within the call.
    scratch = !parallel && keys isa Union{_CubicalPackedKeys,_CubicalRankKeys{true}} ?
              _cubical_forest_scratch(keys, length(f.data)) : nothing
    h0() = isnothing(keys) ? _cubical_h0(f, cutoff, primal) :
           _cubical_h0_linear(f, cutoff, primal, keys, levels, intervals0, scratch)
    h2() = isnothing(keys) ? _cubical_dual(f, dual_cutoff, dual) :
           _cubical_dual_linear(f, dual_cutoff, dual, size(f.data) .- 1, keys, levels, intervals2, scratch)
    if parallel
        # The forests mark separate masks and both read the same grades.
        h0_task, top = @sync begin
            task = Threads.@spawn h0()
            task, h2()
        end
        return fetch(h0_task)::typeof(intervals0), top
    end
    return h0(), h2()
end

_cubical_forest_diagram(filtration, field, dim, intervals, levels) =
    _backend_diagram(filtration, field, dim, intervals)

_cubical_forest_diagram(filtration, field, dim, intervals::Vector{PersistenceInterval}, levels::_CubicalByteLevels) =
    _cubical_diagram(filtration, field, dim, intervals, levels)

struct _CubicalRankedDurations{P,L}
    pairs::P
    levels::L
end

@inline function Base.getindex(durations::_CubicalRankedDurations, i::Integer)
    @inbounds begin
        _, death_cell, b, d = durations.pairs[i]
        return iszero(death_cell) ? Inf :
               Float64(_cubical_decode_grade(durations.levels, d)) -
               Float64(_cubical_decode_grade(durations.levels, b))
    end
end

function _cubical_persistence_order(pairs, levels)
    durations = _CubicalRankedDurations(pairs, levels)
    ids = eachindex(pairs)
    # Ranked pairs have positive lifetimes (or Inf). The stable radix passes
    # preserve record order for equal lifetimes and use 32-bit offsets.
    if 65536 <= length(pairs) < typemax(Int32)
        return _ordered_cubical_float_words(ids, durations, Val(false), Val(false), Val(true))
    end
    return sortperm([durations[i] for i in ids])
end

@inline _cubical_persistence_index(i::Int) = i
@inline _cubical_persistence_index(word::UInt64) = word % UInt32
@inline _cubical_persistence_index(i::UInt32) = i

@inline _cubical_byte_volume_slot(pair) = iszero(pair[2]) ? 256 : Int(pair[4]) - Int(pair[3])

@inline function _cubical_normalized_volume_slot(ranks, pair)
    return iszero(pair[2]) ? ranks.essential : _cubical_normalized_duration_slot(ranks, pair[3], pair[4])
end

function _cubical_bucket_pair_order(pairs, slot_for, bins)
    positions = zeros(Int32, bins)
    @inbounds for pair in pairs
        positions[slot_for(pair)] += 1
    end
    _cubical_bucket_starts!(positions, eachindex(positions))
    order = Vector{UInt32}(undef, length(pairs))
    @inbounds for i in eachindex(pairs)
        slot = slot_for(pairs[i])
        order[positions[slot]] = UInt32(i)
        positions[slot] += 1
    end
    return order
end

_cubical_interval_order(pairs, levels) = _cubical_persistence_order(pairs, levels)

function _cubical_interval_order(pairs, levels::_CubicalByteLevels{T}) where {T}
    palette = levels.palette
    length(pairs) < typemax(Int32) || return _cubical_persistence_order(pairs, levels)
    if isnothing(palette)
        return _cubical_bucket_pair_order(pairs, _cubical_byte_volume_slot, 256)
    end
    if length(pairs) >= 65536 && length(palette) == 256 && all(_cubical_normalized_byte, palette)
        ranks = _cubical_normalized_duration_ranks(T)
        return _cubical_bucket_pair_order(
            pairs, Base.Fix1(_cubical_normalized_volume_slot, ranks), ranks.essential
        )
    end
    return _cubical_persistence_order(pairs, levels)
end

@inline function _cubical_volume_interval(birth_cell, death_cell, b, d, ::Type{T},
                                          ::Val{D}, ::Val{false}) where {D,T}
    bs = Cube{D,T,3}(birth_cell, b)
    ds = isnothing(death_cell) ? nothing : Cube{D+1,T,3}(death_cell, d)
    return PersistenceInterval(Float64(b), isnothing(d) ? Inf : Float64(d),
                               (birth_simplex=bs, death_simplex=ds))
end

@inline function _cubical_pack_volume_locations(::Type{T}, levels, shape) where {T}
    return Val(_CUBICAL_METADATA_PACKING && T === eltype(levels) &&
               T <: Union{UInt8,Float32,Float64} && all(<=(1023), shape))
end

function _cubical_ranked_intervals(pairs, levels, shape, ::Type{T}, dim::Val{D}, packed::Val,
                                   order=_cubical_interval_order(pairs, levels)) where {T,D}
    vertices = D == 0 ? CartesianIndices((shape .+ 1) .÷ 2) : nothing
    top = D == 2 ? CartesianIndices((shape .- 1) .÷ 2) : nothing
    cells = CartesianIndices(shape)
    intervals = Vector{PersistenceInterval}(undef, length(order))
    @inbounds for i in eachindex(order)
        b, d, birth_rank, death_rank = pairs[_cubical_persistence_index(order[i])]
        birth_cell = D == 0 ? 2 * vertices[b] - oneunit(CartesianIndex{3}) : cells[b]
        death_cell = iszero(d) ? nothing : (D == 2 ? 2 * top[d] : cells[d])
        death_grade = iszero(d) ? nothing : _cubical_decode_grade(levels, death_rank)
        intervals[i] = _cubical_volume_interval(birth_cell, death_cell, _cubical_decode_grade(levels, birth_rank),
                                                death_grade, T, dim, packed)
    end
    return intervals
end

function _cubical_forest_diagram(
    f::Cubical{3,T}, field, dim, pairs::_CubicalForestPairs{D}, levels::Union{Vector,_CubicalByteLevels}
) where {T,D}
    shape = 2 .* size(f.data) .- 1
    packed = _cubical_pack_volume_locations(T, levels, shape)
    intervals = _cubical_ranked_intervals(pairs.records, levels, shape, T, Val(D), packed)
    return PersistenceDiagram(intervals; threshold=Float64(threshold(f)), dim, field, filtration=f)
end

_cubical_byte_pairs(keys, levels) = false
_cubical_byte_pairs(::_CubicalPackedKeys, ::_CubicalByteLevels) = true

function _cubical_3d_diagrams(f, cutoff, verbose, field, dim_max, keys=nothing, levels=nothing, output=f)
    # The primal forest clears H₀ death edges. The dual forest clears
    # H₂ birth squares, including squares with deaths past the threshold.
    primal = falses(size(f.cubemap))
    dual = falses(size(f.cubemap))
    dual_cutoff = dim_max >= 2 ? cutoff : Inf
    compact = keys isa _CubicalRankKeys{true} || _cubical_byte_pairs(keys, levels)
    buffers = compact ?
        (_CubicalForestPairs{0}(NTuple{4,UInt32}[]), _CubicalForestPairs{2}(NTuple{4,UInt32}[])) :
        (PersistenceInterval[], PersistenceInterval[])
    h0, h2 = _cubical_forests!(f, cutoff, dual_cutoff, primal, dual,
        _cubical_parallel_volume(f), keys, levels, buffers)
    middle_keys = isnothing(keys) ? _cubical_packed_keys(f) : keys
    h1 = _cubical_middle(f, cutoff, verbose, primal, dual; keys=middle_keys, levels, output)
    result = [_cubical_forest_diagram(output, field, 0, h0, levels), h1]
    dim_max >= 2 && push!(result, _cubical_forest_diagram(output, field, 2, h2, levels))
    for d in 3:dim_max
        push!(result, _backend_diagram(output, field, d, PersistenceInterval[]))
    end
    return result
end

function _cubical_2d_diagrams(filtration, cutoff, field, dim_max, cubemap)
    data = filtration.data
    # Each sort consumes its order before the next one reuses these buffers.
    workspace = if length(data) >= (1 << 18) && eltype(data) <: Union{Float32,Float64}
        (words=UInt64[], scratch=UInt64[])
    else
        nothing
    end
    h0, h1, keys = _cubical_lower_stars(filtration, cutoff, cubemap, Val(true), workspace)
    ranks = if keys isa _CubicalPackedKeys{true} &&
            eltype(data) <: Union{Float32,Float64} && h0 isa Vector{<:_CubicalImagePair} &&
            max(length(h0), length(h1)) >= 65536
        _cubical_normalized_duration_ranks(eltype(data))
    else
        nothing
    end
    result = [_cubical_image_diagram(filtration, field, Val(0), h0, workspace, ranks),
              _cubical_image_diagram(filtration, field, Val(1), h1, workspace, ranks)]
    for d in 2:dim_max
        push!(result, _backend_diagram(filtration, field, d, PersistenceInterval[]))
    end
    return result
end

function _ripserer(
    ::Val{:cubical_union_find}, filtration::Cubical{N}, cutoff, verbose, field, dim_max,
    reps, implicit
) where {N}
    if !(N in (2, 3)) || field !== Mod{2} || cutoff < 0 ||
        any(d -> _reps(reps, d), 0:dim_max) || !all(isfinite, filtration.data) ||
        isnan(threshold(filtration))
        return _ripserer(Val(:cohomology), filtration, cutoff, verbose, field, dim_max, reps, implicit)
    end
    if N == 2 && dim_max >= 1 && all(>(1), size(filtration.data)) &&
        length(filtration.data) <= typemax(Int32) - size(filtration.data, 1) - 2
        return _cubical_2d_diagrams(filtration, cutoff, field, dim_max, filtration.cubemap)
    elseif N == 3 && dim_max >= 1 && implicit
        if filtration isa Cubical{3,UInt8}
            keys = _cubical_packed_keys(filtration)
            levels = keys === nothing ? nothing : _CubicalByteLevels(zero(UInt8))
            # Compile only the reduction for the key width selected by this volume.
            return Base.inferencebarrier(_cubical_3d_diagrams)(
                filtration, cutoff, verbose, field, dim_max, keys, levels
            )::Vector{PersistenceDiagram}
        end
        return _cubical_3d_diagrams(filtration, cutoff, verbose, field, dim_max)
    elseif N == 3 && dim_max >= 1
        result = _ripserer(Val(:cohomology), filtration, cutoff, verbose, field, 1, reps, implicit)
        if dim_max >= 2
            push!(result, _backend_diagram(filtration, field, 2, _cubical_dual(filtration, cutoff)))
        end
    else
        # In 2D the primal edges and the dual edges are the same cells. The
        # primal forest is disjoint from the dual forest of a compatible order.
        primal = N == 2 && dim_max >= 1 ? falses(size(filtration.cubemap)) : nothing
        h0 = _cubical_h0(filtration, cutoff, primal)
        result = [_backend_diagram(filtration, field, 0, h0)]
        if dim_max >= N - 1
            @prog_println verbose "Computing dual cubical persistence..."
            h1 = _cubical_dual(filtration, cutoff, nothing, primal)
            push!(result, _backend_diagram(filtration, field, 1, h1))
        end
    end
    for d in length(result):dim_max
        push!(result, _backend_diagram(filtration, field, d, PersistenceInterval[]))
    end
    return result
end

_try_image_cubical(data, options, kwargs) = nothing

function _try_image_cubical(data::Matrix{T}, options, kwargs) where {T<:Union{Float32,Float64,UInt8}}
    8192 <= length(data) <= typemax(Int32) - size(data, 1) - 2 &&
        all(>(1), size(data)) && options.field === Mod{2} &&
        options.cutoff >= 0 && options.dim_max >= 1 &&
        !any(d -> _reps(options.reps, d), 0:options.dim_max) || return nothing
    isempty(kwargs) || keys(kwargs) == (:threshold,) || return nothing
    all(isfinite, data) || return nothing
    level = isempty(kwargs) ? maximum(data) : T(kwargs[:threshold])
    isnan(level) && return nothing
    filtration = Cubical{2,T,typeof(data)}(data, _CubicalImageMap(data), level)
    index_overflow_check(filtration, options.field, options.dim_max)
    return _cubical_2d_diagrams(filtration, options.cutoff, options.field, options.dim_max, nothing)
end

_try_byte_cubical(data, options, kwargs) = nothing

function _cubical_byte_range(data::Array{T}) where {T}
    lo, hi = T(Inf), T(-Inf)
    for value in data
        # Subtracting the offset must preserve every grade, including the
        # sign of zero, and all persistence lengths must remain exact.
        isinteger(value) && abs(value) <= 0x1p52 && !isequal(value, -zero(T)) ||
            return nothing
        lo = min(lo, value)
        hi = max(hi, value)
    end
    hi - lo <= 255 || return nothing
    return lo, hi
end

@inline function _cubical_float_cell(c::Cube{D,UInt8,3}, lo::T) where {D,T}
    return Cube{D,T,3}(index(c), lo + birth(c))
end

function _restore_cubical_intervals!(intervals, ::Val{D}, lo::T) where {D,T}
    for i in eachindex(intervals)
        bar = intervals[i]
        bc = birth_simplex(bar)::Cube{D,UInt8,3}
        dc = death_simplex(bar)::Union{Nothing,Cube{D+1,UInt8,3}}
        b = Float64(lo) + birth(bar)
        d = Float64(lo) + death(bar)
        bs = _cubical_float_cell(bc, lo)
        if isnothing(dc)
            intervals[i] = PersistenceInterval(b, d, (birth_simplex=bs, death_simplex=nothing))
        else
            ds = _cubical_float_cell(dc, lo)
            intervals[i] = PersistenceInterval(b, d, (birth_simplex=bs, death_simplex=ds))
        end
    end
    return nothing
end

function _try_byte_cubical(data::Array{T,3}, options, kwargs) where {T<:Union{Float32,Float64}}
    length(data) >= 8192 && options.implicit && options.field === Mod{2} &&
        options.cutoff >= 0 && options.dim_max >= 0 &&
        !any(d -> _reps(options.reps, d), 0:options.dim_max) || return nothing
    isempty(kwargs) || keys(kwargs) == (:threshold,) || return nothing

    bounds = _cubical_byte_range(data)
    isnothing(bounds) && return nothing
    lo, hi = bounds
    level = T(get(kwargs, :threshold, hi))
    level >= lo || return nothing
    # Round the cutoff before subtracting lo so a value just below an
    # integer grade cannot round up across that grade during subtraction.
    last_byte = UInt8(floor(Float64(min(level, hi))) - Float64(lo))
    packed = Cubical(UInt8.(data .- lo); threshold=last_byte)
    original = Cubical{3,T,typeof(data)}(data, _CubicalByteMap(packed.data, lo), level)
    index_overflow_check(original, options.field, options.dim_max)
    encoding = _cubical_packed_keys(packed)
    if !isnothing(encoding)
        levels = _CubicalByteLevels(lo)
        if iszero(options.dim_max)
            intervals = _cubical_h0_linear(packed, options.cutoff, nothing, encoding, levels)
            return [_cubical_diagram(original, options.field, 0, intervals, levels)]
        end
        return _cubical_3d_diagrams(packed, options.cutoff, options.verbose, options.field,
            options.dim_max, encoding, levels, original)
    end
    result = Base.inferencebarrier(_ripserer)(
        Val(:cubical_union_find), packed, options.cutoff, options.verbose,
        options.field, options.dim_max, options.reps, options.implicit
    )

    # Volumes beyond the packed index range use the generic forests and
    # restore the grade type and metadata after reduction.
    for i in eachindex(result)
        diagram = result[i]
        if i <= 3
            _restore_cubical_intervals!(diagram.intervals, Val(i - 1), lo)
        end
        meta = merge(diagram.meta, (filtration=original, threshold=Float64(level)))
        result[i] = PersistenceDiagram(diagram.intervals, meta)
    end
    return result
end

function _sort_cubical_grade_bucket!(words, scratch, counts, first, last, ::Val{Bits}) where {Bits}
    @inbounds begin
        low = high = words[first] >>> 32
        for i in (first + 1):last
            prefix = words[i] >>> 32
            low = min(low, prefix)
            high = max(high, prefix)
        end
        # The bucket fill preserves cell order within each grade prefix.
        # A stable pass can ignore the low 32 bits containing cell IDs.
        remaining = 64 - leading_zeros(low ⊻ high)
        start, stop = first, 1
        input, output = words, scratch
        n = last - first + 1
        digit_mask = UInt64((1 << Bits) - 1)
        for shift in 32:Bits:(31 + remaining)
            fill!(counts, 0)
            for i in start:(start+n-1)
                digit = Int((input[i] >>> shift) & digit_mask) + 1
                counts[digit] += 1
            end
            next = stop
            for i in eachindex(counts)
                count = counts[i]
                counts[i] = next
                next += count
            end
            for i in start:(start+n-1)
                word = input[i]
                digit = Int((word >>> shift) & digit_mask) + 1
                index = counts[digit]
                output[index] = word
                counts[digit] = index + 1
            end
            input, output = output, input
            start, stop = stop, start
        end
        input === words || copyto!(words, first, scratch, 1, n)
    end
    return nothing
end

@inline function _cubical_quantized_prefix(value, lo, scale)
    return unsafe_trunc(UInt64, (Float64(value) - lo) * scale)
end

function _bucket_cubical_vertex_prefixes(values, lo, hi, workspace)
    lower = Float64(lo)
    # The unused top code leaves room for rounding in the normalization.
    scale = Float64(0xfffffffe) / (Float64(hi) - lower)
    if VERSION < v"1.9" || !isfinite(scale) || iszero(scale)
        return _ordered_cubical_float_words(eachindex(values), values, Val(false), Val(false)), nothing
    end

    # The arithmetic prefix is monotone even across zero. The original
    # grades resolve ties, so no value is rounded for persistence.
    counts = zeros(Int, 256)
    @inbounds for value in values
        prefix = _cubical_quantized_prefix(value, lower, scale)
        counts[Int(prefix >>> 24) + 1] += 1
    end
    largest = maximum(counts)
    if largest > length(values) ÷ 2
        return _ordered_cubical_float_words(eachindex(values), values, Val(false), Val(false)), nothing
    end
    ends = cumsum(counts)
    positions = [1; ends[1:(end - 1)] .+ 1]
    words = workspace === nothing ? Vector{UInt64}(undef, length(values)) : workspace
    @inbounds for i in eachindex(values)
        prefix = _cubical_quantized_prefix(values[i], lower, scale)
        bucket = Int(prefix >>> 24) + 1
        slot = positions[bucket]
        words[slot] = (prefix << 32) | UInt64(i)
        positions[bucket] = slot + 1
    end
    return words, counts
end

function _rank_normalized_cubical_volume(data::Array{T,3}) where {T}
    codes = zeros(UInt32, 256)
    @inbounds for value in data
        code = _cubical_normalized_byte_code(value)
        value == T(code / 255) && !isequal(value, -zero(T)) || return nothing
        codes[code + 1] = 1
    end

    levels = Vector{T}(undef, sum(codes))
    rank = 0
    @inbounds for i in eachindex(codes)
        iszero(codes[i]) && continue
        rank += 1
        levels[rank] = T((i - 1) / 255)
        codes[i] = rank
    end
    ranks = similar(data, UInt32)
    @inbounds for i in eachindex(data)
        ranks[i] = codes[_cubical_normalized_byte_code(data[i]) + 1]
    end
    return ranks, levels
end

function _radix_cubical_prefixes!(words, scratch, counts, first, last)
    # The bucket fixes the upper byte, leaving three more bytes.
    # Count them in one read before the stable passes.
    fill!(counts, 0)
    mask = UInt64(255)
    @inbounds for i in first:last
        prefix = words[i] >>> 32
        counts[Int(prefix & mask) + 1, 1] += 1
        counts[Int((prefix >>> 8) & mask) + 1, 2] += 1
        counts[Int((prefix >>> 16) & mask) + 1, 3] += 1
    end
    n = last - first + 1
    from, to = first, 1
    input, output = words, scratch
    @inbounds for pass in 1:3
        offset = to
        uniform = false
        for digit in axes(counts, 1)
            count = counts[digit, pass]
            counts[digit, pass] = offset
            offset += count
            # When all codes share this digit the stable pass is already done.
            if count == n
                uniform = true
                break
            end
        end
        uniform && continue
        shift = 32 + 8(pass - 1)
        for i in from:(from + n - 1)
            word = input[i]
            digit = Int((word >>> shift) & mask) + 1
            position = counts[digit, pass]
            output[position] = word
            counts[digit, pass] = position + 1
        end
        input, output = output, input
        from, to = to, from
    end
    return input, from
end

function _emit_cubical_rank_range!(ranks, levels, values, order, i, last, k, refine)
    previous = iszero(k) ? eltype(values)(-Inf) : levels[k]
    @inbounds while i <= last
        next = i + 1
        if refine
            prefix = order[i] >>> 32
            while next <= last && (order[next] >>> 32) == prefix
                next += 1
            end
            if next == i + 1
                # This prefix occurs once, so its grade starts a new rank.
                vertex = order[i] % UInt32
                previous = values[vertex]
                k += 1
                levels[k] = previous
                ranks[vertex] = k
                i = next
                continue
            elseif next == i + 2
                if values[order[i + 1] % UInt32] < values[order[i] % UInt32]
                    order[i], order[i + 1] = order[i + 1], order[i]
                end
            elseif next > i + 2
                sort!(view(order, i:(next - 1)); lt=(a, b) -> begin
                    x, y = values[a % UInt32], values[b % UInt32]
                    x == y ? a < b : x < y
                end)
            end
        end
        for j in i:(next - 1)
            vertex = order[j] % UInt32
            grade = values[vertex]
            if grade != previous
                k += 1
                levels[k] = grade
                previous = grade
            end
            ranks[vertex] = k
        end
        i = next
    end
    return k
end

function _rank_cubical_volume(data::Array{T,3}, workspace=nothing) where {T}
    values = vec(data)
    lo, hi = extrema(values)
    lo == hi && return fill(UInt32(1), size(data)), T[lo]
    if T <: Union{Float32,Float64} && 0 <= lo <= hi <= 1
        normalized = _rank_normalized_cubical_volume(data)
        normalized === nothing || return normalized
    end
    words, buckets = _bucket_cubical_vertex_prefixes(values, lo, hi, workspace)
    ranks = similar(data, UInt32)
    levels = similar(values)
    k = 0
    if buckets === nothing
        k = _emit_cubical_rank_range!(ranks, levels, values, words, 1, length(words), k, false)
    else
        scratch = Vector{UInt64}(undef, maximum(buckets))
        counts = Matrix{Int}(undef, 256, 3)
        start = 1
        for count in buckets
            iszero(count) && continue
            sorted, first = _radix_cubical_prefixes!(words, scratch, counts, start, start + count - 1)
            k = _emit_cubical_rank_range!(ranks, levels, values, sorted, first, first + count - 1, k, true)
            start += count
        end
    end
    resize!(levels, k)
    return ranks, levels
end

_try_ranked_cubical(data, options, kwargs) = nothing

function _try_ranked_cubical(data::Array{T,3}, options, kwargs) where {T<:Union{Float32,Float64}}
    all(>(1), size(data)) &&
        options.implicit && options.field === Mod{2} && options.cutoff >= 0 &&
        options.dim_max in (1, 2) && !any(d -> _reps(options.reps, d), 0:options.dim_max) ||
        return nothing
    isempty(kwargs) || keys(kwargs) == (:threshold,) || return nothing
    _cubical_square_ranks_fit(size(data), prod(2 .* size(data) .- 1)) || return nothing

    # The dual sweep distinguishes signed zeros; the primal and middle
    # sweeps treat them as ties. Use ordinary grades for these inputs.
    all(x -> isfinite(x) && !isequal(x, -zero(T)), data) || return nothing
    level = T(get(kwargs, :threshold, Inf))
    isnan(level) && return nothing
    reuse = Val(length(data) >= 8192)
    return _ranked_cubical(data, options, level, isempty(kwargs), reuse)
end

# Retain at most 8 MiB for the packed grades. Returned filtrations use their
# own rank map. Taking the buffer out of the slot gives each call exclusive use.
const _cubical_rank_scratch = Ref{Union{Nothing,Array{UInt32,3}}}(nothing)
const _cubical_rank_scratch_lock = ReentrantLock()

function _take_cubical_rank_scratch(shape)
    reused = lock(_cubical_rank_scratch_lock) do
        cached = _cubical_rank_scratch[]
        if cached !== nothing && size(cached) == shape
            _cubical_rank_scratch[] = nothing
            return cached
        end
        return nothing
    end
    return reused === nothing ? Array{UInt32,3}(undef, shape) : reused
end

function _ranked_cubical(
    data::Array{T,3}, options, level, default_threshold, ::Val{Reuse}
) where {T,Reuse}
    shape = 2 .* size(data) .- 1
    if Reuse && prod(shape) < typemax(Int32) && level != -Inf
        palette = _cubical_byte_palette(data)
        if palette !== nothing
            codes, levels = palette
            selected = default_threshold ? levels[Int(maximum(codes)) + 1] : level
            limit = searchsortedlast(levels, iszero(selected) ? zero(T) : selected)
            if !iszero(limit)
                return _cubical_palette_diagrams(data, codes, levels, selected, limit, options)
            end
        end
    end
    reuse_scratch = Reuse && prod(shape) <= (1 << 21)
    cubemap = reuse_scratch ? _take_cubical_rank_scratch(shape) : Array{UInt32,3}(undef, shape)
    try
        workspace = if Reuse && length(data) >= (1 << 20) && length(cubemap) >= 2length(data)
            # The expansion below overwrites this storage after ranking.
            reinterpret(UInt64, view(vec(cubemap), 1:2length(data)))
        end
        ranks, levels = _rank_cubical_volume(data, workspace)
        default_threshold && (level = last(levels))
        # Threshold comparison admits +0.0 even when the cutoff is -0.0.
        rank_limit = searchsortedlast(levels, iszero(level) ? zero(T) : level)
        _stream_cubemap!(cubemap, ranks)
        packed = Cubical{3,UInt32,typeof(ranks)}(ranks, cubemap, UInt32(rank_limit))
        return _ranked_cubical_diagrams(packed, data, ranks, levels, level, options, Val(Reuse))
    finally
        # Skip retention during package precompilation.
        if reuse_scratch && ccall(:jl_generating_output, Cint, ()) == 0
            lock(_cubical_rank_scratch_lock) do
                _cubical_rank_scratch[] = cubemap
            end
        end
    end
end

function _cubical_byte_palette(data::Array{T,3}) where {T}
    # Values normalized from bytes already have exact ordinal codes.
    codes = _normalized_cubical_codes(data)
    if codes !== nothing
        return codes, [T(code / 255) for code in 0:255]
    end
    return _small_cubical_palette(data)
end

@inline function _cubical_palette_index!(indices, levels, grade)
    next = length(levels) + 1
    index = get!(indices, grade, UInt16(next))
    if index == next
        next <= 256 || return UInt16(0)
        push!(levels, grade)
    end
    return index
end

function _small_cubical_palette(data::Array{T,3}) where {T}
    indices = Dict{T,UInt16}()
    sizehint!(indices, 256)
    levels = T[]
    # Sample across the volume before allocating space for the codes.
    @inbounds for i in 1:max(1, length(data) ÷ 512):length(data)
        iszero(_cubical_palette_index!(indices, levels, data[i])) && return nothing
    end
    codes = similar(data, UInt8)
    @inbounds for i in eachindex(data, codes)
        index = _cubical_palette_index!(indices, levels, data[i])
        iszero(index) && return nothing
        codes[i] = UInt8(index - 1)
    end
    order = sortperm(levels)
    ordinal = Vector{UInt8}(undef, length(levels))
    @inbounds for (rank, index) in enumerate(order)
        ordinal[index] = UInt8(rank - 1)
    end
    @inbounds @simd for i in eachindex(codes)
        codes[i] = ordinal[Int(codes[i]) + 1]
    end
    return codes, levels[order]
end

function _normalized_cubical_codes(data::Array{T,3}) where {T}
    # Reject continuously graded volumes before allocating the byte array.
    @inbounds for i in 1:min(length(data), 32)
        _cubical_normalized_byte(data[i]) || return nothing
    end
    codes = similar(data, UInt8)
    @inbounds for i in eachindex(data, codes)
        value = data[i]
        0 <= value <= 1 || return nothing
        code = _cubical_normalized_byte_code(value)
        value == T(code / 255) || return nothing
        codes[i] = code
    end
    return codes
end

function _cubical_palette_diagrams(data::Array{T,3}, codes, levels, level, rank_limit, options) where {T}
    packed = Cubical(codes; threshold=UInt8(rank_limit - 1))
    original = Cubical{3,T,typeof(data)}(data, _CubicalRankMap(codes, levels), level)
    index_overflow_check(original, options.field, options.dim_max)
    encoding = _cubical_packed_keys(packed)
    return _cubical_3d_diagrams(packed, options.cutoff, options.verbose, options.field, options.dim_max,
                               encoding, _CubicalByteLevels(levels), original)
end

function _ranked_cubical_diagrams(packed, data::Array{T,3}, ranks, levels, level, options, ::Val{Reuse}) where {T,Reuse}
    original = Cubical{3,T,typeof(data)}(data, _CubicalRankMap(ranks, levels), level)
    index_overflow_check(original, options.field, options.dim_max)
    encoding = if Reuse
        # The four bucket sorts can share their positions on a single worker.
        positions = _cubical_parallel_volume(packed) ? nothing : Vector{Int32}(undef, length(levels))
        _CubicalRankKeys{true}(length(levels), positions)
    else
        _CubicalRankKeys(length(levels))
    end
    return _cubical_3d_diagrams(packed, options.cutoff, options.verbose, options.field, options.dim_max,
                               encoding, levels, original)
end
