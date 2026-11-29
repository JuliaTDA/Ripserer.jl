struct _CubicalGradeOrder{T} <: Base.Order.Ordering
    grades::Vector{T}
end

@inline function Base.Order.lt(order::_CubicalGradeOrder, a, b)
    @inbounds x, y = order.grades[a], order.grades[b]
    return x == y ? a > b : x < y
end

# One bit per signed coordinate direction, in increasing linear offset order.
# A cofacet is a square touching the edge along an axis transverse to the edge.
@inline function _cubical_cofacet_mask(dual, grades, limit, edge, axis, coordinates, shape, offsets)
    mask = zero(UInt8)
    @inbounds for i in 1:3
        i == axis && continue
        if coordinates[i] > 1
            face = edge + offsets[4 - i]
            grades[face] <= limit && !dual[face] && (mask |= UInt8(1) << (3 - i))
        end
        if coordinates[i] < shape[i]
            face = edge + offsets[i + 3]
            grades[face] <= limit && !dual[face] && (mask |= UInt8(1) << (i + 2))
        end
    end
    return mask
end

# In the remaining matrix, an equal-grade pair is apparent when the face is
# the oldest cofacet of the edge and the edge is its youngest uncleared facet.
@inline function _cubical_apparent_pair(grades, primal, offsets, strides, edge, axis, mask)
    @inbounds level = grades[edge]
    @inbounds while !iszero(mask)
        i = 8 - leading_zeros(mask)
        mask ⊻= UInt8(1) << (i - 1)
        face = edge + offsets[i]
        grades[face] == level || continue
        other_axis = i <= 3 ? 4 - i : i - 3
        a, b = strides[axis], strides[other_axis]
        for candidate in (face - a, face - b, face + a, face + b)
            if candidate < edge && !primal[candidate] && grades[candidate] == level
                return 0, 0
            end
        end
        return face, i
    end
    return 0, 0
end

@inline function _add_cubical_column!(
    columns, links, grades, primal, dual, offsets, strides, shape,
    coordinates, vertex, limit, ::Val{Axis}
) where {Axis}
    @inbounds begin
        coordinates[Axis] < shape[Axis] || return nothing
        edge = vertex + strides[Axis]
        (primal[edge] || grades[edge] > limit) && return nothing
        _register_cubical_column!(columns, links, grades, primal, dual,
            offsets, strides, shape, coordinates, edge, limit, Val(Axis))
    end
    return nothing
end

struct _CubicalColumnBuckets{K}
    positions::Vector{Int32}
    keys::K
end

@inline _cubical_column_mark(axis) = UInt8(1) << (3 - axis)

@inline function _store_cubical_column!(columns, links, grades, edge, mask, axis)
    @inbounds links[edge] = mask
    push!(columns, edge)
    return nothing
end

@inline function _store_cubical_column!(buckets::_CubicalColumnBuckets, links, grades, edge, mask, axis)
    # The cofacet mask always excludes both directions parallel to the edge.
    @inbounds begin
        links[edge] = mask | _cubical_column_mark(axis)
        buckets.positions[Int(_cubical_grade_key(buckets.keys, grades[edge])) + 1] += 1
    end
    return nothing
end

@inline function _register_cubical_column!(
    columns, links, grades, primal, dual, offsets, strides, shape,
    coordinates, edge, limit, ::Val{Axis}
) where {Axis}
    @inbounds begin
        mask = _cubical_cofacet_mask(dual, grades, limit, edge, Axis, coordinates, shape, offsets)
        face, direction = _cubical_apparent_pair(grades, primal, offsets, strides, edge, Axis, mask)
        if iszero(face)
            _store_cubical_column!(columns, links, grades, edge, mask, Axis)
        else
            links[edge] = mask
            links[face] = direction
        end
    end
    return nothing
end

function _cubical_middle_columns(filtration, primal, dual)
    grades = vec(filtration.cubemap)
    sx, sy, _ = size(filtration.cubemap)
    shape = size(filtration.data)
    strides = (1, sx, sx * sy)
    offsets = (-strides[3], -strides[2], -1, 1, strides[2], strides[3])
    # Edge positions store cofacet masks and square positions store the
    # direction to an apparent partner. The two sets of cells are disjoint.
    links = zeros(UInt8, length(grades))
    columns = Int[]
    limit = threshold(filtration)
    @inbounds for z in 1:shape[3], y in 1:shape[2], x in 1:shape[1]
        coordinates = (x, y, z)
        vertex = 2x - 1 + 2(y - 1) * sx + 2(z - 1) * strides[3]
        _add_cubical_column!(columns, links, grades, primal, dual, offsets,
            strides, shape, coordinates, vertex, limit, Val(1))
        _add_cubical_column!(columns, links, grades, primal, dual, offsets,
            strides, shape, coordinates, vertex, limit, Val(2))
        _add_cubical_column!(columns, links, grades, primal, dual, offsets,
            strides, shape, coordinates, vertex, limit, Val(3))
    end
    return columns, links, offsets
end

@inline function _cubical_columns_in_line!(columns, links, grades, dual, primal, chunks,
                                           base, width, y, z, offsets, strides, shape, limit,
                                           ::Val{Axis}) where {Axis}
    first = base + (Axis == 1 ? 1 : 0)
    last = base + (Axis == 1 ? width - 2 : width - 1)
    first <= last || return nothing
    first_word, last_word = first >>> 6, last >>> 6
    parity = iseven(first) ? UInt64(0x5555555555555555) : UInt64(0xaaaaaaaaaaaaaaaa)
    @inbounds for word in first_word:last_word
        bits = parity & ~chunks[word + 1]
        word == first_word && (bits &= typemax(UInt64) << (first & 63))
        word == last_word && (bits &= typemax(UInt64) >>> (63 - (last & 63)))
        while !iszero(bits)
            edge = 64word + trailing_zeros(bits) + 1
            bits &= bits - UInt64(1)
            grades[edge] > limit && continue
            x = (edge - base + 1) >>> 1
            _register_cubical_column!(columns, links, grades, primal, dual,
                offsets, strides, shape, (x, y, z), edge, limit, Val(Axis))
        end
    end
    return nothing
end

function _cubical_columns_in_cell_order(
    filtration, primal, dual, grades, keys, links=zeros(UInt8, length(grades))
)
    # For large volumes, stream the marked columns out of the cofacet map.
    # A short ID list avoids the extra map scan on smaller volumes.
    if length(filtration.data) >= (1 << 22)
        buckets = _CubicalColumnBuckets(_cubical_positions(keys), keys)
        return _cubical_columns_in_cell_order(filtration, primal, dual, grades, keys, links, buckets)
    end
    return _cubical_columns_in_cell_order(filtration, primal, dual, grades, keys, links, Int32[])
end

function _cubical_columns_in_cell_order(filtration, primal, dual, grades, keys, links, columns)
    sx, sy, sz = size(filtration.cubemap)
    strides = (1, sx, sx * sy)
    offsets = (-strides[3], -strides[2], -1, 1, strides[2], strides[3])
    shape = size(filtration.data)
    limit = threshold(filtration)
    # Visit candidate edges in consecutive lines for stable grade buckets.
    chunks = primal.chunks
    @inbounds for z in 1:sz, y in 1:sy
        iseven(y) && iseven(z) && continue
        base = (z - 1) * strides[3] + (y - 1) * sx
        py, pz = (y + 1) >>> 1, (z + 1) >>> 1
        if iseven(z)
            _cubical_columns_in_line!(columns, links, grades, dual, primal, chunks,
                                      base, sx, py, pz, offsets, strides, shape, limit, Val(3))
        elseif iseven(y)
            _cubical_columns_in_line!(columns, links, grades, dual, primal, chunks,
                                      base, sx, py, pz, offsets, strides, shape, limit, Val(2))
        else
            _cubical_columns_in_line!(columns, links, grades, dual, primal, chunks,
                                      base, sx, py, pz, offsets, strides, shape, limit, Val(1))
        end
    end
    return _cubical_bucket_columns!(columns, grades, links, sx, sy, sz, keys), links, offsets
end

function _cubical_bucket_starts!(positions)
    first = 1
    @inbounds for grade in length(positions):-1:1
        count = positions[grade]
        positions[grade] = first
        first += count
    end
    return first - 1
end

function _cubical_bucket_columns!(columns::Vector{Int32}, grades, links, sx, sy, sz, keys)
    positions = _cubical_positions(keys)
    @inbounds for id in columns
        positions[Int(_cubical_grade_key(keys, grades[id])) + 1] += 1
    end
    _cubical_bucket_starts!(positions)
    sorted = similar(columns)
    @inbounds for id in columns
        slot = Int(_cubical_grade_key(keys, grades[id])) + 1
        sorted[positions[slot]] = id
        positions[slot] += 1
    end
    return sorted
end

function _cubical_bucket_columns!(buckets::_CubicalColumnBuckets, grades, links, sx, sy, sz, keys)
    positions = buckets.positions
    # Restore each mask when emitting its column. Consecutive cell IDs
    # preserve the original order of equal grades.
    sorted = Vector{Int32}(undef, _cubical_bucket_starts!(positions))
    @inbounds for z in 1:sz, y in 1:sy
        iseven(y) && iseven(z) && continue
        axis = iseven(z) ? 3 : iseven(y) ? 2 : 1
        mark = _cubical_column_mark(axis)
        base = (z - 1) * sx * sy + (y - 1) * sx
        for id in (base + (axis == 1 ? 2 : 1)):2:(base + sx)
            link = links[id]
            iszero(link & mark) && continue
            links[id] = link ⊻ mark
            slot = Int(_cubical_grade_key(keys, grades[id])) + 1
            sorted[positions[slot]] = id
            positions[slot] += 1
        end
    end
    return sorted
end

@inline function _add_cubical_cofacets!(heap, edge, pivot, cofacets, offsets, grades, keys, order)
    @inbounds mask = cofacets[edge]
    while !iszero(mask)
        i = trailing_zeros(mask)
        mask &= mask - UInt8(1)
        @inbounds face = edge + offsets[i + 1]
        face == pivot || heappush!(heap, _cubical_key(keys, grades, face), order)
    end
end

@inline function _cubical_pivot!(heap, order)
    while !isempty(heap)
        pivot = heappop!(heap, order)
        odd = true
        @inbounds while !isempty(heap) && heap[1] == pivot
            heappop!(heap, order)
            odd = !odd
        end
        odd && return pivot
    end
    return zero(eltype(heap))
end

function _cubical_square_ranks_fit(shape, cubemap_length)
    # Cell IDs still index the full map. Each top cell pairs with a
    # distinct square in the dual forest, even at a finite threshold.
    cubemap_length <= typemax(Int32) || return false
    nx, ny, nz = shape
    x, y, z = nx - 1, ny - 1, nz - 1
    remaining = 2x * y * z + x * y + x * z + y * z
    return remaining < _CUBICAL_WIDE_PIVOT_TREE_LIMIT
end

function _cubical_middle(filtration::Cubical{3}, cutoff, verbose, primal, dual;
                         keys=_cubical_packed_keys(filtration), levels=nothing, output=filtration)
    cubemap_length = length(filtration.cubemap)
    # Packed grades compact the square rows before indexing the pivot tree.
    # Only the cell IDs need to fit at this point.
    fits = keys isa _CubicalPackedKeys ? cubemap_length <= typemax(Int32) :
           _cubical_square_ranks_fit(size(filtration.data), cubemap_length)
    if length(filtration.data) >= 8192 && fits
        return _cubical_middle_tree(filtration, cutoff, verbose, primal, dual, keys, levels, output)
    end
    K = isnothing(keys) ? Int : _cubical_key_type(keys)
    return _cubical_middle(filtration, cutoff, verbose, primal, dual, keys, K, levels, output)
end

function _sort_cubical_middle_columns!(columns, grades, keys)
    if isnothing(keys)
        if length(columns) >= 4096 && length(grades) <= typemax(UInt32) &&
                eltype(grades) <: Union{Float32,Float64}
            return _sort_cubical_float_indices!(columns, grades, Val(true), Val(false))
        end
        order = _CubicalGradeOrder(grades)
        sort!(columns; order=Base.Order.ReverseOrdering(order))
    else
        # Build each packed key once instead of accessing scattered grades
        # again for every comparison.
        codes = [_cubical_key(keys, grades, cell) for cell in columns]
        sort!(codes; rev=true)
        @inbounds for i in eachindex(columns)
            columns[i] = _cubical_cell(keys, codes[i])
        end
    end
    return columns
end

# The ranked array path reuses square slots. Two opposite, unchanged
# edges recover the grade of the square as their lower-star maximum.
@inline _cubical_middle_death_grade(grades, pivot, ::Nothing) = (@inbounds grades[pivot])

@inline function _cubical_middle_death_grade(grades, pivot, width::Int)
    stride = isodd((pivot - 1) % width) ? 1 : width
    @inbounds return max(grades[pivot - stride], grades[pivot + stride])
end

@inline function _cubical_middle_interval!(
    intervals, grid, grades, edge, pivot, cutoff, levels=nothing, width=nothing
)
    @inbounds begin
        G = isnothing(levels) ? eltype(grades) : eltype(levels)
        grade = grades[edge]
        end_grade = iszero(pivot) ? nothing : _cubical_middle_death_grade(grades, pivot, width)
        if !isnothing(levels) && grade == end_grade
            return nothing
        end
        value = _cubical_decode_grade(levels, grade)
        a = Float64(value)
        death_grade = isnothing(end_grade) ? nothing : _cubical_decode_grade(levels, end_grade)
        b = isnothing(death_grade) ? Inf : Float64(death_grade)
        if b - a > cutoff
            birth_cube = Cube{1,G,3}(grid[edge], value)
            if isnothing(death_grade)
                push!(intervals, PersistenceInterval(a, b, (birth_simplex=birth_cube, death_simplex=nothing)))
            else
                death_cube = Cube{2,G,3}(grid[pivot], death_grade)
                push!(intervals, PersistenceInterval(a, b, (birth_simplex=birth_cube, death_simplex=death_cube)))
            end
        end
    end
    return nothing
end

function _cubical_middle(
    filtration::Cubical{3,T}, cutoff, verbose, primal, dual, keys, ::Type{K},
    levels=nothing, output=filtration
) where {T,K}
    grades = vec(filtration.cubemap)
    order = isnothing(keys) ? _CubicalGradeOrder(grades) : Base.Order.Forward
    columns, links, offsets = _cubical_middle_columns(filtration, primal, dual)
    _sort_cubical_middle_columns!(columns, grades, keys)
    pivots = zeros(K, length(grades))
    starts = Int[1]
    reduced = K[]
    heap = K[]
    intervals = PersistenceInterval[]
    grid = CartesianIndices(filtration.cubemap)
    verbose && (progress = Progress(length(columns); desc="Computing cubical H₁ intervals... "))
    @inbounds for edge in columns
        _add_cubical_cofacets!(heap, edge, 0, links, offsets, grades, keys, order)
        row = _cubical_pivot!(heap, order)
        pivot = 0
        while !iszero(row)
            pivot = _cubical_cell(keys, row)
            direction = links[pivot]
            if !iszero(direction)
                source = pivot - offsets[direction]
                _add_cubical_cofacets!(heap, source, pivot, links, offsets, grades, keys, order)
            else
                previous = pivots[pivot]
                iszero(previous) && break
                for i in starts[previous]:(starts[previous + 1] - 1)
                    heappush!(heap, reduced[i], order)
                end
            end
            row = _cubical_pivot!(heap, order)
        end
        if !iszero(row)
            # Store the reduced square IDs, omitting the pivot. Rebuilding
            # this support from source edges repeats cancellations on reuse.
            pivots[pivot] = length(starts)
            row = _cubical_pivot!(heap, order)
            while !iszero(row)
                push!(reduced, row)
                row = _cubical_pivot!(heap, order)
            end
            push!(starts, length(reduced) + 1)
        else
            pivot = 0
        end

        _cubical_middle_interval!(intervals, grid, grades, edge, pivot, cutoff, levels)
        verbose && next!(progress)
    end
    return _cubical_diagram(output, Mod{2}, 1, intervals, levels)
end
