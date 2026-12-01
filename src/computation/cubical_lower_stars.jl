const _CUBICAL_AXES_2D = (CartesianIndex(-1, 0), CartesianIndex(0, -1),
                         CartesianIndex(1, 0), CartesianIndex(0, 1))

@inline _previous_cubical_axis(axis) = axis == 1 ? 4 : axis - 1

function _cubical_lower_star_table()
    table = Vector{NTuple{3,UInt8}}(undef, 256)
    for mask in 0:255
        axes = mask & 0x0f
        corners = mask >>> 4
        edge_parent = collect(1:4)
        face_parent = collect(1:4)
        for axis in 1:4
            next = axis == 4 ? 1 : axis + 1
            previous = _previous_cubical_axis(axis)
            bit = 1 << (axis - 1)
            if !iszero(corners & bit)
                edge_parent[_cubical_root!(edge_parent, axis)] = _cubical_root!(edge_parent, next)
            end
            if !iszero(axes & bit)
                face_parent[_cubical_root!(face_parent, previous)] = _cubical_root!(face_parent, axis)
            end
        end

        # One axial neighbour per component of the lower link. The
        # connecting paths through earlier diagonal vertices already exist.
        selected = falses(4)
        primal = 0
        for axis in 1:4
            bit = 1 << (axis - 1)
            iszero(axes & bit) && continue
            root = _cubical_root!(edge_parent, axis)
            if !selected[root]
                primal |= bit
                selected[root] = true
            end
        end

        # A corner bit marks a square that enters the dual sweep at this
        # vertex. Attach it to an older square in its local component, or
        # keep one new square as a root when the whole component is new.
        representative = zeros(Int, 4)
        for square in 1:4
            root = _cubical_root!(face_parent, square)
            if iszero(representative[root]) || iszero(corners & (1 << (square - 1)))
                representative[root] = square
            end
        end
        target = ntuple(4) do square
            iszero(corners & (1 << (square - 1))) && return square
            return representative[_cubical_root!(face_parent, square)]
        end
        dual = 0
        projection = 0
        for axis in 1:4
            previous = _previous_cubical_axis(axis)
            if target[previous] != target[axis]
                dual |= axes & (1 << (axis - 1))
            end
            projection |= (target[axis] - 1) << (2(axis - 1))
        end
        # With a connected lower link, adding the star can fill a hole
        # but cannot merge primal components or create a hole. All dual
        # links between older squares at that vertex are redundant.
        table[mask + 1] = (primal, count_ones(primal) > 1 ? dual : 0, projection)
    end
    return table
end

const _CUBICAL_LOWER_STAR_TABLE = _cubical_lower_star_table()

@inline function _cubical_lower_star_mask(data, vertex, x, y, width, height)
    @inbounds begin
        # Break equal vertex grades by increasing linear index. Only
        # evaluate a corner when both bordering axial neighbours are earlier.
        grade = data[vertex]
        west = x > 1 && data[vertex - 1] <= grade
        south = y > 1 && data[vertex - width] <= grade
        east = x < width && data[vertex + 1] < grade
        north = y < height && data[vertex + width] < grade
        southwest = west && south && data[vertex - width - 1] <= grade
        southeast = south && east && data[vertex - width + 1] <= grade
        northeast = east && north && data[vertex + width + 1] < grade
        northwest = north && west && data[vertex + width - 1] < grade
        return Int(west) | Int(south) << 1 | Int(east) << 2 | Int(north) << 3 |
            Int(southwest) << 4 | Int(southeast) << 5 | Int(northeast) << 6 | Int(northwest) << 7
    end
end

struct _CubicalDualGrid{T}
    parent::Vector{Int32}
    grades::Vector{T}
end

struct _CubicalImageDualGrid
    parent::Vector{Int32}
end

# The reverse sweep changes parent links and leaves the birth grades intact.
Base.copy(grid::_CubicalDualGrid) = _CubicalDualGrid(copy(grid.parent), grid.grades)

@inline function _cubical_lower_star_row_masks!(masks, data, first, last, y, width, height)
    @inbounds if y == 1 || y == height
        for x in 1:width
            vertex = first + x - 1
            masks[vertex] = _cubical_lower_star_mask(data, vertex, x, y, width, height)
        end
    else
        masks[first] = _cubical_lower_star_mask(data, first, 1, y, width, height)
        masks[last] = _cubical_lower_star_mask(data, last, width, y, width, height)
        # Adjacent interior vertices compare the same linear offsets. A
        # separate pass allows SIMD before the irregular projection writes.
        @simd for v in (first + 1):(last - 1)
            grade = data[v]
            west = data[v - 1] <= grade
            south = data[v - width] <= grade
            east = data[v + 1] < grade
            north = data[v + width] < grade
            southwest = west & south & (data[v - width - 1] <= grade)
            southeast = south & east & (data[v - width + 1] <= grade)
            northeast = east & north & (data[v + width + 1] < grade)
            northwest = north & west & (data[v + width - 1] < grade)
            masks[v] = UInt8(west) | UInt8(south) << 1 | UInt8(east) << 2 | UInt8(north) << 3 |
                UInt8(southwest) << 4 | UInt8(southeast) << 5 |
                UInt8(northeast) << 6 | UInt8(northwest) << 7
        end
    end
    return nothing
end

@inline function _cubical_image_square_grade(data, latest, square, width)
    # The latest vertex has the maximum grade. Recheck the four corners
    # for -0 so a tied +0 takes precedence just as in the cubemap.
    if latest isa AbstractFloat && iszero(latest) && signbit(latest)
        first = square - width - 1
        @inbounds return max(max(data[first], data[first + 1]),
                             max(data[first + width], data[first + width + 1]))
    end
    return latest
end

function _prepare_cubical_star_rows!(primal_parent, dual_parent, grades, masks, events,
                                    data, cubemap, limit, rows)
    width, height = size(data)
    map_width = cubemap === nothing ? 2width - 1 : size(cubemap, 1)
    corners_in_map = (-1 - map_width, 1 - map_width, 1 + map_width, -1 + map_width)
    offsets = (-1, -width, 1, width)
    event_count = 0
    @inbounds for y in rows
        first = (y - 1) * width + 1
        if cubemap === nothing
            _cubical_lower_star_row_masks!(masks, data, first, first + width - 1, y, width, height)
        end
        for x in 1:width
            vertex = first + x - 1
            grade = data[vertex]
            mask = cubemap === nothing ? Int(masks[vertex]) :
                _cubical_lower_star_mask(data, vertex, x, y, width, height)
            primal, dual, projection = _CUBICAL_LOWER_STAR_TABLE[mask + 1]
            if !iszero(primal) && grade <= limit
                axis = trailing_zeros(primal) + 1
                primal_parent[vertex] = vertex + offsets[axis]
                primal &= primal - UInt8(1)
            else
                primal = 0x00
                cubemap === nothing && (primal_parent[vertex] = vertex)
            end
            corners = mask >>> 4
            if !iszero(corners)
                squares = (vertex, vertex + 1, vertex + width + 1, vertex + width)
                map_vertex = 2x - 1 + 2(y - 1) * map_width
                while !iszero(corners)
                    i = trailing_zeros(corners)
                    corners &= corners - 1
                    target = Int((projection >>> (2i)) & 0x03)
                    square = squares[i + 1]
                    if i == target && cubemap === nothing
                        # A negative link marks a root and identifies the
                        # input vertex that supplied its grade.
                        dual_parent[square] = -vertex
                    elseif i == target
                        grades[square] = cubemap[map_vertex + corners_in_map[i + 1]]
                    else
                        dual_parent[square] = squares[target + 1]
                    end
                end
            end
            event = primal | (dual << 4)
            masks[vertex] = event
            if events === nothing
                event_count += !iszero(event)
            elseif !iszero(event)
                push!(events, vertex)
            end
        end
    end
    return event_count
end

function _cubical_star_events(masks, count)
    # One extra slot keeps the write in bounds after the last event.
    events = Vector{Int32}(undef, count + 1)
    next = 1
    @inbounds for vertex in eachindex(masks)
        events[next] = vertex
        next += !iszero(masks[vertex])
    end
    return resize!(events, count)
end

struct _CubicalImageScratch
    primal::Vector{Int32}
    dual::Vector{Int32}
    masks::Vector{UInt8}
end

# Buffers contain only provisional links and masks. A worker
# removes the sole cached entry before mutating it; nothing here is returned
# in a diagram. Bound retained storage using the actual vector extents.
const _cubical_image_scratch = Ref{Union{Nothing,_CubicalImageScratch}}(nothing)
const _cubical_image_scratch_lock = ReentrantLock()
const _CUBICAL_IMAGE_SCRATCH_BYTES = 72 << 20

function _take_cubical_image_scratch(data::Matrix{T}, ::Nothing) where {T<:Union{UInt8,Float32,Float64}}
    n = length(data)
    exterior = n + size(data, 1) + 2
    n >= (1 << 18) && 5 * Int64(n) <= _CUBICAL_IMAGE_SCRATCH_BYTES &&
        ccall(:jl_generating_output, Cint, ()) == 0 || return nothing
    reused = lock(_cubical_image_scratch_lock) do
        slot = _cubical_image_scratch[]
        _cubical_image_scratch[] = nothing
        return slot
    end
    if reused isa _CubicalImageScratch && length(reused.primal) == n
        if length(reused.dual) == exterior
            return reused
        end
        return _CubicalImageScratch(reused.primal, Vector{Int32}(undef, exterior), reused.masks)
    end
    return _CubicalImageScratch(Vector{Int32}(undef, n), Vector{Int32}(undef, exterior),
                                Vector{UInt8}(undef, n))
end
_take_cubical_image_scratch(data, cubemap) = nothing

function _release_cubical_image_scratch(scratch::_CubicalImageScratch)
    bytes = 5 * Int64(length(scratch.primal)) + 4 * Int64(length(scratch.dual))
    if bytes > _CUBICAL_IMAGE_SCRATCH_BYTES
        # The primal links and masks fit on their own for larger images.
        scratch = _CubicalImageScratch(scratch.primal, Int32[], scratch.masks)
    end
    lock(_cubical_image_scratch_lock) do
        _cubical_image_scratch[] = scratch
    end
    return nothing
end

function _prepare_cubical_lower_stars(filtration::Cubical{2,T}, cubemap=filtration.cubemap,
                                     scratch=nothing) where {T}
    data = filtration.data
    width, height = size(data)
    len = length(data)
    # For a finite image, each vertex initializes its own primal parent
    # and the latest corner initializes each square's dual entry.
    primal_parent = scratch === nothing ?
        (cubemap === nothing ? Vector{Int32}(undef, len) : collect(Int32, 1:len)) : scratch.primal
    # A square with lower-left vertex v stores its parent at v + width + 1.
    # The padded rows and the last column all represent the exterior.
    exterior = Int32(len + width + 2)
    dual_parent = scratch === nothing ?
        (cubemap === nothing ? Vector{Int32}(undef, exterior) : collect(Int32, 1:exterior)) : scratch.dual
    dual_parent[1:(width + 1)] .= exterior
    dual_parent[(len + 2):exterior] .= exterior
    dual_parent[(2width + 1):width:(len + 1)] .= exterior
    if cubemap === nothing
        dual_parent[exterior] = 0
    end
    grades = cubemap === nothing ? nothing : Vector{T}(undef, exterior)
    masks = scratch === nothing ? Vector{UInt8}(undef, len) : scratch.masks
    limit = threshold(filtration)

    # Ownership by the latest corner keeps the two strips' writes disjoint.
    if cubemap === nothing && len >= (1 << 18) && Threads.nthreads() > 1
        middle = height ÷ 2
        task, count = @sync begin
            second = Threads.@spawn _prepare_cubical_star_rows!(primal_parent, dual_parent,
                grades, masks, nothing, data, cubemap, limit, (middle + 1):height)
            first = _prepare_cubical_star_rows!(primal_parent, dual_parent,
                grades, masks, nothing, data, cubemap, limit, 1:middle)
            second, first
        end
        events = _cubical_star_events(masks, count + (fetch(task)::Int))
    elseif cubemap === nothing
        count = _prepare_cubical_star_rows!(primal_parent, dual_parent,
            grades, masks, nothing, data, cubemap, limit, 1:height)
        events = _cubical_star_events(masks, count)
    else
        events = Int32[]
        _prepare_cubical_star_rows!(primal_parent, dual_parent,
            grades, masks, events, data, cubemap, limit, 1:height)
    end
    dual = cubemap === nothing ? _CubicalImageDualGrid(dual_parent) :
        _CubicalDualGrid(dual_parent, grades)
    return primal_parent, dual, masks, events
end

@inline function _cubical_vertex_isless(data, a, b)
    @inbounds x, y = data[a], data[b]
    return x == y ? a < b : x < y
end

@inline function _cubical_float_word(grade)
    value = Float64(grade)
    # Both signs of zero belong to the same grade.
    bits = reinterpret(UInt64, iszero(value) ? 0.0 : value)
    sign_bit = UInt64(1) << 63
    return (bits & sign_bit) == 0 ? (bits ⊻ sign_bit) : ~bits
end

# IDs arrive in ascending order. A stable sort of the upper words
# preserves that order within a grade prefix without sorting the IDs.
function _order_cubical_image_prefixes(words, workspace=nothing)
    bins = 2048
    mask = UInt64(bins - 1)
    hist = zeros(Int32, bins, 3)
    @inbounds for word in words
        hist[Int((word >>> 32) & mask) + 1, 1] += 1
        hist[Int((word >>> 43) & mask) + 1, 2] += 1
        hist[Int((word >>> 54) & mask) + 1, 3] += 1
    end
    scratch = isnothing(workspace) ? similar(words) : resize!(workspace.scratch, length(words))
    @inbounds for pass in 1:3
        offset = Int32(1)
        for bin in 1:bins
            count = hist[bin, pass]
            hist[bin, pass] = offset
            offset += count
        end
        shift = 32 + 11 * (pass - 1)
        for word in words
            bin = Int((word >>> shift) & mask) + 1
            dest = hist[bin, pass]
            scratch[dest] = word
            hist[bin, pass] = dest + Int32(1)
        end
        words, scratch = scratch, words
    end
    return words
end

function _ordered_cubical_float_words(
    ids, grades,
    ::Val{ReverseGrade}, ::Val{ReverseID}, ::Val{PrefixOnly}=Val(false), workspace=nothing,
) where {ReverseGrade,ReverseID,PrefixOnly}
    words = isnothing(workspace) ? Vector{UInt64}(undef, length(ids)) :
        resize!(workspace.words, length(ids))
    @inbounds for i in eachindex(ids)
        word = _cubical_float_word(grades[ids[i]])
        words[i] = ReverseGrade ? ~word : word
    end
    low, high = extrema(words)
    # Keep up to 32 varying grade bits. Refine equal prefixes with the
    # original grades and the same cell tie-break as the comparison sort.
    shift = max(0, 32 - leading_zeros(high - low))
    @inbounds for i in eachindex(words)
        key = UInt32(ids[i])
        key = ReverseID ? ~key : key
        words[i] = (((words[i] - low) >>> shift) << 32) | UInt64(key)
    end
    words = PrefixOnly && length(words) >= 65536 ?
        _order_cubical_image_prefixes(words, workspace) : sort!(words)
    return _refine_cubical_float_words!(words, grades, shift, Val(ReverseGrade), Val(ReverseID))
end

function _refine_cubical_float_words!(
    words, grades, shift, ::Val{ReverseGrade}, ::Val{ReverseID}
) where {ReverseGrade,ReverseID}
    if shift > 0
        first = 1
        @inbounds while first <= length(words)
            prefix = words[first] >>> 32
            next = first + 1
            while next <= length(words) && (words[next] >>> 32) == prefix
                next += 1
            end
            if next > first + 1
                sort!(view(words, first:(next - 1)); lt=(a, b) -> begin
                    x, y = a % UInt32, b % UInt32
                    if ReverseID
                        x, y = ~x, ~y
                    end
                    a_grade, b_grade = grades[x], grades[y]
                    a_grade == b_grade ? a < b :
                        (ReverseGrade ? a_grade > b_grade : a_grade < b_grade)
                end)
            end
            first = next
        end
    end
    return words
end

function _sort_cubical_float_indices!(
    ids, grades, reverse_grade, ::Val{ReverseID}, prefix_order=Val(false), workspace=nothing,
) where {ReverseID}
    words = _ordered_cubical_float_words(ids, grades, reverse_grade, Val(ReverseID),
                                        prefix_order, workspace)
    @inbounds for i in eachindex(ids)
        key = words[i] % UInt32
        ids[i] = ReverseID ? ~key : key
    end
    return ids
end

_sort_cubical_float_events!(events, data, workspace=nothing) =
    _sort_cubical_float_indices!(events, data, Val(false), Val(false), Val(true), workspace)

function _cubical_bucket_events!(events, data, keys)
    positions = _cubical_positions(keys)
    @inbounds for vertex in events
        positions[Int(_cubical_grade_key(keys, data[vertex])) + 1] += 1
    end
    _cubical_bucket_starts!(positions, eachindex(positions))
    sorted = similar(events)
    @inbounds for vertex in events
        grade = Int(_cubical_grade_key(keys, data[vertex])) + 1
        sorted[positions[grade]] = vertex
        positions[grade] += 1
    end
    return copyto!(events, sorted)
end

function _sort_cubical_lower_stars!(events, data, keys, workspace=nothing)
    if isnothing(keys)
        if eltype(data) <: Union{Float32,Float64} && length(events) >= 4096
            return _sort_cubical_float_events!(events, data, workspace)
        end
        sort!(events; lt=(a, b) -> _cubical_vertex_isless(data, a, b))
    elseif length(events) >= 4096
        # Prepared events are in vertex order, so the scatter preserves ties.
        return _cubical_bucket_events!(events, data, keys)
    else
        codes = Vector{UInt32}(undef, length(events))
        @inbounds for i in eachindex(events)
            vertex = events[i]
            codes[i] = (_cubical_grade_key(keys, data[vertex]) << keys.shift) | UInt32(vertex)
        end
        sort!(codes)
        @inbounds for i in eachindex(events)
            events[i] = codes[i] & keys.mask
        end
    end
    return events
end

# The image path uses Int32 vertex IDs. Their unused high bits leave
# room for the axis of the incident edge in a single word.
struct _CubicalImagePair{T}
    cells::UInt64
    death_grade::T
end

@inline function _record_image_pair!(pairs::Vector{_CubicalImagePair{T}}, grid, first, last,
                                     axis, birth_grade, death_grade, dim) where {T}
    cells = (UInt64(first) << 33) | (UInt64(last) << 2) | UInt64(axis - 1)
    push!(pairs, _CubicalImagePair(cells, death_grade))
    return nothing
end

@inline function _record_image_pair!(intervals::Vector{PersistenceInterval}, grid,
                                     first, last, axis, birth_grade::T, death_grade::T,
                                     dim) where {T}
    push!(intervals, _image_interval(grid, first, last, axis, birth_grade, death_grade, dim))
    return nothing
end

@inline function _image_birth_cube(vertex, axis, grade::T, ::Val{D}) where {T,D}
    root = 2 * vertex - CartesianIndex(1, 1)
    if D == 1
        root += _CUBICAL_AXES_2D[axis]
    end
    return Cube{D,T,2}(root, grade)
end

@inline function _image_death_cube(vertex, axis, grade::T, ::Val{D}) where {T,D}
    root = 2 * vertex
    if D == 0
        root += _CUBICAL_AXES_2D[axis] - CartesianIndex(1, 1)
    end
    return Cube{D+1,T,2}(root, grade)
end

@inline function _image_interval(grid, first, last, axis, birth_grade::T, death_grade::T,
                                 dimension) where {T}
    @inbounds bs = _image_birth_cube(grid[first], axis, birth_grade, dimension)
    if iszero(last)
        return PersistenceInterval(Float64(birth_grade), Inf,
                                   (birth_simplex=bs, death_simplex=nothing))
    end
    @inbounds ds = _image_death_cube(grid[last], axis, death_grade, dimension)
    return PersistenceInterval(Float64(birth_grade), Float64(death_grade),
                               (birth_simplex=bs, death_simplex=ds))
end

@inline _image_birth_cell(pair) = Int32(pair.cells >>> 33)
@inline _image_death_cell(pair) = Int32((pair.cells >>> 2) & UInt64(typemax(Int32)))

@inline function _image_interval(data, grid, pair::_CubicalImagePair, dimension, ::Val{false})
    first, last = _image_birth_cell(pair), _image_death_cell(pair)
    axis = Int(pair.cells & 3) + 1
    @inbounds grade = data[first]
    return _image_interval(grid, first, last, axis, grade, pair.death_grade, dimension)
end

const _CUBICAL_METADATA_PACKING = isdefined(TDAPersistenceDiagrams, :_IntervalMetadata)

_cubical_can_pack_image_locations(data) =
    _CUBICAL_METADATA_PACKING && length(data) <= (1 << 24) && size(data, 1) <= (1 << 13)

if _CUBICAL_METADATA_PACKING
    # Two zero-based vertex IDs, the width minus one, the edge axis, and a
    # flag for finite deaths take 24 + 24 + 13 + 2 + 1 bits. Grades live in
    # the interval itself, so metadata stays valid after the image is edited.
    struct _CubicalImageMetadata{D,T} <: TDAPersistenceDiagrams._IntervalMetadata
        cells::UInt64
    end

    # Each coordinate in a doubled grid of at most 512 vertices per axis
    # needs ten bits. A zero death location denotes an essential interval.
    struct _CubicalVolumeMetadata{D,T} <: TDAPersistenceDiagrams._IntervalMetadata
        cells::UInt64
    end

    @inline function _pack_cubical_volume_cell(cell::CartesianIndex{3})
        x, y, z = Tuple(cell)
        return UInt64(x) | (UInt64(y) << 10) | (UInt64(z) << 20)
    end

    @inline _pack_cubical_volume_cell(::Nothing) = UInt64(0)

    @inline function _unpack_cubical_volume_cell(cell)
        return CartesianIndex(Int(cell & 0x03ff), Int((cell >>> 10) & 0x03ff),
                              Int((cell >>> 20) & 0x03ff))
    end

    @inline function _cubical_volume_interval(birth_cell, death_cell, b, d, ::Type{T},
                                              ::Val{D}, ::Val{true}) where {D,T}
        cells = _pack_cubical_volume_cell(birth_cell) | (_pack_cubical_volume_cell(death_cell) << 30)
        return PersistenceInterval(Float64(b), isnothing(d) ? Inf : Float64(d),
                                   _CubicalVolumeMetadata{D,T}(cells))
    end

    @inline function _image_interval(data, grid, pair::_CubicalImagePair{T}, ::Val{D},
                                     ::Val{true}) where {T,D}
        first, last = _image_birth_cell(pair), _image_death_cell(pair)
        finite = !iszero(last)
        cells = UInt64(first - 1) | (UInt64(max(last - 1, 0)) << 24) |
            (UInt64(size(data, 1) - 1) << 48) | ((pair.cells & 3) << 61) | (UInt64(finite) << 63)
        @inbounds grade = data[first]
        return PersistenceInterval(Float64(grade), finite ? Float64(pair.death_grade) : Inf,
                                   _CubicalImageMetadata{D,T}(cells))
    end

    @inline function _packed_image_vertex(cells, id)
        width = UInt32((cells >>> 48) & 0x1fff) + UInt32(1)
        row, col = divrem(UInt32(id & 0xffffff), width)
        return CartesianIndex(Int(col) + 1, Int(row) + 1)
    end

    @inline function _packed_cubical_birth(meta::_CubicalImageMetadata{D,T}, interval) where {D,T}
        axis = Int((meta.cells >>> 61) & 3) + 1
        return _image_birth_cube(_packed_image_vertex(meta.cells, meta.cells), axis,
                                 T(birth(interval)), Val(D))
    end

    @inline function _packed_cubical_death(meta::_CubicalImageMetadata{D,T}, interval) where {D,T}
        iszero(meta.cells >>> 63) && return nothing
        axis = Int((meta.cells >>> 61) & 3) + 1
        return _image_death_cube(_packed_image_vertex(meta.cells, meta.cells >>> 24), axis,
                                 T(death(interval)), Val(D))
    end

    @inline function _packed_cubical_birth(meta::_CubicalVolumeMetadata{D,T}, interval) where {D,T}
        return Cube{D,T,3}(_unpack_cubical_volume_cell(meta.cells), birth(interval))
    end

    @inline function _packed_cubical_death(meta::_CubicalVolumeMetadata{D,T}, interval) where {D,T}
        cell = meta.cells >>> 30
        iszero(cell) && return nothing
        return Cube{D+1,T,3}(_unpack_cubical_volume_cell(cell), death(interval))
    end

    @inline function TDAPersistenceDiagrams._interval_metaproperty(
        meta::Union{_CubicalImageMetadata,_CubicalVolumeMetadata}, interval, key
    )
        key === :birth_simplex && return _packed_cubical_birth(meta, interval)
        key === :death_simplex && return _packed_cubical_death(meta, interval)
        key === :meta && return (birth_simplex=_packed_cubical_birth(meta, interval),
                                death_simplex=_packed_cubical_death(meta, interval))
        error("interval $interval has no $key")
    end
end

@inline function _image_pair_duration(data, pair)
    @inbounds birth_grade = Float64(data[_image_birth_cell(pair)])
    death_grade = iszero(_image_death_cell(pair)) ? Inf : Float64(pair.death_grade)
    return death_grade - birth_grade
end

function _cubical_image_primal_capacity(parent, data, limit)
    roots = 0
    @inbounds @simd for vertex in eachindex(parent)
        roots += (parent[vertex] == vertex) & (data[vertex] <= limit)
    end
    return roots
end

function _cubical_lower_star_primal(f::Cubical{2,T}, cutoff, parent, masks, events,
                                    ::Type{R}=PersistenceInterval,
                                    ::Val{PruneDual}=Val(false)) where {T,R,PruneDual}
    data = f.data
    width = size(data, 1)
    grid = CartesianIndices(data)
    offsets = (-1, -width, 1, width)
    limit = threshold(f)
    intervals = R[]
    reserve = PruneDual && R <: _CubicalImagePair && iszero(cutoff)
    if reserve
        sizehint!(intervals, _cubical_image_primal_capacity(parent, data, limit))
    end
    dual_capacity = 0
    retained = 0
    @inbounds for vertex in events
        event = masks[vertex]
        flags = event & 0x0f
        if iszero(flags)
            if PruneDual
                # Above the threshold, the reverse sweep still needs the event.
                retained += 1
                events[retained] = vertex
            end
            continue
        end
        root = _cubical_root!(parent, vertex)
        grade = data[vertex]
        remaining = count_ones(flags)
        while !iszero(flags)
            axis = trailing_zeros(flags) + 1
            flags &= flags - UInt8(1)
            other = _cubical_root!(parent, Int32(vertex + offsets[axis]))
            root == other && continue
            old, young = _older_vertex(data, root, other) ? (root, other) : (other, root)
            parent[young] = root = old
            remaining -= 1
            if Float64(grade) - Float64(data[young]) > cutoff
                _record_image_pair!(intervals, grid, young, vertex, axis, data[young], grade, Val(0))
            end
        end
        if PruneDual
            # The primal and dual sweeps share the c-1 unions of a lower
            # link with c components. Compact surviving events into the
            # part already visited and store their budgets in the low bits.
            if !iszero(remaining)
                retained += 1
                events[retained] = vertex
                masks[vertex] = (event & 0xf0) | ((UInt8(1) << remaining) - 0x01)
                dual_capacity += remaining
            end
        end
    end
    @inbounds for vertex in eachindex(parent)
        grade = data[vertex]
        parent[vertex] == vertex && grade <= limit && Inf - Float64(grade) > cutoff || continue
        _record_image_pair!(intervals, grid, vertex, 0, 1, grade, grade, Val(0))
    end
    if PruneDual
        resize!(events, retained)
        return intervals, reserve ? dual_capacity : 0
    end
    return intervals
end

@inline _cubical_image_dual_root!(dual::_CubicalDualGrid, square) =
    _cubical_root!(dual.parent, square)

@inline function _cubical_image_dual_root!(dual::_CubicalImageDualGrid, square)
    parent = dual.parent
    @inbounds link = parent[square]
    @inbounds while link > 0
        next = parent[link]
        next <= 0 && return link
        parent[square] = next
        square = next
        link = parent[square]
    end
    return square
end

@inline _cubical_image_dual_grade(dual::_CubicalDualGrid, _, square) =
    @inbounds dual.grades[square]
@inline _cubical_image_dual_grade(dual::_CubicalImageDualGrid, data, square) =
    @inbounds data[-dual.parent[square]]

@inline function _cubical_image_dual_merge(dual, data, exterior, u, v)
    u == exterior && return u, v, _cubical_image_dual_grade(dual, data, v)
    v == exterior && return v, u, _cubical_image_dual_grade(dual, data, u)
    a = _cubical_image_dual_grade(dual, data, u)
    b = _cubical_image_dual_grade(dual, data, v)
    return (a > b || (a == b && u > v)) ? (u, v, b) : (v, u, a)
end

@inline _cubical_image_dual_death(::_CubicalDualGrid, data, latest, square, width) = latest
@inline _cubical_image_dual_death(::_CubicalImageDualGrid, data, latest, square, width) =
    _cubical_image_square_grade(data, latest, square, width)

function _cubical_lower_star_dual(f::Cubical{2,T}, cutoff, dual, masks, events,
                                  ::Type{R}=PersistenceInterval, capacity::Int=0) where {T,R}
    data = f.data
    width = Int32(size(data, 1))
    grid = CartesianIndices(data)
    parent = dual.parent
    exterior = Int32(length(parent))
    limit = threshold(f)
    intervals = R[]
    capacity > 0 && sizehint!(intervals, capacity)
    @inbounds for vertex in Iterators.reverse(events)
        flags = masks[vertex] >>> 4
        iszero(flags) && continue
        squares = (vertex, vertex + Int32(1), vertex + width + Int32(1), vertex + width)
        grade = data[vertex]
        primal_budget = count_ones(masks[vertex] & 0x0f)
        merges = 0
        while !iszero(flags)
            axis = trailing_zeros(flags) + 1
            flags &= flags - UInt8(1)
            previous = _previous_cubical_axis(axis)
            u = _cubical_image_dual_root!(dual, squares[previous])
            v = _cubical_image_dual_root!(dual, squares[axis])
            u == v && continue
            old, young, latest = _cubical_image_dual_merge(dual, data, exterior, u, v)
            parent[young] = old
            merges += 1
            # A disconnected lower link with c components changes χ by
            # 1-c. Each of the c-1 events either merges primal components
            # or creates a hole. Reverse merges count hole births, including
            # zero-length pairs. A zero budget means the primal vertex is
            # above the threshold and the reverse sweep must still continue.
            if merges == primal_budget
                flags = 0x00
                masks[vertex] &= 0xf0
            end
            # Run the full reverse sweep so that deaths above the
            # filtration limit are correctly reported as essential.
            grade > limit && continue
            # Signed zero ties compare equally when choosing the elder.
            # Restore the exact square grade when reporting its death.
            d = _cubical_image_dual_death(dual, data, latest, young, width)
            censored = d > limit
            death = censored ? Inf : d
            Float64(death) - Float64(grade) > cutoff || continue
            cell = censored ? Int32(0) : young - width - Int32(1)
            _record_image_pair!(intervals, grid, vertex, cell, axis, grade, d, Val(1))
        end
    end
    return intervals
end

function _cubical_lower_stars(filtration::Cubical{2,T}, cutoff, cubemap=filtration.cubemap,
                              ::Val{Compact}=Val(false), workspace=nothing) where {T,Compact}
    scratch = _take_cubical_image_scratch(filtration.data, cubemap)
    try
        primal, dual, masks, events = _prepare_cubical_lower_stars(filtration, cubemap, scratch)
        keys = _cubical_packed_keys(filtration, length(filtration.data))
        _sort_cubical_lower_stars!(events, filtration.data, keys, workspace)
        floating = T <: Union{Float32,Float64} && isnothing(keys)
        packed = T <: Union{UInt8,Float32,Float64} && !isnothing(keys) &&
            _cubical_can_pack_image_locations(filtration.data)
        records = Compact && (floating || packed) && length(filtration.data) >= 65536 ?
            _CubicalImagePair{T} : PersistenceInterval
        if cubemap === nothing
            h0, capacity = _cubical_lower_star_primal(filtration, cutoff, primal, masks,
                                                     events, records, Val(true))
            h1 = _cubical_lower_star_dual(filtration, cutoff, dual, masks, events, records, capacity)
        else
            h1 = _cubical_lower_star_dual(filtration, cutoff, dual, masks, events, records)
            h0 = _cubical_lower_star_primal(filtration, cutoff, primal, masks, events, records)
        end
        return h0, h1, keys
    finally
        scratch === nothing || _release_cubical_image_scratch(scratch)
    end
end

function _cubical_image_diagram(filtration, field, ::Val{D}, intervals, workspace=nothing,
                                duration_ranks=nothing) where {D}
    return _cubical_diagram(filtration, field, D, intervals)
end

struct _CubicalImageDurations{A,P}
    data::A
    pairs::P
end

@inline Base.getindex(durations::_CubicalImageDurations, i::Integer) =
    @inbounds _image_pair_duration(durations.data, durations.pairs[i])

function _cubical_image_intervals(data, pairs, dimension, packed::Val, workspace=nothing)
    grid = CartesianIndices(data)
    intervals = Vector{PersistenceInterval}(undef, length(pairs))
    if length(pairs) <= 1
        @inbounds for i in eachindex(pairs)
            intervals[i] = _image_interval(data, grid, pairs[i], dimension, packed)
        end
    else
        # Accepted pairs have positive durations. Prefix ties are refined
        # by the exact duration and discovery index before building metadata.
        if length(pairs) >= 65536
            durations = _CubicalImageDurations(data, pairs)
            order = _ordered_cubical_float_words(eachindex(pairs), durations, Val(false),
                                                Val(false), Val(true), workspace)
            @inbounds for i in eachindex(pairs)
                intervals[i] = _image_interval(data, grid, pairs[order[i] % UInt32], dimension, packed)
            end
        else
            durations = [_image_pair_duration(data, pair) for pair in pairs]
            @inbounds for (i, j) in enumerate(sortperm(durations))
                intervals[i] = _image_interval(data, grid, pairs[j], dimension, packed)
            end
        end
    end
    return intervals
end

@inline function _cubical_byte_duration_slot(data, pair)
    # Positive finite lifetimes fit in 1:255. The final bin holds essential pairs.
    iszero(_image_death_cell(pair)) && return 256
    return Int(pair.death_grade) - Int(@inbounds data[_image_birth_cell(pair)])
end

function _cubical_bucket_image_intervals(data, pairs, dimension, packed, slot_for, levels)
    grid = CartesianIndices(data)
    intervals = Vector{PersistenceInterval}(undef, length(pairs))
    positions = zeros(Int32, levels)
    @inbounds for pair in pairs
        positions[slot_for(data, pair)] += 1
    end
    _cubical_bucket_starts!(positions, eachindex(positions))
    @inbounds for pair in pairs
        slot = slot_for(data, pair)
        intervals[positions[slot]] = _image_interval(data, grid, pair, dimension, packed)
        positions[slot] += 1
    end
    return intervals
end

_cubical_image_intervals(data::Matrix{UInt8}, pairs::Vector{_CubicalImagePair{UInt8}},
                          dimension, packed::Val, workspace=nothing) =
    _cubical_bucket_image_intervals(data, pairs, dimension, packed, _cubical_byte_duration_slot, 256)

struct _CubicalNormalizedDurationRanks
    slots::Vector{UInt16}
    essential::Int
end

function _build_cubical_normalized_duration_ranks(::Type{T}) where {T}
    # Each normalized grade has the same rounded value used by the interval.
    # Distinct pairs of byte codes can share the same Float64 duration.
    levels = Float64[Float64(T(code / 255)) for code in 0:255]
    durations = Vector{Float64}(undef, 255 * 256 ÷ 2)
    i = 0
    @inbounds for death in 2:256, birth in 1:death-1
        i += 1
        durations[i] = levels[death] - levels[birth]
    end
    slots = Vector{UInt16}(undef, length(durations))
    previous = 0.0
    rank = 0
    @inbounds for i in sortperm(durations)
        duration = durations[i]
        rank += duration != previous
        slots[i] = rank
        previous = duration
    end
    return _CubicalNormalizedDurationRanks(slots, rank + 1)
end

const _cubical_duration_ranks32 = Ref{Union{Nothing,_CubicalNormalizedDurationRanks}}(nothing)
const _cubical_duration_ranks64 = Ref{Union{Nothing,_CubicalNormalizedDurationRanks}}(nothing)
const _cubical_duration_ranks_lock = ReentrantLock()

function _cubical_normalized_duration_ranks(::Type{T}) where {T<:Union{Float32,Float64}}
    storage = T === Float32 ? _cubical_duration_ranks32 : _cubical_duration_ranks64
    return lock(_cubical_duration_ranks_lock) do
        ranks = storage[]
        ranks !== nothing && return ranks
        ranks = _build_cubical_normalized_duration_ranks(T)
        storage[] = ranks
        return ranks
    end
end

@inline function _cubical_normalized_duration_slot(ranks::_CubicalNormalizedDurationRanks, data, pair)
    iszero(_image_death_cell(pair)) && return ranks.essential
    birth = _cubical_normalized_byte_code(@inbounds data[_image_birth_cell(pair)])
    death = _cubical_normalized_byte_code(pair.death_grade)
    return _cubical_normalized_duration_slot(ranks, birth, death)
end

@inline function _cubical_normalized_duration_slot(ranks::_CubicalNormalizedDurationRanks, birth::UInt32, death::UInt32)
    # All smaller death codes occupy the preceding triangular rows.
    preceding = (death * (death - UInt32(1))) >>> 1
    code = preceding + birth + UInt32(1)
    return @inbounds Int(ranks.slots[code])
end

function _cubical_image_diagram(filtration, field, dimension::Val{D},
                                pairs::Vector{<:_CubicalImagePair}, workspace=nothing,
                                duration_ranks=nothing) where {D}
    data = filtration.data
    packed = Val(_cubical_can_pack_image_locations(data))
    intervals = if duration_ranks === nothing
        _cubical_image_intervals(data, pairs, dimension, packed, workspace)
    else
        slot_for = Base.Fix1(_cubical_normalized_duration_slot, duration_ranks)
        _cubical_bucket_image_intervals(data, pairs, dimension, packed, slot_for, duration_ranks.essential)
    end
    return PersistenceDiagram(intervals; threshold=Float64(threshold(filtration)),
                              dim=D, field, filtration)
end

function _cubical_diagram(filtration, field, dimension, intervals)
    if length(intervals) > 1
        # Sort dense scalar keys before moving the metadata-bearing intervals.
        order = sortperm(map(persistence, intervals))
        intervals = intervals[order]
    end
    return PersistenceDiagram(intervals; threshold=Float64(threshold(filtration)),
                              dim=dimension, field, filtration)
end

@inline function _cubical_persistence_bucket(bar)
    duration = persistence(bar)
    return isinf(duration) ? 257 : unsafe_trunc(Int, duration) + 1
end

_cubical_diagram(filtration, field, dim, intervals, levels) =
    _cubical_diagram(filtration, field, dim, intervals)

function _cubical_diagram(filtration, field, dim, intervals, levels::_CubicalByteLevels)
    isnothing(levels.palette) || return _cubical_diagram(filtration, field, dim, intervals)
    # Restored byte grades have exact integer differences. Count them
    # by length and preserve the original cell order within each bucket.
    if length(intervals) > 1
        positions = zeros(Int, 257)
        @inbounds for bar in intervals
            positions[_cubical_persistence_bucket(bar)] += 1
        end
        first = 1
        @inbounds for bucket in eachindex(positions)
            count = positions[bucket]
            positions[bucket] = first
            first += count
        end
        sorted = similar(intervals)
        @inbounds for bar in intervals
            bucket = _cubical_persistence_bucket(bar)
            sorted[positions[bucket]] = bar
            positions[bucket] += 1
        end
        intervals = sorted
    end
    return PersistenceDiagram(intervals; threshold=Float64(threshold(filtration)), dim, field, filtration)
end
