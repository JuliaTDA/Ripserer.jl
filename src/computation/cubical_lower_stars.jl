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

# The reverse sweep changes parent links and leaves the birth grades intact.
Base.copy(grid::_CubicalDualGrid) = _CubicalDualGrid(copy(grid.parent), grid.grades)

function _prepare_cubical_lower_stars(filtration::Cubical{2,T}, cubemap=filtration.cubemap) where {T}
    data = filtration.data
    width, height = size(data)
    primal_parent = collect(Int32, 1:length(data))
    # A square with lower-left vertex v stores its parent at v + width + 1.
    # The padded rows and the last column all represent the exterior, so
    # the neighbours of an event are addressed by fixed linear offsets.
    exterior = Int32(length(data) + width + 2)
    dual_parent = collect(Int32, 1:exterior)
    dual_parent[1:(width + 1)] .= exterior
    dual_parent[(width * height + 2):exterior] .= exterior
    dual_parent[(2width + 1):width:(width * height + 1)] .= exterior
    grades = Vector{T}(undef, exterior)
    map_width = cubemap === nothing ? 2width - 1 : size(cubemap, 1)
    corners_in_map = (-1 - map_width, 1 - map_width, 1 + map_width, -1 + map_width)
    offsets = (-1, -width, 1, width)
    masks = zeros(UInt8, length(data))
    events = Int32[]
    limit = threshold(filtration)
    @inbounds for y in 1:height, x in 1:width
        vertex = x + (y - 1) * width
        mask = _cubical_lower_star_mask(data, vertex, x, y, width, height)
        primal, dual, projection = _CUBICAL_LOWER_STAR_TABLE[mask + 1]
        if !iszero(primal) && data[vertex] <= limit
            axis = trailing_zeros(primal) + 1
            primal_parent[vertex] = vertex + offsets[axis]
            primal &= primal - UInt8(1)
        else
            primal = 0x00
        end
        corners = mask >>> 4
        if !iszero(corners)
            squares = (vertex, vertex + 1, vertex + width + 1, vertex + width)
            map_vertex = 2x - 1 + 2(y - 1) * map_width
            while !iszero(corners)
                i = trailing_zeros(corners)
                corners &= corners - 1
                target = Int((projection >>> (2i)) & 0x03)
                if i == target
                    # A square gets its grade only when it enters as a
                    # root at its latest vertex. The exterior has no grade.
                    square = squares[i + 1]
                    grades[square] = if cubemap === nothing
                        # Use the same order of maxima as the materialized
                        # cubemap, including its treatment of signed zero.
                        first = square - width - 1
                        max(max(data[first], data[first + 1]),
                            max(data[first + width], data[first + width + 1]))
                    else
                        cubemap[map_vertex + corners_in_map[i + 1]]
                    end
                else
                    dual_parent[squares[i + 1]] = squares[target + 1]
                end
            end
        end
        masks[vertex] = primal | (dual << 4)
        iszero(masks[vertex]) || push!(events, vertex)
    end
    return primal_parent, _CubicalDualGrid(dual_parent, grades), masks, events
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

function _ordered_cubical_float_words(
    ids, grades,
    ::Val{ReverseGrade}, ::Val{ReverseID}
) where {ReverseGrade,ReverseID}
    words = Vector{UInt64}(undef, length(ids))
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
    sort!(words)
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

function _sort_cubical_float_indices!(ids, grades, reverse_grade, ::Val{ReverseID}) where {ReverseID}
    words = _ordered_cubical_float_words(ids, grades, reverse_grade, Val(ReverseID))
    @inbounds for i in eachindex(ids)
        key = words[i] % UInt32
        ids[i] = ReverseID ? ~key : key
    end
    return ids
end

_sort_cubical_float_events!(events, data) =
    _sort_cubical_float_indices!(events, data, Val(false), Val(false))

function _sort_cubical_lower_stars!(events, data, keys)
    if isnothing(keys)
        if eltype(data) <: Union{Float32,Float64} && length(events) >= 4096
            return _sort_cubical_float_events!(events, data)
        end
        sort!(events; lt=(a, b) -> _cubical_vertex_isless(data, a, b))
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

function _cubical_lower_star_primal(f::Cubical{2,T}, cutoff, parent, masks, events) where {T}
    data = f.data
    width = size(data, 1)
    grid = CartesianIndices(data)
    offsets = (-1, -width, 1, width)
    off = CartesianIndex(1, 1)
    limit = threshold(f)
    intervals = PersistenceInterval[]
    @inbounds for vertex in events
        flags = masks[vertex] & 0x0f
        iszero(flags) && continue
        root = _cubical_root!(parent, vertex)
        grade = data[vertex]
        while !iszero(flags)
            axis = trailing_zeros(flags) + 1
            flags &= flags - UInt8(1)
            other = _cubical_root!(parent, Int32(vertex + offsets[axis]))
            root == other && continue
            old, young = _older_vertex(data, root, other) ? (root, other) : (other, root)
            parent[young] = root = old
            if Float64(grade) - Float64(data[young]) > cutoff
                bs = Cube{0,T,2}(2 * grid[young] - off, data[young])
                ds = Cube{1,T,2}(2 * grid[vertex] - off + _CUBICAL_AXES_2D[axis], grade)
                push!(intervals, PersistenceInterval(birth(bs), birth(ds); birth_simplex=bs, death_simplex=ds))
            end
        end
    end
    @inbounds for vertex in eachindex(parent)
        grade = data[vertex]
        parent[vertex] == vertex && grade <= limit && Inf - Float64(grade) > cutoff || continue
        bs = Cube{0,T,2}(2 * grid[vertex] - off, grade)
        push!(intervals, PersistenceInterval(grade, Inf; birth_simplex=bs, death_simplex=nothing))
    end
    return intervals
end

function _cubical_lower_star_dual(f::Cubical{2,T}, cutoff, dual::_CubicalDualGrid, masks, events) where {T}
    data = f.data
    width = Int32(size(data, 1))
    grid = CartesianIndices(data)
    parent, grades = dual.parent, dual.grades
    exterior = Int32(length(parent))
    off = CartesianIndex(1, 1)
    limit = threshold(f)
    intervals = PersistenceInterval[]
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
            u = _cubical_root!(parent, squares[previous])
            v = _cubical_root!(parent, squares[axis])
            u == v && continue
            old, young = _older_dual(grades, exterior, u, v) ? (u, v) : (v, u)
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
            d = grades[young]
            censored = d > limit
            death = censored ? Inf : d
            Float64(death) - Float64(grade) > cutoff || continue
            bs = Cube{1,T,2}(2 * grid[vertex] - off + _CUBICAL_AXES_2D[axis], grade)
            if censored
                push!(intervals, PersistenceInterval(Float64(grade), Inf,
                    (birth_simplex=bs, death_simplex=nothing)))
            else
                ds = Cube{2,T,2}(2 * grid[young - width - 1], d)
                push!(intervals, PersistenceInterval(Float64(grade), Float64(d),
                    (birth_simplex=bs, death_simplex=ds)))
            end
        end
    end
    return intervals
end

function _cubical_lower_stars(filtration::Cubical{2}, cutoff, cubemap=filtration.cubemap)
    primal, dual, masks, events = _prepare_cubical_lower_stars(filtration, cubemap)
    keys = _cubical_packed_keys(filtration, length(filtration.data))
    _sort_cubical_lower_stars!(events, filtration.data, keys)
    h1 = _cubical_lower_star_dual(filtration, cutoff, dual, masks, events)
    h0 = _cubical_lower_star_primal(filtration, cutoff, primal, masks, events)
    return h0, h1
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

function _cubical_diagram(filtration, field, dim, intervals, ::_CubicalByteLevels)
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
