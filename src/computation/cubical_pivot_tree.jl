# Each summary bit tells whether a word one level below is occupied.
# Four levels cover 64^4 rows. Larger trees add a word summarizing the
# root words, and use a higher tail tag to leave room for their row ranks.
const _CUBICAL_PIVOT_TREE_LIMIT = 1 << 24
const _CUBICAL_WIDE_PIVOT_TREE_LIMIT = 1 << 30
const _CUBICAL_LINK_SHIFT = 26
const _CUBICAL_GRADE_MASK = (UInt32(1) << _CUBICAL_LINK_SHIFT) - UInt32(1)

# Large ranked volumes on one worker can share each word's low bits
# between cell grades and later square ranks, with six direction bits above them.
struct _CubicalGradeWords{Wide} <: AbstractVector{UInt32}
    words::Vector{UInt32}
end

_CubicalGradeWords(words) = _CubicalGradeWords{false}(words)

Base.size(grades::_CubicalGradeWords) = size(grades.words)

@inline function Base.getindex(grades::_CubicalGradeWords, cell::Integer)
    return @inbounds grades.words[cell] & _CUBICAL_GRADE_MASK
end

@inline function Base.setindex!(grades::_CubicalGradeWords, value, cell::Integer)
    @inbounds grades.words[cell] = (grades.words[cell] & ~_CUBICAL_GRADE_MASK) | UInt32(value)
    return value
end

struct _CubicalLinkWords
    words::Vector{UInt32}
end

@inline function Base.getindex(links::_CubicalLinkWords, cell)
    return @inbounds UInt8(links.words[cell] >>> _CUBICAL_LINK_SHIFT)
end

@inline function Base.setindex!(links::_CubicalLinkWords, value, cell)
    @inbounds links.words[cell] =
        (links.words[cell] & _CUBICAL_GRADE_MASK) | (UInt32(value) << _CUBICAL_LINK_SHIFT)
    return value
end

struct _CubicalPivotTree{Wide}
    leaves::Vector{UInt64}
    groups::Vector{UInt64}
    blocks::Vector{UInt64}
    root::Vector{UInt64}
end

_CubicalPivotTree(n::Int) = _CubicalPivotTree(n, Val(n > _CUBICAL_PIVOT_TREE_LIMIT))

function _CubicalPivotTree(n::Int, ::Val{Wide}) where {Wide}
    leaves = cld(max(1, n), 64)
    groups = cld(leaves, 64)
    blocks = cld(groups, 64)
    roots = Wide ? cld(blocks, 64) + 1 : 1
    return _CubicalPivotTree{Wide}(zeros(UInt64, leaves), zeros(UInt64, groups),
                                   zeros(UInt64, blocks), zeros(UInt64, roots))
end

_cubical_tail_tag(::_CubicalPivotTree{Wide}) where {Wide} =
    Wide ? _CUBICAL_WIDE_PIVOT_TREE_LIMIT : _CUBICAL_PIVOT_TREE_LIMIT

@inline function _flip_cubical_bit!(words, id)
    slot = ((id - 1) >>> 6) + 1
    bit = UInt64(1) << ((id - 1) & 63)
    @inbounds old = words[slot]
    new = old ⊻ bit
    @inbounds words[slot] = new
    return slot, iszero(old) != iszero(new)
end

@inline function _update_cubical_tree!(tree::_CubicalPivotTree{Wide}, word) where {Wide}
    block, changed = _flip_cubical_bit!(tree.groups, word)
    if changed
        root, changed = _flip_cubical_bit!(tree.blocks, block)
        if changed
            slot, root_changed = _flip_cubical_bit!(tree.root, root)
            if Wide && root_changed
                @inbounds tree.root[end] ⊻= UInt64(1) << (slot - 1)
            end
        end
    end
    return nothing
end

@inline function _flip_cubical_row!(tree, row)
    word, changed = _flip_cubical_bit!(tree.leaves, row)
    changed && _update_cubical_tree!(tree, word)
    return nothing
end

@inline function _first_cubical_row(tree::_CubicalPivotTree{Wide}, previous) where {Wide}
    # Reduction only adds rows later than its current pivot. Check that
    # pivot's word first, climbing to the summaries if it is now empty.
    @inbounds begin
        word = (previous - 1) >>> 6
        bits = tree.leaves[word + 1]
        iszero(bits) || return 64word + trailing_zeros(bits) + 1
        group = (previous - 1) >>> 12
        bits = tree.groups[group + 1]
        if !iszero(bits)
            word = 64group + trailing_zeros(bits)
            return 64word + trailing_zeros(tree.leaves[word + 1]) + 1
        end
        block = (previous - 1) >>> 18
        bits = tree.blocks[block + 1]
        if iszero(bits)
            slot = Wide ? (block >>> 6) : 0
            root = tree.root[slot + 1]
            if iszero(root)
                Wide || return 0
                summary = tree.root[end]
                iszero(summary) && return 0
                slot = trailing_zeros(summary)
                root = tree.root[slot + 1]
            end
            block = 64slot + trailing_zeros(root)
            bits = tree.blocks[block + 1]
        end
        group = 64block + trailing_zeros(bits)
        word = 64group + trailing_zeros(tree.groups[group + 1])
        return 64word + trailing_zeros(tree.leaves[word + 1]) + 1
    end
end

struct _CubicalGridSlots
    row::UInt32
    plane::UInt32
    row_reciprocal::UInt64
    plane_reciprocal::UInt64
    row_gap::UInt32
    plane_gap::UInt32
    origin::UInt32
end

function _cubical_grid_slots(nx, ny, sx, sy, origin)
    plane = nx * ny
    numerator = UInt64(1) << 32
    return _CubicalGridSlots(nx, plane, cld(numerator, UInt64(nx)), cld(numerator, UInt64(plane)),
                           sx - nx, sx * (sy - ny), origin)
end

@inline function _cubical_slot_quotient(i::UInt32, divisor::UInt32, reciprocal::UInt64)
    # The reciprocal rounds up. The estimate exceeds the quotient by at most one.
    q = ((UInt64(i) * reciprocal) >>> 32) % UInt32
    return q - UInt32(UInt64(q) * divisor > i)
end

@inline function _cubical_grid_slot(layout, i)
    y = _cubical_slot_quotient(i, layout.row, layout.row_reciprocal)
    z = _cubical_slot_quotient(i, layout.plane, layout.plane_reciprocal)
    return Int(layout.origin + 2 * (i + layout.row_gap * y + layout.plane_gap * z))
end

# Vertices and top cells are no longer read after the two forest sweeps.
# Their disjoint slots can hold the ordered square IDs.
struct _CubicalSquareList
    words::Vector{UInt32}
    count::Int
    vertices::UInt32
    point::_CubicalGridSlots
    cube::_CubicalGridSlots
end

function _cubical_shared_square_ids(grades, count, shape, vertex_shape)
    nx, ny, nz = vertex_shape
    sx, sy, _ = shape
    v = nx * ny * nz
    count <= v + (nx - 1) * (ny - 1) * (nz - 1) || return Vector{Int32}(undef, count)
    return _CubicalSquareList(grades, count, v, _cubical_grid_slots(nx, ny, sx, sy, 1),
        _cubical_grid_slots(nx - 1, ny - 1, sx, sy, sx * sy + sx + 2))
end

function _cubical_shared_square_ids(grades::_CubicalGradeWords, count, shape, vertex_shape)
    return _cubical_shared_square_ids(grades.words, count, shape, vertex_shape)
end

Base.length(rows::_CubicalSquareList) = rows.count

@inline function _cubical_square_list_slot(rows::_CubicalSquareList, i)
    zero_based = (i - 1) % UInt32
    return zero_based < rows.vertices ? _cubical_grid_slot(rows.point, zero_based) :
           _cubical_grid_slot(rows.cube, zero_based - rows.vertices)
end

@inline Base.getindex(rows::_CubicalSquareList, i) =
    (@inbounds Int32(rows.words[_cubical_square_list_slot(rows, i)]))

@inline Base.setindex!(rows::_CubicalSquareList, value, i) =
    (@inbounds rows.words[_cubical_square_list_slot(rows, i)] = UInt32(value))


_foreach_cubical_square(visit, shape, grades, dual, limit) =
    _foreach_cubical_square(visit, shape, grades, dual, limit, Val(false))

function _foreach_cubical_square(visit::F, shape, grades, dual, limit, ::Val{Full}) where {F,Full}
    sx, sy, sz = shape
    stride = sx * sy
    # Descending linear ID is the tie-break in the cofacet order.
    @inbounds for z in sz:-1:1, y in sy:-1:1
        even_axes = Int(iseven(y)) + Int(iseven(z))
        iszero(even_axes) && continue
        base = (z - 1) * stride + (y - 1) * sx
        for x in (even_axes == 2 ? sx : sx - 1):-2:1
            id = base + x
            (Full || grades[id] <= limit) && !dual[id] && visit(id)
        end
    end
    return nothing
end

function _foreach_cubical_square(visit::F, shape, grades, dual::BitArray, limit, ::Val{Full}) where {F,Full}
    sx, sy, sz = shape
    stride = sx * sy
    # Ignore already paired faces a word at a time, keeping the reverse cell-ID order.
    chunks = dual.chunks
    @inbounds for z in sz:-1:1, y in sy:-1:1
        even_axes = Int(iseven(y)) + Int(iseven(z))
        iszero(even_axes) && continue
        base = (z - 1) * stride + (y - 1) * sx
        first = base + (even_axes == 1 ? 1 : 0)
        last = base + (even_axes == 1 ? sx - 2 : sx - 1)
        first <= last || continue
        first_word, last_word = first >>> 6, last >>> 6
        parity = iseven(first) ? UInt64(0x5555555555555555) : UInt64(0xaaaaaaaaaaaaaaaa)
        for word in last_word:-1:first_word
            bits = parity & ~chunks[word + 1]
            word == first_word && (bits &= typemax(UInt64) << (first & 63))
            word == last_word && (bits &= typemax(UInt64) >>> (63 - (last & 63)))
            while !iszero(bits)
                leading = leading_zeros(bits)
                bits ⊻= UInt64(1) << (63 - leading)
                id = 64word + (64 - leading)
                (Full || grades[id] <= limit) && visit(id)
            end
        end
    end
    return nothing
end

# Consecutive cells along a line have different x parity. Across a line
# boundary, at most one line can have both y and z even. Hence consecutive
# linear IDs cannot both be squares and each adjacent pair needs one slot.
@inline _cubical_square_slot(id) = (id + 1) >>> 1
@inline _cubical_rank_slot(::Vector{Int32}, face) = _cubical_square_slot(face)
@inline _cubical_rank_slot(::Union{Vector{UInt32},_CubicalGradeWords}, face) = face

struct _CubicalSparseRanks
    masks::Vector{UInt64}
    offsets::Vector{Int32}
    ranks::Vector{Int32}
end

# The cofacet masks and the ordered squares use the same inclusion rule.
# Only those squares are assigned a rank and subsequently looked up.
@inline function _cubical_rank_slot(ranks::_CubicalSparseRanks, face)
    offset = (face - 1) >>> 1
    word = (offset >>> 6) + 1
    lower = (UInt64(1) << (offset & 63)) - UInt64(1)
    @inbounds return Int(ranks.offsets[word]) + count_ones(ranks.masks[word] & lower) + 1
end

@inline Base.getindex(ranks::_CubicalSparseRanks, i::Integer) = @inbounds ranks.ranks[i]
@inline Base.setindex!(ranks::_CubicalSparseRanks, x, i::Integer) = @inbounds ranks.ranks[i] = x

function _cubical_sparse_ranks(rows, cells, buffer=nothing)
    masks = zeros(UInt64, cld(cells, 128))
    @inbounds for face in rows
        offset = (face - 1) >>> 1
        masks[(offset >>> 6) + 1] |= UInt64(1) << (offset & 63)
    end
    count = 0
    offsets = Vector{Int32}(undef, length(masks))
    @inbounds for word in eachindex(masks)
        offsets[word] = count
        count += count_ones(masks[word])
    end
    return _CubicalSparseRanks(masks, offsets, _cubical_row_buffer(buffer, count))
end

_cubical_row_buffer(::Nothing, n) = Vector{Int32}(undef, n)
_cubical_row_buffer(buffer::Vector{Int32}, n) =
    length(buffer) == n ? buffer : Vector{Int32}(undef, n)

function _cubical_ranked_rows(filtration, dual, grades, ::Nothing)
    shape, limit = size(filtration.cubemap), threshold(filtration)
    ranks = zeros(Int32, cld(length(grades), 2))
    ids = Int32[]
    _foreach_cubical_square(shape, grades, dual, limit) do id
        push!(ids, id)
    end
    if length(ids) >= 4096 && eltype(grades) <: Union{Float32,Float64}
        _sort_cubical_float_indices!(ids, grades, Val(false), Val(true))
    else
        sort!(ids; order=_CubicalGradeOrder(grades))
    end
    @inbounds for (rank, id) in enumerate(ids)
        ranks[_cubical_square_slot(id)] = rank
    end
    return ids, ranks
end

function _cubical_ranked_rows(filtration, dual, grades, keys::Union{_CubicalPackedKeys,_CubicalRankKeys})
    ranks = zeros(Int32, cld(length(grades), 2))
    return _cubical_ordered_squares(filtration, dual, grades, keys, ranks), ranks
end

function _cubical_ordered_squares(filtration, dual, grades, keys, ranks, ::Val{Shared}=Val(false),
                                  buffer=nothing) where {Shared}
    shape, limit = size(filtration.cubemap), threshold(filtration)
    positions = _cubical_positions(keys)
    all_grades = Val(keys isa _CubicalRankKeys && limit == keys.levels)
    _foreach_cubical_square(shape, grades, dual, limit, all_grades) do id
        @inbounds positions[Int(_cubical_grade_key(keys, grades[id])) + 1] += 1
    end
    n = 0
    for grade in eachindex(positions)
        count = positions[grade]
        positions[grade] = n + 1
        n += count
    end
    ids = Shared ? _cubical_shared_square_ids(grades, n, shape, size(filtration.data)) :
          _cubical_row_buffer(buffer, n)
    _foreach_cubical_square(shape, grades, dual, limit, all_grades) do id
        @inbounds begin
            grade = Int(_cubical_grade_key(keys, grades[id])) + 1
            rank = positions[grade]
            ids[rank] = id
            isnothing(ranks) || (ranks[_cubical_square_slot(id)] = rank)
            positions[grade] += 1
        end
    end
    return ids
end

# Square links use only three bits for their apparent-pair direction.
const _CUBICAL_ROW_REDIRECT = UInt8(0x20)
# A redirect can also reuse the retained-row flag: the redirect flag
# already distinguishes that state.
const _CUBICAL_ROW_REDIRECT_HIGH = UInt8(0x18)
const _CUBICAL_WIDE_REDIRECT_MAX = (1 << 29) - 3
const _CUBICAL_ROW_RETAINED = UInt8(0x10)
const _CUBICAL_ROW_RESOLVED = _CUBICAL_ROW_REDIRECT | _CUBICAL_ROW_RETAINED

struct _CubicalRowRepresentatives{Grades,Links}
    grades::Grades
    links::Links
end

@inline _cubical_rank_slot(::_CubicalRowRepresentatives, face) = face

@inline _cubical_redirect_value(grades, representative) = representative
@inline _cubical_redirect_face(grades, value) = Int32(value)

# A square has two even coordinates and one odd coordinate. All cubemap
# strides are odd, so every square has an odd linear ID. Keep zero distinct.
@inline _cubical_redirect_value(::_CubicalGradeWords, representative) = (representative + 1) >>> 1
@inline _cubical_redirect_face(::_CubicalGradeWords, value) = max(Int32(0), 2 * Int32(value) - Int32(1))

@inline _cubical_redirect_link(_, _) = _CUBICAL_ROW_REDIRECT
@inline function _cubical_redirect_link(::_CubicalGradeWords{true}, value)
    return _CUBICAL_ROW_REDIRECT | (UInt8(value >>> _CUBICAL_LINK_SHIFT) << 3)
end

@inline _cubical_redirect_face(grades, value, _) = _cubical_redirect_face(grades, value)
@inline function _cubical_redirect_face(grades::_CubicalGradeWords{true}, value, link)
    high = UInt32(link & _CUBICAL_ROW_REDIRECT_HIGH) << (_CUBICAL_LINK_SHIFT - 3)
    return _cubical_redirect_face(grades, value | high)
end

@inline function Base.getindex(rows::_CubicalRowRepresentatives, face::Integer)
    link = rows.links[face]
    return iszero(link & _CUBICAL_ROW_REDIRECT) ? face :
           _cubical_redirect_face(rows.grades, rows.grades[face], link)
end

@inline function _unresolved_cubical_cofacet(links, edge, mask, offsets)
    @inbounds while !iszero(mask)
        direction = trailing_zeros(mask)
        mask &= mask - UInt8(1)
        face = edge + offsets[direction + 1]
        iszero(links[face] & _CUBICAL_ROW_RESOLVED) && return face
    end
    return 0
end

function _resolve_cubical_dependencies!(rows, retained, redirects, stack, offsets, limit)
    grades, links = rows.grades, rows.links
    @inbounds while !isempty(stack)
        live = length(stack) + length(retained)
        if live + length(redirects) > limit
            # Long chains of redirects can still leave very few rows to sort.
            live <= limit ÷ 8 && length(redirects) < 4limit || return false
        end
        face = last(stack)
        direction = links[face]
        first = second = third = Int32(0)
        if !iszero(direction)
            edge = face - offsets[direction]
            mask = links[edge] & ~(UInt8(1) << (direction - 1))
            next = _unresolved_cubical_cofacet(links, edge, mask, offsets)
            if !iszero(next)
                push!(stack, next)
                continue
            end
            first, second, third = _cubical_projected_support(rows, links, offsets, face, direction)
        end
        if !iszero(direction) && iszero(third) && (iszero(first) || iszero(second))
            push!(redirects, face)
            value = _cubical_redirect_value(grades, first | second)
            grades[face] = value
            links[face] = direction | _cubical_redirect_link(grades, value)
        else
            push!(retained, face)
            links[face] = direction | _CUBICAL_ROW_RETAINED
        end
        pop!(stack)
    end
    return true
end

function _cubical_resolved_rows(columns, grades, links, offsets, width, limit)
    retained, redirects, stack = Int32[], Int32[], Int32[]
    representatives = _CubicalRowRepresentatives(grades, links)
    for edge in columns
        mask = links[edge]
        while !iszero(mask)
            next = _unresolved_cubical_cofacet(links, edge, mask, offsets)
            iszero(next) && break
            push!(stack, next)
            if !_resolve_cubical_dependencies!(representatives, retained, redirects, stack, offsets, limit)
                for face in redirects
                    grades[face] = _cubical_middle_death_grade(grades, face, width)
                    links[face] &= ~(_CUBICAL_ROW_REDIRECT | _CUBICAL_ROW_REDIRECT_HIGH)
                end
                for face in retained
                    links[face] &= ~_CUBICAL_ROW_RETAINED
                end
                return nothing
            end
        end
    end

    ordered = UInt64[(UInt64(grades[face]) << 32) | UInt64(~UInt32(face)) for face in retained]
    sort!(ordered)
    @inbounds for i in eachindex(retained)
        face = retained[i] = ~(ordered[i] % UInt32)
        grades[face] = i
        links[face] &= ~_CUBICAL_ROW_RETAINED
    end
    @inbounds for face in redirects
        representative = _cubical_redirect_face(grades, grades[face], links[face])
        grades[face] = iszero(representative) ? 0 : grades[representative]
        links[face] &= ~(_CUBICAL_ROW_REDIRECT | _CUBICAL_ROW_REDIRECT_HIGH)
    end

    pivots = zeros(Int32, length(retained))
    supports = NTuple{3,Int32}[]
    @inbounds for (id, face) in enumerate(retained)
        direction = links[face]
        if !iszero(direction)
            push!(supports, _cubical_projected_support(grades, links, offsets, face, direction))
            pivots[id] = -length(supports)
        end
    end
    return retained, pivots, supports
end

@inline function _cubical_projected_support(ranks, links, offsets, row, direction)
    @inbounds begin
        edge = row - offsets[direction]
        mask = links[edge] & ~(UInt8(1) << (direction - 1))
        first = second = third = Int32(0)
        while !iszero(mask)
            d = trailing_zeros(mask)
            mask &= mask - UInt8(1)
            rank = Int32(ranks[_cubical_rank_slot(ranks, edge + offsets[d + 1])])
            if rank == first
                first = zero(Int32)
            elseif rank == second
                second = zero(Int32)
            elseif iszero(first)
                first = rank
            elseif iszero(second)
                second = rank
            else
                third = rank
            end
        end
    end
    return first, second, third
end

function _foreach_ordered_cubical_row(visit::F, rows) where {F}
    @inbounds for position in length(rows):-1:1
        visit(position, rows[position])
    end
    return nothing
end

function _foreach_cubical_slot_line(visit::F, words, layout, n, row_base) where {F}
    # Walk two cells at a time within a line. Decode its coordinates once.
    @inbounds while n > 0
        column = Int(rem(UInt32(n - 1), layout.row)) + 1
        last_slot = _cubical_grid_slot(layout, UInt32(n - 1))
        position = row_base + n
        for slot in last_slot:-2:(last_slot - 2 * (column - 1))
            visit(position, Int32(words[slot]))
            position -= 1
        end
        n -= column
    end
    return nothing
end

function _foreach_ordered_cubical_row(visit::F, rows::_CubicalSquareList) where {F}
    vertices = Int(rows.vertices)
    _foreach_cubical_slot_line(visit, rows.words, rows.cube, length(rows) - vertices, vertices)
    _foreach_cubical_slot_line(visit, rows.words, rows.point, min(length(rows), vertices), 0)
    return nothing
end

function _project_cubical_rows!(pivots, ranks, rows, links, offsets)
    # An apparent row is equivalent to the rest of its paired column. Those
    # rows are later in the order, so their redirects are already available.
    # There are at most three terms after removing the pivot. Collapse the
    # result if it is empty or has a single term after F₂ cancellations.
    # Cache the other supports once. Negative pivot indices select these
    # short columns and positive indices select the reduced columns.
    supports = NTuple{3,Int32}[]
    _foreach_ordered_cubical_row(rows) do position, row
        @inbounds begin
            slot = _cubical_rank_slot(ranks, row)
            # With scratch storage, the square still contains its old grade.
            # Every term in its projected support has already been visited.
            ranks isa Vector{Int32} || (ranks[slot] = position)
            direction = links[row]
            iszero(direction) && return nothing
            first, second, third = _cubical_projected_support(ranks, links, offsets, row, direction)
            if iszero(third) && (iszero(first) || iszero(second))
                ranks[slot] = first | second
            else
                push!(supports, (first, second, third))
                pivots[position] = -length(supports)
            end
        end
    end
    return supports
end

@inline _forward_cubical_rank(rank, next_rank) = iszero(rank) ? rank : next_rank - rank

struct _CubicalForwardRanks{R}
    ranks::R
    next_rank::Int32
end

@inline _cubical_rank_slot(ranks::_CubicalForwardRanks, face) =
    _cubical_rank_slot(ranks.ranks, face)

@inline Base.getindex(ranks::_CubicalForwardRanks, slot) =
    _forward_cubical_rank(Int32(ranks.ranks[slot]), ranks.next_rank)

function _cubical_forward_ranks!(ranks::Vector{Int32}, next_rank)
    @inbounds @simd for i in eachindex(ranks)
        ranks[i] = _forward_cubical_rank(ranks[i], next_rank)
    end
    return ranks
end

function _cubical_forward_ranks!(ranks::_CubicalSparseRanks, next_rank)
    _cubical_forward_ranks!(ranks.ranks, next_rank)
    return ranks
end

# Scratch ranks share the cubemap with live edge grades. Convert square
# ranks on lookup instead of rewriting every word.
_cubical_forward_ranks!(ranks, next_rank) = _CubicalForwardRanks(ranks, next_rank)

const _CubicalProjectionBuffers = Tuple{Vector{Int32},Vector{NTuple{3,Int32}}}
const _cubical_projection_scratch = Ref{Union{Nothing,_CubicalProjectionBuffers}}(nothing)
const _cubical_projection_lock = ReentrantLock()

function _take_cubical_projection_scratch(rows, keys)
    # These lists contain only internal ranks and never leave reduction.
    (keys isa _CubicalRankKeys{true} && length(rows) <= (1 << 19) &&
        ccall(:jl_generating_output, Cint, ()) == 0) || return nothing
    reused = lock(_cubical_projection_lock) do
        take = _cubical_projection_scratch[]
        _cubical_projection_scratch[] = nothing
        return take
    end
    return reused === nothing ? (Int32[], NTuple{3,Int32}[]) : reused
end

function _release_cubical_projection_scratch(buffers::_CubicalProjectionBuffers)
    pivots, supports = buffers
    sizeof(pivots) + sizeof(supports) <= (3 << 19) || return nothing
    lock(_cubical_projection_lock) do
        _cubical_projection_scratch[] = buffers
    end
    return nothing
end

function _project_compact_cubical_rows!(
    rows, ranks, links, offsets, hint, buffers=(Int32[], NTuple{3,Int32}[])
)
    pivots, supports = buffers
    length(pivots) < hint && sizehint!(pivots, hint)
    empty!(pivots)
    empty!(supports)
    # Process the largest ranks first so redirects are available when read.
    # Retained rows reuse the suffix of the ID buffer in the same order.
    destination = Ref(length(rows))
    _foreach_ordered_cubical_row(rows) do _, row
        @inbounds begin
            slot = _cubical_rank_slot(ranks, row)
            direction = links[row]
            pivot = Int32(0)
            if !iszero(direction)
                first, second, third = _cubical_projected_support(ranks, links, offsets, row, direction)
                if iszero(third) && (iszero(first) || iszero(second))
                    ranks[slot] = first | second
                    return nothing
                end
                push!(supports, (first, second, third))
                pivot = -Int32(length(supports))
            end
            push!(pivots, pivot)
            ranks[slot] = length(pivots)
            rows[destination[]] = row
            destination[] -= 1
        end
    end

    # Reverse the temporary ranks for the reducer, leaving absent rows at 0.
    next_rank = Int32(length(pivots) + 1)
    forward = _cubical_forward_ranks!(ranks, next_rank)
    @inbounds for i in eachindex(supports)
        a, b, c = supports[i]
        supports[i] = (_forward_cubical_rank(a, next_rank),
                       _forward_cubical_rank(b, next_rank),
                       _forward_cubical_rank(c, next_rank))
    end
    reverse!(pivots)
    return pivots, supports, destination[], forward
end

@inline function _save_cubical_tail_word!(reduced::Vector{Int32}, word, bits)
    while !iszero(bits)
        push!(reduced, 64word + trailing_zeros(bits) + 1)
        bits &= bits - UInt64(1)
    end
    return nothing
end

# Store up to eight neighboring rows as one byte mask. The remaining bits
# identify its position, so each entry still occupies four bytes.
@inline function _save_cubical_tail_word!(reduced::Vector{UInt32}, word, bits)
    while !iszero(bits)
        offset = trailing_zeros(bits) & ~7
        mask = (bits >>> offset) & UInt64(0xff)
        group = UInt32(8word + (offset >>> 3))
        push!(reduced, (group << 8) | UInt32(mask))
        bits ⊻= mask << offset
    end
    return nothing
end

@inline _single_cubical_tail_row(row::Int32) = Int(row)

@inline function _single_cubical_tail_row(code::UInt32)
    mask = code & UInt32(0xff)
    count_ones(mask) == 1 || return 0
    return 8Int(code >>> 8) + trailing_zeros(mask) + 1
end

@inline _apply_cubical_tail_entry!(tree, row::Int32) = _flip_cubical_row!(tree, Int(row))

@inline function _apply_cubical_tail_entry!(tree, code::UInt32)
    group = Int(code >>> 8)
    slot = (group >>> 3) + 1
    mask = UInt64(code & UInt32(0xff)) << (8(group & 7))
    @inbounds old = tree.leaves[slot]
    new = old ⊻ mask
    @inbounds tree.leaves[slot] = new
    iszero(old) != iszero(new) && _update_cubical_tree!(tree, slot)
    return nothing
end

function _save_cubical_rows!(reduced, tree, pivot)
    row = _first_cubical_row(tree, pivot)
    @inbounds while !iszero(row)
        word = (row - 1) >>> 6
        bits = tree.leaves[word + 1]
        tree.leaves[word + 1] = 0
        _update_cubical_tree!(tree, word + 1)
        _save_cubical_tail_word!(reduced, word, bits)
        row = _first_cubical_row(tree, row)
    end
    return nothing
end

@inline function _store_cubical_tail!(reduced, starts, tree, pivot)
    before = length(reduced)
    _save_cubical_rows!(reduced, tree, pivot)
    tail_length = length(reduced) - before
    # The tag holds zero for an empty tail or one row. The index of a
    # column with multiple rows is below the tag.
    if iszero(tail_length)
        return _cubical_tail_tag(tree)
    elseif tail_length == 1
        row = _single_cubical_tail_row(last(reduced))
        if !iszero(row)
            pop!(reduced)
            return _cubical_tail_tag(tree) + row
        end
    end
    column = length(starts)
    push!(starts, length(reduced) + 1)
    return column
end

function _cubical_sorted_columns(filtration, primal, dual, grades, keys)
    columns, links, offsets = _cubical_middle_columns(filtration, primal, dual)
    _sort_cubical_middle_columns!(columns, grades, keys)
    return columns, links, offsets
end

function _cubical_sorted_columns(
    filtration, primal::BitArray, dual, grades, keys::Union{_CubicalPackedKeys,_CubicalRankKeys}
)
    return _cubical_columns_in_cell_order(filtration, primal, dual, grades, keys)
end

_cubical_tree_rows(filtration, dual, grades, keys, ::Val=Val(false)) =
    _cubical_ranked_rows(filtration, dual, grades, keys)

function _cubical_tree_rows(
    filtration, dual, grades, keys::_CubicalPackedKeys, ::Val{Parallel}=Val(false)
) where {Parallel}
    rows = _cubical_ordered_squares(filtration, dual, grades, keys, nothing)
    # Direct rank lookups are faster when row preparation runs in parallel
    # with column assembly.
    ranks = Parallel ? zeros(Int32, cld(length(grades), 2)) : _cubical_sparse_ranks(rows, length(grades))
    return rows, ranks
end

function _cubical_tree_rows(filtration, dual, grades, keys::_CubicalRankKeys{true}, ::Val=Val(false))
    # The rank cubemap belongs to the array backend. Its square grades
    # are dead once both the column assembly and row ordering have finished.
    return _cubical_ordered_squares(filtration, dual, grades, keys, nothing), grades
end

# The sorted square IDs and rank vector contain only internal cell data. Keep
# one pair up to 32 MiB, borrowed exclusively while a reduction uses it.
const _CubicalByteRowBuffers = Tuple{Vector{Int32},Vector{Int32}}
const _cubical_byte_row_buffers = Ref{Union{Nothing,_CubicalByteRowBuffers}}(nothing)
const _cubical_byte_row_lock = ReentrantLock()

function _use_cubical_byte_row_workspace(filtration, keys)
    return keys isa _CubicalPackedKeys && eltype(filtration.data) === UInt8 &&
           (1 << 18) <= length(filtration.data) <= (1 << 21) &&
           ccall(:jl_generating_output, Cint, ()) == 0
end

function _reduce_cubical_with_byte_rows(
    filtration, cutoff, verbose, primal, dual, keys, levels, output, grades, plan
)
    buffers = lock(_cubical_byte_row_lock) do
        cached = _cubical_byte_row_buffers[]
        _cubical_byte_row_buffers[] = nothing
        return cached
    end
    ids, values = isnothing(buffers) ? (nothing, nothing) : buffers
    rows = _cubical_ordered_squares(filtration, dual, grades, keys, nothing, Val(false), ids)
    ranks = _cubical_sparse_ranks(rows, length(grades), values)
    try
        return _reduce_cubical_middle_tree(
            filtration, cutoff, verbose, primal, dual, keys, levels, output,
            grades, plan, rows, ranks, nothing
        )
    finally
        if sizeof(rows) + sizeof(ranks.ranks) <= (32 << 20)
            lock(_cubical_byte_row_lock) do
                _cubical_byte_row_buffers[] = (rows, ranks.ranks)
            end
        end
    end
end

function _cubical_tree_pivots(rows, ranks, links, offsets, columns, keys)
    pivots = zeros(Int32, length(rows))
    return pivots, _project_cubical_rows!(pivots, ranks, rows, links, offsets), 0, ranks
end

_cubical_tree_pivots(rows, ranks, links, offsets, columns, ::_CubicalPackedKeys) =
    _project_compact_cubical_rows!(rows, ranks, links, offsets, 0)

_cubical_tree_pivots(rows, ranks::_CubicalSparseRanks, links, offsets, columns, ::_CubicalPackedKeys) =
    _project_compact_cubical_rows!(rows, ranks, links, offsets, min(length(columns), length(rows)))

function _cubical_tree_pivots(rows, ranks, links, offsets, columns, ::_CubicalRankKeys{true})
    return _project_compact_cubical_rows!(rows, ranks, links, offsets, min(length(columns), length(rows)))
end

struct _CubicalMiddlePairs
    pairs::Vector{NTuple{4,UInt32}}
end

_cubical_materialize_middle(diagram::PersistenceDiagram, output, levels, shape) = diagram

function _cubical_materialize_middle(result::_CubicalMiddlePairs, output, levels, shape)
    T = eltype(levels)
    packed = _cubical_pack_volume_locations(T, levels, shape)
    intervals = _cubical_ranked_intervals(result.pairs, levels, shape, T, Val(1), packed)
    return PersistenceDiagram(intervals; threshold=Float64(threshold(output)), dim=1, field=Mod{2}, filtration=output)
end

function _cubical_middle_tree(filtration::Cubical{3,T}, cutoff, verbose, primal, dual, keys, levels=nothing, output=filtration) where {T}
    shape = size(filtration.cubemap)
    result = _cubical_middle_work(filtration, cutoff, verbose, primal, dual, keys, levels, output)
    return _cubical_materialize_middle(result, output, levels, shape)
end

function _unpack_cubical_links!(grades, shape)
    sx, sy, sz = shape
    links = zeros(UInt8, length(grades))
    # Vertex and top-cell slots can already hold the sorted square IDs.
    # Only edges and squares carry links or grades used by the reducer.
    @inbounds for z in 1:sz, y in 1:sy
        even_axes = Int(iseven(y)) + Int(iseven(z))
        first = iszero(even_axes) ? 2 : 1
        step = even_axes == 1 ? 1 : 2
        base = sx * ((y - 1) + sy * (z - 1))
        @simd for x in first:step:sx
            i = base + x
            word = grades[i]
            links[i] = word >>> _CUBICAL_LINK_SHIFT
            grades[i] = word & _CUBICAL_GRADE_MASK
        end
    end
    return links
end

function _cubical_middle_work(filtration::Cubical{3}, cutoff, verbose, primal, dual, keys, levels, output)
    grades = vec(filtration.cubemap)
    reuse = keys isa _CubicalRankKeys{true}
    R = reuse ? UInt32 : Int32
    parallel = _cubical_parallel_volume(filtration)
    width = reuse ? size(filtration.cubemap, 1) : nothing
    # Assemble columns first when the packed words can hold either every
    # square rank or the temporary redirects used to reach only live rows.
    packed_ranks = _cubical_square_rank_bound(size(filtration.data)) <= _CUBICAL_GRADE_MASK
    needs_wide = length(grades) > 2 * Int(_CUBICAL_GRADE_MASK) - 1
    packed_wide = needs_wide && length(grades) <= _CUBICAL_WIDE_REDIRECT_MAX
    if reuse && !parallel && keys.levels <= _CUBICAL_GRADE_MASK &&
            length(filtration.data) >= (1 << 18) && (packed_ranks || packed_wide)
        row_grades = packed_wide ? _CubicalGradeWords{true}(grades) : _CubicalGradeWords(grades)
        plan = _cubical_columns_in_cell_order(
            filtration, primal, dual, row_grades, keys, _CubicalLinkWords(grades)
        )
        columns, links, offsets = plan
        nvertices = length(filtration.data)
        if length(columns) <= nvertices ÷ 16
            # A redirected square can also use the spare bit beside its
            # direction. Larger maps still need separate links.
            if needs_wide && !packed_wide
                links = _unpack_cubical_links!(grades, size(filtration.cubemap))
                row_grades = grades
                plan = (columns, links, offsets)
            end
            search_limit = min(nvertices ÷ 2, Int(_CUBICAL_GRADE_MASK))
            resolved = _cubical_resolved_rows(columns, row_grades, links, offsets, width, search_limit)
            if resolved !== nothing
                rows, pivots, supports = resolved
                return _reduce_cubical_projected_columns(
                    filtration, cutoff, verbose, keys, levels, output, row_grades,
                    columns, links, offsets, rows, row_grades, width, pivots, supports, 0
                )
            end
        end
        rows = _cubical_ordered_squares(filtration, dual, row_grades, keys, nothing, Val(true))
        if row_grades isa _CubicalGradeWords && length(rows) > _CUBICAL_GRADE_MASK
            links = _unpack_cubical_links!(grades, size(filtration.cubemap))
            row_grades = grades
            plan = (columns, links, offsets)
        end
        return _reduce_cubical_middle_tree(
            filtration, cutoff, verbose, primal, dual, keys, levels, output,
            row_grades, plan, rows, row_grades, width
        )
    end
    if reuse && !parallel && keys.levels <= _CUBICAL_GRADE_MASK
        rows = _cubical_ordered_squares(filtration, dual, grades, keys, nothing, Val(true))
        if length(rows) <= _CUBICAL_GRADE_MASK
            # The row order is complete before column assembly writes links.
            packed = _CubicalGradeWords(grades)
            plan = _cubical_columns_in_cell_order(
                filtration, primal, dual, packed, keys, _CubicalLinkWords(grades)
            )
            return _reduce_cubical_middle_tree(
                filtration, cutoff, verbose, primal, dual, keys, levels, output,
                packed, plan, rows, packed, width
            )
        end
        plan = _cubical_sorted_columns(filtration, primal, dual, grades, keys)
        return _reduce_cubical_middle_tree(
            filtration, cutoff, verbose, primal, dual, keys, levels, output,
            grades, plan, rows, grades, width
        )
    end
    if parallel
        # Row ranks and column supports depend only on the immutable grades
        # and the completed forests. Project apparent pairs after both finish.
        rows_task, plan = @sync begin
            task = Threads.@spawn _cubical_tree_rows(filtration, dual, grades, keys, Val(true))
            task, _cubical_sorted_columns(filtration, primal, dual, grades, keys)
        end
        rows, ranks = fetch(rows_task)::Tuple{Vector{Int32},Vector{R}}
    else
        plan = _cubical_sorted_columns(filtration, primal, dual, grades, keys)
        if _use_cubical_byte_row_workspace(filtration, keys)
            return _reduce_cubical_with_byte_rows(
                filtration, cutoff, verbose, primal, dual, keys, levels, output, grades, plan
            )
        end
        rows, ranks = _cubical_tree_rows(filtration, dual, grades, keys)
    end
    return _reduce_cubical_middle_tree(
        filtration, cutoff, verbose, primal, dual, keys, levels, output,
        grades, plan, rows, ranks, width
    )
end

function _reduce_cubical_middle_tree(
    filtration, cutoff, verbose, primal, dual, keys, levels, output,
    grades, plan, rows, ranks, width
)
    columns, links, offsets = plan
    if !isnothing(width) && length(rows) >= _CUBICAL_WIDE_PIVOT_TREE_LIMIT
        return _cubical_middle(
            filtration, cutoff, verbose, primal, dual, keys, _cubical_key_type(keys), levels, output
        )
    end
    scratch = _take_cubical_projection_scratch(rows, keys)
    try
        return _reduce_cubical_middle_tree!(
            filtration, cutoff, verbose, primal, dual, keys, levels, output,
            grades, columns, links, offsets, rows, ranks, width, scratch
        )
    finally
        scratch === nothing || _release_cubical_projection_scratch(scratch)
    end
end

function _reduce_cubical_middle_tree!(
    filtration, cutoff, verbose, primal, dual, keys, levels, output,
    grades, columns, links, offsets, rows, ranks, width, scratch
)
    pivots, supports, row_offset, ranks = if scratch === nothing
        _cubical_tree_pivots(rows, ranks, links, offsets, columns, keys)
    else
        _project_compact_cubical_rows!(rows, ranks, links, offsets,
                                       min(length(columns), length(rows)), scratch)
    end
    if length(pivots) >= _CUBICAL_WIDE_PIVOT_TREE_LIMIT
        K = isnothing(keys) ? Int : _cubical_key_type(keys)
        return _cubical_middle(filtration, cutoff, verbose, primal, dual, keys, K, levels, output)
    end
    return _reduce_cubical_projected_columns(
        filtration, cutoff, verbose, keys, levels, output, grades, columns, links,
        offsets, rows, ranks, width, pivots, supports, row_offset
    )
end

function _reduce_cubical_projected_columns(
    filtration, cutoff, verbose, keys, levels, output, grades, columns, links,
    offsets, rows, ranks, width, pivots, supports, row_offset
)
    tree = _CubicalPivotTree(length(pivots))
    # At zero cutoff, rank equality determines zero persistence. Collect
    # cell IDs and exact ranks so the reducer can release its workspace before
    # constructing intervals and their location metadata. Byte levels also
    # use these records when a cutoff is applied to the decoded grades.
    compact = (keys isa _CubicalRankKeys{true} && iszero(cutoff)) || _cubical_byte_pairs(keys, levels)
    entries = compact ?
              NTuple{4,UInt32}[] : PersistenceInterval[]
    return _reduce_cubical_tree_columns!(
        tree, pivots, supports, row_offset, filtration, cutoff, verbose, keys, levels, output,
        grades, columns, links, offsets, rows, ranks, width, entries
    )
end

@inline function _record_cubical_middle!(
    entries::Vector{PersistenceInterval}, grid, grades, edge, death, cutoff, levels, width
)
    return _cubical_middle_interval!(entries, grid, grades, edge, death, cutoff, levels, width)
end

@inline function _record_cubical_middle!(
    entries::Vector{NTuple{4,UInt32}}, grid, grades, edge, death, cutoff, levels, width
)
    birth_grade = @inbounds grades[edge]
    death_grade = iszero(death) ? UInt32(0) : _cubical_middle_death_grade(grades, death, width)
    if birth_grade != death_grade
        push!(entries, (UInt32(edge), UInt32(death), birth_grade, death_grade))
    end
    return nothing
end

@inline function _record_cubical_middle!(
    entries::Vector{NTuple{4,UInt32}}, grid, grades, edge, death, cutoff, levels::_CubicalByteLevels, width
)
    birth_grade = @inbounds grades[edge]
    death_grade = iszero(death) ? UInt8(0) : _cubical_middle_death_grade(grades, death, width)
    return _push_cubical_pair!(entries, edge, death, birth_grade, death_grade, cutoff, levels)
end

_cubical_middle_result(entries::Vector{PersistenceInterval}, output, levels, grades, width) =
    _cubical_diagram(output, Mod{2}, 1, entries, levels)

_cubical_middle_result(entries::Vector{NTuple{4,UInt32}}, output, levels, grades, width) =
    _CubicalMiddlePairs(entries)

@inline function _cubical_take_cofacet(mask, edge, offsets, ranks)
    iszero(mask) && return Int32(0), mask
    id = edge + @inbounds offsets[trailing_zeros(mask) + 1]
    row = @inbounds ranks[_cubical_rank_slot(ranks, id)]
    return Int32(row), mask & (mask - UInt8(1))
end

@inline function _cubical_begin_column!(tree, pivots, supports, edge, links, offsets, ranks, tag)
    mask = @inbounds links[edge]
    # An edge in 3D has at most four incident squares.
    a, mask = _cubical_take_cofacet(mask, edge, offsets, ranks)
    b, mask = _cubical_take_cofacet(mask, edge, offsets, ranks)
    c, mask = _cubical_take_cofacet(mask, edge, offsets, ranks)
    d, _ = _cubical_take_cofacet(mask, edge, offsets, ranks)
    a, b = minmax(a, b)
    c, d = minmax(c, d)
    a, c = minmax(a, c)
    b, d = minmax(b, d)
    b, c = minmax(b, c)
    # Equal rows cancel in F₂. Pivot selection ignores absent rows.
    a == b && (a = b = Int32(0))
    b == c && (b = c = Int32(0))
    c == d && (c = d = Int32(0))
    pivot, first, second, third = if !iszero(a)
        a, b, c, d
    elseif !iszero(b)
        b, c, d, Int32(0)
    else
        iszero(c) ? (d, Int32(0), Int32(0), Int32(0)) : (c, d, Int32(0), Int32(0))
    end
    iszero(pivot) && return 0, true
    if @inbounds iszero(pivots[pivot])
        # A free pivot can store its remaining rows directly.
        # Any hole besides a leading zero comes from cancellation of a
        # pair, leaving at most one row after the pivot.
        if iszero(first) || iszero(second)
            @inbounds pivots[pivot] = tag + (first | second | third)
        else
            push!(supports, (first, second, third))
            @inbounds pivots[pivot] = -length(supports)
        end
        return Int(pivot), true
    end
    _flip_cubical_row!(tree, Int(pivot))
    iszero(first) || _flip_cubical_row!(tree, Int(first))
    iszero(second) || _flip_cubical_row!(tree, Int(second))
    iszero(third) || _flip_cubical_row!(tree, Int(third))
    return Int(pivot), false
end

function _reduce_cubical_tree_columns!(
    tree, pivots, supports, row_offset, filtration, cutoff, verbose, keys, levels, output,
    grades, columns, links, offsets, rows, ranks, width, entries
)
    tag = _cubical_tail_tag(tree)
    starts = Int[1]
    pack_tails = tree isa _CubicalPivotTree{false} &&
                 keys isa Union{_CubicalPackedKeys,_CubicalRankKeys{true}}
    reduced = pack_tails ? UInt32[] : Int32[]
    # The compact solver usually retains several tail entries per column.
    # Reserve bounded storage once to avoid copying growing vectors.
    count = length(columns)
    if keys isa _CubicalRankKeys{true} && count >= (1 << 17)
        sizehint!(starts, 1 + min(cld(3count, 5), 1 << 21))
        sizehint!(reduced, min(3count, 1 << 23))
    end
    grid = CartesianIndices(filtration.cubemap)
    verbose && (progress = Progress(length(columns); desc="Computing cubical H₁ intervals... "))
    @inbounds for edge in columns
        pivot, finalized =
            _cubical_begin_column!(tree, pivots, supports, edge, links, offsets, ranks, tag)
        while !finalized && !iszero(pivot)
            previous = pivots[pivot]
            if previous < 0
                _flip_cubical_row!(tree, pivot)
                first, second, third = supports[-previous]
                _flip_cubical_row!(tree, Int(first))
                _flip_cubical_row!(tree, Int(second))
                iszero(third) || _flip_cubical_row!(tree, Int(third))
            elseif !iszero(previous)
                _flip_cubical_row!(tree, pivot)
                if previous >= tag
                    row = Int(previous) - tag
                    iszero(row) || _flip_cubical_row!(tree, row)
                else
                    for i in starts[previous]:(starts[previous + 1] - 1)
                        _apply_cubical_tail_entry!(tree, reduced[i])
                    end
                end
            else
                break
            end
            pivot = _first_cubical_row(tree, pivot)
        end
        if !finalized && !iszero(pivot)
            _flip_cubical_row!(tree, pivot)
            pivots[pivot] = _store_cubical_tail!(reduced, starts, tree, pivot)
        end
        death = iszero(pivot) ? 0 : rows[row_offset + pivot]
        _record_cubical_middle!(entries, grid, grades, edge, death, cutoff, levels, width)
        verbose && next!(progress)
    end
    return _cubical_middle_result(entries, output, levels, grades, width)
end
