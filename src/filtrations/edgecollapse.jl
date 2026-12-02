struct LazyFalses end
Base.getindex(::LazyFalses, i, j) = false

mutable struct _EdgeMarks
    positions::Dict{Tuple{Int,Int},Int}
    marks::Vector{Int}
    generation::Int
end

_EdgeMarks(positions) = _EdgeMarks(positions, zeros(Int, length(positions)), 1)
_reset!(marks::_EdgeMarks) = (marks.generation += 1)

function Base.getindex(marks::_EdgeMarks, u, v)
    i = get(marks.positions, minmax(u, v), 0)
    return i != 0 && marks.marks[i] == marks.generation
end

function _mark!(marks::_EdgeMarks, u, v)
    u == v && return
    marks.marks[marks.positions[minmax(u, v)]] = marks.generation
    return nothing
end

function _get_edge_neighbors!(buffer, graph::AbstractGraph, edge, removed=LazyFalses())
    s, d = src(edge), dst(edge)
    nu = neighbors(graph, s)
    nv = neighbors(graph, d)
    empty!(buffer)
    # Sorted version of intersect
    i, j = 1, 1
    while i ≤ length(nu) && j ≤ length(nv)
        u = nu[i]
        v = nv[j]
        if u == v
            if !removed[u, s] && !removed[u, d]
                push!(buffer, u)
            end
            i += 1
            j += 1
        elseif u < v
            i += 1
        elseif v < u
            j += 1
        end
    end
    return buffer
end

function _get_adjacent_edges!(adjacent, graph::AbstractGraph, edge, removed=LazyFalses())
    for u in (src(edge), dst(edge))
        for v in neighbors(graph, u)
            if !removed[v, u]
                _mark!(adjacent, u, v)
            end
        end
    end
    return adjacent
end

function _not_dominated(buffer, graph::AbstractGraph, edge, removed=LazyFalses())
    # N[e] ⊆ N[v] for some v ∉ edge
    s, d = src(edge), dst(edge)
    ne = _get_edge_neighbors!(buffer, graph, edge, removed)
    for w in ne
        (w == s || w == d) && continue

        nw = neighbors(graph, w)
        # Sorted version of issubset
        i, j = 1, 1
        while i ≤ length(ne) && j ≤ length(nw)
            u = ne[i]
            v = nw[j]
            if removed[v, w]
                #
            elseif u < v
                break
            elseif u == v
                i += 1
            end
            j += 1
        end
        i > length(ne) && return false
    end
    return true
end

@inline function _backward_float_order(grade::Float32)
    bits = reinterpret(UInt32, grade)
    sign_bit = UInt32(1) << 31
    return iszero(bits & sign_bit) ? bits ⊻ sign_bit : ~bits
end

@inline function _backward_edge_grade(key::UInt64)
    grade = UInt32(key >>> 32)
    sign_bit = UInt32(1) << 31
    bits = iszero(grade & sign_bit) ? ~grade : grade ⊻ sign_bit
    return reinterpret(Float32, bits)
end

@inline _backward_edge_grade(edge) = birth(edge)

_sort_collapse_edges!(simplices) = sort!(simplices)

function _sort_collapse_edges!(simplices::Vector{Simplex{1,Float32,I}}) where {I}
    # Sort the Float32 grade and reverse simplex index with one scalar key.
    # Use the ordinary simplex order when the keys would not fit.
    length(simplices) >= 4096 &&
        all(e -> 0 < index(e) <= typemax(UInt32), simplices) || return sort!(simplices)
    keys = map(simplices) do edge
        grade = _backward_float_order(birth(edge))
        return (UInt64(grade) << 32) | ~UInt32(index(edge))
    end
    sort!(keys)
    @inbounds for i in eachindex(keys)
        key = keys[i]
        id = ~(key % UInt32)
        simplices[i] = Simplex{1,Float32,I}(id, _backward_edge_grade(key))
    end
    return simplices
end

_collapse_edges(filtration::Rips) = edges(filtration)

function _collapse_edges(filtration::Rips{I,T,<:Matrix}) where {I,T}
    result = edge_type(filtration)[]
    # The collapse sorts these edges afterward, so visit the upper triangle
    # in column order, matching the entries read by unsafe_simplex.
    @inbounds for v in 2:nv(filtration), u in 1:(v - 1)
        edge = unsafe_simplex(filtration, Val(1), (v, u))
        isnothing(edge) || push!(result, edge)
    end
    return result
end

struct _PackedBackwardEndpoints <: AbstractVector{UInt32}
    keys::Vector{UInt64}
end

Base.IndexStyle(::Type{_PackedBackwardEndpoints}) = IndexLinear()
Base.size(edges::_PackedBackwardEndpoints) = size(edges.keys)
@inline @propagate_inbounds function Base.getindex(edges::_PackedBackwardEndpoints, i::Int)
    return ~(edges.keys[i] % UInt32)
end

_backward_dense_edge_keys(::Rips) = nothing

function _backward_dense_edge_keys(filtration::Rips{I,Float32,Matrix{Float32}}) where {I}
    n = nv(filtration)
    # With UInt16 endpoints, every edge index fits in Int32 or wider.
    256 <= n <= typemax(UInt16) && I <: Union{Int32,Int64,Int128} || return nothing
    matrix = adjacency_matrix(filtration)
    cutoff = threshold(filtration)
    if n >= 8192 && Threads.nthreads() >= 4
        return _collect_backward_key_quarters(matrix, cutoff, n)
    end
    if n >= 4096 && Threads.nthreads() > 1
        # The upper triangle grows with the column index. Split it by area
        # so each worker scans about half of the matrix entries.
        middle = Int(isqrt((Int64(n) * n) ÷ 2))
        task = Threads.@spawn _collect_backward_edge_keys(matrix, cutoff, (middle + 1):n, true)
        try
            left = _collect_backward_edge_keys(matrix, cutoff, 2:middle, true)
            return _merge_backward_edge_keys(left, fetch(task)::Vector{UInt64})
        finally
            # Join the reader before returning, including when collection fails.
            istaskdone(task) || wait(task)
        end
    end
    return _collect_backward_edge_keys(matrix, cutoff, 2:n)
end

@inline function _pack_backward_graded_edge(weight, u, v)
    grade = _backward_float_order(ifelse(weight > -Inf32, weight, -Inf32))
    return (UInt64(grade) << 32) | ~_pack_backward_endpoints(u, v)
end

function _collect_backward_edge_keys(matrix, cutoff, columns, reserve=false)
    if reserve
        edge_count = 0
        @inbounds for v in columns
            @simd for u in 1:(v - 1)
                weight = matrix[u, v]
                edge_count += !iszero(weight) & !(weight > cutoff)
            end
        end
        return _collect_reserved_backward_edge_keys(matrix, cutoff, columns, edge_count)
    end
    keys = UInt64[]
    @inbounds for v in columns, u in 1:(v - 1)
        weight = matrix[u, v]
        (iszero(weight) || weight > cutoff) && continue
        push!(keys, _pack_backward_graded_edge(weight, u, v))
    end
    return sort!(keys)
end

@inline function _backward_edge_lanes(ptr::Ptr{Float32}, cutoff::Float32)
    # Keep the unordered cases to match !(weight > cutoff), and exclude both zeros.
    mask = Base.llvmcall("""
        %src = inttoptr i64 %0 to <8 x float>*
        %weights = load <8 x float>, <8 x float>* %src, align 4
        %scalar = insertelement <8 x float> zeroinitializer, float %1, i32 0
        %cutoff = shufflevector <8 x float> %scalar, <8 x float> zeroinitializer, <8 x i32> zeroinitializer
        %nonzero = fcmp une <8 x float> %weights, zeroinitializer
        %within = fcmp ule <8 x float> %weights, %cutoff
        %keep = and <8 x i1> %nonzero, %within
        %mask = bitcast <8 x i1> %keep to i8
        ret i8 %mask
        """, UInt8, Tuple{UInt64,Float32}, UInt64(UInt(ptr)), cutoff)
    return ENDIAN_BOM == 0x04030201 ? mask : bitreverse(mask)
end

function _collect_reserved_backward_edge_keys(matrix, cutoff, columns, edge_count)
    keys = Vector{UInt64}(undef, edge_count)
    isempty(keys) && return keys
    pos = 1
    n = size(matrix, 1)
    # Descending endpoints give ascending low bits, which settles every grade tie.
    GC.@preserve matrix @inbounds for v in Iterators.reverse(columns)
        u = v - 1
        column_offset = (v - 1) * n
        while u >= 8
            first_row = u - 7
            lanes = _backward_edge_lanes(pointer(matrix, column_offset + first_row), cutoff)
            while !iszero(lanes)
                lane = 7 - leading_zeros(lanes)
                row = first_row + lane
                keys[pos] = _pack_backward_graded_edge(matrix[row, v], row, v)
                pos += 1
                lanes ⊻= UInt8(1) << lane
            end
            u -= 8
        end
        for row in u:-1:1
            weight = matrix[row, v]
            (iszero(weight) || weight > cutoff) && continue
            keys[pos] = _pack_backward_graded_edge(weight, row, v)
            pos += 1
        end
    end
    return length(keys) >= (1 << 16) ? _sort_backward_grades!(keys) : sort!(keys)
end

@inline _backward_grade_bucket(key, shift) = Int((key >>> shift) % UInt8) + 1

function _sort_backward_grades!(keys)
    # The low 32 bits are already ordered. Stably distribute the four grade bytes.
    offsets = zeros(Int, 256, 4)
    @inbounds for key in keys
        for byte in 1:4
            offsets[_backward_grade_bucket(key, 24 + 8 * byte), byte] += 1
        end
    end
    src = dest = keys
    @inbounds for byte in 1:4
        offset = 1
        used = 0
        for bucket in 1:256
            count = offsets[bucket, byte]
            offsets[bucket, byte] = offset
            offset += count
            used += !iszero(count)
        end
        used <= 1 && continue
        src === dest && (dest = similar(src))
        shift = 24 + 8 * byte
        for key in src
            bucket = _backward_grade_bucket(key, shift)
            dest[offsets[bucket, byte]] = key
            offsets[bucket, byte] += 1
        end
        src, dest = dest, src
    end
    return src
end

function _collect_backward_key_quarters(matrix, cutoff, n)
    a, b, c = _rips_triangle_quarters(length(matrix))
    runs = @sync begin
        second = Threads.@spawn _collect_backward_edge_keys(matrix, cutoff, (a + 1):b, true)
        third = Threads.@spawn _collect_backward_edge_keys(matrix, cutoff, (b + 1):c, true)
        fourth = Threads.@spawn _collect_backward_edge_keys(matrix, cutoff, (c + 1):n, true)
        first = _collect_backward_edge_keys(matrix, cutoff, 2:a, true)
        (first, fetch(second)::Vector{UInt64}, fetch(third)::Vector{UInt64},
         fetch(fourth)::Vector{UInt64})
    end
    return _merge_backward_key_quarters(runs)
end

function _backward_key_partition(runs, upper, rank)
    lower = zero(UInt64)
    while lower < upper
        pivot = lower + ((upper - lower) >>> 1)
        counts = map(keys -> searchsortedlast(keys, pivot), runs)
        if sum(counts) < rank
            lower = pivot + 1
        else
            upper = pivot
        end
    end
    return map(keys -> searchsortedlast(keys, lower), runs)
end

function _merge_backward_key_quarters(runs)
    ends = map(length, runs)
    total = sum(ends)
    iszero(total) && return UInt64[]
    upper = maximum(keys -> isempty(keys) ? zero(UInt64) : last(keys), runs)
    # Choose three ranks across all four runs. The resulting workers write
    # disjoint slices of the final array and need no intermediate runs.
    a, b, c = ntuple(i -> _backward_key_partition(runs, upper, (i * total) ÷ 4), Val(3))
    keys = Vector{UInt64}(undef, total)
    @sync begin
        Threads.@spawn _merge_backward_key_range!(keys, runs, a, b)
        Threads.@spawn _merge_backward_key_range!(keys, runs, b, c)
        Threads.@spawn _merge_backward_key_range!(keys, runs, c, ends)
        _merge_backward_key_range!(keys, runs, (0, 0, 0, 0), a)
    end
    return keys
end

function _merge_backward_key_range!(keys, runs, lo, hi)
    a, b, c, d = runs
    i, j, k, l = lo .+ 1
    p, q, r, s = hi
    # The highest possible grade word is that of +Inf32, so no packed
    # backward edge key can have every bit set.
    exhausted = typemax(UInt64)
    @inbounds begin
        x = i <= p ? a[i] : exhausted
        y = j <= q ? b[j] : exhausted
        z = k <= r ? c[k] : exhausted
        w = l <= s ? d[l] : exhausted
        for dest in (sum(lo) + 1):sum(hi)
            first_pair = x <= y
            second_pair = z <= w
            left = ifelse(first_pair, x, y)
            right = ifelse(second_pair, z, w)
            if left <= right
                keys[dest] = left
                if first_pair
                    i += 1
                    x = i <= p ? a[i] : exhausted
                else
                    j += 1
                    y = j <= q ? b[j] : exhausted
                end
            else
                keys[dest] = right
                if second_pair
                    k += 1
                    z = k <= r ? c[k] : exhausted
                else
                    l += 1
                    w = l <= s ? d[l] : exhausted
                end
            end
        end
    end
    return nothing
end

function _merge_backward_edge_keys(left, right)
    isempty(left) && return right
    isempty(right) && return left
    keys = Vector{UInt64}(undef, length(left) + length(right))
    if length(keys) >= (1 << 20) && Threads.nthreads() > 1
        if length(left) < length(right)
            left, right = right, left
        end
        # Partition both sorted runs at the same key. Each worker writes
        # a disjoint range of the final vector.
        middle_left = cld(length(left), 2)
        middle_right = searchsortedlast(right, left[middle_left])
        task = Threads.@spawn _merge_backward_edge_keys!(
            keys, middle_left + middle_right + 1, left, (middle_left + 1):length(left),
            right, (middle_right + 1):length(right)
        )
        try
            _merge_backward_edge_keys!(keys, 1, left, 1:middle_left, right, 1:middle_right)
        finally
            wait(task)
        end
    else
        _merge_backward_edge_keys!(keys, 1, left, eachindex(left), right, eachindex(right))
    end
    return keys
end

function _merge_backward_edge_keys!(keys, dest, left, left_indices, right, right_indices)
    i, i_end = first(left_indices), last(left_indices)
    j, j_end = first(right_indices), last(right_indices)
    @inbounds while i <= i_end && j <= j_end
        a, b = left[i], right[j]
        take_left = a < b
        keys[dest] = ifelse(take_left, a, b)
        i += take_left
        j += !take_left
        dest += 1
    end
    remaining = i_end - i + 1
    copyto!(keys, dest, left, i, remaining)
    copyto!(keys, dest + remaining, right, j, j_end - j + 1)
    return nothing
end

function _core_graph(filtration::Rips; verbose=false, backend=:auto, passes=1)
    backend in (:auto, :sparse, :packed, :backward) ||
        throw(ArgumentError("collapse backend must be :auto, :sparse, :packed, or :backward"))
    if backend === :backward
        keys = _backward_dense_edge_keys(filtration)
        if !isnothing(keys)
            endpoints = _PackedBackwardEndpoints(keys)
            return _backward_core_graph(filtration, keys, endpoints, verbose, passes)
        end
    end
    simplices = _collapse_edges(filtration)
    _sort_collapse_edges!(simplices)
    endpoints = [minmax(Int.(vertices(e))...) for e in simplices]
    if backend === :backward
        return _backward_core_graph(filtration, simplices, endpoints, verbose, passes)
    elseif backend === :packed ||
            (backend === :auto && _prefer_packed_collapse(nv(filtration), length(simplices)))
        return _packed_core_graph(births(filtration), simplices, endpoints, verbose)
    elseif backend === :auto && nv(filtration) > 8192 &&
            length(endpoints) >= max(10000, nv(filtration))
        vertex_births = births(filtration)
        if !verbose
            collapsed = _component_packed_core_graph(vertex_births, simplices, endpoints)
            isnothing(collapsed) || return collapsed
        end
        if _prefer_wide_packed_collapse(nv(filtration), length(endpoints))
            return _packed_core_graph(vertex_births, simplices, endpoints, verbose)
        end
    end
    return _sparse_core_graph(filtration, simplices, endpoints, verbose)
end

function _sparse_core_graph(filtration::Rips{<:Any,T}, simplices, endpoints, verbose) where {T}
    positions = Dict(pair => i for (i, pair) in enumerate(endpoints))

    buffer = Int[]
    removed = _EdgeMarks(positions)
    adjacent = _EdgeMarks(positions)
    retained = falses(length(simplices))
    weights = Vector{T}(undef, length(simplices))
    graph = Graph(nv(filtration))
    # Add self loops so i ∈ neighbors(graph, i)
    for i in 1:nv(filtration)
        add_edge!(graph, i, i)
    end

    if verbose
        progbar = Progress(length(simplices); desc="Collapsing edges...")
    end
    for (i, (u, v)) in enumerate(endpoints)
        curr_edge = Edge(u, v)
        curr_time = birth(simplices[i])
        add_edge!(graph, curr_edge)
        if _not_dominated(buffer, graph, curr_edge)
            retained[i] = true
            weights[i] = curr_time

            _reset!(adjacent)
            _reset!(removed)
            _get_adjacent_edges!(adjacent, graph, curr_edge)
            # Some edges that were not dominated before may be dominated now.
            for j in (i - 1):-1:1
                retained[j] && continue
                edge = Edge(endpoints[j]...)
                if adjacent.marks[j] == adjacent.generation &&
                        _not_dominated(buffer, graph, edge, removed)
                    retained[j] = true
                    weights[j] = curr_time
                    _get_adjacent_edges!(adjacent, graph, edge, removed)
                else
                    removed.marks[j] = removed.generation
                end
            end
        end
        verbose && next!(progbar)
    end
    return _collapsed_adjacency(births(filtration), endpoints, retained, weights)
end

function _collapsed_adjacency(vertex_births::AbstractVector{T}, endpoints, retained, weights) where {T}
    rows, cols, values = Int[], Int[], T[]
    for i in eachindex(retained)
        retained[i] || continue
        u, v = endpoints[i]
        push!(rows, u, v)
        push!(cols, v, u)
        push!(values, weights[i], weights[i])
    end
    for (v, value) in enumerate(vertex_births)
        iszero(value) && continue
        push!(rows, v)
        push!(cols, v)
        push!(values, value)
    end
    return sparse(rows, cols, values, length(vertex_births), length(vertex_births))
end

# Packed neighborhoods amortize column copies on graphs with enough edges.
# At 8192 vertices the two packed matrices together cost 16 MiB.
_prefer_packed_collapse(n, m) = 32 <= n <= 8192 && m >= 4n

# Bound both packed matrices to 64 MiB and require enough incident edges
# to amortize scanning longer neighborhoods.
_prefer_wide_packed_collapse(n, m) = 8192 < n <= 16384 && m >= 16n

struct _CollapseSweep
    adjacency::Matrix{UInt64}
    scratch::Matrix{UInt64}
    common::Vector{UInt64}
    incidences::Vector{Vector{Tuple{Int,Int}}}
    cursor::Vector{Int}
    refreshed::Vector{Int}
    activated::Vector{Int}
    pending::Vector{UInt64}
    pending_words::BinaryMaxHeap{Int}
    retained::BitVector
end

_collapse_word(i) = ((i - 1) >>> 6) + 1
_collapse_bit(i) = UInt64(1) << ((i - 1) & 63)

function _CollapseSweep(n, m)
    adjacency = zeros(UInt64, cld(n, 64), n)
    for i in 1:n
        adjacency[_collapse_word(i), i] = _collapse_bit(i)
    end
    return _CollapseSweep(adjacency, similar(adjacency), zeros(UInt64, size(adjacency, 1)),
        [Tuple{Int,Int}[] for _ in 1:n], zeros(Int, n), zeros(Int, n), zeros(Int, n),
        zeros(UInt64, cld(m, 64)), BinaryMaxHeap{Int}(), falses(m))
end

struct _ForwardWordSummary
    occupied::Matrix{UInt64}
    scratch::Matrix{UInt64}
    shared::Vector{Int}
end

function _ForwardWordSummary(n)
    occupied = zeros(UInt64, cld(cld(n, 64), 64), n)
    for v in 1:n
        q = _collapse_word(v)
        occupied[_collapse_word(q), v] = _collapse_bit(q)
    end
    return _ForwardWordSummary(occupied, similar(occupied), Int[])
end

@inline _add_forward_word!(::Nothing, word, v) = nothing
@inline function _add_forward_word!(summary::_ForwardWordSummary, word, v)
    @inbounds summary.occupied[_collapse_word(word), v] |= _collapse_bit(word)
    return nothing
end

# In a backward sweep, edges above the current position are absent unless they
# survived. Catch up each queried column lazily using its sorted edge incidences.
@inline function _refresh_collapse_column!(state, v, position, sweep, summary=nothing)
    incoming = state.incidences[v]
    @inbounds if state.refreshed[v] != sweep
        state.refreshed[v] = sweep
        state.cursor[v] = length(incoming)
        for q in axes(state.adjacency, 1)
            state.scratch[q, v] = state.adjacency[q, v]
        end
        if summary !== nothing
            for q in axes(summary.occupied, 1)
                summary.scratch[q, v] = summary.occupied[q, v]
            end
        end
    end
    @inbounds while state.cursor[v] > 0
        j, u = incoming[state.cursor[v]]
        j <= position && break
        if !state.retained[j]
            q = _collapse_word(u)
            state.scratch[q, v] &= ~_collapse_bit(u)
            if summary !== nothing && iszero(state.scratch[q, v])
                summary.scratch[_collapse_word(q), v] &= ~_collapse_bit(q)
            end
        end
        state.cursor[v] -= 1
    end
    return nothing
end

function _packed_dominated!(state, u, v, position, sweep, ::Nothing)
    forward = position == sweep
    adj = forward ? state.adjacency : state.scratch
    if !forward
        _refresh_collapse_column!(state, u, position, sweep)
        _refresh_collapse_column!(state, v, position, sweep)
    end
    common = state.common
    @inbounds for q in eachindex(common)
        common[q] = adj[q, u] & adj[q, v]
    end
    @inbounds for q in eachindex(common)
        candidates = common[q]
        q == _collapse_word(u) && (candidates &= ~_collapse_bit(u))
        q == _collapse_word(v) && (candidates &= ~_collapse_bit(v))
        while !iszero(candidates)
            w = 64 * (q - 1) + trailing_zeros(candidates) + 1
            forward || _refresh_collapse_column!(state, w, position, sweep)
            covered = true
            for r in eachindex(common)
                if !iszero(common[r] & ~adj[r, w])
                    covered = false
                    break
                end
            end
            covered && return true
            candidates &= candidates - UInt64(1)
        end
    end
    return false
end

function _packed_dominated!(state, u, v, position, sweep, summary::_ForwardWordSummary)
    forward = position == sweep
    adj = forward ? state.adjacency : state.scratch
    occupied = forward ? summary.occupied : summary.scratch
    if !forward
        _refresh_collapse_column!(state, u, position, sweep, summary)
        _refresh_collapse_column!(state, v, position, sweep, summary)
    end
    shared = summary.shared
    empty!(shared)
    common = state.common
    @inbounds for group in axes(occupied, 1)
        pending = occupied[group, u] & occupied[group, v]
        while !iszero(pending)
            q = 64 * (group - 1) + trailing_zeros(pending) + 1
            pending &= pending - UInt64(1)
            bits = adj[q, u] & adj[q, v]
            if !iszero(bits)
                common[q] = bits
                push!(shared, q)
            end
        end
    end
    @inbounds for q in shared
        candidates = common[q]
        q == _collapse_word(u) && (candidates &= ~_collapse_bit(u))
        q == _collapse_word(v) && (candidates &= ~_collapse_bit(v))
        while !iszero(candidates)
            w = 64 * (q - 1) + trailing_zeros(candidates) + 1
            forward || _refresh_collapse_column!(state, w, position, sweep, summary)
            covered = true
            for r in shared
                if !iszero(common[r] & ~adj[r, w])
                    covered = false
                    break
                end
            end
            covered && return true
            candidates &= candidates - UInt64(1)
        end
    end
    return false
end

@inline function _queue_incident_edges!(state, v, position, sweep)
    @inbounds if state.activated[v] != sweep
        state.activated[v] = sweep
        for (j, _) in state.incidences[v]
            j >= position && break
            state.retained[j] && continue
            word = _collapse_word(j)
            iszero(state.pending[word]) && push!(state.pending_words, word)
            state.pending[word] |= _collapse_bit(j)
        end
    end
    return nothing
end

@inline function _pop_pending_edge!(state)
    word = first(state.pending_words)
    @inbounds bits = state.pending[word]
    j = 64 * word - leading_zeros(bits)
    @inbounds state.pending[word] &= ~_collapse_bit(j)
    iszero(state.pending[word]) && pop!(state.pending_words)
    return j
end

function _packed_core_graph(vertex_births::AbstractVector{T}, simplices, endpoints, verbose) where {T}
    n = length(vertex_births)
    summary = 8192 < n <= 16384 && length(simplices) < 128n ? _ForwardWordSummary(n) : nothing
    return _packed_core_graph(vertex_births, simplices, endpoints, verbose, summary)
end

function _packed_core_graph(vertex_births::AbstractVector{T}, simplices, endpoints, verbose, summary) where {T}
    state = _CollapseSweep(length(vertex_births), length(simplices))
    weights = Vector{T}(undef, length(simplices))
    verbose && (progbar = Progress(length(simplices); desc="Collapsing edges..."))
    @inbounds for (i, (u, v)) in enumerate(endpoints)
        state.adjacency[_collapse_word(u), v] |= _collapse_bit(u)
        state.adjacency[_collapse_word(v), u] |= _collapse_bit(v)
        _add_forward_word!(summary, _collapse_word(u), v)
        _add_forward_word!(summary, _collapse_word(v), u)
        push!(state.incidences[u], (i, v))
        push!(state.incidences[v], (i, u))
        if !_packed_dominated!(state, u, v, i, i, summary)
            state.retained[i] = true
            weights[i] = birth(simplices[i])
            _queue_incident_edges!(state, u, i, i)
            _queue_incident_edges!(state, v, i, i)
            while !isempty(state.pending_words)
                j = _pop_pending_edge!(state)
                a, b = endpoints[j]
                _packed_dominated!(state, a, b, j, i, summary) && continue
                state.retained[j] = true
                weights[j] = weights[i]
                _queue_incident_edges!(state, a, j, i)
                _queue_incident_edges!(state, b, j, i)
            end
        end
        verbose && next!(progbar)
    end
    return _collapsed_adjacency(vertex_births, endpoints, state.retained, weights)
end

# A witness must cover the whole current closed neighborhood. The bitset
# rejects missing links before consulting the ranks of the remaining links.
function _dense_backward_dominator(adjacency, ranks, common, active, u, v, rank)
    @inbounds for w in active
        (w == u || w == v) && continue
        missing = zero(UInt64)
        @simd for k in eachindex(common)
            missing |= common[k] & ~adjacency[k, w]
        end
        iszero(missing) && all(z -> @inbounds(ranks[z, w] <= rank), active) && return w
    end
    return zero(eltype(active))
end

function _backward_dominator(adjacency, ranks, common, active, u, v, rank)
    # Dense rank tables are capped at 4096 vertices. On multiword
    # neighborhoods in this range it pays to reduce missing bits in SIMD.
    if ranks isa Matrix{Int32} && length(common) >= 16
        return _dense_backward_dominator(adjacency, ranks, common, active, u, v, rank)
    end
    @inbounds for w in active
        (w == u || w == v) && continue
        covered = true
        for k in eachindex(common)
            if !iszero(common[k] & ~adjacency[k, w])
                covered = false
                break
            end
        end
        covered && all(z -> @inbounds(ranks[z, w] <= rank), active) && return w
    end
    return zero(eltype(active))
end

# The frontier intersection contains the neighbors that have arrived by the
# starting grade. Cache the arrival ranks of the rest while testing its witness.
function _frontier_failure!(arrival_cache, adjacency, ranks, common, future_words, u, v, apex)
    failure = typemax(Int32)
    # Intersect whole words before looking up ranks. Many witnesses have
    # no later common neighbors, so the vectorized scan can finish here.
    joined = zero(UInt64)
    @inbounds @simd for k in eachindex(common)
        bits = adjacency[k, u] & adjacency[k, v] & ~common[k]
        future_words[k] = bits
        joined |= bits
    end
    iszero(joined) && return failure, isnothing(arrival_cache) ? nothing : 0

    n_future = 0
    @inbounds for k in eachindex(common)
        bits = future_words[k]
        first_vertex = Int32(64 * (k - 1) + 1)
        while !iszero(bits)
            z = first_vertex + unsafe_trunc(Int32, trailing_zeros(bits))
            arrival = max(ranks[z, u], ranks[z, v])
            if !isnothing(arrival_cache)
                n_future += 1
                arrival_cache[n_future] = (arrival, z)
            end
            if ranks[z, apex] > arrival
                failure = min(failure, arrival)
            end
            bits &= bits - UInt64(1)
        end
    end
    return failure, isnothing(arrival_cache) ? nothing : n_future
end

function _initial_shift!(adjacency, ranks, common, active, future, u, v, rank, ::Nothing)
    remaining = 0
    @inbounds for k in eachindex(common)
        present = zero(UInt64)
        bits = adjacency[k, u] & adjacency[k, v]
        first_vertex = Int32(64 * (k - 1) + 1)
        while !iszero(bits)
            z = first_vertex + unsafe_trunc(Int32, trailing_zeros(bits))
            arrival = max(ranks[z, u], ranks[z, v])
            if arrival <= rank
                push!(active, z)
                present |= bits & -bits
            else
                remaining += 1
                future[remaining] = (arrival, z)
            end
            bits &= bits - UInt64(1)
        end
        common[k] = present
    end
    return remaining
end

function _initial_shift!(adjacency, ranks, common, active, future, u, v, rank, n_future::Int)
    remaining = 0
    # Admit every neighbor at the new grade, including tied arrivals.
    @inbounds for i in 1:n_future
        arrival, z = future[i]
        if arrival <= rank
            common[_collapse_word(z)] |= _collapse_bit(z)
        else
            remaining += 1
            future[remaining] = (arrival, z)
        end
    end
    @inbounds for k in eachindex(common)
        bits = common[k]
        first_vertex = Int32(64 * (k - 1) + 1)
        while !iszero(bits)
            push!(active, first_vertex + unsafe_trunc(Int32, trailing_zeros(bits)))
            bits &= bits - UInt64(1)
        end
    end
    return remaining
end

function _shift_edge!(adjacency, ranks, common, active, future, n_future, u, v, rank)
    empty!(active)
    remaining = _initial_shift!(adjacency, ranks, common, active, future, u, v, rank, n_future)
    while true
        apex = _backward_dominator(adjacency, ranks, common, active, u, v, rank)
        iszero(apex) && return rank
        # Jump to the first grade at which a new neighbor invalidates the witness.
        failure = typemax(Int32)
        @inbounds for i in 1:remaining
            arrival, z = future[i]
            if ranks[z, apex] > arrival
                failure = min(failure, arrival)
            end
        end
        failure == typemax(Int32) && return zero(rank)
        rank = failure
        keep = 0
        @inbounds for i in 1:remaining
            arrival, z = future[i]
            if arrival <= rank
                push!(active, z)
                common[_collapse_word(z)] |= _collapse_bit(z)
            else
                keep += 1
                future[keep] = (arrival, z)
            end
        end
        remaining = keep
    end
end

# At an edge's starting grade, the sweep already has its exact neighborhood
# graph. Test for a witness with packed subset checks before reading any ranks.
function _frontier_dominator!(frontier, common, u, v)
    @inbounds for k in eachindex(common)
        common[k] = frontier[k, u] & frontier[k, v]
    end
    @inbounds for k in eachindex(common)
        candidates = common[k]
        k == _collapse_word(u) && (candidates &= ~_collapse_bit(u))
        k == _collapse_word(v) && (candidates &= ~_collapse_bit(v))
        while !iszero(candidates)
            w = 64 * (k - 1) + trailing_zeros(candidates) + 1
            missing = zero(UInt64)
            @simd for j in eachindex(common)
                missing |= common[j] & ~frontier[j, w]
            end
            iszero(missing) && return w
            candidates &= candidates - UInt64(1)
        end
    end
    return 0
end

# Components whose neighborhood columns fit in 64 words can represent
# their nonempty words as one additional bitset per vertex.
function _summarize_frontier!(occupied, frontier)
    @inbounds for vertex in eachindex(occupied)
        words = zero(UInt64)
        @simd for k in axes(frontier, 1)
            words |= UInt64(!iszero(frontier[k, vertex])) << (k - 1)
        end
        occupied[vertex] = words
    end
    return nothing
end

function _sparse_frontier_dominator!(frontier, occupied, common, u, v)
    fill!(common, 0)
    @inbounds words = occupied[u] & occupied[v]
    shared = zero(UInt64)
    @inbounds while !iszero(words)
        k = trailing_zeros(words) + 1
        bits = frontier[k, u] & frontier[k, v]
        common[k] = bits
        !iszero(bits) && (shared |= words & -words)
        words &= words - UInt64(1)
    end
    pending = shared
    @inbounds while !iszero(pending)
        k = trailing_zeros(pending) + 1
        candidates = common[k]
        k == _collapse_word(u) && (candidates &= ~_collapse_bit(u))
        k == _collapse_word(v) && (candidates &= ~_collapse_bit(v))
        while !iszero(candidates)
            w = 64 * (k - 1) + trailing_zeros(candidates) + 1
            _covers_sparse_frontier(frontier, common, shared, w) && return w
            candidates &= candidates - UInt64(1)
        end
        pending &= pending - UInt64(1)
    end
    return 0
end

@inline function _covers_sparse_frontier(frontier, common, shared, vertex)
    @inbounds while !iszero(shared)
        k = trailing_zeros(shared) + 1
        iszero(common[k] & ~frontier[k, vertex]) || return false
        shared &= shared - UInt64(1)
    end
    return true
end

@inline function _erase_collapse_edge!(graph, u, v, occupied=nothing)
    i, j = _collapse_word(u), _collapse_word(v)
    @inbounds begin
        left = graph[i, v] &= ~_collapse_bit(u)
        right = graph[j, u] &= ~_collapse_bit(v)
        if !isnothing(occupied)
            iszero(left) && (occupied[v] &= ~_collapse_bit(i))
            iszero(right) && (occupied[u] &= ~_collapse_bit(j))
        end
    end
    return nothing
end

@inline _backward_edge_vertices(edge::Tuple) = edge

@inline function _backward_edge_vertices(pair::UInt32)
    return Int(pair % UInt16), Int(pair >>> 16)
end

@inline _backward_edge_vertices(key::UInt64) = _backward_edge_vertices(~(key % UInt32))

@inline _pack_backward_endpoints(u, v) = (UInt32(v) << 16) | UInt32(u)

@inline function _backward_edge_key(edge::Tuple, rank)
    # Lexicographic order on (v, u) is the simplex order for edges, even
    # after the vertices of a component are renumbered in increasing order.
    return _backward_edge_key(_pack_backward_endpoints(edge...), rank)
end

@inline function _backward_edge_key(pair::UInt32, rank)
    return (UInt64(rank) << 32) | UInt64(~pair)
end

@inline function _backward_edge_key(key::UInt64, rank)
    return (UInt64(rank) << 32) | UInt64(key % UInt32)
end

function _surviving_backward_keys(endpoints, ranks)
    keys = UInt64[]
    @inbounds for edge in endpoints
        rank = ranks[_backward_edge_vertices(edge)...]
        rank == typemax(Int32) && continue
        push!(keys, _backward_edge_key(edge, rank))
    end
    return keys
end

# Large dense tables store a symmetric tile once. Within a tile, consecutive
# vertex IDs in either orientation reuse cache lines on the neighboring reads.
const _BACKWARD_RANK_TILE_LOG2 = 5

struct _TiledBackwardRanks
    values::Vector{Int32}
end

function _TiledBackwardRanks(n::Int)
    tiles = cld(n, 1 << _BACKWARD_RANK_TILE_LOG2)
    tile_count = (tiles * (tiles + 1)) ÷ 2
    return _TiledBackwardRanks(fill(typemax(Int32), tile_count << (2 * _BACKWARD_RANK_TILE_LOG2)))
end

@inline function _tiled_backward_rank_position(u, v)
    shift = _BACKWARD_RANK_TILE_LOG2
    row, column = minmax(Int(u) - 1, Int(v) - 1)
    tile_row, tile_column = row >>> shift, column >>> shift
    tile = ((tile_column * (tile_column + 1)) >>> 1) + tile_row
    mask = (1 << shift) - 1
    return (tile << (2 * shift)) + ((column & mask) << shift) + (row & mask) + 1
end

@inline function Base.getindex(ranks::_TiledBackwardRanks, u, v)
    return @inbounds ranks.values[_tiled_backward_rank_position(u, v)]
end

@inline function Base.setindex!(ranks::_TiledBackwardRanks, rank, u, v)
    return @inbounds ranks.values[_tiled_backward_rank_position(u, v)] = rank
end

@inline function _set_backward_edge_rank!(ranks, u, v, rank)
    @inbounds ranks[u, v] = ranks[v, u] = rank
    return nothing
end

@inline function _set_backward_edge_rank!(ranks::_TiledBackwardRanks, u, v, rank)
    @inbounds ranks[u, v] = rank
    return nothing
end

# A pending edge has kept its starting rank, which later sweeps already pack.
@inline _backward_order_rank(ranks, key::UInt64) = (key >>> 32) % Int32
@inline _backward_order_rank(ranks, edge) = @inbounds ranks[_backward_edge_vertices(edge)...]

# Process equal starting grades together. An edge that shifts or disappears
# leaves the frontier immediately, while an unchanged edge stays through its
# grade. The full adjacency and ranks still serve jumps to later grades.
function _backward_sweep!(ranks, adjacency, frontier, common, future_words, active, future,
                          order, verbose, arrival_cache, occupied, following=nothing, initial_grades=nothing)
    copyto!(frontier, adjacency)
    isnothing(occupied) || _summarize_frontier!(occupied, frontier)
    changed = false
    i = lastindex(order)
    verbose && (progbar = Progress(length(order); desc="Collapsing edges backward..."))
    @inbounds while i >= firstindex(order)
        top = i
        # On the first sweep the immutable grade run already gives the rank
        # of the last tied edge. Later sweeps carry their updated ranks.
        initial = isnothing(initial_grades) ? _backward_order_rank(ranks, order[i]) : i % Int32
        grade = isnothing(initial_grades) ? initial : _backward_edge_grade(initial_grades[i])
        while true
            edge = order[i]
            u, v = _backward_edge_vertices(edge)
            rank = initial
            apex = isnothing(occupied) ? _frontier_dominator!(frontier, common, u, v) :
                   _sparse_frontier_dominator!(frontier, occupied, common, u, v)
            if !iszero(apex)
                failure, n_future =
                    _frontier_failure!(arrival_cache, adjacency, ranks, common, future_words,
                                       u, v, apex)
                rank = failure == typemax(Int32) ? Int32(0) :
                    _shift_edge!(adjacency, ranks, common, active, future, n_future, u, v, failure)
            end
            if iszero(rank)
                _set_backward_edge_rank!(ranks, u, v, typemax(Int32))
                _erase_collapse_edge!(adjacency, u, v)
            else
                if rank != initial
                    _set_backward_edge_rank!(ranks, u, v, rank)
                end
                isnothing(following) || push!(following, _backward_edge_key(edge, rank))
            end
            changed |= rank != initial
            verbose && next!(progbar)
            i -= 1
            if i < firstindex(order) || (isnothing(initial_grades) ?
                    _backward_order_rank(ranks, order[i]) : _backward_edge_grade(initial_grades[i])) != grade
                for j in (i + 1):top
                    a, b = _backward_edge_vertices(order[j])
                    _erase_collapse_edge!(frontier, a, b, occupied)
                end
                break
            end
            rank == initial || _erase_collapse_edge!(frontier, u, v, occupied)
        end
    end
    return changed
end

function _backward_sparse_result(adjacency, ranks, simplices, vertex_births::AbstractVector{T}) where {T}
    n = length(vertex_births)
    stored = sum(count_ones, adjacency) - count(iszero, vertex_births)
    colptr = Vector{Int}(undef, n + 1)
    rows = Vector{Int}(undef, stored)
    weights = Vector{T}(undef, stored)
    ptr = 1
    # Set bits enumerate each column in increasing row order. The
    # artificial self-loop carries the original vertex birth.
    @inbounds for v in 1:n
        colptr[v] = ptr
        vertex_birth = vertex_births[v]
        for k in axes(adjacency, 1)
            bits = adjacency[k, v]
            while !iszero(bits)
                u = 64 * (k - 1) + trailing_zeros(bits) + 1
                rank = ranks[u, v]
                if !iszero(rank) || !iszero(vertex_birth)
                    rows[ptr] = u
                    weights[ptr] = iszero(rank) ? vertex_birth : _backward_edge_grade(simplices[rank])
                    ptr += 1
                end
                bits &= bits - UInt64(1)
            end
        end
    end
    colptr[n + 1] = ptr
    return SparseMatrixCSC(n, n, colptr, rows, weights)
end

# The original neighborhood determines each rank's position. The sweep can
# change or remove edges without relocating the ranks of the remaining edges.
struct _BackwardCompactRanks
    neighbors::Matrix{UInt64}
    starts::Matrix{Int32}
    ranks::Vector{Int32}
end

@inline function _backward_rank_position(storage::_BackwardCompactRanks, u, v)
    word_index = _collapse_word(u)
    bit = _collapse_bit(u)
    @inbounds word = storage.neighbors[word_index, v]
    iszero(word & bit) && return 0
    return @inbounds storage.starts[word_index, v] + count_ones(word & (bit - UInt64(1)))
end

@inline function Base.getindex(storage::_BackwardCompactRanks, u, v)
    position = _backward_rank_position(storage, u, v)
    iszero(position) && return typemax(Int32)
    return @inbounds storage.ranks[position]
end

@inline function Base.setindex!(storage::_BackwardCompactRanks, rank, u, v)
    position = _backward_rank_position(storage, u, v)
    @boundscheck checkbounds(storage.ranks, position)
    return @inbounds storage.ranks[position] = rank
end

function _backward_compact_ranks(adjacency, endpoints)
    @inbounds for edge in endpoints
        u, v = _backward_edge_vertices(edge)
        adjacency[_collapse_word(u), v] |= _collapse_bit(u)
        adjacency[_collapse_word(v), u] |= _collapse_bit(v)
    end
    starts = Matrix{Int32}(undef, size(adjacency))
    next = 1
    @inbounds for i in eachindex(adjacency, starts)
        starts[i] = next
        next += count_ones(adjacency[i])
    end
    return _BackwardCompactRanks(copy(adjacency), starts, Vector{Int32}(undef, next - 1))
end

function _prefer_compact_backward_ranks(n, edges, parallel=false)
    n >= 1024 && edges < (typemax(Int32) - n) ÷ 2 || return false
    cld(edges, n) <= 16 && return true
    # Concurrent large components benefit from a lower combined footprint.
    # Use a lower density limit when one component runs on its own.
    inverse_density = parallel ? 14 : 32
    n >= 2048 && inverse_density * Int64(edges) <= Int64(n)^2 || return false
    # Count 32-bit entries, including both directions, the diagonal, and
    # each word's UInt64 mask and Int32 offset. Keep dense lookup for
    # more heavily connected components and larger compact tables.
    entries = Int64(n) * (3 * cld(n, 64) + 1) + 2 * edges
    return entries <= (1 << 22)
end

struct _AdaptiveCollapse
    reuse_dense_cofacets::Bool
end

function _restore_backward_keys!(ranks, adjacency, keys)
    @inbounds for key in keys
        u, v = _backward_edge_vertices(key)
        _set_backward_edge_rank!(ranks, u, v, _backward_order_rank(ranks, key))
        adjacency[_collapse_word(u), v] |= _collapse_bit(u)
        adjacency[_collapse_word(v), u] |= _collapse_bit(v)
    end
    return nothing
end

function _adaptive_backward_passes!(policy, ranks, adjacency, frontier, common, future_words,
                                    active, future, endpoints, verbose, arrival_cache, occupied)
    n = size(adjacency, 2)
    original_edges = length(endpoints)
    # Very sparse graphs and large components use one sweep.
    32 <= n <= 8192 && original_edges >= 8n || return nothing
    edges = (sum(count_ones, adjacency) - n) ÷ 2
    removed = original_edges - edges
    edges >= 6n && removed * 24 >= edges || return nothing
    keys = _surviving_backward_keys(endpoints, ranks)
    pending = UInt64[]
    lower = 64 <= n <= 2048 ?
        cld(_packed_rips_adjacency_cutoff(n, policy.reuse_dense_cofacets), 2) : 0
    for _ in 2:12
        edges >= 6n && removed * 24 >= edges || break
        sort!(keys)
        changed = _backward_sweep!(ranks, adjacency, frontier, common, future_words,
                                   active, future, keys, verbose, arrival_cache, occupied, pending)
        changed || break
        retained = length(pending)
        if edges >= lower > retained
            # Retain the previous graph when the new size would switch the
            # reduction away from packed cofacets. The keys retain its grades.
            _restore_backward_keys!(ranks, adjacency, keys)
            break
        end
        removed = edges - retained
        edges = retained
        empty!(keys)
        keys, pending = pending, keys
    end
    return nothing
end

function _backward_component(n, simplices, endpoints, verbose, passes, vertex_births, parallel::Bool=false)
    absent = typemax(Int32)
    max(n, length(simplices)) < absent ||
        throw(OverflowError("backward edge collapse requires Int32 ranks and vertex IDs"))
    compact = _prefer_compact_backward_ranks(n, length(endpoints), parallel)
    sparse_frontier = 2048 <= n <= 4096 && cld(length(endpoints), n) <= 16
    occupied = sparse_frontier ? Vector{UInt64}(undef, n) : nothing
    return _backward_component(n, simplices, endpoints, verbose, passes, vertex_births,
                               Val(compact), occupied)
end

function _backward_component(n, simplices, endpoints, verbose, passes, vertex_births, ::Val{Compact}, occupied=nothing) where {Compact}
    absent = typemax(Int32)
    adjacency = zeros(UInt64, cld(n, 64), n)
    @inbounds for v in 1:n
        adjacency[_collapse_word(v), v] = _collapse_bit(v)
    end
    ranks = if Compact
        _backward_compact_ranks(adjacency, endpoints)
    elseif n > 4096
        _TiledBackwardRanks(n)
    else
        fill(absent, n, n)
    end
    @inbounds for v in 1:n
        ranks[v, v] = 0
    end
    # Tied edges share a rank. That rank indexes a representative edge of
    # the grade so the output keeps the original weight and its precision.
    last_same_grade = length(simplices)
    @inbounds for i in length(simplices):-1:1
        u, v = _backward_edge_vertices(endpoints[i])
        if _backward_edge_grade(simplices[i]) != _backward_edge_grade(simplices[last_same_grade])
            last_same_grade = i
        end
        _set_backward_edge_rank!(ranks, u, v, last_same_grade)
        if !Compact
            adjacency[_collapse_word(u), v] |= _collapse_bit(u)
            adjacency[_collapse_word(v), u] |= _collapse_bit(v)
        end
    end
    frontier = similar(adjacency)
    common = zeros(UInt64, size(adjacency, 1))
    future_words = similar(common)
    active = Int32[]
    future = Vector{Tuple{Int32,Int32}}(undef, n)
    # Caching every arrival pays off on dense components. Sparse components
    # read the ranks again only when their starting witness fails.
    arrival_cache = length(simplices) >= n * cld(n, 32) ? future : nothing
    initial_grades = length(simplices) >= (1 << 20) ? simplices : nothing
    changed = _backward_sweep!(ranks, adjacency, frontier, common, future_words, active, future,
                               endpoints, verbose, arrival_cache, occupied, nothing, initial_grades)
    if changed && passes isa _AdaptiveCollapse
        _adaptive_backward_passes!(passes, ranks, adjacency, frontier, common, future_words,
                                   active, future, endpoints, verbose, arrival_cache, occupied)
    elseif changed && passes isa Integer && passes > 1
        # Every shift uses an existing grade, so later sweeps can keep the same
        # ranks and neighborhoods. Restore the simplex order among new ties.
        if n > typemax(UInt16) || length(endpoints) < 256
            retained_edge(i) = @inbounds ranks[_backward_edge_vertices(endpoints[i])...] != absent
            order = collect(eachindex(endpoints))
            for _ in 2:passes
                filter!(retained_edge, order)
                sort!(order; by=i -> @inbounds begin
                    u, v = _backward_edge_vertices(endpoints[i])
                    (ranks[u, v], -v, -u)
                end)
                _backward_sweep!(ranks, adjacency, frontier, common, future_words, active, future,
                                 view(endpoints, order), verbose, arrival_cache, occupied) || break
            end
        else
            keys = _surviving_backward_keys(endpoints, ranks)
            pending = UInt64[]
            for pass in 2:passes
                sort!(keys)
                following = pass < passes ? pending : nothing
                _backward_sweep!(ranks, adjacency, frontier, common, future_words, active, future,
                                 keys, verbose, arrival_cache, occupied, following) || break
                pass == passes && break
                empty!(keys)
                keys, pending = pending, keys
            end
        end
    end

    return _backward_sparse_result(adjacency, ranks, simplices, vertex_births)
end

function _collapse_components(n, endpoints)
    sets = IntDisjointSets(n)
    for edge in endpoints
        u, v = _backward_edge_vertices(edge)
        union!(sets, u, v)
        if DataStructures.num_groups(sets) == 1
            ids = collect(1:n)
            return [eachindex(endpoints)], [ids], ones(Int, n), ids
        end
    end
    roots = [find_root!(sets, vertex) for vertex in 1:n]
    # Only components with an edge require a sweep. Isolated vertices keep
    # their original births when the component graphs are joined.
    part_of_root = zeros(Int, n)
    counts = Int[]
    for edge in endpoints
        u, _ = _backward_edge_vertices(edge)
        root = roots[u]
        part = part_of_root[root]
        if iszero(part)
            push!(counts, 0)
            part_of_root[root] = part = length(counts)
        end
        counts[part] += 1
    end
    # Allocate each group's sorted edge IDs once, then reuse counts as cursors.
    index_type = length(endpoints) <= typemax(Int32) ? Int32 : Int
    groups = [Vector{index_type}(undef, count) for count in counts]
    fill!(counts, 0)
    @inbounds for (i, edge) in enumerate(endpoints)
        u, _ = _backward_edge_vertices(edge)
        part = part_of_root[roots[u]]
        counts[part] += 1
        groups[part][counts[part]] = i
    end
    vertices = [Int[] for _ in groups]
    parts = zeros(Int, n)
    local_ids = zeros(Int, n)
    for v in 1:n
        part = part_of_root[roots[v]]
        parts[v] = part
        iszero(part) && continue
        ids = vertices[part]
        push!(ids, v)
        local_ids[v] = length(ids)
    end
    return groups, vertices, parts, local_ids
end

function _join_collapsed_components(vertex_births::AbstractVector{T}, vertices, parts, local_ids,
                                   blocks) where {T}
    n = length(vertex_births)
    stored = sum(nnz, blocks; init=0)
    @inbounds for v in 1:n
        stored += iszero(parts[v]) && !iszero(vertex_births[v])
    end
    colptr = Vector{Int}(undef, n + 1)
    rows = Vector{Int}(undef, stored)
    weights = Vector{T}(undef, stored)
    ptr = 1
    @inbounds for v in 1:n
        colptr[v] = ptr
        part = parts[v]
        if iszero(part)
            value = vertex_births[v]
            iszero(value) && continue
            rows[ptr] = v
            weights[ptr] = value
            ptr += 1
        else
            block = blocks[part]
            ids = vertices[part]
            # Local IDs increase with global IDs, so these rows stay sorted.
            for j in nzrange(block, local_ids[v])
                rows[ptr] = ids[rowvals(block)[j]]
                weights[ptr] = nonzeros(block)[j]
                ptr += 1
            end
        end
    end
    colptr[n + 1] = ptr
    return SparseMatrixCSC(n, n, colptr, rows, weights)
end

# A forward sweep only revisits edges incident to the affected vertices.
# Each component can keep its original relative edge order and run separately.
function _component_packed_core_graph(vertex_births::AbstractVector{T}, simplices, endpoints) where {T}
    n = length(vertex_births)
    groups, vertices, parts, local_ids = _collapse_components(n, endpoints)
    sizes = length.(vertices)
    maximum(sizes; init=0) <= 8192 || return nothing
    # Both packed frontiers together have a 32 MiB aggregate word budget.
    sum(s -> s * cld(s, 64), sizes) <= (1 << 21) || return nothing

    function collapse_part(part)
        edge_ids = groups[part]
        ids = vertices[part]
        local_edges = map(view(endpoints, edge_ids)) do (u, v)
            (local_ids[u], local_ids[v])
        end
        return _packed_core_graph(view(vertex_births, ids), view(simplices, edge_ids),
                                  local_edges, false)
    end

    results = Vector{SparseMatrixCSC{T,Int}}(undef, length(groups))
    Threads.@threads for part in eachindex(groups)
        results[part] = collapse_part(part)
    end
    return _join_collapsed_components(vertex_births, vertices, parts, local_ids, results)
end

function _backward_core_graph(filtration::Rips{I,T}, simplices, endpoints, verbose, passes) where {I,T}
    n = nv(filtration)
    groups, vertices, parts, local_ids = _collapse_components(n, endpoints)
    vertex_births = births(filtration)
    if length(groups) == 1 && length(only(vertices)) == n
        return _backward_component(n, simplices, endpoints, verbose, passes, vertex_births)
    end

    threaded = !verbose && Threads.nthreads() > 1 && length(groups) > 1 && length(endpoints) >= 10_000
    parallel = threaded && count(ids -> length(ids) >= 2048, vertices) >= 2
    function collapse_part(part)
        edge_ids = groups[part]
        ids = vertices[part]
        selected = view(endpoints, edge_ids)
        local_edges = if length(ids) <= typemax(UInt16) && length(edge_ids) >= 256
            map(selected) do edge
                u, v = _backward_edge_vertices(edge)
                _pack_backward_endpoints(local_ids[u], local_ids[v])
            end
        else
            map(selected) do edge
                u, v = _backward_edge_vertices(edge)
                (local_ids[u], local_ids[v])
            end
        end
        return _backward_component(length(ids), view(simplices, edge_ids), local_edges, verbose,
                                   passes, view(vertex_births, ids), parallel)
    end
    results = Vector{SparseMatrixCSC{T,Int}}(undef, length(groups))
    if threaded
        Threads.@threads for part in eachindex(groups)
            results[part] = collapse_part(part)
        end
    else
        for part in eachindex(groups)
            results[part] = collapse_part(part)
        end
    end
    return _join_collapsed_components(vertex_births, vertices, parts, local_ids, results)
end

"""
    EdgeCollapsedRips{I, T} <: AbstractRipsFiltration{I, T}

Perform a sequence of edge collapses on a filtration. This may significantly reduce
computation time and does not change the result. The speedup is especially apparent with
datasets that have a boundary, and with high-dimensional persistent homology computation.

The sparse backend uses storage linear in the number of vertices and edges.
The packed backend uses two packed neighborhood matrices and a descending
worklist of eligible edges. It uses quadratic space in the number of vertices
for the matrices. `backend=:auto` selects between them by graph size and edge
count, and `:sparse` and `:packed` select a backend explicitly. Automatic selection
uses packed neighborhoods for 32–8192 vertices with at least four edges per
vertex (mean degree at least eight). Larger graphs can use packed neighborhoods
through 16,384 vertices with at least 16 edges per vertex. Eligible small
components are processed separately before trying the larger packed matrices.

The `:backward` backend shifts and trims edges in descending filtration order.
It stores Int32 ranks densely or only for present edges. It chooses a
format per component based on edge count, the estimated rank footprint,
and whether large components run in parallel. The backend can retain different edges at
tied grades.
Use `passes` to repeat a collapse until the specified limit or until the
adjacency stops changing. The backward backend reuses its ranks and
neighborhoods between passes.

Use `passes=:auto` with `backend=:auto` or `backend=:backward` to select the
number of backward sweeps from the surviving edges. This mode is intended for
reductions in higher homological dimensions. It uses one sweep on sparse or
large components and tries additional sweeps while the graph continues to shrink.
A trial that crosses the packed cofacet density boundary retains the previous
graph. Barcodes are exact, and additional sweeps can move simplex locations
and change representatives.

See the reference below for a description of the algorithm.

# Constructors

* `EdgeCollapsedRips(::Rips; verbose=false, threshold=nothing, backend=:auto, passes=1)`:
  Collapse a given filtration, retaining its threshold by default. Setting `verbose` shows
  a progress bar.

* `EdgeCollapsedRips(::EdgeCollapsedRips; verbose=false, threshold=nothing)`: Allows
  changing `I` or `threshold` without recomputing.

* `EdgeCollapsedRips(arg; kwargs...)`: Use `arg` and `kwargs` to construct a `Rips`
  filtration and collapse it

* `EdgeCollapsedRips{I}(arg; kwargs...)`: Change the index type used to represent
  simplices. May be necessary for large inputs and high-dimensional computation.

# Examples

```jldoctest
julia> using Random; Random.seed!(1337);

julia> data = [tuple(rand(6)...) for _ in 1:100];

julia> rips = Rips(data)
Rips{Int64, Float64}(nv=100, sparse=false)

julia> length(TDARipserer.edges(rips))
3934

julia> collapsed = EdgeCollapsedRips(data) # or EdgeCollapsedRips(rips)
EdgeCollapsedRips{Int64, Float64}(nv=100)

julia> length(TDARipserer.edges(collapsed))
1324

julia> ripserer(rips) == ripserer(collapsed)
true

julia> ripserer(collapsed; dim_max=4)
5-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 100-element 0-dimensional PersistenceDiagram
 58-element 1-dimensional PersistenceDiagram
 35-element 2-dimensional PersistenceDiagram
 10-element 3-dimensional PersistenceDiagram
 4-element 4-dimensional PersistenceDiagram

```

# Reference

Boissonnat, J. D., & Pritam, S. (2019). [Edge Collapse and Persistence of Flag
Complexes](https://hal.inria.fr/hal-02395227/).
Glisse, M., & Pritam, S. (2022). [Swap, Shift and Trim to Edge Collapse a
Filtration](https://arxiv.org/abs/2203.07022).
"""
struct EdgeCollapsedRips{I,T} <: AbstractRipsFiltration{I,T}
    adj::SparseMatrixCSC{T,Int}
    threshold::T
end

function EdgeCollapsedRips(
    rips::Rips{I,T}; verbose=false, threshold=nothing, backend=:auto,
    passes::Union{Integer,Symbol}=1,
) where {I,T}
    if passes isa Symbol
        passes === :auto || throw(ArgumentError("collapse passes must be a positive integer or :auto"))
        backend in (:auto, :backward) ||
            throw(ArgumentError("automatic passes require the backward backend"))
        reuse_dense_cofacets = I <: Union{Int64,Int128} && isbitstype(T) && sizeof(T) <= 8
        passes = _AdaptiveCollapse(reuse_dense_cofacets)
        backend = :backward
    else
        passes >= 1 || throw(ArgumentError("collapse passes must be positive"))
    end
    adj = _core_graph(rips; verbose, backend, passes)
    if backend !== :backward
        for _ in 2:passes
            current = Rips{I,T,typeof(adj)}(adj, rips.threshold)
            next = _core_graph(current; verbose, backend)
            next == adj && break
            adj = next
        end
    end
    isnothing(threshold) && (threshold = rips.threshold)
    return EdgeCollapsedRips{I,T}(adj, T(threshold))
end
function EdgeCollapsedRips(rips::EdgeCollapsedRips{I}; verbose=false, threshold=rips.threshold) where {I}
    return EdgeCollapsedRips{I}(rips; threshold=threshold)
end
function EdgeCollapsedRips{I}(
    distances::Matrix{T}; verbose=false, backend=:auto, passes::Union{Integer,Symbol}=1,
    threshold=nothing, sparse=false,
) where {I,T}
    rips = if sparse
        Rips{I}(distances; threshold, sparse)
    else
        cutoff = _checked_rips_threshold(distances, threshold)
        # Collapse reads this matrix and returns a newly built sparse graph.
        Rips{I,T,typeof(distances)}(distances, cutoff)
    end
    return EdgeCollapsedRips(rips; verbose, backend, passes)
end
function EdgeCollapsedRips{I}(
    dist_or_points; verbose=false, backend=:auto, passes::Union{Integer,Symbol}=1, kwargs...
) where {I}
    return EdgeCollapsedRips(Rips{I}(dist_or_points; kwargs...); verbose, backend, passes)
end
function EdgeCollapsedRips{I}(
    rips::EdgeCollapsedRips{<:Any,T}; threshold=rips.threshold
) where {I,T}
    return EdgeCollapsedRips{I,T}(rips.adj, T(threshold))
end
function EdgeCollapsedRips(arg; kwargs...)
    return EdgeCollapsedRips{Int}(arg; kwargs...)
end

threshold(rips::EdgeCollapsedRips) = rips.threshold
adjacency_matrix(rips::EdgeCollapsedRips) = rips.adj
