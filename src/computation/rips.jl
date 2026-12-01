# Threshold adjacency, packed by column. Final-dimensional reduction uses the
# same common-neighbor index to enumerate cofacets and recover omitted pairs.
struct _RipsApparentPairs{F}
    filtration::F
    neighbors::Matrix{UInt64}
end

# Intermediate dimensions need their paired columns for the next
# assembly. Share the packed neighborhood without omitting those pairs.
struct _RipsCoboundaryIndex{P<:_RipsApparentPairs}
    pairs::P
end

_rips_coboundary_index(_) = nothing
function _rips_coboundary_index(
    pairs::_RipsApparentPairs{<:Rips{I}}
) where {I<:Union{Int64,Int128}}
    return _RipsCoboundaryIndex(pairs)
end

struct _SparseRipsApparentPairs{F}
    filtration::F
end

const _TerminalRipsPairs = Union{_RipsApparentPairs,_SparseRipsApparentPairs}

function _terminal_rips_pairs(rips::Rips{I,T,<:Matrix}, _) where {I,T}
    n = nv(rips)
    neighbors = zeros(UInt64, cld(n, 64), n)
    @inbounds for v in 1:n, w in (v + 1):n
        e = rips.adj[w, v]
        if !iszero(e) && !(e > threshold(rips))
            neighbors[((w - 1) >>> 6) + 1, v] |= one(UInt64) << ((w - 1) & 63)
            neighbors[((v - 1) >>> 6) + 1, w] |= one(UInt64) << ((v - 1) & 63)
        end
    end
    return _RipsApparentPairs(rips, neighbors)
end

function _packed_rips_from_csc(rips::Rips, adj::SparseMatrixCSC)
    n = size(adj, 1)
    rows, weights = rowvals(adj), nonzeros(adj)
    neighbors = zeros(UInt64, cld(n, 64), n)
    @inbounds for v in 1:n, i in nzrange(adj, v)
        u, grade = rows[i], weights[i]
        if u > v && !iszero(grade) && !(grade > threshold(rips))
            neighbors[_collapse_word(u), v] |= _collapse_bit(u)
            neighbors[_collapse_word(v), u] |= _collapse_bit(v)
        end
    end
    return _RipsApparentPairs(rips, neighbors)
end

function _packed_rips_adjacency_cutoff(n, reuse_dense_cofacets)
    # Building the bitsets from stored edges lowers the setup cost for
    # collapsed graphs that reuse the index across dimensions.
    word_weight = reuse_dense_cofacets && n <= 1024 ? 2 : 8
    return n * (word_weight * cld(n, 64) + 1)
end

function _terminal_rips_pairs(
    rips::Union{Rips{I,T,<:SparseMatrixCSC},EdgeCollapsedRips{I,T}}, _
) where {I,T}
    n = nv(rips)
    # Moderate dense graphs amortize the temporary grade matrix. Sparse
    # graphs are cheaper to enumerate directly from their existing columns.
    64 <= n <= 16384 && isbitstype(T) && sizeof(T) <= 8 || return nothing
    adj = adjacency_matrix(rips)
    # The dense view also serves intermediate dimensions on collapsed graphs
    # with native or wide simplex indices. For larger graphs, build the
    # bitsets from stored edges so moderate degrees can amortize the view.
    # Choose this after collapse so its adaptive sweep retains the same graph.
    reusable = I <: Union{Int64,Int128} && rips isa EdgeCollapsedRips
    cutoff = reusable && n > 1024 ? 16n : _packed_rips_adjacency_cutoff(n, reusable)
    # Collapsed graphs can reuse packed cofacets beyond 2,048 vertices
    # while keeping the previous maximum of 32 MiB for the dense grades.
    fits = n <= 2048 || (reusable && Int64(n) * n * sizeof(T) <= (32 << 20))
    if fits && nnz(adj) >= cutoff
        grades = Matrix(adj)
        dense = Rips{I,T,typeof(grades)}(grades, threshold(rips))
        if reusable
            return _packed_rips_from_csc(dense, adj)
        end
        return _terminal_rips_pairs(dense, false)
    end
    return nnz(adj) >= 32n ? _SparseRipsApparentPairs(rips) : nothing
end

# Enumerate common neighbors in descending vertex order. The word
# intersection skips vertices which cannot form a cofacet at the threshold.
struct _CommonNeighbors{V}
    masks::Matrix{UInt64}
    vertices::V
    lower::Int
end

Base.IteratorSize(::Type{<:_CommonNeighbors}) = Base.SizeUnknown()
Base.eltype(::Type{_CommonNeighbors{V}}) where {V} = eltype(V)

@inline function _common_mask(it, block)
    return @inbounds mapreduce(v -> it.masks[block, v], &, it.vertices)
end

@inline function Base.iterate(
    it::_CommonNeighbors, (block, mask)=(size(it.masks, 1) + 1, zero(UInt64))
)
    @inbounds while iszero(mask)
        block -= 1
        block > (it.lower >>> 6) || return nothing
        mask = _common_mask(it, block)
    end
    bit = 63 - leading_zeros(mask)
    w = (block - 1) * 64 + bit + 1
    w > it.lower || return nothing
    return oftype(first(it.vertices), w), (block, mask ⊻ (one(UInt64) << bit))
end

function _indexed_cofacet(filtration, column, vs, w)
    larger = count(v -> v > w, vs)
    face = TupleTools.insertafter(vs, larger, (w,))
    S = simplex_type(filtration, dim(column) + 1)
    sx = unsafe_cofacet(filtration, column, face, w)::S
    return isodd(length(vs) - larger) ? -sx : sx
end

function _indexed_coboundary(pairs::_RipsApparentPairs, _, column)
    vs = vertices(column)
    neighbors = _CommonNeighbors(pairs.neighbors, vs, 0)
    return (_indexed_cofacet(pairs.filtration, column, vs, w) for w in neighbors)
end

_indexed_coboundary(index::_RipsCoboundaryIndex, filtration, column) =
    _indexed_coboundary(index.pairs, filtration, column)

_implicit_facet(::_RipsCoboundaryIndex, _) = nothing

function columns_to_reduce(index::_RipsCoboundaryIndex, faces)
    pairs = index.pairs
    return Iterators.flatten(imap(faces) do column
        vs = vertices(column)
        neighbors = _CommonNeighbors(pairs.neighbors, vs, Int(first(vs)))
        (_indexed_cofacet(pairs.filtration, column, vs, w) for w in neighbors)
    end)
end

@inline function _has_equal_cofacet_above(pairs::_RipsApparentPairs, vs, grade, lower)
    for w in _CommonNeighbors(pairs.neighbors, vs, Int(lower))
        all(v -> pairs.filtration.adj[w, v] <= grade, vs) && return true
    end
    return false
end

_indexed_coboundary(::_SparseRipsApparentPairs, filtration, column) =
    coboundary(filtration, column)

@inline function _has_equal_cofacet_above(
    pairs::_SparseRipsApparentPairs, vs::NTuple{N}, grade, lower
) where {N}
    adj = adjacency_matrix(pairs.filtration)
    colptr, rows, weights = adj.colptr, rowvals(adj), nonzeros(adj)
    @inbounds ends = SVector(ntuple(i -> colptr[vs[i]], Val(N)))
    @inbounds ptrs = SVector(ntuple(i -> colptr[vs[i] + 1], Val(N)))
    @inbounds while true
        ptrs, _ = _next_common(ptrs, ends, rows, lower)
        iszero(ptrs[1]) && return false
        all(i -> weights[i] <= grade, ptrs) && return true
    end
end

function columns_to_reduce(pairs::_SparseRipsApparentPairs, faces)
    return Iterators.filter(columns_to_reduce(pairs.filtration, faces)) do column
        return !_implicit_pair(pairs, column)
    end
end

# Earlier cofacets of the same parent already satisfy two or more of
# the incident-edge tests. Check the remaining edge and its grade.
@inline function _earlier_sparse_witness(adj, vertices, grades, vertex, grade)
    rows, weights = rowvals(adj), nonzeros(adj)
    @inbounds start, p = adj.colptr[vertex], adj.colptr[vertex + 1] - 1
    @inbounds for i in eachindex(vertices, grades)
        grades[i] <= grade || continue
        candidate = vertices[i]
        while p >= start && rows[p] > candidate
            p -= 1
        end
        p < start && return false
        rows[p] == candidate && weights[p] <= grade && return true
    end
    return false
end

function _foreach_next_matrix_column(
    visit::F, pairs::_SparseRipsApparentPairs, faces, ::Type{C}
) where {F,C}
    filtration = pairs.filtration
    adj = adjacency_matrix(filtration)
    rows, weights = rowvals(adj), nonzeros(adj)
    limit = threshold(filtration)
    earlier = Int[]
    grades = eltype(weights)[]
    for parent in faces
        empty!(earlier)
        empty!(grades)
        cb = SparseCoboundary{false}(filtration, parent)
        vs = cb.vertices
        ptrs = cb.ptrs_begin
        @inbounds while true
            ptrs, w = _next_common(ptrs, cb.ptrs_end, rows, first(vs))
            iszero(ptrs[1]) && break
            grade = birth(parent)
            for ptr in ptrs
                weight = weights[ptr]
                if weight > limit
                    grade = weight
                    break
                end
                grade = ifelse(weight > grade, weight, grade)
            end
            grade > limit && continue
            apparent = _earlier_sparse_witness(adj, earlier, grades, w, grade)
            push!(earlier, w)
            push!(grades, grade)
            if !apparent
                visit(C(index((convert(eltype(vs), w), vs...)), grade))
            end
        end
    end
    return nothing
end

# Among equal-grade cofacets, adding the largest possible vertex gives the
# oldest cofacet. If the new vertex exceeds every vertex of the column,
# deleting it gives the youngest facet. The pair is therefore apparent.
function _implicit_pair(pairs::_TerminalRipsPairs, column)
    vs = vertices(column)
    return _has_equal_cofacet_above(pairs, vs, birth(column), first(vs))
end

# The omitted column is its pivot's facet opposite the largest vertex. Check
# both the grade and the absence of an older cofacet before using it over F₂.
function _implicit_facet(pairs::_TerminalRipsPairs, cofacet)
    vs = vertices(cofacet)
    face = Base.tail(vs)
    facet = unsafe_simplex(pairs.filtration, Val(dim(cofacet) - 1), face)
    if !isnothing(facet) && birth(facet) == birth(cofacet) &&
        !_has_equal_cofacet_above(pairs, face, birth(cofacet), first(vs))
        return facet
    end
    return nothing
end

# During assembly the parent vertices are already known. Test the new column
# before constructing its simplex index or reserving space in the next matrix.
function _unpaired_cofacet(pairs, column, vs, w)
    grade = max(birth(column), maximum(v -> pairs.filtration.adj[w, v], vs))
    face = (w, vs...)
    _has_equal_cofacet_above(pairs, face, grade, w) && return nothing
    S = simplex_type(pairs.filtration, dim(column) + 1)
    return S(index(face), grade)
end

function columns_to_reduce(pairs::_RipsApparentPairs, faces)
    return Iterators.flatten(imap(faces) do column
        vs = vertices(column)
        neighbors = _CommonNeighbors(pairs.neighbors, vs, Int(first(vs)))
        cofacets = (_unpaired_cofacet(pairs, column, vs, w) for w in neighbors)
        Iterators.filter(!isnothing, cofacets)
    end)
end

# Prim's algorithm needs one candidate per remaining vertex. Using the full
# simplex order makes its forest identical to the edges accepted by Kruskal,
# including the death simplices and the order of merges at tied grades.
function _sorted_h0_edges(rips::Rips{I,T,<:Matrix}) where {I,T}
    n = nv(rips)
    if T === Float32 && n >= 128 && binomial(n, 2) <= typemax(UInt32)
        return _packed_h0_edges(rips, n)
    end
    S = edge_type(rips)
    forest = S[]
    u = n
    remaining = collect(1:(n - 1))
    parents = zeros(Int, n)
    grades = Vector{T}(undef, n)
    limit = threshold(rips)
    while !isempty(remaining)
        next_slot = lastindex(remaining)
        nearest_hi = nearest_lo = 0
        nearest_grade = zero(T)
        @inbounds for (slot, v) in enumerate(remaining)
            grade = rips.adj[v, u]
            parent = parents[v]
            # For a fixed v, increasing the other endpoint increases the edge index.
            if !iszero(grade) && !(grade > limit) &&
                    (iszero(parent) || grade < grades[v] || (grade == grades[v] && u > parent))
                parents[v] = parent = u
                grades[v] = grade
            end
            if !iszero(parent)
                weight = grades[v]
                if iszero(nearest_hi) || weight <= nearest_grade
                    lo, hi = minmax(parent, v)
                    if iszero(nearest_hi) || weight < nearest_grade ||
                            hi > nearest_hi || (hi == nearest_hi && lo > nearest_lo)
                        nearest_hi, nearest_lo, nearest_grade = hi, lo, weight
                        next_slot = slot
                    end
                end
            end
        end
        # If no edge crosses the cut, start another component.
        iszero(nearest_hi) || push!(forest, S(index((nearest_hi, nearest_lo)), nearest_grade))
        u = remaining[next_slot]
        remaining[next_slot] = last(remaining)
        pop!(remaining)
    end
    return sort!(forest)
end

function _packed_h0_edges(rips::Rips{I,Float32,Matrix{Float32}}, n) where {I}
    S = edge_type(rips)
    forest = S[]
    no_edge = typemax(UInt64)
    best = fill(no_edge, n)
    prefix = [UInt32((v - 1) * (v - 2) ÷ 2) for v in 1:n]
    limit = threshold(rips)
    u = n
    @inbounds for _ in 1:(n - 1)
        # Zero marks a visited vertex. Every admissible edge key is positive.
        best[u] = 0
        nearest = no_edge
        base = prefix[u]
        @simd for v in 1:n
            grade = rips.adj[v, u]
            id = ifelse(v > u, prefix[v] + UInt32(u), base + UInt32(v))
            # The high word orders grades. The low word prefers larger IDs at ties.
            key = (UInt64(_backward_float_order(grade)) << 32) | UInt64(~id)
            allowed = !(iszero(grade) | (grade > limit))
            entry = min(best[v], ifelse(allowed, key, no_edge))
            best[v] = entry
            nearest = min(nearest, ifelse(iszero(entry), no_edge, entry))
        end
        if nearest == no_edge
            u = findlast(!iszero, best)::Int
        else
            edge = S(~(nearest % UInt32), _backward_edge_grade(nearest))
            push!(forest, edge)
            first_vertex, second_vertex = vertices(edge)
            u = iszero(best[first_vertex]) ? Int(second_vertex) : Int(first_vertex)
        end
    end
    return sort!(forest)
end

function _collapsed_component_vertices(rips::EdgeCollapsedRips)
    n = nv(rips)
    sets = IntDisjointSets(n)
    adj = adjacency_matrix(rips)
    rows, weights = rowvals(adj), nonzeros(adj)
    @inbounds for u in 1:n, i in nzrange(adj, u)
        v, grade = rows[i], weights[i]
        if v > u && !iszero(grade) && grade <= threshold(rips)
            union!(sets, u, v)
        end
    end
    components = Dict{Int,Vector{Int}}()
    for v in 1:n
        push!(get!(Vector{Int}, components, find_root!(sets, v)), v)
    end
    return sort!(collect(values(components)); by=first)
end

_global_rips_cell(::Nothing, _, ::Type) = nothing

function _global_rips_cell(cell::Simplex{D,T}, ids, ::Type{I}) where {D,T,I}
    global_vertices = map(v -> I(ids[v]), vertices(cell))
    result = Simplex{D,T,I}(index(global_vertices), birth(cell))
    return sign(cell) < 0 ? -result : result
end

function _global_rips_representative(rep::Chain{F,Simplex{D,T,J}}, ids, ::Type{I}) where {F,D,T,J,I}
    S = Simplex{D,T,I}
    return Chain{F,S}(map(rep) do element
        ChainElement{S,F}(_global_rips_cell(simplex(element), ids, I), coefficient(element))
    end)
end

function _global_rips_representative(rep::AbstractVector, ids, ::Type{I}) where {I}
    return map(s -> _global_rips_cell(s, ids, I), rep)
end

function _global_rips_interval(bar, ids, ::Type{I}) where {I}
    bs = _global_rips_cell(birth_simplex(bar), ids, I)
    ds = _global_rips_cell(death_simplex(bar), ids, I)
    if hasproperty(bar, :representative)
        rep = _global_rips_representative(representative(bar), ids, I)
        return PersistenceInterval(birth(bar), death(bar); birth_simplex=bs, death_simplex=ds,
                                   representative=rep)
    end
    return PersistenceInterval(birth(bar), death(bar); birth_simplex=bs, death_simplex=ds)
end

function _component_index_type(::Type{I}, n, dim_max) where {I}
    # This bound leaves room for all binomial products in dimension four and
    # for the next exponential-search bound when decoding those simplices.
    return I === Int128 && n <= 8192 && dim_max <= 3 ? Int64 : I
end

function _component_cohomology(rips::EdgeCollapsedRips{I,T}, cutoff, field, dim_max, reps) where {I,T}
    components = _collapsed_component_vertices(rips)
    count(ids -> length(ids) > 1, components) >= 2 || return nothing
    parts = Vector{Vector{PersistenceDiagram}}(undef, length(components))
    Threads.@threads for i in eachindex(components)
        ids = components[i]
        # Sorted vertex IDs preserve simplex order within the component.
        local_rips = if I === Int128
            local_index = _component_index_type(I, length(ids), dim_max)
            EdgeCollapsedRips{local_index,T}(rips.adj[ids, ids], threshold(rips))
        else
            EdgeCollapsedRips{I,T}(rips.adj[ids, ids], threshold(rips))
        end
        parts[i] = _cohomology(local_rips, cutoff, false, field, dim_max, reps, true, false)
    end
    return map(0:dim_max) do d
        bars = PersistenceInterval[]
        for (ids, diagrams) in zip(components, parts), bar in diagrams[d + 1]
            push!(bars, _global_rips_interval(bar, ids, I))
        end
        return _backend_diagram(rips, field, d, bars)
    end
end
