# Batch zigzag via the ordinary persistence of an extended filtration.
# The coning construction and interval correspondence are from Dey and Hou,
# Fast Computation of Zigzag Persistence, ESA 2022.
struct _ZigzagBatch
    active::Dict{_SimplexKey,Int}
    boundary::Vector{Vector{Int}}
    dimension::Vector{Int}
    time::Vector{Int}
    cofaces::Vector{Int}
    deletions::Vector{Tuple{Int,Int}}
end

function _ZigzagBatch()
    # The cone's apex is present before the first original cell.
    return _ZigzagBatch(Dict{_SimplexKey,Int}(), [Int[]], [0], [0], [0], Tuple{Int,Int}[])
end

function _zz_batch_add!(batch, simplex::NTuple{N,Int}, t) where {N}
    haskey(batch.active, simplex) && throw(ArgumentError("simplex $simplex is already present"))
    boundary = Vector{Int}(undef, N == 1 ? 0 : N)
    for i in eachindex(boundary)
        face = ntuple(j -> @inbounds(simplex[j + (j >= i)]), Val(N - 1))
        id = get(batch.active, face, 0)
        iszero(id) && throw(ArgumentError("all facets must be present before adding $simplex"))
        @inbounds boundary[i] = id
    end
    sort!(boundary)
    for id in boundary
        batch.cofaces[id] += 1
    end
    push!(batch.boundary, boundary)
    push!(batch.dimension, length(simplex) - 1)
    push!(batch.time, t)
    push!(batch.cofaces, 0)
    batch.active[simplex] = length(batch.boundary)
    return nothing
end

function _zz_batch_remove!(batch, simplex, t)
    id = get(batch.active, simplex, 0)
    iszero(id) && throw(ArgumentError("simplex $simplex is absent"))
    iszero(batch.cofaces[id]) || throw(ArgumentError("only maximal simplices can be removed"))
    for face in batch.boundary[id]
        batch.cofaces[face] -= 1
    end
    delete!(batch.active, simplex)
    push!(batch.deletions, (id, t))
    return nothing
end

function _zz_batch_cone!(batch, steps)
    # Close the filtration after its last observed state. Reverse insertion
    # order removes every remaining coface before its faces.
    original = length(batch.boundary)
    active = sort!(collect(values(batch.active)); rev=true)
    for id in active
        push!(batch.deletions, (id, steps + 1))
    end

    total = original + length(batch.deletions)
    sizehint!(batch.boundary, total)
    sizehint!(batch.dimension, total)
    sizehint!(batch.time, total)
    cones = zeros(Int, original)
    for (id, t) in Iterators.reverse(batch.deletions)
        # Every occurrence is its own cell. Its facets refer to the copies
        # present at insertion, even when a simplex later reappears.
        faces = batch.boundary[id]
        boundary = if isempty(faces)
            Int[1, id]
        else
            joined = Vector{Int}(undef, length(faces) + 1)
            joined[1] = id
            @inbounds for i in eachindex(faces)
                joined[i + 1] = cones[faces[i]]
            end
            sort!(joined)
        end
        push!(batch.boundary, boundary)
        push!(batch.dimension, batch.dimension[id] + 1)
        push!(batch.time, t)
        cones[id] = length(batch.boundary)
    end
    return original
end

# The maximal row already agrees, so merge only the prefixes and cancel it.
function _zz_batch_xor!(out, a, b)
    empty!(out)
    na, nb = length(a) - 1, length(b) - 1
    i = j = 1
    @inbounds while i <= na && j <= nb
        x, y = a[i], b[j]
        if x < y
            push!(out, x)
            i += 1
        elseif x > y
            push!(out, y)
            j += 1
        else
            i += 1
            j += 1
        end
    end
    append!(out, @view a[i:na])
    append!(out, @view b[j:nb])
    return nothing
end

function _zz_batch_pair!(intervals, batch, original, pivot, column, steps)
    dim = batch.dimension[pivot]
    first, last = batch.time[pivot], batch.time[column]
    if pivot > original
        # Two coned cells correspond to removal events in reverse order.
        first, last = last, first
        dim -= 1
    elseif column > original && first > last
        # The extended pairing reverses the creator and destroyer here.
        first, last = last, first
        dim -= 1
    end
    0 <= dim < length(intervals) && first < last || return nothing
    bar = last > steps ? PersistenceInterval(first, Inf; right_censored=true) :
                        PersistenceInterval(first, last)
    push!(intervals[dim + 1], bar)
    return nothing
end

function _zz_batch_reduce!(intervals, batch, original, steps)
    # One extra homology degree is needed because some coned pairs lower
    # the dimension after mapping to the original sequence.
    max_dimension = maximum(batch.dimension)
    if max_dimension <= 2
        return _zz_graph_reduce!(intervals, batch, original, steps, max_dimension)
    end
    top = min(max_dimension, length(intervals) + 1)
    columns = [Int[] for _ in 1:top]
    for (id, dim) in enumerate(batch.dimension)
        1 <= dim <= top && push!(columns[dim], id)
    end
    pivots = zeros(Int, length(batch.boundary))
    scratch, buffer = Int[], Int[]
    for dim in top:-1:1
        for column in columns[dim]
            # A column paired in the higher dimension reduces to zero.
            iszero(pivots[column]) || continue
            chain = batch.boundary[column]
            while !isempty(chain)
                pivot = last(chain)
                owner = pivots[pivot]
                if iszero(owner)
                    pivots[pivot] = column
                    chain === batch.boundary[column] || (batch.boundary[column] = copy(chain))
                    _zz_batch_pair!(intervals, batch, original, pivot, column, steps)
                    break
                end
                _zz_batch_xor!(scratch, chain, batch.boundary[owner])
                chain = scratch
                scratch, buffer = buffer, scratch
            end
        end
    end
    return nothing
end

function _zigzag_batch(events, dim_max, initial)
    dim_max isa Integer && dim_max >= 0 || throw(ArgumentError("dim_max must be a nonnegative integer"))
    batch = _ZigzagBatch()
    for simplex in _simplex_closure(initial)
        _zz_batch_add!(batch, simplex, 0)
    end
    steps = 0
    for event in events
        steps += 1
        zz = event isa ZigzagEvent ? event : ZigzagEvent(event)
        if zz.operation === :add
            _zz_batch_add!(batch, zz.simplex, steps)
        else
            _zz_batch_remove!(batch, zz.simplex, steps)
        end
    end
    original = _zz_batch_cone!(batch, steps)
    intervals = [PersistenceInterval[] for _ in 0:dim_max]
    _zz_batch_reduce!(intervals, batch, original, steps)
    return [PersistenceDiagram(sort!(bars); dim=d-1, kind=:zigzag, steps)
            for (d, bars) in enumerate(intervals)]
end
