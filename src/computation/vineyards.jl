"""
    VinePoint

One knot of a persistence vine: `time`, `birth`, `death`, and `dimension`.
Connect consecutive knots linearly. Infinite deaths stay infinite. Vines are
tracked through filtration-order transpositions, including zero-length bars.
"""
struct VinePoint
    time::Float64
    birth::Float64
    death::Float64
    dimension::Int
end

"""
    Vineyard(simplices; dim_max=1, time=0.0)
    Vineyard(filtration::AbstractFiltration; dim_max=1, time=0.0)

Incremental F2 persistence on a simplicial complex. `simplices` is a
collection of `vertices => filtration_value` pairs. Missing faces are supplied
at the earliest coface value; explicitly specified face values must be <=
their coface values. The filtration constructor enumerates cells through
dimension `dim_max+1` using the existing filtration interface.

Retains a reduced boundary matrix R and upper triangular basis V satisfying
R = D*V. [`update_vineyard!`](@ref) follows affine filtration changes, updating
this factorization at adjacent order transpositions. It never reruns PH on a
new boundary matrix. `vines[id]` contains the knots of a continuous interval
track, and `swaps` records crossing times and work counts. `column_additions`
counts actual sparse F2 column additions; `transpositions` counts swaps.

[`remove_simplices!`](@ref) prunes simplices and their cofaces while reusing
the factorization. Use [`ZigzagPersistence`](@ref) to track homology through
insertions and removals. At simultaneous equal-value crossings the endpoint
continuation is deterministic but need not be unique. No global matching of
independently recomputed diagrams is used.

Reference: Cohen-Steiner, Edelsbrunner and Morozov (2006),
https://mrzv.org/publications/vineyards/.
"""
mutable struct Vineyard
    simplices::Vector{_SimplexKey}
    values::Dict{_SimplexKey,Float64}
    reduced::Vector{BitSet}
    basis::Vector{BitSet}
    vine_ids::Dict{Tuple,Int}
    vines::Dict{Int,Vector{VinePoint}}
    swaps::Vector{NamedTuple}
    time::Float64
    dim_max::Int
    transpositions::Int
    column_additions::Int
end

function _vine_values(simplices)
    values = Dict{_SimplexKey,Float64}()
    for (vs, value) in simplices
        key = _simplex_key(vs)
        isfinite(value) || throw(ArgumentError("filtration values must be finite"))
        haskey(values, key) && values[key] != value &&
            throw(ArgumentError("conflicting values for simplex $key"))
        values[key] = Float64(value)
    end
    explicit = copy(values)
    function faces!(vs, value)
        for face in _facets(vs)
            if haskey(explicit, face)
                explicit[face] <= value || throw(ArgumentError("a face is born after its coface"))
            else
                values[face] = min(value, get(values, face, Inf))
            end
            faces!(face, values[face])
        end
    end
    for (vs, value) in explicit
        faces!(vs, value)
    end
    return values
end

function _reduce_binary_columns!(reduced, basis, owner=zeros(Int, length(reduced)))
    fill!(owner, 0)
    additions = 0
    for j in eachindex(reduced)
        while !isempty(reduced[j])
            low = maximum(reduced[j])
            i = owner[low]
            if !iszero(i)
                symdiff!(reduced[j], reduced[i])
                symdiff!(basis[j], basis[i])
                additions += 1
            else
                owner[low] = j
                break
            end
        end
    end
    return additions
end

function _vine_pairs(state)
    deaths = zeros(Int, length(state.reduced))
    for (j, column) in enumerate(state.reduced)
        isempty(column) || (deaths[maximum(column)] = j)
    end
    return _vine_pairs(state, deaths)
end

function _vine_pairs(state, deaths)
    return [(birth=state.simplices[i],
             death=iszero(deaths[i]) ? nothing : state.simplices[deaths[i]],
             dimension=length(state.simplices[i]) - 1)
            for i in eachindex(state.reduced) if isempty(state.reduced[i]) &&
                length(state.simplices[i]) - 1 <= state.dim_max]
end
_vine_key(pair) = (pair.birth, pair.death)

struct _VineInterpolation
    start::Dict{_SimplexKey,Float64}
    target::Dict{_SimplexKey,Float64}
    alpha::Float64
end

function Base.getindex(values::_VineInterpolation, simplex)
    start = values.start[simplex]
    return start + values.alpha * (values.target[simplex] - start)
end

function _record_vines!(state, values, time; pairs=_vine_pairs(state),
                        ids=state.vine_ids, selected=nothing)
    for pair in pairs
        id = ids[_vine_key(pair)]
        isnothing(selected) || id in selected || continue
        knot = VinePoint(time, values[pair.birth],
            isnothing(pair.death) ? Inf : values[pair.death], pair.dimension)
        knots = state.vines[id]
        if isempty(knots) || (last(knots).time, last(knots).birth, last(knots).death) !=
                            (knot.time, knot.birth, knot.death)
            push!(knots, knot)
        end
    end
end

function Vineyard(simplices; dim_max=1, time=0.0)
    dim_max isa Integer && dim_max >= 0 || throw(ArgumentError("dim_max must be nonnegative"))
    isfinite(time) || throw(ArgumentError("time must be finite"))
    values = _vine_values(simplices)
    order = sort!(collect(keys(values)); by=s -> (values[s], length(s), s))
    positions = Dict(s => i for (i, s) in enumerate(order))
    reduced = [BitSet([positions[f] for f in _facets(s)]) for s in order]
    basis = [BitSet([i]) for i in eachindex(order)]
    additions = _reduce_binary_columns!(reduced, basis)
    state = Vineyard(order, values, reduced, basis, Dict{Tuple,Int}(),
        Dict{Int,Vector{VinePoint}}(), NamedTuple[], Float64(time), dim_max, 0, additions)
    for (id, pair) in enumerate(_vine_pairs(state))
        state.vine_ids[_vine_key(pair)] = id
        state.vines[id] = VinePoint[]
    end
    _record_vines!(state, values, Float64(time))
    return state
end

function Vineyard(flt::AbstractFiltration; dim_max=1, time=0.0)
    simplex_type(flt, 0) <: AbstractSimplex ||
        throw(ArgumentError("Vineyard requires a simplicial filtration; cubical cells are not supported"))
    pairs = Pair[(i,) => b for (i, b) in enumerate(births(flt))]
    cells = collect(edges(flt))
    append!(pairs, [Tuple(vertices(s)) => birth(s) for s in cells])
    for _ in 2:(dim_max + 1)
        isempty(cells) && break
        cells = unique(collect(columns_to_reduce(flt, cells)))
        append!(pairs, [Tuple(vertices(s)) => birth(s) for s in cells])
    end
    return Vineyard(pairs; dim_max=dim_max, time=time)
end

function _swap_rows!(column, i)
    a, b = i in column, i + 1 in column
    if a != b
        delete!(column, a ? i : i + 1)
        push!(column, a ? i + 1 : i)
    end
end

function _vine_swap!(state, i, owner, oldpairs)
    left, right = state.simplices[i], state.simplices[i + 1]
    oldids = state.vine_ids
    additions = 0
    # Remove the only entry that would become subdiagonal after conjugation.
    if i in state.basis[i + 1]
        symdiff!(state.basis[i + 1], state.basis[i])
        symdiff!(state.reduced[i + 1], state.reduced[i])
        additions += 1
    end
    for column in state.reduced
        _swap_rows!(column, i)
    end
    for column in state.basis
        _swap_rows!(column, i)
    end
    state.reduced[i], state.reduced[i + 1] = state.reduced[i + 1], state.reduced[i]
    state.basis[i], state.basis[i + 1] = state.basis[i + 1], state.basis[i]
    state.simplices[i], state.simplices[i + 1] = right, left
    # Only reduced columns affected by the transposition need additions. The
    # owner scan detects those collisions, retaining every unaffected column.
    additions += _reduce_binary_columns!(state.reduced, state.basis, owner)
    newpairs = _vine_pairs(state, owner)
    changed = if length(newpairs) == length(oldids) &&
                 all(pair -> haskey(oldids, _vine_key(pair)), newpairs)
        nothing
    else
        newids = Dict{Tuple,Int}()
        available = Set(values(oldids))
        for pair in newpairs
            key = _vine_key(pair)
            if haskey(oldids, key)
                newids[key] = oldids[key]
                delete!(available, oldids[key])
            end
        end
        swapped_dimension = length(left) - 1
        for pair in newpairs
            key = _vine_key(pair)
            haskey(newids, key) && continue
            # At a same-dimensional cell swap, H_d birth endpoints cross and
            # H_(d-1) death endpoints cross. Continue along the other endpoint.
            candidates = [old for old in oldpairs if oldids[_vine_key(old)] in available &&
                old.dimension == pair.dimension &&
                (pair.dimension == swapped_dimension ? old.death == pair.death : old.birth == pair.birth)]
            isempty(candidates) && error("cannot continue vine through adjacent transposition")
            chosen = first(candidates)
            newids[key] = oldids[_vine_key(chosen)]
            delete!(available, newids[key])
        end
        isempty(available) || error("vine count changed on a fixed complex")
        state.vine_ids = newids
        Set(oldids[key] for key in keys(oldids)
            if !haskey(newids, key) || newids[key] != oldids[key])
    end
    state.transpositions += 1
    state.column_additions += additions
    return (; additions, previous_pairs=oldpairs, previous_ids=oldids, newpairs, changed)
end

# Store unclamped crossing times up to the right endpoint. A leftmost search
# among all entries due at the next time also handles crossings clamped to
# the current time, including simultaneous ties.
struct _VineCrossings
    minima::Vector{Float64}
    first_leaf::Int
end

function _vine_crossing(a, b, rank, start, target)
    rank[a] > rank[b] || return Inf
    slope = (target[a] - start[a]) - (target[b] - start[b])
    iszero(slope) && return -Inf
    t = (start[b] - start[a]) / slope
    return isnan(t) ? Inf : min(t, 1.0)
end

function _VineCrossings(simplices, rank, start, target)
    n = length(simplices)
    first_leaf = nextpow(2, max(1, n - 1))
    minima = fill(Inf, 2first_leaf - 1)
    for i in 1:(n - 1)
        minima[first_leaf + i - 1] = _vine_crossing(simplices[i], simplices[i + 1],
            rank, start, target)
    end
    for i in (first_leaf - 1):-1:1
        minima[i] = min(minima[2i], minima[2i + 1])
    end
    return _VineCrossings(minima, first_leaf)
end

function _next_vine_crossing(crossings::_VineCrossings, alpha)
    minima, first_leaf = crossings.minima, crossings.first_leaf
    minima[1] == Inf && error("no adjacent inversion in a changed filtration order")
    due = max(alpha, minima[1])
    i = 1
    while i < first_leaf
        child = 2i
        i = minima[child] <= due ? child : child + 1
    end
    return clamp(minima[i], alpha, 1.0), i - first_leaf + 1
end

function _set_vine_crossing!(crossings::_VineCrossings, index, t)
    minima = crossings.minima
    i = crossings.first_leaf + index - 1
    minima[i] = t
    while i > 1
        i >>>= 1
        minima[i] = min(minima[2i], minima[2i + 1])
    end
    return nothing
end

"""
    update_vineyard!(state, values; time=state.time+1)

Update a [`Vineyard`](@ref) along the affine interpolation from its previous
filtration to `values`. Supply a dictionary/collection of simplex-value pairs
(partial updates are allowed), or a vector of values in the current
`state.simplices` order. The time must be finite and strictly increasing.
Validate all face inequalities before mutating the state.

Crossings are processed chronologically by adjacent transpositions. The
factorization is conjugated and repaired by sparse column additions; the
unaffected reduced columns are reused. Runtime depends on the number of
order crossings, so a large permutation can cost more than fresh PH. Updates
that preserve the order perform no reduction work. With coincident crossing
times, the leftmost available transposition is selected first.
"""
function update_vineyard!(state::Vineyard, updates; time=state.time + 1)
    isfinite(time) && time > state.time || throw(ArgumentError("time must be finite and increasing"))
    target = copy(state.values)
    entries = if updates isa AbstractVector{<:Real}
        length(updates) == length(state.simplices) || throw(DimensionMismatch("one value per simplex is required"))
        zip(state.simplices, updates)
    else
        updates
    end
    for (simplex, value) in entries
        key = _simplex_key(simplex)
        haskey(target, key) || throw(ArgumentError("updates cannot change the complex"))
        isfinite(value) || throw(ArgumentError("filtration values must be finite"))
        target[key] = Float64(value)
    end
    for (simplex, value) in target, face in _facets(simplex)
        target[face] <= value || throw(ArgumentError("a face is born after its coface"))
    end
    final_order = sort!(collect(keys(target)); by=s -> (target[s], length(s), s))
    rank = Dict(s => i for (i, s) in enumerate(final_order))
    start = copy(state.values)
    alpha = 0.0
    owner = zeros(Int, length(state.reduced))
    pairs = _vine_pairs(state)
    crossings = state.simplices == final_order ? nothing :
        _VineCrossings(state.simplices, rank, start, target)
    while state.simplices != final_order
        alpha, next_index = _next_vine_crossing(crossings, alpha)
        crossing_time = state.time + alpha * (time - state.time)
        a, b = state.simplices[next_index], state.simplices[next_index + 1]
        result = _vine_swap!(state, next_index, owner, pairs)
        pairs = result.newpairs
        if !isnothing(result.changed)
            crossing_values = _VineInterpolation(start, target, alpha)
            _record_vines!(state, crossing_values, crossing_time;
                pairs=result.previous_pairs, ids=result.previous_ids, selected=result.changed)
            _record_vines!(state, crossing_values, crossing_time; pairs, selected=result.changed)
        end
        push!(state.swaps, (; time=crossing_time, left=a, right=b, column_additions=result.additions))
        for i in max(1, next_index - 1):min(length(state.simplices) - 1, next_index + 1)
            crossing = _vine_crossing(state.simplices[i], state.simplices[i + 1],
                rank, start, target)
            _set_vine_crossing!(crossings, i, crossing)
        end
    end
    state.values = target
    state.time = Float64(time)
    _record_vines!(state, target, state.time; pairs)
    return state
end

# SiRUP (Giunti–Lazovskis, Algorithm 2). A zero column has pivot 0,
# below every nonzero pivot in the one-based row order.
_sirup_pivot(column) = isempty(column) ? 0 : maximum(column)

function _sirup_remove!(reduced, basis, basis_rows, j)
    affected = sort!(collect(basis_rows[j]))
    records = [j]
    pivots = [_sirup_pivot(reduced[j])]
    sources = Int[]
    for i in affected
        pivot = _sirup_pivot(reduced[i])
        k = min(searchsortedfirst(pivots, pivot; rev=true), length(pivots))
        push!(sources, records[k])
        if pivot < last(pivots)
            push!(records, i)
            push!(pivots, pivot)
        end
    end
    # Apply right to left so that each source column is still unchanged.
    for k in reverse(eachindex(affected))
        i, source = affected[k], sources[k]
        symdiff!(reduced[i], reduced[source])
        for row in basis[source]
            columns = basis_rows[row]
            isnothing(columns) && continue
            if i in columns
                delete!(columns, i)
            else
                push!(columns, i)
            end
        end
        symdiff!(basis[i], basis[source])
    end
    for row in basis[j]
        columns = basis_rows[row]
        isnothing(columns) || delete!(columns, j)
    end
    return length(affected)
end

"""
    remove_simplices!(state, simplices; time=state.time+1)

Remove a collection of vertex tuples and all their cofaces from a [`Vineyard`](@ref).
Vertex order within a tuple is immaterial, duplicates are allowed, and every
requested simplex must be present. Vertex labels and filtration values of
survivors are preserved. The time must be finite and strictly increasing.
An empty request leaves the state as it was, including its time.

SiRUP updates `R = D*V` through sparse column additions in reverse filtration
order, so cofaces are removed before their faces. Surviving cells keep their
relative order, including ties. `column_additions` includes pruning operations.
Vines with the same birth and death simplices keep their IDs. Other old vines
end and other new vines start at the removal time. Use [`ZigzagPersistence`](@ref)
for class continuation through removal events.

Reference: Giunti and Lazovskis (2026), https://doi.org/10.3934/fods.2026007.
"""
function remove_simplices!(state::Vineyard, simplices; time=state.time + 1)
    time = Float64(time)
    isfinite(time) && time > state.time || throw(ArgumentError("time must be finite and increasing"))
    removed = Set{_SimplexKey}()
    for simplex in simplices
        key = _simplex_key(simplex)
        haskey(state.values, key) || throw(ArgumentError("simplex $key is not in the vineyard"))
        push!(removed, key)
    end
    isempty(removed) && return state

    # The filtration order places each facet before its cofaces, so this
    # single pass extends the request to the union of the open stars.
    deleted = falses(length(state.simplices))
    for (i, simplex) in enumerate(state.simplices)
        if simplex in removed || any(face -> face in removed, _facets(simplex))
            push!(removed, simplex)
            deleted[i] = true
        end
    end

    basis_rows = [drop ? Set{Int}() : nothing for drop in deleted]
    for (i, column) in enumerate(state.basis), row in column
        deleted[row] && row != i && push!(basis_rows[row], i)
    end
    old_pairs = _vine_pairs(state)
    for j in reverse(findall(deleted))
        state.column_additions += _sirup_remove!(state.reduced, state.basis, basis_rows, j)
    end

    # Keep the old indices while pruning and compact both factors once.
    survivors = findall(!, deleted)
    rank = zeros(Int, length(deleted))
    for (new, old) in enumerate(survivors)
        rank[old] = new
    end
    state.reduced = [BitSet(rank[row] for row in state.reduced[i]) for i in survivors]
    state.basis = [BitSet(rank[row] for row in state.basis[i]) for i in survivors]
    state.simplices = state.simplices[survivors]
    pairs = _vine_pairs(state)
    new_ids = Dict{Tuple,Int}()
    next_id = isempty(state.vines) ? 1 : maximum(keys(state.vines)) + 1
    for pair in pairs
        key = _vine_key(pair)
        new_ids[key] = get(state.vine_ids, key) do
            id = next_id
            next_id += 1
            state.vines[id] = VinePoint[]
            id
        end
    end
    ended = [pair for pair in old_pairs if !haskey(new_ids, _vine_key(pair))]
    _record_vines!(state, state.values, time; pairs=ended)
    state.vine_ids = new_ids
    for simplex in removed
        delete!(state.values, simplex)
    end
    state.time = time
    _record_vines!(state, state.values, time; pairs)
    return state
end

"""
    remove_simplex!(state, vertices; kwargs...)

Remove one simplex and its cofaces. See [`remove_simplices!`](@ref).
"""
remove_simplex!(state::Vineyard, vertices; kwargs...) =
    remove_simplices!(state, (vertices,); kwargs...)

"""
    remove_observations!(state, vertices; kwargs...)

Remove the given integer observation labels and every simplex containing one
of them. See [`remove_simplices!`](@ref).
"""
remove_observations!(state::Vineyard, vertices; kwargs...) =
    remove_simplices!(state, ((vertex,) for vertex in vertices); kwargs...)

"""
    vineyard_diagrams(state; include_zero=false, reps=false)

Current persistence diagrams of a [`Vineyard`](@ref), with `vine_id`,
`birth_simplex` and `death_simplex` metadata on each interval. Zero-length
intervals are omitted by default, as in `ripserer`; they remain tracked in
`state.vines` so diagonal crossings do not erase an interval's identity.
With `reps=true`, each interval also has a `representative`, an F2 cycle
stored as a vector of simplex vertex tuples in the current filtration order.
For finite bars this is the reduced death column, and for infinite bars it
is the change-of-basis birth column.
"""
function vineyard_diagrams(state::Vineyard; include_zero=false, reps::Bool=false)
    intervals = [PersistenceInterval[] for _ in 0:state.dim_max]
    positions = reps ? Dict(s => i for (i, s) in enumerate(state.simplices)) : nothing
    for pair in _vine_pairs(state)
        b = state.values[pair.birth]
        d = isnothing(pair.death) ? Inf : state.values[pair.death]
        (include_zero || b < d) || continue
        metadata = if reps
            column = isnothing(pair.death) ? state.basis[positions[pair.birth]] :
                state.reduced[positions[pair.death]]
            (; representative=[state.simplices[i] for i in column])
        else
            (;)
        end
        push!(intervals[pair.dimension + 1], PersistenceInterval(b, d;
            vine_id=state.vine_ids[_vine_key(pair)], birth_simplex=pair.birth,
            death_simplex=pair.death, metadata...))
    end
    return [PersistenceDiagram(sort(intervals[d + 1]); dim=d, kind=:vineyard, time=state.time)
            for d in 0:state.dim_max]
end
