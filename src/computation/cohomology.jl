"""
    CoboundaryMatrix{I}

This `struct` is used to compute cohomology. The `I` parameter sets whether the implicit
algoritm is used or not.
"""
struct CoboundaryMatrix{
    I,T<:Number,F,S<:AbstractCell,R<:ReducedMatrix,B<:Chain{T},C<:Chain{T},P
}
    filtration::F
    reduced::R
    buffer::B
    chain::C
    columns_to_reduce::Vector{S}
    columns_to_skip::Vector{S}
    apparent_pairs::P
end

function CoboundaryMatrix{I}(
    ::Type{T}, filtration, columns_to_reduce, columns_to_skip, apparent_pairs=nothing
) where {I,T}
    S = eltype(columns_to_reduce)
    C = simplex_type(filtration, dim(S) + 1)
    if I
        packed = apparent_pairs isa Union{_RipsApparentPairs,_RipsCoboundaryIndex} &&
            filtration isa EdgeCollapsedRips
        reduced = ReducedMatrix{C,T,S}(packed ? index_type(C) : C)
        buffer = Chain{T,S}()
    else
        reduced = ReducedMatrix{C,T,C}()
        buffer = Chain{T,C}()
    end
    sizehint!(reduced, length(columns_to_reduce))
    chain = Chain{T,C}()

    return CoboundaryMatrix{
        I,T,typeof(filtration),S,typeof(reduced),typeof(buffer),typeof(chain),
        typeof(apparent_pairs),
    }(
        filtration, reduced, buffer, chain, columns_to_reduce, columns_to_skip,
        apparent_pairs,
    )
end

field_type(::CoboundaryMatrix{<:Any,T}) where {T} = T
dim(cm::CoboundaryMatrix{<:Any,<:Any,<:Any,S}) where {S} = dim(S)

is_implicit(::CoboundaryMatrix{I}) where {I} = I
is_cohomology(::CoboundaryMatrix) = true
ordering(::CoboundaryMatrix) = Base.Order.Forward

_indexed_coboundary(::Nothing, filtration, simplex) = coboundary(filtration, simplex)

function coboundary(matrix::CoboundaryMatrix, simplex::AbstractCell)
    return _indexed_coboundary(matrix.apparent_pairs, matrix.filtration, simplex)
end

_implicit_facet(::Nothing, _) = nothing
_implicit_facet(matrix::CoboundaryMatrix, row) = _implicit_facet(matrix.apparent_pairs, row)

function _rips_column_range(::Type{C}, matrix, source, lo, hi, ::Val{Keep}) where {C,Keep}
    n = length(matrix.columns_to_reduce)
    faces = Iterators.flatten((
        view(matrix.columns_to_reduce, min(lo, n + 1):min(hi, n)),
        view(matrix.columns_to_skip, max(1, lo - n):max(0, hi - n)),
    ))
    to_reduce = C[]
    to_skip = C[]
    for simplex in columns_to_reduce(source, faces)
        if haskey(matrix.reduced, simplex)
            Keep && push!(to_skip, abs(simplex))
        else
            push!(to_reduce, abs(simplex))
        end
    end
    return to_reduce, to_skip
end

function _threaded_rips_columns(::Type{C}, matrix, source, n, keep_cleared) where {C}
    workers = min(8, 2Threads.nthreads())
    parts = Vector{Tuple{Vector{C},Vector{C}}}(undef, workers)
    Threads.@threads for i in 1:workers
        lo = ((i - 1) * n) ÷ workers + 1
        hi = (i * n) ÷ workers
        parts[i] = _rips_column_range(C, matrix, source, lo, hi, keep_cleared)
    end
    # The order of faces is part of assembly, including across the split
    # between the previous matrix's reduced and cleared columns.
    return reduce(vcat, first.(parts)), reduce(vcat, last.(parts))
end

_next_matrix_columns(source, faces, _) = columns_to_reduce(source, faces)

function _foreach_next_matrix_column(visit::F, source, faces, ::Type{C}) where {F,C}
    for simplex in _next_matrix_columns(source, faces, C)
        visit(simplex)
    end
    return nothing
end

function next_matrix(
        matrix::CoboundaryMatrix{I}, verbose, apparent=nothing,
        keep_cleared::Val{Keep}=Val(true),
    ) where {I,Keep}
    C = simplex_type(matrix.filtration, dim(matrix) + 1)
    source = isnothing(apparent) ? matrix.filtration : apparent
    n = length(matrix.columns_to_reduce) + length(matrix.columns_to_skip)
    if !verbose && Threads.nthreads() > 1 && n >= 12_000 &&
            matrix.filtration isa Rips{<:Any,<:Any,<:Matrix}
        new_to_reduce, new_to_skip = _threaded_rips_columns(C, matrix, source, n, keep_cleared)
        return CoboundaryMatrix{I}(
            field_type(matrix), matrix.filtration, new_to_reduce, new_to_skip, apparent
        )
    end
    new_to_reduce = C[]
    new_to_skip = C[]
    Keep && sizehint!(new_to_skip, length(matrix.reduced))

    if verbose
        progbar = ProgressUnknown("Assembling columns:")
    end
    faces = Iterators.flatten((matrix.columns_to_reduce, matrix.columns_to_skip))
    _foreach_next_matrix_column(source, faces, C) do simplex
        if haskey(matrix.reduced, simplex)
            Keep && push!(new_to_skip, abs(simplex))
        else
            push!(new_to_reduce, abs(simplex))
        end
        verbose && next!(
            progbar;
            showvalues=(
                ("cleared", length(new_to_skip)), ("to reduce", length(new_to_reduce))
            ),
        )
    end
    @prog_print verbose '\r'

    return CoboundaryMatrix{I}(
        field_type(matrix), matrix.filtration, new_to_reduce, new_to_skip, apparent
    )
end

"""
    BoundaryMatrix{I}

This `struct` is used to compute homology. The `I` parameter sets whether the implicit
algoritm is used or not.
"""
struct BoundaryMatrix{
    I,T<:Number,F,S<:AbstractCell,R<:ReducedMatrix,B<:Chain{T},C<:Chain{T}
}
    filtration::F
    reduced::R
    buffer::B
    chain::C
    columns_to_reduce::Vector{S}
end

function BoundaryMatrix{I}(::Type{T}, filtration, columns_to_reduce) where {I,T}
    if eltype(columns_to_reduce) === Any
        S = typeof(first(columns_to_reduce))
    else
        S = eltype(columns_to_reduce)
    end
    C = simplex_type(filtration, dim(S) - 1)

    columns = S[]
    foreach(columns_to_reduce) do c
        push!(columns, abs(c))
    end

    if !I
        reduced = ReducedMatrix{C,T,C}()
        buffer = Chain{T,C}()
    else
        reduced = ReducedMatrix{C,T,S}()
        buffer = Chain{T,S}()
    end
    sizehint!(reduced, length(columns))
    chain = Chain{T,C}()

    return BoundaryMatrix{
        I,T,typeof(filtration),S,typeof(reduced),typeof(buffer),typeof(chain)
    }(
        filtration, reduced, buffer, chain, columns
    )
end

field_type(::BoundaryMatrix{<:Any,T}) where {T} = T
dim(::BoundaryMatrix{<:Any,<:Any,<:Any,S}) where {S} = dim(S) - 1
ordering(::BoundaryMatrix) = Base.Order.Reverse
_implicit_facet(::BoundaryMatrix, _) = nothing

is_implicit(::BoundaryMatrix{I}) where {I} = I
is_cohomology(::BoundaryMatrix) = false

# The naming here is not ideal...
function coboundary(matrix::BoundaryMatrix, simplex::AbstractCell)
    return boundary(matrix.filtration, simplex)
end

"""
    initialize_coboundary!(matrix, column)

Initialize the column indexed by `column` by adding its (co)boundary to `matrix.chain`. This
is where the emergent pairs optimization gets triggered for implicit versions of the
algorithm.

"""
function initialize_coboundary!(matrix, column)
    empty!(matrix.chain)
    # Emergent pairs: we are looking for pairs of simplices (σ, τ) where σ is the youngest
    # facet of τ and τ is the oldest cofacet of σ. These pairs give birth to persistence
    # intervals with zero length and can be skipped.

    # This implementation of this optimization only works if (co)boundary simplices are
    # returned in the correct order and if the birth times of σ and τ are the same.
    emergent_check = emergent_pairs(matrix.filtration) && is_implicit(matrix)
    for cofacet in coboundary(matrix, column)
        if emergent_check && birth(cofacet) == birth(column)
            emergent_check = false
            if !haskey(matrix.reduced, cofacet) &&
                isnothing(_implicit_facet(matrix, cofacet))
                return ChainElement{typeof(cofacet),field_type(matrix)}(cofacet)
            end
        end
        push!(matrix.chain, cofacet)
    end
    if isempty(matrix.chain)
        return nothing
    else
        heapify!(matrix.chain, ordering(matrix))
        return heappop!(matrix.chain, ordering(matrix))
    end
end

"""
    add!(matrix, column, pivot)

Add already reduced column indexed by `column` multiplied by `-coefficient(pivot)` to
`matrix.chain`.

"""
function add!(matrix, column, pivot)
    return add!(Val(is_implicit(matrix)), matrix, column, pivot)
end
# Implicit version
function add!(::Val{true}, matrix, column, pivot)
    factor = -coefficient(pivot)
    for element in column
        for cofacet in coboundary(matrix, simplex(element))
            simplex(pivot) == cofacet && continue
            heappush!(
                matrix.chain, (cofacet, coefficient(element) * factor), ordering(matrix)
            )
        end
    end
    return append!(matrix.buffer, (s, c * factor) for (s, c) in column)
end
# Explicit version
function add!(::Val{false}, matrix, column, pivot)
    factor = -coefficient(pivot)
    for element in column
        # The pivot is not stored in the column, so there is no need to check for it.
        heappush!(matrix.chain, element * factor, ordering(matrix))
    end
end

"""
    finalize!(matrix, column, pivot)

After reduction is done, finalize the column by adding it to the reduced matrix.
"""
function finalize!(matrix, column, pivot)
    return finalize!(Val(is_implicit(matrix)), matrix, column, pivot)
end
# Implicit version
function finalize!(::Val{true}, matrix, column, pivot)
    push!(matrix.buffer, column)
    return matrix.reduced[simplex(pivot)] = clean!(
        matrix.buffer, ordering(matrix), inv(coefficient(pivot))
    )
end
# Explicit version
function finalize!(::Val{false}, matrix, column, pivot)
    return matrix.reduced[simplex(pivot)] = clean!(
        matrix.chain, ordering(matrix), inv(coefficient(pivot))
    )
end

"""
    reduce_column!(matrix, column_to_reduce)

Reduce `column_to_reduce` by repeatedly adding other columns to it. Once nothing more can be
added, `finalize!` the column.

"""
function reduce_column!(matrix, column_to_reduce)
    empty!(matrix.buffer)
    pivot = initialize_coboundary!(matrix, column_to_reduce)
    while !isnothing(pivot)
        column = matrix.reduced[pivot]
        if isempty(column)
            facet = _implicit_facet(matrix, simplex(pivot))
            isnothing(facet) && break
            add!(matrix, (ChainElement{typeof(facet),field_type(matrix)}(facet),), pivot)
        else
            add!(matrix, column, pivot)
        end
        pivot = heappop!(matrix.chain, ordering(matrix))
    end
    if !isnothing(pivot)
        finalize!(matrix, column_to_reduce, pivot)
    end

    return pivot
end

"""
    collect_cocycle!(matrix, pivot, reps)

Collect the representative (co)cycle.
"""
function collect_cocycle!(matrix, column, pivot)
    if is_cohomology(matrix)
        if !is_implicit(matrix)
            error("representative cocycles for explicit cohomology not supported")
        elseif isnothing(pivot)
            push!(matrix.buffer, column)
            return copy(clean!(matrix.buffer, ordering(matrix)))
        else
            return Chain(matrix.reduced[pivot])
        end
    else
        if is_implicit(matrix)
            heappush!(matrix.chain, pivot, ordering(matrix))
            return heapmove!(matrix.chain, ordering(matrix))
        else
            rep = Chain(matrix.reduced[pivot])
            push!(rep, pivot)
            return clean!(rep, ordering(matrix))
        end
    end
end

"""
    interval(matrix, column, pivot, cutoff, reps)

Construct a persistence interval.
"""
function interval(matrix, column, pivot, cutoff, reps)
    if is_cohomology(matrix)
        birth_simplex = column
        death_simplex = isnothing(pivot) ? nothing : simplex(pivot)
    elseif isnothing(pivot)
        # In homology, birth simplex is nothing when column is fully reduced.
        return nothing
    else
        birth_simplex, death_simplex = simplex(pivot), column
    end
    birth_time = Float64(birth(birth_simplex))
    death_time = isnothing(death_simplex) ? Inf : Float64(birth(death_simplex))
    if death_time - birth_time > cutoff
        if reps
            rep = (; representative=collect_cocycle!(matrix, column, pivot))
        else
            rep = NamedTuple()
        end
        meta = (; birth_simplex=birth_simplex, death_simplex=death_simplex, rep...)
        return PersistenceInterval(birth_time, death_time, meta)
    else
        return nothing
    end
end

"""
    handle_apparent_pairs!(matrix, intervals, cutoff, verbose, reps)

Handle apparent pair precomputation, if defined for `matrix.filtration`. Only does anything
for implicit cohomology. Resulting intervals (if any) are `push!`ed to `intervals`.
"""
function handle_apparent_pairs!(matrix, intervals, cutoff, verbose, reps)
    coho = Val(is_cohomology(matrix))
    impl = Val(is_implicit(matrix))
    return handle_apparent_pairs!(coho, impl, matrix, intervals, cutoff, verbose, reps)
end
# Implicit cohomology version
function handle_apparent_pairs!(
    ::Val{true}, ::Val{true}, matrix, intervals, cutoff, verbose, reps
)
    columns, apparent = find_apparent_pairs(
        matrix.filtration, matrix.columns_to_reduce, verbose
    )
    bulk_insert!(matrix.reduced, apparent)
    for (σ, τ) in apparent
        τ_elem = ChainElement{typeof(τ),field_type(matrix)}(τ)
        int = interval(matrix, σ, τ_elem, cutoff, reps)
        !isnothing(int) && push!(intervals, int)
    end
    return columns
end
# Other versions don't support this
function handle_apparent_pairs!(::Val, ::Val, matrix, _, _, _, _)
    return matrix.columns_to_reduce
end

# In a Rips filtration the first equal-grade cofacet is the oldest cofacet.
# It forms an apparent pair exactly when the input is its youngest facet.
function _apparent_cofacet(filtration, column)
    for cofacet in coboundary(filtration, column)
        birth(cofacet) == birth(column) || continue
        for facet in boundary(filtration, cofacet)
            isless(column, facet) && return nothing
            column == facet && return cofacet
        end
        return cofacet
    end
    return nothing
end

function _discover_apparent_pairs(filtration, columns::AbstractVector{S}) where {S}
    C = simplex_type(filtration, dim(S) + 1)
    matches = Vector{Union{Nothing,C}}(undef, length(columns))
    Threads.@threads for i in eachindex(columns)
        matches[i] = _apparent_cofacet(filtration, columns[i])
    end
    return matches
end

_apparent_batch_size(_, count) = count

_preclear_apparent_pairs!(matrix) =
    _preclear_apparent_pairs!(matrix, _discover_apparent_pairs, nothing, 0, false, true)

function _preclear_apparent_pairs!(matrix, discover, intervals, cutoff, reps, keep_paired)
    columns = matrix.columns_to_reduce
    isempty(columns) && return columns
    batch_size = _apparent_batch_size(discover, length(columns))
    keep = 0
    for lo in 1:batch_size:length(columns)
        batch = view(columns, lo:min(lo + batch_size - 1, length(columns)))
        matches = discover(matrix.filtration, batch)
        apparent = [(column, cofacet) for (column, cofacet) in zip(batch, matches) if cofacet !== nothing]
        bulk_insert!(matrix.reduced, apparent)
        if cutoff < 0
            for (column, cofacet) in apparent
                pivot = ChainElement{typeof(cofacet),field_type(matrix)}(cofacet)
                int = interval(matrix, column, pivot, cutoff, reps)
                isnothing(int) || push!(intervals, int)
            end
        end
        # Compact columns in place and retain paired faces if another matrix follows.
        for (column, cofacet) in zip(batch, matches)
            if cofacet === nothing
                keep += 1
                columns[keep] = column
            elseif keep_paired
                push!(matrix.columns_to_skip, column)
            end
        end
    end
    return resize!(columns, keep)
end

"""
    compute_intervals!(matrix, cutoff, verbose, reps)

Compute all intervals by fully reducing `matrix`.
"""
function compute_intervals!(matrix, cutoff, verbose, reps; discover_apparent=nothing, keep_paired=true)
    ###
    ### Set up output.
    ###
    intervals = PersistenceInterval[]

    ###
    ### Apparent pair stuff.
    ###
    columns = if isnothing(discover_apparent)
        handle_apparent_pairs!(matrix, intervals, cutoff, verbose, reps)
    else
        _preclear_apparent_pairs!(matrix, discover_apparent, intervals, cutoff, reps, keep_paired)
    end

    ###
    ### Interval computation.
    ###
    @prog_print(
        verbose,
        fmt_number(length(columns)),
        " ",
        simplex_name(eltype(columns)),
        " to reduce.",
    )
    # One-dimensional columns in cohomology are already sorted.
    if !is_cohomology(matrix) || dim(matrix) > 1
        sort_t = time_ns()
        sort!(columns; rev=is_cohomology(matrix))
        elapsed = round((time_ns() - sort_t) / 1e9; digits=3)
        @prog_println verbose " Sorted in " elapsed "s."
    else
        @prog_println verbose
    end

    if verbose
        progbar = Progress(length(columns); desc="Computing $(dim(matrix))d intervals... ")
    end
    for column in columns
        pivot = reduce_column!(matrix, column)
        int = interval(matrix, column, pivot, cutoff, reps)
        !isnothing(int) && push!(intervals, int)

        verbose && next!(progbar; showvalues=((:intervals, length(intervals)),))
    end

    diagram = PersistenceDiagram(
        sort!(intervals; by=persistence);
        threshold=Float64(threshold(matrix.filtration)),
        dim=dim(matrix),
        field=field_type(matrix),
        filtration=matrix.filtration,
    )
    return postprocess_diagram(matrix.filtration, diagram)
end

"""
    compute_death_simplices!(matrix::CoboundaryMatrix{true}, verbose, cutoff)

Fully reduce `matrix`, but only compute (homological) death simplices. Return all death
simplices up to the last that produces an interval with persistence greater than `cutoff`.

Used for assisted homology.
"""
function compute_death_simplices!(matrix::CoboundaryMatrix{true}, verbose, cutoff)
    columns, apparent = find_apparent_pairs(
        matrix.filtration, matrix.columns_to_reduce, verbose
    )
    bulk_insert!(matrix.reduced, apparent)
    deaths = simplex_type(matrix.filtration, dim(matrix) + 1)[]
    inf_births = simplex_type(matrix.filtration, dim(matrix))[]
    if isempty(columns)
        return deaths, inf_births
    else
        dim(matrix) > 1 && sort!(columns; rev=true)
        thresh = typemin(birth(first(columns)))
        for pair in apparent
            if birth(pair[2]) - birth(pair[1]) > cutoff
                thresh = max(thresh, birth(pair[2]))
            end
            push!(deaths, pair[2])
        end
        if verbose
            progbar = Progress(length(columns); desc="Precomputing columns...   ")
        end
        for column in columns
            pivot = reduce_column!(matrix, column)
            if !isnothing(pivot)
                if birth(pivot) - birth(column) > cutoff
                    thresh = max(thresh, birth(pivot))
                end
                push!(deaths, simplex(pivot))
            else
                push!(inf_births, column)
            end
            verbose && next!(progbar; showvalues=((:simplices, length(deaths)),))
        end
        return filter!(x -> birth(x) ≤ thresh, deaths), inf_births
    end
end
