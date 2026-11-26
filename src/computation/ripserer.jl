function _unpack_kwargs(;
    dim_max=1,
    cutoff=0,
    modulus=2,
    field=Mod{modulus},
    verbose=false,
    alg=:cohomology,
    reps=alg in (:homology, :involuted) ? (1:dim_max) : false,
    implicit=alg != :homology,
    # deprecated
    progress=nothing,
    field_type=nothing,
    #
    filtration_kwargs...,
)
    if !isnothing(progress)
        @warn "`progress` is deprecated. Use `verbose` instead" maxlog = 1
        verbose = progress
    end
    if !isnothing(field_type)
        @warn "`field_type` is deprecated. Use `field` instead" maxlog = 1
        field = field_type
    end
    ripserer_kwargs = (
        dim_max=dim_max,
        cutoff=cutoff,
        field=field,
        verbose=verbose,
        alg=alg,
        reps=reps,
        implicit=implicit,
    )

    return ripserer_kwargs, filtration_kwargs
end

"""
    ripserer(Type{<:AbstractFiltration}, args...; kwargs...)
    ripserer(filtration::AbstractFiltration; kwargs...)

Compute the persistent homology of a filtration. The filtration can be given as an
[`AbstractFiltration`](@ref) type, followed by its arguments, or as an initialized object
(see examples below). If only data is given, `Rips` is used by default.

Returns a `Vector` of [`PersistenceDiagram`](@ref)s with (`dim_max` + 1) elements. The
diagrams are sorted by dimension; the first element of the result is the 0-dimensional
diagram, and the last is the (`dim_max`)-dimensional diagram.

# Keyword Arguments

* `dim_max`: compute persistent homology up to this dimension. Defaults to `1`.

* `modulus`: compute persistent homology with coefficients in the prime field of integers
  mod `modulus`. Defaults to `2`.

* `field`: use this type of field of coefficients. Defaults to
  [`TDARipserer.Mod`](@ref)`{modulus}`.

* `threshold`: compute persistent homology up to diameter smaller than threshold. Note that
  this parameter is passed to the filtration constructor. When using low thresholds with
    Rips filtrations, consider setting `sparse=true` or, for Euclidean point clouds,
    `radius_graph=true` or `radius_graph=:auto`.

* `cutoff`: only keep intervals with `persistence(interval) > cutoff`. Defaults to `0`. When
  `cutoff < 0`, the result will also contain zero-length intervals.

* `reps`: if `true`, attach representative (co)cycles to persistence intervals. Can also be
  set to collection of integers to only find representatives in specified dimensions,
  e.g. `reps=1:2` will only find representatives in dimensions 1 and 2. This is useful for
  large filtrations (such as cubical) where calculating zero-dimensional representatives can
  be very slow. Defaults to `false` for cohomology and `1:dim_max` for homology.
  Representatives are wrapped in a [`Chain`](@ref).

* `verbose`: If `true`, show a verbose bar. Defaults to `false`.

* `alg`: select the algorithm used in computation. The options are:

  - `:cohomology`: Default algorithm. When `reps` is set, intervals are equipped
    with representative _co_cycles.

  - `:parallel_cohomology`: Experimental implicit Rips cohomology over F₂.
    Discover apparent pairs in H₂ and above across Julia threads before serial
    pivot reduction. Requires a nonnegative cutoff and no representatives in
    H₂ or above. Use `alg=:cohomology` for the default reduction.

  - `:reduced_rips`: Exact `H₀` and `H₁` barcodes over F₂ for a vector of 2D or 3D
    Euclidean points. Uses pointwise Float64 distances, which can differ from the
    matrix-based Euclidean distances by rounding. Supports nonnegative cutoffs,
    explicit thresholds, and birth/death simplices. Use with `reps=false` and
    `dim_max=0` or `dim_max=1`. See [Koyama et al.](https://arxiv.org/abs/2307.16333).

  - `:redzed`: RedZeD for dense, unweighted Rips filtrations over F₂. Uses
    Float64 grades with birth and death simplices. Requires finite positive
    off-diagonal distances and a nonnegative cutoff. See
    [Kapulkin and Kershaw (2026)](https://arxiv.org/abs/2606.06310).

  - `:cubical_union_find`: Fast vertex lower-star cubical barcodes on 2D and 3D
    arrays over F₂. Uses primal and dual union-find, with cohomology for
    3D H₁, representatives, and zero-persistence pairs. See
    [Le Breton et al. (2026)](https://arxiv.org/abs/2606.04801).

  - `:homology`: Significantly slower than `:cohomology`, but finds representative
    cycles. Does not find infinite intervals beyond dimension 0.

  - `:involuted`: Use cohomology result to compute representative cycles. Can be extremely
    efficient compared to `:homology`, especially with `Rips` filtrations. See [this
    paper](https://arxiv.org/abs/2105.03629) for more information.

* `implicit`: If `true`, an implicit reduction algorithm is used. Defaults to `true` for
  :cohomology and `:involuted`, and `false` for `:homology`. `implicit=false` is not
  recommended for `:cohomology` because it disables the emergent pairs optimization.

Other `kwargs...` are passed to the filtration.

# Examples

```jldoctest
julia> ts = range(0, 2π; length=20)[1:(end - 1)];

julia> X = [((2 + cos(θ)) * cos(φ), (2 + cos(θ)) * sin(φ), sin(θ)) for θ in ts for φ in ts];

julia> ripserer(X)
2-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 361-element 0-dimensional PersistenceDiagram
 362-element 1-dimensional PersistenceDiagram

julia> ripserer(EdgeCollapsedRips, X; modulus=7, threshold=2)
2-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 361-element 0-dimensional PersistenceDiagram
 362-element 1-dimensional PersistenceDiagram

julia> ripserer(Rips(X; threshold=1); alg=:involuted)
2-element Vector{TDAPersistenceDiagrams.PersistenceDiagram}:
 361-element 0-dimensional PersistenceDiagram
 362-element 1-dimensional PersistenceDiagram

```

"""
function ripserer(F::Type, args...; kwargs...)
    ripserer_kwargs, filtration_kwargs = _unpack_kwargs(; kwargs...)
    if ripserer_kwargs.alg === :reduced_rips
        return _reduced_rips(F, args...; ripserer_kwargs..., filtration_kwargs...)
    end
    start_time = time_ns()
    filtration = F(args...; verbose=ripserer_kwargs.verbose, filtration_kwargs...)
    return _ripserer(filtration, start_time; ripserer_kwargs...)
end

# Default: Rips
ripserer(dist; kwargs...) = ripserer(Rips, dist; kwargs...)

function ripserer(filtration::AbstractFiltration; kwargs...)
    ripserer_kwargs, other_kwargs = _unpack_kwargs(; kwargs...)
    if ripserer_kwargs.alg === :reduced_rips
        throw(ArgumentError("reduced Rips requires Euclidean point coordinates"))
    end
    start_time = time_ns()
    return _ripserer(filtration, start_time; ripserer_kwargs..., other_kwargs...)
end

_reps(reps::Bool, _) = reps
_reps(reps, dim) = dim in reps

function _ripserer(
    filtration::AbstractFiltration,
    start_time;
    dim_max,
    cutoff,
    field,
    verbose,
    alg,
    reps,
    implicit,
)
    if field <: Union{Signed,Unsigned,AbstractFloat}
        error("$field is not a field! Please try a differnet field type")
    end
    if alg === :redzed && filtration isa Rips
        nv(filtration) >= 2 && index_overflow_check(filtration, field, min(dim_max, nv(filtration) - 2))
    else
        index_overflow_check(filtration, field, dim_max)
    end
    result = _ripserer(
        Val(alg), filtration, cutoff, verbose, field, dim_max, reps, implicit
    )
    elapsed = round((time_ns() - start_time) / 1e9; digits=3)
    @prog_println verbose "Done. Time: " ProgressMeter.durationstring(elapsed)

    return result
end

function _ripserer(
    ::Val{:cohomology}, filtration, cutoff, verbose, field, dim_max, reps, implicit
)
    return _cohomology(filtration, cutoff, verbose, field, dim_max, reps, implicit, false)
end

function _ripserer(
    ::Val{:parallel_cohomology}, filtration::AbstractFiltration, cutoff, verbose,
    field, dim_max, reps, implicit,
)
    filtration isa Union{Rips,EdgeCollapsedRips} ||
        throw(ArgumentError("parallel cohomology requires Rips or EdgeCollapsedRips"))
    field === Mod{2} && implicit && cutoff >= 0 ||
        throw(ArgumentError("parallel cohomology requires implicit F₂ reduction and cutoff ≥ 0"))
    any(d -> _reps(reps, d), 2:dim_max) &&
        throw(ArgumentError("parallel cohomology does not support H₂ or higher representatives"))
    return _cohomology(filtration, cutoff, verbose, field, dim_max, reps, implicit, true)
end

_terminal_rips_pairs(::AbstractFiltration) = nothing

function _cohomology(filtration, cutoff, verbose, field, dim_max, reps, implicit, parallel)
    result = PersistenceDiagram[]
    zeroth, to_reduce, to_skip = zeroth_intervals(
        filtration, cutoff, verbose, field, _reps(reps, 0); h0_only=iszero(dim_max)
    )
    push!(result, zeroth)
    if dim_max > 0
        # Only omit pairs in the final dimension. Earlier columns are needed
        # as faces when assembling the next coboundary matrix.
        apparent = if !parallel && implicit && field === Mod{2} && cutoff >= 0 &&
            !_reps(reps, dim_max) && !isempty(to_reduce)
            _terminal_rips_pairs(filtration)
        end
        if !isnothing(apparent) && dim_max == 1
            filter!(c -> !_implicit_pair(apparent, c), to_reduce)
        end
        matrix = CoboundaryMatrix{implicit}(
            field, filtration, to_reduce, to_skip, dim_max == 1 ? apparent : nothing
        )
        for dim in 1:dim_max
            diagram = compute_intervals!(matrix, cutoff, verbose, _reps(reps, dim);
                parallel_apparent=parallel && dim >= 2)
            push!(result, diagram)
            if dim < dim_max
                matrix = next_matrix(
                    matrix, verbose, dim + 1 == dim_max ? apparent : nothing
                )
            end
        end
    end
    return result
end

function _ripserer(
    ::Val{:homology}, filtration, cutoff, verbose, field, dim_max, reps, implicit
)
    result = PersistenceDiagram[]
    zeroth, to_reduce, to_skip = zeroth_intervals(
        filtration, cutoff, verbose, field, _reps(reps, 0); h0_only=iszero(dim_max)
    )
    push!(result, zeroth)
    if dim_max > 0
        simplices = columns_to_reduce(filtration, Iterators.flatten((to_reduce, to_skip)))
        for dim in 1:dim_max
            matrix = BoundaryMatrix{implicit}(field, filtration, simplices)
            push!(result, compute_intervals!(matrix, cutoff, verbose, _reps(reps, dim)))
            if dim < dim_max
                simplices = columns_to_reduce(filtration, simplices)
            end
        end
    end
    return result
end

function _ripserer(
    ::Val{:involuted}, filtration, cutoff, verbose, field, dim_max, reps, implicit
)
    result = PersistenceDiagram[]
    zeroth, to_reduce, to_skip = zeroth_intervals(
        filtration, cutoff, verbose, field, _reps(reps, 0); h0_only=iszero(dim_max)
    )
    push!(result, zeroth)
    if dim_max > 0
        comatrix = CoboundaryMatrix{true}(field, filtration, to_reduce, to_skip)
        for dim in 1:dim_max
            columns, inf_births = compute_death_simplices!(comatrix, verbose, cutoff)
            matrix = BoundaryMatrix{implicit}(field, filtration, columns)
            diagram = compute_intervals!(matrix, cutoff, verbose, _reps(reps, dim))
            for birth_simplex in inf_births
                push!(
                    diagram.intervals,
                    interval(comatrix, birth_simplex, nothing, 0, _reps(reps, dim)),
                )
            end
            push!(result, diagram)
            if dim < dim_max
                comatrix = next_matrix(comatrix, verbose)
            end
        end
    end
    return result
end

function _ripserer(::Val{A}, args...) where {A}
    return throw(ArgumentError("unsupported alg=$A"))
end
