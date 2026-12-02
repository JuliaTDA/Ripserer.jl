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
    with representative _co_cycles. Implicit F₂ Rips reduction can use packed
    cofacet enumeration and apparent pairs in the last dimension.

  - `:parallel_cohomology`: Experimental implicit Rips cohomology over F₂.
    Reduce disconnected components of an edge-collapsed graph independently,
    retaining global simplex IDs. When reducing a whole graph, discover
    apparent pairs in H₂ and above across Julia threads before serial pivot
    reduction. The packed terminal path discovers its own apparent pairs on
    dense Rips matrices and sufficiently dense sparse graphs.
    Requires a nonnegative cutoff and no representatives in H₂ or above.
    Use `alg=:cohomology` for the default reduction.

  - `:cuda_cohomology`: Hybrid implicit cohomology over F₂. Discovers apparent
    pairs on an NVIDIA GPU and computes H₀ and the remaining reduction on the CPU.
    Supports Rips (including sparse and edge-collapsed Rips) and 2D or 3D Cubical
    filtrations. Load `CUDA` first on Julia 1.9 or newer. Input and returned
    diagrams are on the host. Supports cutoffs and representative cocycles.

  - `:reduced_rips`: Exact Euclidean barcodes over F₂ without a dense distance matrix.
    Use `dim_max=0` for points with 1 to 16 coordinates or `dim_max=1` for 2D or 3D
    points. Uses pointwise Float64 distances, which can differ from the matrix-based
    Euclidean distances by rounding. Supports nonnegative cutoffs, explicit thresholds,
    and birth/death simplices. Use with `reps=false`. See
    [Koyama et al.](https://arxiv.org/abs/2307.16333) for the H₁ reduction.

  - `:redzed`: RedZeD for dense, unweighted Rips filtrations over F₂. Uses
    Float64 grades with birth and death simplices. Requires finite positive
    off-diagonal distances and a nonnegative cutoff. See
    [Kapulkin and Kershaw (2026)](https://arxiv.org/abs/2606.06310).

  - `:cubical_union_find`: Fast vertex lower-star cubical barcodes on 2D and 3D
    arrays over F₂. In 2D, local lower-star tables remove zero pairs before
    the primal and dual sweeps. In 3D, primal and dual union-find clear paired cells before
    reducing the remaining 3D H₁ cohomology. The larger-grid reduction projects
    apparent pairs with at most one remaining cofacet and uses a bit tree for
    the working column. Calls with `Cubical` and a 3D floating-point array can
    use a lossless byte encoding for integer grades. The returned filtration
    retains the original grade type and decodes its cubemap on first access.
    The general cohomology algorithm
    handles representative and zero-persistence requests and explicit 3D H₁
    reduction. Tied grades can select different birth and death cubes. See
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
    if F === Cubical && ripserer_kwargs.alg === :cubical_union_find && length(args) == 1
        result = _try_image_cubical(args[1], ripserer_kwargs, filtration_kwargs)
        result === nothing || return _report_ripserer_time(result, start_time, ripserer_kwargs.verbose)
        result = _try_byte_cubical(args[1], ripserer_kwargs, filtration_kwargs)
        result === nothing || return _report_ripserer_time(result, start_time, ripserer_kwargs.verbose)
        result = _try_ranked_cubical(args[1], ripserer_kwargs, filtration_kwargs)
        result === nothing || return _report_ripserer_time(result, start_time, ripserer_kwargs.verbose)
        # Compile the generic reduction when it is selected. Its other
        # specializations need not be in the packed volume's package image.
        return Base.inferencebarrier(_ripserer_from_input)(
            F, args, start_time, ripserer_kwargs, filtration_kwargs
        )
    end
    return _ripserer_from_input(F, args, start_time, ripserer_kwargs, filtration_kwargs)
end

@inline function _ripserer_from_input(F, args, start_time, options, kwargs)
    filtration = F(args...; verbose=options.verbose, kwargs...)
    return _ripserer(filtration, start_time; options...)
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
    elseif alg === :cohomology && implicit && field === Mod{2} && dim_max == 2 &&
            _can_reduce_alpha_dually(filtration, cutoff, verbose, _reps(reps, 2))
        # The dual graph uses tetrahedron indices without coefficient bits.
        index_overflow_check(filtration, field, 1)
    else
        index_overflow_check(filtration, field, dim_max)
    end
    result = _ripserer(
        Val(alg), filtration, cutoff, verbose, field, dim_max, reps, implicit
    )
    return _report_ripserer_time(result, start_time, verbose)
end

function _report_ripserer_time(result, start_time, verbose)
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
    if filtration isa EdgeCollapsedRips && Threads.nthreads() > 1 && !verbose && dim_max > 0
        components = _component_cohomology(filtration, cutoff, field, dim_max, reps)
        isnothing(components) || return components
    end
    return _cohomology(filtration, cutoff, verbose, field, dim_max, reps, implicit, true)
end

_terminal_rips_pairs(::AbstractFiltration, _) = nothing
_initial_alpha_context(_, _, default) = default
_terminal_alpha_diagram(_, _, _, _) = nothing
_can_reduce_alpha_dually(_, _, _, _) = false
_try_ranked_alpha_h1!(_, _, _, _, _, _) = false
_try_ranked_alpha_highdim!(_, _, _, _, _, _) = false

function _ripserer(
    ::Val{:cuda_cohomology}, filtration::AbstractFiltration, cutoff, verbose,
    field, dim_max, reps, implicit,
)
    filtration isa Union{Rips,EdgeCollapsedRips,Cubical{2},Cubical{3}} ||
        throw(ArgumentError("CUDA cohomology requires Rips, EdgeCollapsedRips, or 2D/3D Cubical"))
    field === Mod{2} && implicit ||
        throw(ArgumentError("CUDA cohomology requires implicit F₂ reduction"))
    dim_max >= 0 || throw(ArgumentError("dim_max must be nonnegative"))
    @static if VERSION < v"1.9"
        throw(ArgumentError("CUDA cohomology requires Julia 1.9 or newer"))
    else
        ext = Base.get_extension(@__MODULE__, :TDARipsererCUDAExt)
        isnothing(ext) && throw(ArgumentError("load CUDA with `using CUDA` before selecting CUDA cohomology"))
        return _cuda_cohomology(filtration, cutoff, verbose, field, dim_max, reps)
    end
end

function _cuda_cohomology end

function _cohomology(
    filtration, cutoff, verbose, field, dim_max, reps, implicit, parallel;
    discover_apparent=nothing,
)
    result = PersistenceDiagram[]
    zeroth, to_reduce, to_skip = zeroth_intervals(
        filtration, cutoff, verbose, field, _reps(reps, 0); h0_only=iszero(dim_max)
    )
    push!(result, zeroth)
    if dim_max > 0
        # Only omit pairs in the final dimension. Earlier columns are needed
        # as faces when assembling the next coboundary matrix.
        apparent = if isnothing(discover_apparent) && implicit && field === Mod{2} && cutoff >= 0 &&
            !_reps(reps, dim_max) && !isempty(to_reduce)
            _terminal_rips_pairs(filtration, parallel)
        end
        intermediate = if !parallel && !verbose && dim_max > 1 &&
                filtration isa EdgeCollapsedRips
            _rips_coboundary_index(apparent)
        end
        if !isnothing(apparent) && dim_max == 1
            filter!(c -> !_implicit_pair(apparent, c), to_reduce)
        end
        context = dim_max == 1 ? apparent : intermediate
        if implicit && field === Mod{2} && !verbose && !parallel
            _try_ranked_alpha_h1!(result, filtration, to_reduce, cutoff, dim_max, reps) &&
                return result
            _try_ranked_alpha_highdim!(result, filtration, to_reduce, cutoff, dim_max, reps) &&
                return result
            context = _initial_alpha_context(filtration, to_reduce, context)
        end
        matrix = CoboundaryMatrix{implicit}(field, filtration, to_reduce, to_skip, context)
        for dim in 1:dim_max
            discover = if parallel && dim >= 2 && isnothing(matrix.apparent_pairs)
                _discover_apparent_pairs
            else
                discover_apparent
            end
            diagram = compute_intervals!(matrix, cutoff, verbose, _reps(reps, dim);
                discover_apparent=discover, keep_paired=dim < dim_max)
            push!(result, diagram)
            if dim < dim_max
                terminal = dim + 1 == dim_max
                if terminal
                    top = _terminal_alpha_diagram(matrix, cutoff, verbose, _reps(reps, dim_max))
                    if top !== nothing
                        push!(result, top)
                        break
                    end
                end
                matrix = next_matrix(
                    matrix, verbose, terminal ? apparent : intermediate, Val(!terminal)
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
