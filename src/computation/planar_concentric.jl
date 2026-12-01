function _concentric_layers(input, center, squared_cutoff)
    squared_cutoff isa Union{Integer,Rational,AbstractFloat} &&
    isfinite(squared_cutoff) && squared_cutoff >= 0 ||
        throw(ArgumentError("expected a finite nonnegative squared_cutoff"))
    origin = only(_planar_exact_sites((center,)))
    points = _planar_exact_sites(input)
    layers = Dict{Rational{BigInt},Vector{Int}}()
    for (i, point) in enumerate(points)
        radius_squared = _planar_dist2(point, origin)
        push!(get!(() -> Int[], layers, radius_squared), i)
    end
    radii = sort!(collect(keys(layers)))
    return points, Rational{BigInt}(squared_cutoff), radii, [layers[r] for r in radii]
end

function _concentric_low_cutoff(radii, cutoff, closed)
    precedes = closed ? (<) : (<=)
    precedes(cutoff, radii[1] + radii[2]) || return false
    for i in 3:length(radii)
        inner, outer = radii[i - 2], radii[i]
        # cutoff ≤ (√outer - √inner)² iff delta ≥ 2√(inner * outer).
        delta = inner + outer - cutoff
        if delta < 0 || !precedes(4 * inner * outer, delta^2)
            return false
        end
    end
    return true
end

function _concentric_separated(inner, outer)
    # inner/outer ≤ 2 - √3, where inner and outer are already squared.
    return (2 * outer - inner)^2 >= 3 * outer^2
end

function _concentric_criterion(points, radii, cutoff, closed; all_scales=false)
    isempty(radii) && return :empty
    iszero(cutoff) && return :zero_cutoff
    iszero(first(radii)) && return nothing
    length(radii) == 1 && return :single_circle
    if all_scales && length(radii) == 2 && _concentric_separated(radii...)
        return :separated_two_circles
    end
    _concentric_low_cutoff(radii, cutoff, closed) && return :radial_gap
    # At a closed-cutoff boundary the strict result still applies if the
    # closed and strict graphs at the requested cutoff coincide.
    if closed && _concentric_low_cutoff(radii, cutoff, false)
        tied = any(
            _planar_dist2(points[i], points[j]) == cutoff
            for j in eachindex(points) for i in 1:(j - 1)
        )
        tied || return :radial_gap
    end
    return nothing
end

function _concentric_adjacency(points, cutoff, closed)
    precedes = closed ? (<=) : (<)
    adjacency = falses(length(points), length(points))
    for j in eachindex(points), i in 1:(j - 1)
        if precedes(_planar_dist2(points[i], points[j]), cutoff)
            adjacency[i, j] = adjacency[j, i] = true
        end
    end
    return adjacency
end

"""
    planar_concentric_wedge_type(points; center=(0, 0), squared_cutoff, closed=true)

Certify that every component of a planar diameter-Rips complex is homotopy
equivalent to a finite wedge of positive-dimensional spheres. A contractible
component is allowed. Return a named tuple containing the sufficient
`criterion`, the sorted `squared_radii`, the original input labels in each
of those `layers`, and the original input labels in each of the `components`.
Return `nothing` when no criterion applies. The certificate gives wedge
existence and leaves the sphere multiplicities unspecified.

The center, points and nonnegative squared cutoff accept finite integers,
rationals and floating-point values. The algorithm groups points by their
exact supplied squared radii. Set `closed=false` to exclude edges tied at
the cutoff. The empty cloud and the zero cutoff are always certified.

At positive cutoff a single positive radius is sufficient. For two positive
radii `s < R`, the ratio bound `s/R ≤ √(2 - √3)` certifies every cutoff.
For any number of positive radii `s₁ < s₂ < …`, the radial-gap test requires
`r² ≤ s₁² + s₂²` and `r ≤ sᵢ - sᵢ₋₂` for every `i ≥ 3`, where `r` is
the diameter cutoff. For closed complexes this test allows equality only
when no pair distance equals the cutoff.
"""
function planar_concentric_wedge_type(
    input::AbstractVector; center=(0, 0), squared_cutoff, closed::Bool=true
)
    points, cutoff, squared_radii, layers = _concentric_layers(input, center, squared_cutoff)
    criterion = _concentric_criterion(points, squared_radii, cutoff, closed; all_scales=true)
    isnothing(criterion) && return nothing
    adjacency = _concentric_adjacency(points, cutoff, closed)
    components = isempty(points) ? Vector{Int}[] : connected_components(SimpleGraph(adjacency))
    return (; criterion, squared_radii, layers, components=sort!.(components))
end

function _concentric_integral_group(adjacency, degree)
    trivial = (betti=0, torsion_orders=BigInt[])
    size(adjacency, 1) <= degree && return trivial
    faces = [(i,) for i in axes(adjacency, 1)]
    for _ in 1:(degree - 1)
        faces = _moore_extend(adjacency, faces)
        isempty(faces) && return trivial
    end
    cofaces = _moore_extend(adjacency, faces)
    rank, _ = _integral_boundary(faces, cofaces)
    # The degree boundary image is free, so the torsion of its kernel
    # modulo the next image equals the torsion of the next cokernel.
    next_rank, orders = _integral_boundary(
        cofaces, _moore_extend(adjacency, cofaces); smith=true
    )
    return (betti=length(cofaces) - rank - next_rank, torsion_orders=orders)
end

"""
    planar_concentric_homology(points; center=(0, 0), squared_cutoff, degree, closed=true)

Compute the integral homology of the planar diameter-Rips complex in integer
`degree ≥ 2`. Return `(betti, torsion_orders)`, combining all components.
Return `nothing` when the reduction to the innermost circle cannot be certified.

For positive radii the radial-gap test in [`planar_concentric_wedge_type`](@ref)
certifies that inclusion of the innermost layer induces an integral homology
isomorphism in these degrees. The single-circle case is also supported. The
two-circle all-cutoff wedge criterion alone gives no such inclusion guarantee.
The empty cloud and the zero cutoff give the trivial group.

The computation forms simplicial boundaries only on the innermost layer.
Its cost can grow rapidly with the size and density of that layer and the
requested degree. Exact coordinate and cutoff conventions match
[`planar_concentric_wedge_type`](@ref).
"""
function planar_concentric_homology(
    input::AbstractVector; center=(0, 0), squared_cutoff, degree, closed::Bool=true
)
    degree isa Integer && degree >= 2 || throw(ArgumentError("expected integer degree ≥ 2"))
    points, cutoff, radii, layers = _concentric_layers(input, center, squared_cutoff)
    criterion = _concentric_criterion(points, radii, cutoff, closed)
    isnothing(criterion) && return nothing
    trivial = (betti=0, torsion_orders=BigInt[])
    criterion in (:empty, :zero_cutoff) && return trivial

    inner = unique(points[first(layers)])
    length(inner) <= degree && return trivial
    adjacency = _concentric_adjacency(inner, cutoff, closed)
    core = _moore_core(adjacency, collect(eachindex(inner)))
    return _concentric_integral_group(adjacency[core, core], degree)
end
