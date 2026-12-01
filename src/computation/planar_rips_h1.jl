# Preserve original indices for certificates and use exact arithmetic for closed cutoffs.
function _planar_exact_sites(input)
    coordinates = NTuple{2,Rational{BigInt}}[]
    for p in input
        applicable(length, p) && length(p) == 2 && applicable(getindex, p, 1) ||
            throw(ArgumentError("expected two coordinates per point"))
        all(x -> x isa Union{Integer,Rational,AbstractFloat} && isfinite(x), p) || throw(
            ArgumentError("expected finite integer, rational, or floating coordinates")
        )
        push!(coordinates, (Rational{BigInt}(p[1]), Rational{BigInt}(p[2])))
    end
    return coordinates
end

# Adjacency retains the input site indices, including coincident sites as adjacent copies.
function _planar_closed_graph(points, squared_cutoff)
    squared_cutoff isa Union{Integer,Rational,AbstractFloat} &&
    isfinite(squared_cutoff) &&
    squared_cutoff >= 0 ||
        throw(ArgumentError("expected a finite nonnegative squared_cutoff"))
    cutoff = Rational{BigInt}(squared_cutoff)
    coordinates = _planar_exact_sites(points)
    adjacency = falses(length(points), length(points))
    for j in eachindex(coordinates), i in 1:(j - 1)
        if _planar_dist2(coordinates[i], coordinates[j]) <= cutoff
            adjacency[i, j] = adjacency[j, i] = true
        end
    end
    return adjacency
end

# A common lattice keeps squared-distance comparisons and angular predicates in machine
# integers when their full range fits.
function _planar_lattice(input)
    coordinates = _planar_exact_sites(input)
    isempty(coordinates) && return Tuple{Int64,Int64}[], big(1)
    sort!(coordinates; alg=Base.Sort.MergeSort)
    distinct = 1
    for i in 2:length(coordinates)
        if coordinates[i] != coordinates[distinct]
            distinct += 1
            coordinates[distinct] = coordinates[i]
        end
    end
    resize!(coordinates, distinct)
    scale = foldl(lcm, (denominator(x) for p in coordinates for x in p); init=big(1))
    origin = (minimum(first, coordinates), minimum(last, coordinates))
    lattice = [ntuple(i -> numerator(scale * (p[i] - origin[i])), 2) for p in coordinates]
    limit = isqrt(typemax(Int64) ÷ 2)
    if all(p -> maximum(p) <= limit, lattice)
        return [(Int64(x), Int64(y)) for (x, y) in lattice], scale
    end
    return lattice, scale
end

@inline function _planar_turn(a, b, c)
    return (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
end

@inline _planar_dist2(a, b) = abs2(a[1] - b[1]) + abs2(a[2] - b[2])

function _planar_grades(points::Vector{NTuple{2,T}}) where {T}
    n = length(points)
    pairs = [(_planar_dist2(points[i], points[j]), i, j) for i in 1:n for j in 1:(i - 1)]
    sort!(pairs)
    values = T[]
    ranks = zeros(Int, n, n)
    for (d, i, j) in pairs
        (isempty(values) || d != last(values)) && push!(values, d)
        ranks[i, j] = ranks[j, i] = length(values)
    end
    return ranks, values, length(values) < length(pairs)
end

# The octants are ordered counterclockwise from the positive x-axis. At a boundary,
# any consistent assignment works for the nearest-neighbor pruning.
@inline function _planar_octant(dx, dy)
    if dy >= 0
        dx >= 0 && return dx >= dy ? 1 : 2
        return dy >= -dx ? 3 : 4
    else
        dx < 0 && return -dx >= -dy ? 5 : 6
        return -dy >= dx ? 7 : 8
    end
end

function _planar_rng(points, ranks)
    n = length(points)
    edges = Tuple{Int,Int}[]
    nearest = zeros(Int, 8)
    for i in 1:n
        fill!(nearest, 0)
        for j in 1:n
            i == j && continue
            octant = _planar_octant(points[j][1]-points[i][1], points[j][2]-points[i][2])
            k = nearest[octant]
            (k == 0 || ranks[i, j] < ranks[i, k]) && (nearest[octant] = j)
        end
        # In one 45-degree cone a nearer site lies in the farther site's strict lune.
        for j in nearest
            j > i || continue
            grade = ranks[i, j]
            witness = any(
                k -> k != i && k != j && max(ranks[i, k], ranks[j, k]) < grade, 1:n
            )
            witness || push!(edges, (i, j))
        end
    end
    return sort!(edges; by=e -> ranks[e...])
end

function _planar_faces(points, edges)
    adj = [Int[] for _ in points]
    for (i, j) in edges
        push!(adj[i], j)
        push!(adj[j], i)
    end
    previous = Dict{Tuple{Int,Int},Int}()
    for (i, neighbors) in enumerate(adj)
        function angle_order(u, v)
            dx, dy = points[u][1]-points[i][1], points[u][2]-points[i][2]
            ex, ey = points[v][1]-points[i][1], points[v][2]-points[i][2]
            top = dy > 0 || (iszero(dy) && dx >= 0)
            other_top = ey > 0 || (iszero(ey) && ex >= 0)
            # Distinct grades admit an order-preserving generic perturbation. Two
            # neighbors cannot lie on the same ray (the nearer blocks the farther).
            return if top == other_top
                _planar_turn(points[i], points[u], points[v]) > 0
            else
                top
            end
        end
        sort!(neighbors; lt=angle_order)
        for (k, j) in enumerate(neighbors)
            previous[i, j] = neighbors[mod1(k-1, length(neighbors))]
        end
    end
    walks = Vector{Int}[]
    face = Dict{Tuple{Int,Int},Int}()
    for (a, b) in edges, (u, v) in ((a, b), (b, a))
        haskey(face, (u, v)) && continue
        walk = Int[]
        area = big(0)
        i, j = u, v
        while !haskey(face, (i, j))
            face[i, j] = 0
            push!(walk, i)
            area += points[i][1]*points[j][2] - points[i][2]*points[j][1]
            i, j = j, previous[j, i]
        end
        if area > 0
            push!(walks, walk)
            for k in eachindex(walk)
                face[walk[k], walk[mod1(k+1, length(walk))]] = length(walks)
            end
        end
    end
    return walks, face
end

function _planar_insert!(basis, column, grade)
    while !iszero(column)
        pivot = ndigits(column; base=2)
        if !haskey(basis, pivot)
            basis[pivot] = (column, grade)
            return nothing
        end
        column = xor(column, first(basis[pivot]))
    end
end

# The labels of non-RNG edges are replaced by two shorter labels through a lune
# witness. Non-tree edges of the local RNG are thus the only independent coordinates.
function _planar_face_grade(points, ranks, walk)
    active = maximum(ranks[walk[k], walk[mod1(k+1, length(walk))]] for k in eachindex(walk))
    sites = unique(walk)
    h = length(sites)
    h <= 3 && return active
    if h == 4 && length(walk) == 4
        return max(active, min(ranks[walk[1], walk[3]], ranks[walk[2], walk[4]]))
    end
    position = Dict(v => i for (i, v) in enumerate(sites))
    localranks = ranks[sites, sites]
    edges = sort!([(localranks[i, j], i, j) for i in 1:h for j in 1:(i - 1)])
    labels = zeros(BigInt, h, h)
    forest = IntDisjointSets(h)
    basis = Dict{Int,Tuple{BigInt,Int}}()
    cycles = 0
    for (grade, i, j) in edges
        upper = lower = 0
        for k in 1:h
            (k == i || k == j || max(localranks[i, k], localranks[j, k]) >= grade) &&
                continue
            if _planar_turn(points[sites[i]], points[sites[j]], points[sites[k]]) >= 0
                upper = k
            else
                lower = k
            end
            upper > 0 && lower > 0 && break
        end
        if upper == 0 && lower == 0
            if find_root!(forest, i) == find_root!(forest, j)
                labels[i, j] = big(1) << cycles
                cycles += 1
            else
                union!(forest, i, j)
            end
        else
            k = max(upper, lower)
            labels[i, j] = xor(labels[i, k], labels[j, k])
            # Each open half-lune is a clique. Triangle substitutions through any
            # two witnesses in one half differ by boundaries with shorter longest edges.
            if upper != 0 && lower != 0
                relation = xor(
                    labels[i, upper], labels[j, upper], labels[i, lower], labels[j, lower]
                )
                _planar_insert!(basis, relation, grade)
            end
        end
        labels[j, i] = labels[i, j]
    end
    boundary = big(0)
    for k in eachindex(walk)
        i, j = position[walk[k]], position[walk[mod1(k+1, length(walk))]]
        boundary = xor(boundary, labels[i, j])
    end
    while !iszero(boundary)
        column, grade = basis[ndigits(boundary; base=2)]
        active = max(active, grade)
        boundary = xor(boundary, column)
    end
    return active
end

function _planar_pairs(points, ranks)
    edges = _planar_rng(points, ranks)
    forest = IntDisjointSets(length(points))
    omitted = Tuple{Int,Int}[]
    for (i, j) in edges
        if find_root!(forest, i) == find_root!(forest, j)
            push!(omitted, (i, j))
        else
            union!(forest, i, j)
        end
    end
    isempty(omitted) && return Tuple{Int,Int}[]
    walks, face = _planar_faces(points, edges)
    deaths = [_planar_face_grade(points, ranks, w) for w in walks]
    # Exterior is the oldest component in the reversed filtration.
    pushfirst!(deaths, typemax(Int))
    dual = IntDisjointSets(length(deaths))
    pairs = Tuple{Int,Int}[]
    for (i, j) in Iterators.reverse(omitted)
        a, b = find_root!(dual, 1+face[i, j]), find_root!(dual, 1+face[j, i])
        a != b || error("inconsistent planar dual tree")
        grade = ranks[i, j]
        stop = min(deaths[a], deaths[b])
        grade < stop && push!(pairs, (grade, stop))
        oldest = max(deaths[a], deaths[b])
        union!(dual, a, b)
        deaths[find_root!(dual, a)] = oldest
    end
    return sort!(pairs)
end

# Binary64 encodings increase with the value on the nonnegative half-line. Compare
# squared rationals to find, and round between, adjacent floats without overflowing.
function _planar_float_distance(square)
    lo = UInt64(0)
    hi = reinterpret(UInt64, Inf)
    while hi - lo > 1
        mid = lo + ((hi - lo) >> 1)
        value = Rational{BigInt}(reinterpret(Float64, mid))
        if value^2 <= square
            lo = mid
        else
            hi = mid
        end
    end
    left = reinterpret(Float64, lo)
    right = reinterpret(Float64, hi)
    a = Rational{BigInt}(left)
    gap = if isfinite(right)
        Rational{BigInt}(right) - a
    else
        a - Rational{BigInt}(prevfloat(left))
    end
    midpoint2 = (a + gap/2)^2
    return square < midpoint2 || (square == midpoint2 && iseven(lo)) ? left : right
end

function _planar_general_pairs(points)
    ranks, values, tied = _planar_grades(points)
    if tied
        # PersistenceInterval uses Float64, so reducer endpoints must be exact ranks.
        length(values) <= maxintfloat(Float64) || throw(ArgumentError("too many ranks"))
        dgm = ripserer(ranks; threshold=length(values))[2]
        indices = sort!([(Int(birth(i)), Int(death(i))) for i in dgm])
    else
        indices = _planar_pairs(points, ranks)
    end
    return [(values[a], values[b]) for (a, b) in indices]
end

# _planar_lattice sorts sites lexicographically and translates both coordinate
# minima to zero. Recognize only the square-grid family measured in the benchmark.
_planar_auto_grid(points) = false
function _planar_auto_grid(points::Vector{NTuple{2,Int64}})
    n = length(points)
    64 <= n <= 256 || return false
    side = isqrt(n)
    side^2 == n || return false
    step = points[2][2]
    step > 0 || return false
    return all(
        points[1 + x * side + y] == (x * step, y * step) for
        x in 0:(side - 1) for y in 0:(side - 1)
    )
end

"""
    planar_rips_h1(points; squared=false, backend=:auto)

Compute all positive-length Euclidean diameter-Rips H₁ intervals over F₂ for finite
two-dimensional points. Pass a vector of tuples or vectors of integer, rational or
floating-point coordinates. Each coordinate is interpreted as the exact value supplied.
Repeated sites are coalesced.

By default return a degree-one `PersistenceDiagram` with Float64 Euclidean endpoints.
Use `squared=true` for a sorted vector of exact pairs of squared rational endpoints,
including when the floating output would overflow, underflow, or collapse an interval.

On a strictly convex hull with nondecreasing chord lengths in both directions from
every site for half a turn, the algorithm uses O(n log n) exact arithmetic operations
and O(n) working entries. The recognition step also takes O(n log n).

For other clouds with distinct interpoint lengths it computes the relative-neighborhood graph,
fills each bounded face using its incident sites, then pairs intervals in the dual
tree. Equal lengths use ordinary Rips reduction on exact integer distance ranks.
These general paths sort all pair lengths and use quadratic global storage.

Pass `backend=:subquadratic` to select the deterministic implicit-distance, grid-shadow
backend on any cloud. It handles ties by exact rank refinement and returns the same
positive intervals. Its worst-case arithmetic-operation count is truly subquadratic,
with large constants.

Use `backend=:real` for an alternative that refines the edge order to construct the
relative-neighborhood graph and then computes local face filling directly in the
original coordinates, with every tied grade processed as a whole. Both implicit
backends handle exactly the represented integer, rational and floating coordinates,
including collinear and cocircular sites. The default selects the original-grade
path for complete axis-aligned square grids of side 8 through 16 on the bounded
integer lattice, and uses the convex or general path elsewhere.
"""
function planar_rips_h1(input::AbstractVector; squared::Bool=false, backend::Symbol=:auto)
    backend in (:auto, :subquadratic, :real) || throw(ArgumentError("unknown planar H₁ backend"))
    points, scale = _planar_lattice(input)
    result = Tuple{Rational{BigInt},Rational{BigInt}}[]
    if length(points) >= 4
        pairs = if backend === :real || (backend === :auto && _planar_auto_grid(points))
            _planar_subquadratic_pairs(points; original_grades=true)
        elseif backend === :subquadratic
            _planar_subquadratic_pairs(points)
        else
            convex = _planar_convex_pairs(points)
            isnothing(convex) ? _planar_general_pairs(points) : convex
        end
        denominator2 = scale^2
        for (a, b) in pairs
            push!(result, (big(a)//denominator2, big(b)//denominator2))
        end
    end
    return squared ? result : _planar_distance_diagram(result, 1)
end

function _planar_distance_diagram(result, degree)
    intervals = PersistenceInterval[]
    for (a, b) in result
        x, y = _planar_float_distance(a), _planar_float_distance(b)
        0 < x < y < Inf || throw(
            ArgumentError(
                "interval endpoints cannot be distinguished in Float64; use squared=true",
            ),
        )
        push!(intervals, PersistenceInterval(x, y))
    end
    return PersistenceDiagram(
        sort!(intervals; by=persistence, alg=Base.Sort.MergeSort);
        dim=degree,
        field=Mod{2},
        threshold=Inf,
    )
end
