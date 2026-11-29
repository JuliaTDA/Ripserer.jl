module TDARipsererAbstractAlgebraExt
import AbstractAlgebra as AA
import TDARipserer as TDA

# Multiplication by a power of t is invertible in the Laurent ring. All stored matrix
# entries are ordinary polynomials after shifting columns; no negative powers are needed.
function remove_t_power(poly)
    iszero(poly) && return poly
    exponent = 0
    while iszero(AA.coeff(poly, exponent))
        exponent += 1
    end
    return AA.shift_right(poly, exponent)
end

function unit_monomial(poly)
    iszero(poly) && return false
    return abs(AA.leading_coefficient(poly)) == 1 && AA.degree(remove_t_power(poly)) == 0
end

function prime_divisors(value)
    primes = BigInt[]
    candidate = big(2)
    while candidate^2 <= value
        if iszero(rem(value, candidate))
            push!(primes, candidate)
            while iszero(rem(value, candidate))
                value ÷= candidate
            end
        end
        candidate = candidate == 2 ? big(3) : candidate + 2
    end
    value > 1 && push!(primes, value)
    return primes
end

coefficient_vector(f) = [AA.coeff(f, i) for i in 0:AA.degree(f)]
function denominator_lcm(f)
    return foldl(lcm, (denominator(c) for c in coefficient_vector(f)); init=big(1))
end

# The integer multiple of the rational gcd is an integral combination of the minors.
# Once the rational gcd is 1, only primes dividing that integer can still obstruct it.
function ideal_obstruction(polys)
    isempty(polys) && error("positive rank requires a nonzero maximal minor")
    rationals, _ = AA.polynomial_ring(AA.QQ, :t)
    divisor = zero(rationals)
    multiple = big(1)
    for f in polys
        rational_poly = rationals(coefficient_vector(f))
        divisor, a, b = AA.gcdx(divisor, rational_poly)
        multiple = lcm(denominator_lcm(a * inv(multiple // big(1))), denominator_lcm(b))
        isone(divisor) && break
    end
    if AA.degree(divisor) > 0
        scale = denominator_lcm(divisor)
        coeffs = [numerator(scale * c) for c in coefficient_vector(divisor)]
        return (characteristic=big(0), coefficients=coeffs)
    end
    for p in prime_divisors(multiple)
        field = AA.GF(p; check=false) # Trial division above proved p is prime.
        ring, _ = AA.polynomial_ring(field, :t)
        reduced_gcd = zero(ring)
        for f in polys
            image = ring([field(c) for c in coefficient_vector(f)])
            reduced_gcd = gcd(reduced_gcd, remove_t_power(image))
            isone(reduced_gcd) && break
        end
        if !isone(reduced_gcd)
            return (
                characteristic=p,
                coefficients=[AA.lift(c) for c in coefficient_vector(reduced_gcd)],
            )
        end
    end
    return nothing
end

# Stream k-subsets in increasing lexicographic order. A successful callback stops early.
function any_subset(f, n, k)
    selected = collect(1:k)
    while true
        f(selected) && return true
        i = k
        while i >= 1 && selected[i] == n - k + i
            i -= 1
        end
        iszero(i) && return false
        selected[i] += 1
        for j in (i + 1):k
            selected[j] = selected[j - 1] + 1
        end
    end
end

# Clear Laurent-unit pivots. Scaling another row by the pivot keeps every operation
# invertible over Z[t,t⁻¹] and keeps the new entries in the polynomial subring.
function split_units(matrix)
    pivots = 0
    while true
        rows, cols = size(matrix)
        pivot_row = pivot_col = 0
        for j in 1:cols
            for i in 1:rows
                if unit_monomial(matrix[i, j])
                    pivot_row, pivot_col = i, j
                    break
                end
            end
            !iszero(pivot_row) && break
        end
        iszero(pivot_row) && return pivots, matrix
        remaining_rows = [i for i in 1:rows if i != pivot_row]
        remaining_cols = [j for j in 1:cols if j != pivot_col]
        next = matrix[remaining_rows, remaining_cols]
        pivot = matrix[pivot_row, pivot_col]
        for (ii, i) in enumerate(remaining_rows)
            factor = matrix[i, pivot_col]
            iszero(factor) && continue
            for (jj, j) in enumerate(remaining_cols)
                next[ii, jj] = pivot * matrix[i, j] - factor * matrix[pivot_row, j]
            end
        end
        matrix = next
        pivots += 1
    end
end

function boundary_decision(matrix)
    units, reduced = split_units(matrix)
    rank = AA.rank(reduced)
    iszero(rank) && return (rank=units, obstruction=nothing)
    ring = AA.base_ring(reduced)
    minors = typeof(zero(ring))[]
    has_unit = any_subset(size(reduced, 1), rank) do rows
        any_subset(size(reduced, 2), rank) do cols
            minor = remove_t_power(AA.det(reduced[rows, cols]))
            if !iszero(minor)
                unit_monomial(minor) && return true
                push!(minors, minor)
            end
            return false
        end
    end
    return (rank=units + rank, obstruction=has_unit ? nothing : ideal_obstruction(minors))
end

# Gauge the tree edges to zero, then compute a primitive integral cochain on the
# chords by imposing the signed triangle equations and clearing rational denominators.
function primitive_cocycle(n, edges, triangles)
    forest = TDA.IntDisjointSets(n)
    chords = zeros(Int, n, n)
    count = 0
    for (a, b) in edges
        if TDA.find_root!(forest, a) == TDA.find_root!(forest, b)
            count += 1
            chords[a, b] = count
        else
            TDA.union!(forest, a, b)
        end
    end
    equations = AA.zero_matrix(AA.QQ, length(triangles), count)
    for (row, (a, b, c)) in enumerate(triangles)
        for (u, v, sign) in ((a, b, 1), (b, c, 1), (a, c, -1))
            col = chords[u, v]
            !iszero(col) && (equations[row, col] = sign)
        end
    end
    dimension, kernel = AA.nullspace(equations)
    dimension == 1 || error("expected rank one for the integral first cohomology")
    solution = [kernel[i, 1] for i in 1:count]
    scale = foldl(lcm, denominator.(solution); init=big(1))
    integral = [numerator(scale * x) for x in solution]
    content = foldl(gcd, integral; init=big(0))
    return map(col -> iszero(col) ? big(0) : integral[col] ÷ content, chords)
end

function twisted_third(heights, triangles, tetrahedra)
    ring, t = AA.polynomial_ring(AA.ZZ, :t)
    matrix = AA.zero_matrix(ring, length(triangles), length(tetrahedra))
    index = Dict(face => i for (i, face) in enumerate(triangles))
    for (j, (a, b, c, d)) in enumerate(tetrahedra)
        winding = heights[a, b]
        scale = t^Int(max(-winding, 0))
        matrix[index[(b, c, d)], j] = t^Int(max(winding, 0))
        matrix[index[(a, c, d)], j] = -scale
        matrix[index[(a, b, d)], j] = scale
        matrix[index[(a, b, c)], j] = -scale
    end
    return matrix
end

function classify(adjacency, vertices)
    _, first_betti = TDA._wedge_h01(adjacency, vertices)
    octahedron = TDA._planar_octahedron(adjacency, vertices)
    certificate = isnothing(octahedron) ? :octahedron_free : nothing
    obstruction = decomposition = is_wedge = nothing
    if first_betti == 1
        sites = isnothing(octahedron) ? vertices : TDA._moore_core(adjacency, vertices)
        graph = adjacency[sites, sites]
        edges = TDA._moore_extend(graph, [(i,) for i in eachindex(sites)])
        triangles = TDA._moore_extend(graph, edges)
        tetrahedra = TDA._moore_extend(graph, triangles)
        if isnothing(certificate)
            has_five_clique = any(tetrahedra) do face
                return any(v -> all(u -> graph[u, v], face), (last(face) + 1):length(sites))
            end
            !has_five_clique && (certificate = :folded_dimension)
        end
        if !isnothing(certificate)
            if !isempty(tetrahedra)
                heights = primitive_cocycle(length(sites), edges, triangles)
                obstruction =
                    boundary_decision(twisted_third(heights, triangles, tetrahedra)).obstruction
            end
            is_wedge = isnothing(obstruction)
            if is_wedge
                four_simplices = TDA._moore_extend(graph, tetrahedra)
                rank_three, _ = TDA._integral_boundary(triangles, tetrahedra)
                rank_four, _ = TDA._integral_boundary(tetrahedra, four_simplices)
                rank_two = length(edges) - length(sites)
                decomposition = (
                    circles=1,
                    two_spheres=length(triangles)-rank_two-rank_three,
                    three_spheres=length(tetrahedra)-rank_three-rank_four,
                )
            end
        end
    end
    return (;
        vertices,
        first_betti,
        induced_octahedron=octahedron,
        dimension_certificate=certificate,
        is_wedge,
        decomposition,
        obstruction,
    )
end

function TDA.planar_one_loop_type(points::AbstractVector; squared_cutoff)
    adjacency = TDA._planar_closed_graph(points, squared_cutoff)
    components = if isempty(points)
        Vector{Int}[]
    else
        TDA.connected_components(TDA.SimpleGraph(adjacency))
    end
    return [classify(adjacency, vertices) for vertices in components]
end

end
