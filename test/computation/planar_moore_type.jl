using LinearAlgebra, Random, TDARipserer, Test

function index_sets(n, k)
    return [
        [i for i in 1:n if !iszero(mask & (1 << (i - 1)))] for
        mask in 0:((1 << n) - 1) if count_ones(mask) == k
    ]
end

# Determinantal divisors give an independent exact Smith oracle on small matrices.
function minors_diagonal(matrix)
    m, n = size(matrix)
    diagonal = BigInt[]
    previous = big(1)
    for k in 1:min(m, n)
        divisor = big(0)
        for rows in index_sets(m, k), columns in index_sets(n, k)
            minor = det(Rational{BigInt}.(matrix[rows, columns]))
            divisor = gcd(divisor, abs(numerator(minor)))
        end
        iszero(divisor) && break
        push!(diagonal, divisor ÷ previous)
        previous = divisor
    end
    return diagonal
end

function skeleton(facets, ::Val{N}) where {N}
    faces = Set{NTuple{N,Int}}()
    for facet in facets, indices in index_sets(length(facet), N)
        push!(faces, Tuple(sort!([facet[i] for i in indices])))
    end
    return sort!(collect(faces))
end

function from_facets(facets)
    vertices, edges, triangles, tetrahedra, four_simplices = ntuple(
        k -> skeleton(facets, Val(k)), 5
    )
    return TDARipserer._moore_decomposition(
        triangles, tetrahedra, four_simplices, length(edges) - length(vertices) + 1
    )
end

function valid_octahedron(points, cutoff, witness)
    length(unique(vcat(collect.(witness)...))) == 6 || return false
    for (i, first_pair) in enumerate(witness), (j, second_pair) in enumerate(witness)
        for u in first_pair, v in second_pair
            u == v && continue
            (sum(abs2, points[u] .- points[v]) <= cutoff) == (i != j) || return false
        end
    end
    return true
end

@testset "Integer pivots and invariant factors" begin
    rng = MersenneTwister(27080)
    n = big(2)^90
    fixtures = Matrix{BigInt}[
        [6 0; 0 10],
        [4 4 -2; 2 -6 8; 0 10 8],
        [-6 0 0; 0 9 0],
        [n 0; 0 6n],
        [4 -2; -8 4],
        zeros(Int, 0, 3),
        zeros(Int, 3, 0),
        zeros(Int, 3, 4),
    ]
    for _ in 1:48
        push!(fixtures, big.(rand(rng, -7:7, rand(rng, 1:4), rand(rng, 1:4))))
    end
    for matrix in fixtures
        expected = minors_diagonal(matrix)
        @test TDARipserer._integer_diagonal!(copy(matrix); smith=true) == expected
        @test length(TDARipserer._integer_diagonal!(copy(matrix); smith=false)) ==
            length(expected)
    end
end

@testset "Signed simplicial torsion and fourth boundaries" begin
    # The 10 triangles form the six-vertex RP² triangulation. Its two cones share this
    # base and present the suspension. Its H₂ torsion must survive as a Smith factor.
    projective = [
        (1, 2, 3),
        (1, 2, 4),
        (1, 3, 5),
        (1, 4, 6),
        (1, 5, 6),
        (2, 3, 6),
        (2, 4, 5),
        (2, 5, 6),
        (3, 4, 5),
        (3, 4, 6),
    ]
    @test length(skeleton(projective, Val(2))) == 15
    suspended = [(tri..., apex) for tri in projective for apex in (7, 8)]
    @test from_facets(suspended) == (two_spheres=0, three_spheres=0, moore_orders=BigInt[2])
    sphere2 = index_sets(4, 3)
    sphere3 = index_sets(5, 4)
    @test from_facets(sphere2) == (two_spheres=1, three_spheres=0, moore_orders=BigInt[])
    @test from_facets(sphere3) == (two_spheres=0, three_spheres=1, moore_orders=BigInt[])
    # Wedge the suspension with a copy of itself at vertex 1, then with both spheres.
    shifted(f, offset) = Tuple(i == 1 ? 1 : i + offset for i in f)
    wedge = vcat(
        suspended,
        [shifted(f, 7) for f in suspended],
        [shifted(f, 14) for f in sphere2],
        [shifted(f, 17) for f in sphere3],
    )
    @test from_facets(wedge) == (two_spheres=1, three_spheres=1, moore_orders=BigInt[2, 2])
    @test from_facets([(1, 2, 3, 4, 5, 6)]) ==
        (two_spheres=0, three_spheres=0, moore_orders=BigInt[])
    # Raw tetrahedra of the actual 3×3 planar cloud at squared cutoff 5 have many
    # three-cycles. Rank ∂₄ must be subtracted even though the component is contractible.
    grid = [(x, y) for x in 0:2 for y in 0:2]
    graph = TDARipserer._planar_closed_graph(vec(grid), 5)
    edges = TDARipserer._moore_extend(graph, [(i,) for i in 1:9])
    triangles = TDARipserer._moore_extend(graph, edges)
    tetrahedra = TDARipserer._moore_extend(graph, triangles)
    four_simplices = TDARipserer._moore_extend(graph, tetrahedra)
    @test first(TDARipserer._integral_boundary(tetrahedra, four_simplices)) == 41
    @test TDARipserer._moore_decomposition(
        triangles, tetrahedra, four_simplices, length(edges)-8
    ) == (two_spheres=0, three_spheres=0, moore_orders=BigInt[])
end

@testset "Planar components and original-site diagnostics" begin
    trivial = (two_spheres=0, three_spheres=0, moore_orders=BigInt[])
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    loop = only(planar_moore_type(square; squared_cutoff=1))
    @test loop.first_betti == 1 &&
        isnothing(loop.induced_octahedron) &&
        isnothing(loop.decomposition)
    @test only(planar_moore_type(square; squared_cutoff=2)).decomposition == trivial
    # These two actual planar flag complexes have no dominated sites. In the second
    # example the 14 triangles give two independent tetrahedron boundaries.
    uncollapsed = [
        ([(4, 6), (4, 3), (9, 4), (5, 0), (3, 5), (8, 0), (10, 2), (8, 7)], 29, 0),
        ([(5, 7), (1, 3), (6, 6), (6, 5), (4, 1), (2, 9), (0, 4), (1, 8)], 33, 2),
    ]
    for (sites, cutoff, tetrahedron_count) in uncollapsed
        graph = TDARipserer._planar_closed_graph(sites, cutoff)
        @test TDARipserer._moore_core(graph, collect(eachindex(sites))) == eachindex(sites)
        tetrahedra = [
            v for v in index_sets(8, 4) if all(graph[i, j] for i in v for j in v if i < j)
        ]
        @test length(tetrahedra) == tetrahedron_count
        @test only(planar_moore_type(sites; squared_cutoff=cutoff)).decomposition == trivial
    end
    hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    octagon = [(10, 0), (7, 7), (0, 10), (-7, 7), (-10, 0), (-7, -7), (0, -10), (7, -7)]
    for (sites, cutoff) in ((hexagon, 324), (octagon, 350), (vcat(hexagon, [(0, 0)]), 324))
        result = only(planar_moore_type(sites; squared_cutoff=cutoff))
        @test isnothing(result.decomposition) && result.first_betti == 0
        @test valid_octahedron(sites, cutoff, result.induced_octahedron)
    end
    # Both hypotheses fail in the same connected component.
    attached = vcat(hexagon, [(28, 0), (46, 0), (46, 18), (28, 18)])
    both = only(planar_moore_type(attached; squared_cutoff=324))
    @test both.first_betti == 1 && isnothing(both.decomposition)
    @test valid_octahedron(attached, 324, both.induced_octahedron)
    mixed = planar_moore_type(vcat(square, [(7, 0), (7, 0), (8, 0)]); squared_cutoff=1)
    @test [c.vertices for c in mixed] == [1:4, 5:7]
    @test isnothing(mixed[1].decomposition) && mixed[2].decomposition == trivial
    @test isempty(planar_moore_type(Tuple{Int,Int}[]; squared_cutoff=0))
    @test length(planar_moore_type([(0.1, 0), (0.0, 0)]; squared_cutoff=1//100)) == 2
    @test length(
        planar_moore_type([(0.1, 0), (0.0, 0)]; squared_cutoff=Rational{BigInt}(0.1)^2)
    ) == 1
    @test only(
        planar_moore_type(
            [(typemin(Int), 0), (typemax(Int), 0)]; squared_cutoff=(big(2)^64-1)^2
        ),
    ).decomposition == trivial
    @test only(planar_moore_type([(i, 0) for i in 1:100]; squared_cutoff=100^2)).decomposition == trivial
    for points in ([(Inf, 0)], [(1, 2, 3)], [missing])
        @test_throws ArgumentError planar_moore_type(points; squared_cutoff=1)
    end
    for cutoff in (-1, NaN, Inf)
        @test_throws ArgumentError planar_moore_type(square; squared_cutoff=cutoff)
    end
end
