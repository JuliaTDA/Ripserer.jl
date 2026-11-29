using TDARipserer, Test
import AbstractAlgebra as AA

const OneLoop = Base.get_extension(TDARipserer, :TDARipsererAbstractAlgebraExt)

# Direct finite-field reduction of ordinary columns from an explicitly constructed cover.
function rank_mod_prime(columns, p)
    basis = Dict{Int,Dict{Int,Int}}()
    for original in columns
        column = Dict(i => mod(c, p) for (i, c) in original if !iszero(mod(c, p)))
        while !isempty(column)
            pivot = maximum(keys(column))
            if !haskey(basis, pivot)
                inv = invmod(column[pivot], p)
                basis[pivot] = Dict(i => mod(v*inv, p) for (i, v) in column)
                break
            end
            coeff = column[pivot]
            for (i, b) in basis[pivot]
                value = mod(get(column, i, 0)-coeff*b, p)
                iszero(value) ? delete!(column, i) : (column[i] = value)
            end
        end
    end
    return length(basis)
end

function lift_columns(graph, heights, sheets)
    n = size(graph, 1)
    lifted = falses(sheets*n, sheets*n)
    for i in 1:n, j in (i + 1):n
        graph[i, j] || continue
        for k in 0:(sheets - 1)
            u = k*n+i
            v = Int(mod(k+heights[i, j], sheets))*n+j
            lifted[u, v] = lifted[v, u] = true
        end
    end
    triangles = Dict{NTuple{3,Int},Int}()
    tetrahedra = NTuple{4,Int}[]
    for a in 1:(sheets * n), b in (a + 1):(sheets * n)
        lifted[a, b] || continue
        for c in (b + 1):(sheets * n)
            lifted[a, c] && lifted[b, c] || continue
            triangles[(a, b, c)] = length(triangles)+1
            for d in (c + 1):(sheets * n)
                lifted[a, d] &&
                    lifted[b, d] &&
                    lifted[c, d] &&
                    push!(tetrahedra, (a, b, c, d))
            end
        end
    end
    return [
        [
            (triangles[(b, c, d)], 1),
            (triangles[(a, c, d)], -1),
            (triangles[(a, b, d)], 1),
            (triangles[(a, b, c)], -1),
        ] for (a, b, c, d) in tetrahedra
    ]
end

@testset "Laurent determinantal ideals" begin
    R, t = AA.polynomial_ring(AA.ZZ, :t)
    cyclic = [(2, BigInt[1, 1, 1]), (0, BigInt[-1, 1]), (0, BigInt[2, 1]), (5, BigInt[])]
    for (data, (p, coeff)) in zip(
        ([2 t^2+t+1], reshape([t-1], 1, 1), reshape([t+2], 1, 1), reshape([5], 1, 1)),
        cyclic,
    )
        out = OneLoop.boundary_decision(AA.matrix(R, data))
        @test out.rank == 1
        @test out.obstruction == (characteristic=big(p), coefficients=coeff)
    end
    for (data, rank) in
        (([2 3], 1), ([2 t+2], 1), ([2 2t+1], 1), ([2 3 0; 0 2 3], 2), ([0 0], 0))
        @test OneLoop.boundary_decision(AA.matrix(R, data)) ==
            (rank=rank, obstruction=nothing)
    end
    mixed = AA.matrix(R, [t^3 0 0; 1+t 2t^2 t^2+t+1])
    @test OneLoop.boundary_decision(mixed) ==
        (rank=2, obstruction=(characteristic=big(2), coefficients=BigInt[1, 1, 1]))
    # The rank drop of [2, 1+t+t²] is invisible at t=1 in characteristic two,
    # but visible over F₄ or in the ordinary threefold cyclic cover.
    for (n, expected) in ((1, (1, 1)), (3, (1, 3)))
        columns = Vector{Tuple{Int,Int}}[]
        for i in 1:n
            push!(columns, [(i, 2)])
            counts = zeros(Int, n)
            for step in 0:2
                counts[mod1(i+step, n)] += 1
            end
            push!(columns, [(j, counts[j]) for j in 1:n if counts[j]>0])
        end
        @test (rank_mod_prime(columns, 2), rank_mod_prime(columns, 3)) == expected
    end
end

@testset "Ordinary covers of planar examples" begin
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    for width in (2, 3)
        points = [(100*x+j, 100*y+2j) for j in 0:(width - 1) for (x, y) in square]
        graph = TDARipserer._planar_closed_graph(points, 1100^2)
        edges = TDARipserer._moore_extend(graph, [(i,) for i in eachindex(points)])
        triangles = TDARipserer._moore_extend(graph, edges)
        tetrahedra = TDARipserer._moore_extend(graph, triangles)
        heights = OneLoop.primitive_cocycle(length(points), edges, triangles)
        @test foldl(gcd, heights; init=big(0)) == 1
        @test all(heights[a, b]+heights[b, c]==heights[a, c] for (a, b, c) in triangles)
        matrix = OneLoop.twisted_third(heights, triangles, tetrahedra)
        @test !isempty(tetrahedra)
        @test any(
            AA.degree(matrix[i, j])>0 for i in 1:size(matrix, 1) for j in 1:size(matrix, 2)
        )
        result = OneLoop.boundary_decision(matrix)
        @test isnothing(result.obstruction)
        cover = lift_columns(graph, heights, 3)
        @test rank_mod_prime(cover, 2) == rank_mod_prime(cover, 3) == 3*result.rank
        classified = only(planar_one_loop_type(points; squared_cutoff=1100^2))
        @test classified.is_wedge &&
            classified.decomposition == (circles=1, two_spheres=0, three_spheres=0)
        @test classified.dimension_certificate == :octahedron_free
    end
end

@testset "One-loop component decisions" begin
    s1 = [(0, 0), (1, 0), (1, 1), (0, 1)]
    loop, point = planar_one_loop_type(vcat(s1, [(6, 4)]); squared_cutoff=1)
    @test loop.first_betti == 1 && loop.vertices == 1:4 && loop.is_wedge
    @test point.first_betti == 0 && point.vertices == [5] && isnothing(point.is_wedge)
    cross2 = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    cross3 = [(10, 0), (7, 7), (0, 10), (-7, 7), (-10, 0), (-7, -7), (0, -10), (7, -7)]
    for (sphere, cutoff, b2, b3) in ((cross2, 324, 1, 0), (cross3, 350, 0, 1))
        sites = vcat(sphere, [(28, 0), (46, 0), (46, 18), (28, 18)])
        c = only(planar_one_loop_type(sites; squared_cutoff=cutoff))
        @test c.dimension_certificate == :folded_dimension &&
            !isnothing(c.induced_octahedron)
        @test c.is_wedge && c.decomposition == (circles=1, two_spheres=b2, three_spheres=b3)
    end
    cross4 = [
        (100, 0),
        (81, 59),
        (31, 95),
        (-31, 95),
        (-81, 59),
        (-100, 0),
        (-81, -59),
        (-31, -95),
        (31, -95),
        (81, -59),
    ]
    sites = vcat(cross4, [(290, 0), (480, 0), (480, 190), (290, 190)])
    c = only(planar_one_loop_type(sites; squared_cutoff=37500))
    @test c.first_betti == 1 && !isnothing(c.induced_octahedron)
    @test isnothing(c.dimension_certificate) &&
        isnothing(c.is_wedge) &&
        isnothing(c.decomposition)
    @test isempty(planar_one_loop_type(Tuple{Int,Int}[]; squared_cutoff=0))
    @test_throws ArgumentError planar_one_loop_type(s1; squared_cutoff=-1)
end
