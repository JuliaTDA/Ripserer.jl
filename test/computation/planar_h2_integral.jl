using Test
using Random
using TDARipserer

function full_integral_h2(points, squared_cutoff)
    adj = TDARipserer._planar_closed_graph(points, squared_cutoff)
    edges = TDARipserer._moore_extend(adj, [(i,) for i in eachindex(points)])
    triangles = TDARipserer._moore_extend(adj, edges)
    tetrahedra = TDARipserer._moore_extend(adj, triangles)
    rank2, _ = TDARipserer._integral_boundary(edges, triangles)
    rank3, orders = TDARipserer._integral_boundary(triangles, tetrahedra; smith=true)
    return (betti=length(triangles) - rank2 - rank3, torsion_orders=orders)
end

@testset "Integral second homology on closed planar grades" begin
    hex = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    cap = vcat(hex, [(0, 0)])
    delayed = vcat(hex, [(8, 3)])
    tied = vcat(hex, hex[1:2])
    nested = [
        (-147, 41), (-138, -48), (-70, -119), (-68, 125), (20, -148),
        (39, 154), (106, -83), (110, 97), (160, 11),
    ]
    trivial = (betti=0, torsion_orders=BigInt[])
    unit = (betti=1, torsion_orders=BigInt[])
    @test planar_h2_integral(hex; squared_cutoff=324) == unit
    @test planar_h2_integral(hex; squared_cutoff=400) == trivial
    @test planar_h2_integral(nested; squared_cutoff=72133) == (betti=2, torsion_orders=BigInt[])
    @test planar_h2_integral(cap; squared_cutoff=324) == trivial
    @test planar_h2_integral(delayed; squared_cutoff=332) == unit
    @test planar_h2_integral(delayed; squared_cutoff=333) == trivial
    @test planar_h2_integral(tied; squared_cutoff=324.0) == unit
    @test planar_h2_integral([(x // 3, y // 3) for (x, y) in hex]; squared_cutoff=36) == unit
    @test planar_h2_integral(Tuple{Int,Int}[]; squared_cutoff=0) == trivial
    @test planar_h2_integral([(i, 2i) for i in 1:300]; squared_cutoff=100) == trivial
    @test_throws ArgumentError planar_h2_integral(hex; squared_cutoff=-1)
    @test_throws ArgumentError planar_h2_integral(hex; squared_cutoff=NaN)
    @test_throws ArgumentError planar_h2_integral(hex; squared_cutoff=Inf)
    @test_throws ArgumentError planar_h2_integral([(0, -Inf)]; squared_cutoff=0)

    clouds = [hex, cap, delayed, tied, nested, reverse(nested),
              [(i, j) for i in 0:2 for j in 0:2], vcat(hex, [(x + 40, y) for (x, y) in hex])]
    rng = MersenneTwister(27146)
    for n in 6:10
        push!(clouds, [(rand(rng, -5:5), rand(rng, -5:5)) for _ in 1:n])
        push!(clouds, [(x + rand(rng, -1:1), y + rand(rng, -1:1)) for (x, y) in hex])
    end
    for cloud in clouds
        grades = unique(sum(abs2, p .- q) for p in cloud for q in cloud)
        @test all(t -> planar_h2_integral(cloud; squared_cutoff=t) == full_integral_h2(cloud, t), grades)
    end
end

@testset "Signed relation invariant factors" begin
    # Synthetic columns model two generators killed by relations of index
    # six. The hand-computed determinant detects lost signs or division by a
    # nonunit during integral reduction.
    relations = [Dict(1 => big(2), 2 => big(2)), Dict(1 => big(2), 2 => big(-1))]
    @test TDARipserer._integral_columns(2, relations; smith=true) == (2, BigInt[6])
    @test TDARipserer._integral_columns(1, [Dict(1 => big(2))]; smith=true) ==
          (1, BigInt[2])
end

@testset "Signed chain identities before Smith reduction" begin
    hex = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    clouds = [
        hex,
        [hex; [(8, 3)]],
        [(-147, 41), (-138, -48), (-70, -119), (-68, 125), (20, -148),
         (39, 154), (106, -83), (110, 97), (160, 11)],
    ]
    nonzero_relations = 0
    for cloud in clouds
        sites, scale = TDARipserer._planar_lattice(cloud)
        ranks, grades, ties = TDARipserer._planar_grades(sites)
        for (grade, value) in enumerate(grades)
            edges_left, d2, d3 = TDARipserer._h2_integral_chains(sites, ranks, ties, grade)
            nonzero_relations += length(d3)
            for column in d3
                product = zeros(BigInt, edges_left)
                for (triangle, coefficient) in column, (edge, weight) in d2[triangle]
                    product[edge] += coefficient * weight
                end
                @test all(iszero, product)
            end
            graph = TDARipserer._planar_closed_graph(cloud, value // scale^2)
            edges = TDARipserer._moore_extend(graph, [(i,) for i in eachindex(cloud)])
            triangles = TDARipserer._moore_extend(graph, edges)
            tetrahedra = TDARipserer._moore_extend(graph, triangles)
            cancelled_edges = length(edges) - edges_left
            cancelled_tetrahedra = length(triangles) - cancelled_edges - length(d2)
            @test first(TDARipserer._integral_boundary(edges, triangles)) ==
                  cancelled_edges + first(TDARipserer._integral_columns(edges_left, d2))
            @test first(TDARipserer._integral_boundary(triangles, tetrahedra)) ==
                  cancelled_tetrahedra + first(TDARipserer._integral_columns(length(d2), d3))
        end
    end
    @test nonzero_relations > 0
end
