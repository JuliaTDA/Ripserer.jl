using Compat
using Distances
using TDARipserer
using SparseArrays
using Random
using StaticArrays
using Suppressor
using Test

using TDARipserer:
    distances, births, adjacency_matrix, edges, nv, unsafe_simplex, ChainElement, Chain

include("../testdatasets.jl")
include("interfacetest.jl")

@testset "distances" begin
    for points in (
        [(0, 0), (0, 1), (1, 1), (1, 0)],
        [SVector(0, 0), SVector(0, 1), SVector(1, 1), SVector(1, 0)],
    )
        @test distances(points) ≈ [0 1 √2 1; 1 0 1 √2; √2 1 0 1; 1 √2 1 0]
        @test distances(points, Cityblock()) == [0 1 2 1; 1 0 1 2; 2 1 0 1; 1 2 1 0]
    end
end

@testset "Static point coordinates own their matrix" begin
    for T in (Float32, Float64)
        points = [SVector{3,T}(-zero(T), T(Inf), one(T)), SVector{3,T}(T(NaN), T(2), T(3))]
        matrix = TDARipserer.to_matrix(points)
        @test isequal(matrix, T[-0.0 NaN; Inf 2; 1 3])
        matrix[1, 1] = one(T)
        @test isequal(points[1][1], -zero(T))
    end
    @test size(TDARipserer.to_matrix(fill(SVector{0,Float64}(), 2))) == (0, 2)
    @test_throws BoundsError TDARipserer.to_matrix(SVector{3,Float64}[])
end

@testset "Rips points constructor, sparse=false" begin
    filtration = Rips([(sin(x), cos(x)) for x in range(0, 2π; length=101)[1:(end - 1)]])
    adj = adjacency_matrix(filtration)
    @test all(x -> x > 0, adj[i, j] for i in 1:100 for j in (i + 1):100)
    @test eltype(edges(filtration)) === Simplex{1,Float64,Int}

    filtration = Rips{Int32}([
        (sin(x), cos(x)) for x in range(0.0f0, 2.0f0π; length=101)[1:(end - 1)]
    ])
    adj = adjacency_matrix(filtration)
    @test !issparse(adj)
    @test all(x -> x > 0, adj[i, j] for i in 1:100 for j in (i + 1):100)
    @test eltype(edges(filtration)) === Simplex{1,Float32,Int32}
end

@testset "Rips points constructor, sparse=true" begin
    filtration = Rips(
        [(sin(x), cos(x)) for x in range(0, 2π; length=101)[1:(end - 1)]];
        threshold=0.1,
        sparse=true,
    )
    adj = adjacency_matrix(filtration)
    @test issparse(adj)
    @test maximum(adj) ≤ 0.1
    @test maximum(adj) ≤ threshold(filtration)
end

@testset "Sparse cofacets with a partially stored diagonal" begin
    f = Rips(sparse([0 1 1; 1 1 1; 1 1 0]))
    edge = simplex(f, Val(1), (3, 2))
    @test vertices(only(TDARipserer.coboundary(f, edge))) == (3, 2, 1)
    @test isempty(TDARipserer.coboundary(f, edge, Val(false)))
    vertex = simplex(f, Val(0), (2,))
    cofacets = Tuple{Int,Int}[]
    for cofacet in TDARipserer.coboundary(f, vertex)
        push!(cofacets, vertices(cofacet))
    end
    @test cofacets == [(3, 2), (2, 1)]
    @test vertices(only(TDARipserer.coboundary(f, vertex, Val(false)))) == (3, 2)
end

@testset "Construction does not alter input" begin
    dist = [
        0 9 1 2
        9 0 3 4
        1 3 0 4
        2 4 4 0
    ]
    orig_dist = copy(dist)
    Rips(dist; threshold=1)
    @test dist == orig_dist
    Rips(dist; threshold=1, sparse=true)
    @test dist == orig_dist

    dist = sparse(dist)
    orig_dist = copy(dist)
    Rips(dist; threshold=1)
    @test dist == orig_dist
end

@testset "Dense Euclidean distance ownership and automatic radius" begin
    for T in (Float32, Float64)
        points = [T[cospi(i / 13), sinpi(i / 13)] for i in 0:15]
        grades = distances(points)
        for limit in (nothing, T(0.75)), sparse in (true, false)
            expected = Rips{Int32}(grades; threshold=limit, sparse)
            actual = Rips{Int32}(points; threshold=limit, sparse)
            @test actual.adj == expected.adj
            @test actual.threshold === expected.threshold
        end
        retained = Rips(points)
        points[1][1] = T(-4)
        @test retained.adj == grades
    end

    n = 4097
    grades = fill(3.0f0, n, n)
    for i in 1:n
        grades[i, i] = -0.0f0
    end
    grades[1, n] = grades[n, 1] = Inf32
    filtration = Rips(grades)
    @test filtration.adj == grades
    @test filtration.adj !== grades
    @test signbit(filtration.adj[n, n])
    @test filtration.threshold === 3.0f0
    grades[n, 1] = grades[1, n] = 0.0f0
    grades[3, 2] = 4.0f0
    @test filtration.adj[n, 1] === Inf32
    @test_throws ArgumentError("zero edges in input matrix") Rips(grades)
end

@testset "Warns with duplicate points" begin
    pts = [(1, 0), (1, 1), (0, 1), (0, 0), (0, 0)]
    @test @capture_err(Rips(pts)) ≠ ""
    @test @capture_err(Rips(pts[1:4])) == ""
    @test nv(@suppress Rips(pts)) == 4
end

@testset "Tiled Euclidean distances" begin
    rng = MersenneTwister(194701)
    for T in (Float32, Float64)
        points = [SVector{4,T}(randn(rng, T, 4)) for _ in 1:1031]
        for metric in (Euclidean(), Euclidean(1e-12))
            expected = distances(points, metric)
            filtration = Rips{Int32}(points; metric, threshold=0.1)
            @test isequal(adjacency_matrix(filtration), expected)
            @test threshold(filtration) === T(0.1)
        end

        points[1] = SVector{4,T}(1, 0, 0, 0)
        points[2] = SVector{4,T}(1, eps(T), 0, 0)
        filtration = Rips(points)
        expected = distances(points)
        @test isequal(adjacency_matrix(filtration), expected)
        @test filtration.adj[1, 2] === eps(T)
        @test threshold(filtration) === TDARipserer.radius(expected)
        @test_throws ArgumentError("zero edges in input matrix") Rips(points; metric=Euclidean())

        points[2] = SVector{4,T}(Inf, 0, 0, 0)
        @test_throws ArgumentError("input matrix not symmetric") Rips(points)
    end
end

@testset "Errors" begin
    @testset "Non-square matrices throw an error" begin
        @test_throws DimensionMismatch Rips(zeros(3, 2))
        @test_throws DimensionMismatch Rips(zeros(3, 2); sparse=true)
    end
    @testset "Asymmetric matrices throw an error" begin
        @test_throws ArgumentError Rips([1 1 1; 1 1 1; 1 2 1])
        @test_throws ArgumentError Rips([1 1 1; 2 1 1; 1 2 1]; sparse=true)
    end
    @testset "Edge births must be larger than vertex births" begin
        @test_throws ArgumentError Rips([1 1 1; 1 1 1; 1 1 2])
        @test_throws ArgumentError Rips([1 1 1; 1 2 1; 1 1 1]; sparse=true)
    end
end

@testset "ripserer" begin
    @testset "Dense" begin
        @testset "Icosahedron" begin
            d0, d1, d2 = ripserer(icosahedron; dim_max=2)
            @test d0 == [fill((0.0, 1.0), 11); (0.0, Inf)]
            @test d1 == []
            @test d2 == [(1.0, 2.0)]
        end
        @testset "Cycle with various fields" begin
            d0_2, d1_2, d2_2, d3_2 = ripserer(Rips{Int32}, cycle; dim_max=3)
            d0_7, d1_7, d2_7, d3_7 = ripserer(Rips(cycle); dim_max=3, modulus=7)
            d0_r, d1_r, d2_r, d3_r = ripserer(cycle; dim_max=3, field=Rational{Int})

            @test d0_2 == d0_7 == d0_r == [fill((0, 1), size(cycle, 1) - 1); (0, Inf)]
            @test d1_2 == d1_7 == d1_r == [(1, 6)]
            @test d2_2 == d2_7 == d2_r == fill((6, 7), 5)
            @test d3_2 == d3_7 == d3_r == [(7, 8)]
        end
        @testset "RP2 with various fields" begin
            _, d1_2, d2_2 = ripserer(Rips(projective_plane); dim_max=2)
            _, d1_3, d2_3 = ripserer(Rips, projective_plane; dim_max=2, modulus=3)
            _, d1_331, d2_331 = ripserer(projective_plane; dim_max=2, field=Mod{5})
            _, d1_r, d2_r = ripserer(projective_plane; dim_max=2, field=Rational{Int})
            @test d1_2 == [(1, 2)]
            @test d2_2 == [(1, 2)]
            @test d1_3 == d1_331 == d1_r == []
            @test d2_3 == d2_331 == d1_r == []
        end
        @testset "Icosahedron, threshold=1" begin
            d0, d1, d2 = ripserer(Rips(icosahedron; threshold=1); dim_max=2)
            @test d0 == [fill((0.0, 1.0), 11); (0.0, Inf)]
            @test d1 == []
            @test d2 == [(1.0, Inf)]
        end
        @testset "Icosahedron, threshold=0.5" begin
            d0, d1, d2 = ripserer(icosahedron; dim_max=2, threshold=0.5)
            @test d0 == fill((0.0, Inf), 12)
            @test d1 == []
            @test d2 == []
        end
        @testset "RP2 with various fields, threshold=1" begin
            _, d1_2, d2_2 = ripserer(Rips, projective_plane; dim_max=2, threshold=1)
            _, d1_3, d2_3 = ripserer(projective_plane; dim_max=2, modulus=3, threshold=1)
            _, d1_331, d2_331 = ripserer(
                projective_plane; dim_max=2, field=Mod{5}, threshold=1
            )
            _, d1_r, d2_r = ripserer(
                projective_plane; dim_max=2, field=Rational{Int}, threshold=1
            )
            @test d1_2 == [(1, Inf)]
            @test d2_2 == [(1, Inf)]
            @test d1_3 == d1_331 == d1_r == []
            @test d2_3 == d2_331 == d1_r == []
        end
        @testset "Points as input" begin
            for metric in (Euclidean(), Cityblock())
                pts = torus_points(9)
                @test ripserer(pts; metric=metric) == ripserer(Rips(pts; metric=metric))
            end
        end
        @testset "Cutoff" begin
            d0, d1 = ripserer(rand_dist_matrix(20); cutoff=0.5)
            @test all(persistence.(d0) .> 0.5)
            @test all(persistence.(d1) .> 0.5)
        end
    end

    @testset "Sparse" begin
        @testset "Icosahedron" begin
            d0, d1, d2 = ripserer(sparse(icosahedron); dim_max=2)
            @test d0 == [fill((0.0, 1.0), 11); (0.0, Inf)]
            @test d1 == []
            @test d2 == [(1.0, 2.0)]
        end
        @testset "RP2 with various fields, threshold=1" begin
            _, d1_2, d2_2 = ripserer(sparse(projective_plane); dim_max=2, threshold=1)
            _, d1_3, d2_3 = ripserer(
                Rips(projective_plane; threshold=1, sparse=true); dim_max=2, modulus=3
            )
            _, d1_331, d2_331 = ripserer(
                Rips, sparse(projective_plane); dim_max=2, field=Mod{5}, threshold=1
            )
            _, d1_r, d2_r = ripserer(
                Rips,
                projective_plane;
                sparse=true,
                dim_max=2,
                field=Rational{Int},
                threshold=1,
            )
            @test d1_2 == [(1, Inf)]
            @test d2_2 == [(1, Inf)]
            @test d1_3 == d1_331 == d1_r == []
            @test d2_3 == d2_331 == d1_r == []
        end
        @testset "Equal to Rips" begin
            for thresh in (nothing, 1, 0.5, 0.126)
                data = torus_points(100)
                r_res = ripserer(data; threshold=thresh, dim_max=2)
                s_res_1 = ripserer(Rips, data; threshold=thresh, sparse=true, dim_max=2)

                # Add zeros to diagonal. Adding ones first actually changes the structure of
                # the matrix.
                data2 = sparse(TDARipserer.distances(data))
                for i in axes(data2, 1)
                    data2[i, i] = 1
                    data2[i, i] = 0
                end
                s_res_2 = ripserer(data2; threshold=thresh, dim_max=2)

                @test r_res == s_res_1 == s_res_2
            end
        end
    end

    @testset "Representatives" begin
        @testset "Known example" begin
            # This example was generated by getting representatives from ripser.
            _, d1, d2 = ripserer(projective_plane; dim_max=2, reps=true)

            @test simplex.(representative(only(d1))) == [
                Simplex{1}((11, 10), 1),
                Simplex{1}((10, 7), 1),
                Simplex{1}((10, 6), 1),
                Simplex{1}((8, 1), 1),
                Simplex{1}((7, 3), 1),
                Simplex{1}((7, 1), 1),
                Simplex{1}((6, 2), 1),
                Simplex{1}((5, 1), 1),
                Simplex{1}((2, 1), 1),
            ]
            @test coefficient.(representative(only(d1))) == fill(Mod{2}(1), 9)
            @test simplex.(representative(only(d2))) == [Simplex{2}((6, 2, 1), 1)]
            @test coefficient.(representative(only(d2))) == [Mod{2}(1)]
        end
        @testset "Types" begin
            d0, d1, d2, d3 = ripserer(cycle; dim_max=3, reps=true)
            @test d1[1].representative isa Chain

            d0, d1, d2, d3 = ripserer(cycle; dim_max=3, reps=true, field=Rational{Int})
            @test d3[1].representative isa Chain
        end
        @testset "Infinite interval very low threshold" begin
            _, d1 = ripserer(cycle; dim_max=1, reps=true, threshold=1, field=Rational{Int})
            rep = representative(only(d1))
            @test simplex(only(rep)) == birth_simplex(only(d1))
            @test rep isa Chain{Rational{Int},Simplex{1,Int,Int}}
        end
        @testset "Infinite interval higher threshold" begin
            _, d1 = ripserer(cycle; dim_max=1, reps=true, threshold=3, field=Rational{Int})
            rep = representative(only(d1))
            @test !isempty(rep)
            @test rep isa Chain{Rational{Int},Simplex{1,Int,Int}}
        end
        @testset "Critical simplices" begin
            result = ripserer(torus(100); reps=true, threshold=0.5)
            for diag in result
                @test birth.(diag) == birth.(birth_simplex.(diag))
                finite = filter(isfinite, diag)
                @test death.(finite) == birth.(death_simplex.(finite))
                infinite = filter(!isfinite, diag)
                @test all(isnothing, death_simplex.(infinite))
            end
        end
    end

    @testset "Diagram metadata" begin
        filtration = Rips(cycle)
        d0, d1, d2, d3 = ripserer(filtration; dim_max=3, reps=true, field=Rational{Int})
        @test d0.dim == 0
        @test d1.dim == 1
        @test d2.dim == 2
        @test d3.dim == 3
        thresh = Float64(threshold(Rips(cycle)))
        @test d0.threshold ≡ thresh
        @test d1.threshold ≡ thresh
        @test d2.threshold ≡ thresh
        @test d3.threshold ≡ thresh
        field = Rational{Int}
        @test d0.field ≡ field
        @test d1.field ≡ field
        @test d2.field ≡ field
        @test d3.field ≡ field
        @test d0.filtration == filtration
        @test d1.filtration == filtration
        @test d2.filtration == filtration
        @test d3.filtration == filtration
    end

    @testset "Zero-dimensional sublevel set persistence" begin
        @testset "with sparse matrix" begin
            data = [1, 0, 1, 2, 3, 4, 3, 2, 3, 2, 1, 2]

            # Create distance matrix from data, where neighboring points are connected by edges
            # and the edge weights are equal to the max of both vertex births.
            n = length(data)
            dists = spzeros(n, n)
            for i in 1:n
                dists[i, i] = data[i]
            end
            for i in 1:(n - 1)
                j = i + 1
                dists[i, j] = dists[j, i] = max(dists[i, i], dists[j, j])
            end
            # 0-dimensional persistence should find values of minima and maxima of our data.
            d0 = ripserer(dists; dim_max=0)[1]
            @test d0 == [(2, 3), (1, 4), (0, Inf)]
        end

        @testset "with Rips" begin
            data = [1, 0, 1, 2, 3, 4, 3, 2, 3, 2, 1, 2]

            n = length(data)
            dists = zeros(Int, (n, n))
            for i in 1:n, j in 1:n
                if abs(i - j) ≤ 1
                    dists[i, j] = max(data[i], data[j])
                else
                    dists[i, j] = 5
                end
            end
            d0 = ripserer(dists; dim_max=0)[1]
            @test d0 == [(2, 3), (1, 4), (0, Inf)]
        end
    end

    @testset "Homology and explicit cohomology" begin
        @testset "Representative cycle" begin
            res_hom = ripserer(cycle; alg=:homology, reps=true, dim_max=3)
            @test vertices.(simplex.(representative(res_hom[2][1]))) ==
                sort!(vcat([(i + 1, i) for i in 1:17], [(18, 1)]))
        end
        @testset "Infinite intervals" begin
            @test_broken ripserer(
                Rips(cycle; threshold=2); alg=:homology, implicit=true
            )[2][1] == (1.0, Inf)
            @test_broken ripserer(
                Rips, cycle; alg=:homology, threshold=2, implicit=false
            )[2][1] == (1.0, Inf)
            @test ripserer(cycle; alg=:involuted, threshold=2)[2][1] == (1.0, Inf)
        end
    end

    @testset "Interface" begin
        test_filtration(Rips, cycle; modulus=3, dim_max=2)
    end

    @testset "Errors" begin
        @testset "Overflow checking" begin
            @test_throws OverflowError ripserer(Rips{Int16}(ones(1000, 1000)))
        end
        @testset "Unsupported algirithms" begin
            @test_throws ArgumentError ripserer(ones(5, 5); alg=:something)
        end
        @testset "Int or Float64 field type" begin
            @test_throws ErrorException ripserer(ones(5, 5); field=Int)
            @test_throws ErrorException ripserer(ones(5, 5); field=Float64)
            @test_throws ErrorException ripserer(ones(5, 5); field=UInt8)
        end
        @testset "Explicit cohomology reperesentatives unsupported" begin
            @test_throws ErrorException ripserer(cycle; implicit=false, reps=true)
        end
    end
end
