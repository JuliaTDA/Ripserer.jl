using Test
using TDARipserer
using Suppressor
using StaticArrays

using TDARipserer: _alpha_radius, circumcenter_radius2, radius

include("interfacetest.jl")

@static if Sys.iswindows()
    @test_broken begin
        Alpha(points)
        true
    end
else
    @testset "circumcenter_radius2" begin
        c1, r2 = circumcenter_radius2([SA[1.0, 2.0, 3.0, 4.0]])
        @test c1 == [1.0, 2.0, 3.0, 4.0]
        @test r2 == 0

        c2, r2 = circumcenter_radius2([SA[1, 1, 1], SA[-1, -1, -1]])
        @test c2 == [0, 0, 0]
        @test r2 == 3.0

        c3, r3 = circumcenter_radius2([SA[1, 0], SA[-1, 0], SA[0, √3]])
        @test c3 ≈ [0, 1 / √3]
        @test r3 ≈ (2 / √3)^2

        c4, r4 = circumcenter_radius2([SA[1, 0], SA[0, 0], SA[-1, 0]])
        c4 = [NaN, NaN]
        r4 = Inf
    end

    @testset "Fixed-size circumcenters and default radius" begin
        a2 = SA[1e8, -1e8]
        a3 = SA[1e8, -1e8, 1e8]
        for (points, center, expected_r2) in (
            (SVector(a2, a2 + SA[4, 0], a2 + SA[0, 6]), a2 + SA[2, 3], 13.0),
            (SVector(a3, a3 + SA[4, 0, 0], a3 + SA[0, 6, 8]), a3 + SA[2, 3, 4], 29.0),
            (SVector(a3, a3 + SA[4, 0, 0], a3 + SA[0, 6, 0], a3 + SA[0, 0, 8]),
                a3 + SA[2, 3, 4], 29.0),
        )
            c, r2 = circumcenter_radius2(points)
            @test c == center
            @test r2 ≈ expected_r2
        end
        _, r2 = circumcenter_radius2(SVector(SA[-1.0, 0.0], SA[0.0, 0.0], SA[1.0, 0.0]))
        @test r2 == Inf

        points = [SA[0.0, 2.0], SA[1.0, 0.0], SA[-2.0, 0.0], SA[0.0, 2.0], SA[0.0, 0.0]]
        @test _alpha_radius(points) === radius(points)
        @test _alpha_radius(reverse(points)) === radius(points)
        @test TDARipserer.threshold(Alpha(points)) === 2 * radius(points)
    end

    @testset "Planar sites in three-dimensional coordinates" begin
        points = [(x + y / 17, y + x / 13) for x in 1:5 for y in 1:4]
        expected = ripserer(Alpha, points; dim_max=2, threshold=Inf)
        for axis in 1:3
            cloud = [ntuple(i -> i < axis ? p[i] : i == axis ? 1.625 : p[i - 1], 3)
                     for p in points]
            filtration = Alpha(cloud; threshold=Inf)
            @test Tuple.(filtration.points) == cloud
            @test filtration.dicts[1:3] == expected[1].filtration.dicts
            @test isempty(filtration.dicts[4])
            actual = ripserer(filtration; dim_max=2)
            for (a, b) in zip(actual, expected)
                @test [(birth(bar), death(bar), birth_simplex(bar), death_simplex(bar)) for bar in a] ==
                      [(birth(bar), death(bar), birth_simplex(bar), death_simplex(bar)) for bar in b]
            end
        end
    end

    @testset "Coplanar tetrahedra in 3D alpha filtrations" begin
        n = 5
        step = 0.25
        points = [(step * x, step * y, step * z) for z in 0:(n - 1)
            for y in 0:(n - 1) for x in 0:(n - 1)]
        for cloud in (points, reverse(points), [Int.(p ./ step) for p in points],
            [Float32.(p) for p in points])
            spacing = eltype(first(cloud)) <: Integer ? 1.0 : step
            d0, d1, d2 = ripserer(Alpha, cloud; dim_max=2, threshold=Inf, cutoff=1e-10)
            @test length(d0) == n^3
            @test count(isinf, death.(d0)) == 1
            @test all(d -> d ≈ spacing, filter(isfinite, death.(d0)))
            @test length(d1) == 3n^2 * (n - 1) - n^3 + 1
            @test all(b -> b ≈ spacing, birth.(d1))
            @test all(d -> d ≈ sqrt(2) * spacing, death.(d1))
            @test length(d2) == (n - 1)^3
            @test all(b -> b ≈ sqrt(2) * spacing, birth.(d2))
            @test all(d -> d ≈ sqrt(3) * spacing, death.(d2))
        end

        d2 = ripserer(Alpha, points; dim_max=2, threshold=1.5 * step, cutoff=1e-10)[3]
        @test length(d2) == (n - 1)^3
        @test all(b -> b ≈ sqrt(2) * step, birth.(d2))
        @test all(isinf, death.(d2))

        thin = [(x, y, 1e-6 * z) for (x, y, z) in points]
        h0 = ripserer(Alpha, thin; dim_max=0, threshold=Inf)[1]
        @test count(isinf, death.(h0)) == 1
        @test count(d -> d ≈ 1e-6 * step, death.(h0)) == (n - 1) * n^2
    end

    @testset "Compare to Cechmate" begin
        # This test compares the results to cechmate: https://github.com/scikit-tda/cechmate/
        points = [(t * sinpi(t), t * cospi(t)) for t in range(0, 2; length=20)]

        d0_cechmate_deaths =
            2 .* [
                0.05263158,
                0.05805554,
                0.06761044,
                0.07982644,
                0.09366810,
                0.10851510,
                0.12400688,
                0.13992943,
                0.15615105,
                0.17258742,
                0.18918257,
                0.20589813,
                0.22270697,
                0.23958947,
                0.25653108,
                0.27352082,
                0.29055025,
                0.30761277,
                0.32470317,
                Inf,
            ]
        d1_cechmate_births = 2 .* [0.83075319, 0.86707034, 0.91920916, 0.89414800]
        d1_cechmate_deaths = 2 .* [0.83143060, 0.86803555, 0.92415392, 0.89985412]

        d0, d1, d2 = ripserer(Alpha(points); dim_max=2)
        @test all(iszero, birth.(d0))
        @test death.(d0) ≈ d0_cechmate_deaths atol = 1e-7
        @test birth.(d1) ≈ d1_cechmate_births atol = 1e-7
        @test death.(d1) ≈ d1_cechmate_deaths atol = 1e-7
        @test isempty(d2)
    end

    @testset "Interface" begin
        points = [(t * sinpi(t), t * cospi(t)) for t in range(0, 2; length=20)]
        test_filtration(Alpha, points)
    end
end
