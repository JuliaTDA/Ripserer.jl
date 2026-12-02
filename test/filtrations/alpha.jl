using Test
using TDARipserer
using Suppressor
using StaticArrays
using Random
using Distances: Euclidean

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
        a4 = SA[1e8, -1e8, 1e8, -1e8]
        b4 = a4 + SA[4, 0, 0, 0]
        c4 = a4 + SA[0, 6, 0, 0]
        d4 = a4 + SA[0, 0, 8, 0]
        e4 = a4 + SA[0, 0, 0, 10]
        for (points, center, expected_r2) in (
            (SVector(a2, a2 + SA[4, 0], a2 + SA[0, 6]), a2 + SA[2, 3], 13.0),
            (SVector(a3, a3 + SA[4, 0, 0], a3 + SA[0, 6, 8]), a3 + SA[2, 3, 4], 29.0),
            (SVector(a3, a3 + SA[4, 0, 0], a3 + SA[0, 6, 0], a3 + SA[0, 0, 8]),
                a3 + SA[2, 3, 4], 29.0),
            (SVector(a4, b4, c4), a4 + SA[2, 3, 0, 0], 13.0),
            (SVector(a4, b4, c4, d4), a4 + SA[2, 3, 4, 0], 29.0),
            (SVector(a4, b4, c4, d4, e4), a4 + SA[2, 3, 4, 5], 54.0),
        )
            c, r2 = circumcenter_radius2(points)
            @test c == center
            @test r2 ≈ expected_r2
        end
        _, r2 = circumcenter_radius2(SVector(SA[-1.0, 0.0], SA[0.0, 0.0], SA[1.0, 0.0]))
        @test r2 == Inf
        collinear = SVector(
            SA[-1.0, 0.0, 0.0, 0.0], SA[0.0, 0.0, 0.0, 0.0], SA[1.0, 0.0, 0.0, 0.0],
        )
        @test last(circumcenter_radius2(collinear)) == Inf

        points = [SA[0.0, 2.0], SA[1.0, 0.0], SA[-2.0, 0.0], SA[0.0, 2.0], SA[0.0, 0.0]]
        @test _alpha_radius(points) === radius(points)
        @test _alpha_radius(reverse(points)) === radius(points)
        @test TDARipserer.threshold(Alpha(points)) === 2 * radius(points)
    end

    @testset "Observed bounding corners give the same Alpha radius" begin
        metric = Euclidean(1e-12)
        for height in (0:0, -2:2)
            points = [SA[1.625x, 0.25y, 0.125z] for x in -2:2 for y in 3:7 for z in height]
            expected = minimum(p -> maximum(q -> metric(p, q), points), points)
            @test TDARipserer._alpha_box_radius(points, metric) === expected
            popfirst!(points)
            @test TDARipserer._alpha_box_radius(points, metric) === nothing
        end
    end

    @testset "Alpha facet bounds and sorted adjacency" begin
        PH = TDARipserer
        rng = MersenneTwister(5001)
        for I in (Int, Int128), shift in (0.0, 8.0)
            points = [SA[rand(rng), rand(rng), rand(rng)] .+ shift for _ in 1:800]
            tetrahedra = PH._alpha_triangulation(points)
            for tetrahedron in eachcol(tetrahedra)
                sort!(tetrahedron; rev=true)
            end
            expected = [Dict{I,Float64}() for _ in 0:3]
            merged = [Dict{I,Float64}() for _ in 0:3]
            PH._alpha_build_grades!(expected, tetrahedra, points, false)
            for d in 3:-1:1
                PH._fix_dim!(expected, Inf, Val(d), false)
            end
            @test PH._alpha_fused_grades!(merged, tetrahedra, points)
            # The two grading paths can round at slightly different points.
            for (reference, actual) in zip(expected, merged)
                @test keys(reference) == keys(actual)
                @test all(isapprox(get(actual, key, NaN), grade; rtol=32eps(Float64))
                    for (key, grade) in reference)
            end
        end
        sample = [SA[0.0, 0.0, 0.0], SA[1.0, 0.0, 0.0],
                  SA[0.0, 1.0, 0.0], SA[1.0, 1.0, 0.0]]
        dicts = [Dict{Int,Float64}() for _ in 0:3]
        @test !PH._alpha_fused_grades!(dicts, reshape([4, 3, 2, 1], 4, 1), sample)
        @test all(isempty, dicts)
        for i in 1:1050
            dicts[1][i] = 0.0
        end
        for i in 20:20:1050, j in 1:7:i-1
            dicts[2][PH.index((i, j))] = 1.0
        end
        old, packed = PH._adjacency_matrix(dicts), PH._alpha_adjacency_matrix(dicts)
        @test old.colptr == packed.colptr
        @test old.rowval == packed.rowval
        @test old.nzval == packed.nzval
    end

    @testset "Descending Alpha grades in higher dimensions" begin
        PH = TDARipserer
        rng = MersenneTwister(3801)
        for (d, I) in ((4, Int), (5, Int128), (6, Int))
            points = [SVector{d}(rand(rng, d)) for _ in 1:36]
            triangulation = PH._alpha_triangulation(points)
            PH._alpha_sort_connectivity!(triangulation, Val(d + 1))
            expected = [Dict{I,Float64}() for _ in 0:d]
            actual = [Dict{I,Float64}() for _ in 0:d]
            PH._alpha_build_grades!(expected, triangulation, points, false)
            for k in d:-1:1
                PH._fix_dim!(expected, Inf, Val(k), false)
            end
            @test PH._alpha_highdim_grades!(actual, triangulation, points)
            @test isequal(actual, expected)
        end

        origin = SA[0.0, 0.0, 0.0, 0.0]
        points = [origin, SA[1.0, 0.0, 0.0, 0.0], SA[0.0, 1.0, 0.0, 0.0],
                  SA[0.0, 0.0, 1.0, 0.0], SA[0.0, 0.0, 0.0, 1.0], fill(origin, 4)...]
        triangulation = Int32[5 9; 4 8; 3 7; 2 6; 1 1]
        grades = [Dict{Int,Float64}() for _ in 0:4]
        grades[1][1] = 0
        @test !PH._alpha_highdim_grades!(grades, triangulation, points)
        @test grades[1] == Dict(1 => 0.0)
        @test all(isempty, grades[2:end])
    end

    @testset "Barycentric Alpha facet signs and geometric fallback" begin
        PH = TDARipserer
        a = SA[0.0, 0.0, 0.0, 0.0]
        b = SA[2.0, 0.0, 0.0, 0.0]
        c = SA[0.0, 2.0, 0.0, 0.0]
        opposite(z) = SA[0.0, 1.0, z, 0.0]
        for z in (0.5, 2.0)
            p = opposite(z)
            @test PH._alpha_inside(SVector(a, b, c), p) == (z < 1)
            for (points, bit) in ((SVector(a, b, c, p), 0x08), (SVector(p, a, b, c), 0x01))
                known, blocked = PH._alpha_coface_signs(points)
                @test !iszero(known & bit)
                @test !iszero(blocked & bit) == (z < 1)
            end
        end

        regular = SVector(a, b, c, opposite(0.5))
        @test first(PH._alpha_coface_signs(map(p -> p .+ 0x1p40, regular))) == 0
        @test first(PH._alpha_coface_signs(map(p -> p * 0x1p-210, regular))) == 0
        simplex = (4, 3, 2, 1)
        ids = PH._alpha_facet_ids(simplex)
        for z in (0.0, prevfloat(1.0), 1.0, nextfloat(1.0))
            p = opposite(z)
            known, _ = PH._alpha_coface_signs(SVector(a, b, c, p))
            @test iszero(known & 0x08)
            points = [p, c, b, a]
            facets = Dict{Int,Float64}()
            PH._alpha_record_facets!(facets, points, simplex, 3.0)
            expected = PH._alpha_inside(SVector(a, b, c), p) ? -3.0 : 3.0
            @test facets[ids[4]] == expected
        end
    end

    @testset "Adjacent Alpha facet indices" begin
        PH = TDARipserer
        for (I, top, step) in ((Int32, 35, 4), (Int64, 2_000, 37), (Int128, 2_000_000, 765)), n in 3:7
            consecutive = ntuple(i -> I(n + 1 - i), n)
            widely_spaced = ntuple(i -> I(top - step * i), n)
            for vertices in (consecutive, widely_spaced)
                expected = ntuple(i -> index(PH.TupleTools.deleteat(vertices, i)), n)
                @test PH._alpha_facet_ids(vertices) === expected
            end
        end
    end

    @testset "Cartesian Alpha grades keep the Qhull simplices" begin
        PH = TDARipserer
        for exponent in (-18, 0, 7), scales in (SA[1.0,1.0,1.0], SA[1.0,2.0,8.0], SA[4.0,8.0,1.0])
            step = ldexp.(scales, exponent)
            points = [SA[x,y,z] .* step for x in -2:3 for y in 3:7 for z in -5:1]
            shuffle!(MersenneTwister(6891), points)
            result = Alpha(points; threshold=Inf)
            triangulation = PH._alpha_triangulation(points)
            for face in eachcol(triangulation)
                sort!(face; rev=true)
            end
            expected = result.dicts
            computed = [d == 1 ? copy(expected[d]) : empty(expected[d]) for d in 1:4]
            @test PH._alpha_cartesian_grades!(computed, triangulation, points)
            @test isequal(computed, expected)
        end

        points = [SA[x,y,z] .* 0.25 for x in 1:5 for y in 1:4 for z in 1:3]
        irregular = [SA[p[1] + (p[1] > 1.0 ? 0.125 : 0.0), p[2], p[3]] for p in points]
        @test PH._alpha_dyadic_grid(irregular) === nothing
        @test PH._alpha_dyadic_grid(points[2:end]) === nothing
        points[2] = points[1]
        @test PH._alpha_dyadic_grid(points) === nothing

        points = [SA[x,y,z] .* 0.25 for x in 1:5 for y in 1:4 for z in 1:3]
        invalid = reshape(Int32[60,15,2,1], 4, 1)
        dicts = [Dict{Int,Float64}() for _ in 0:3]
        @test !PH._alpha_cartesian_grades!(dicts, invalid, points)
        @test all(isempty, dicts)
    end

    @testset "Alpha native connectivity and largest sorted simplex" begin
        PH = TDARipserer
        for rows in (3, 4, 5)
            cells = rand(MersenneTwister(881 + rows), Int32(1):Int32(300), rows, 13)
            expected = copy(cells)
            for cell in eachcol(expected)
                sort!(cell; rev=true)
            end
            @test PH._alpha_sort_connectivity!(cells, Val(rows)) == Tuple(maximum(eachcol(expected)))
            @test cells == expected
        end
        points = [SA[x / 4, y / 2, 1.0z] for x in 1:4 for y in 1:5 for z in 1:6]
        shuffle!(MersenneTwister(1378), points)
        snapshot = copy(points)
        @test PH._alpha_triangulation(points) == PH.delaunay(PH.to_matrix(points))
        @test points == snapshot
    end

    @testset "Alpha column assembly keeps the filtered simplex order" begin
        PH = TDARipserer
        points = [SA[x / 4, y / 2, 1.0z] for x in 1:4 for y in 1:4 for z in 1:5]
        signature(s) = (index(s), birth(s))
        for I in (Int, Int128)
            full = Alpha{I}(points; threshold=Inf)
            for limit in (0.0, 0.6, Inf), d in 2:4
                alpha = typeof(full)(full.dicts, full.adj, limit, full.points)
                faces = PH.simplex_type(alpha, d - 1)[]
                columns = PH._next_matrix_columns(alpha, faces, PH.simplex_type(alpha, d))
                @test map(signature, collect(columns)) ==
                    map(signature, PH.columns_to_reduce(alpha, faces))
            end
        end
    end

    @testset "Alpha triangle order refines tied grade prefixes" begin
        grades = (-Inf, -1.0, -0.0, 0.0, nextfloat(0.0), 0.5, nextfloat(0.5), Inf)
        for I in (Int, Int128)
            offset = I === Int128 ? I(1) << 80 : zero(I)
            triangles = [Simplex{2,Float64,I}(offset + I(i), grades[mod1(i, length(grades))])
                         for i in 1:32_768]
            shuffle!(MersenneTwister(18183), triangles)
            @test TDARipserer._alpha_coface_order(triangles) == sortperm(triangles)
        end
    end

    @testset "Indexed Alpha cofacets and terminal dual pairing" begin
        PH = TDARipserer
        points = [SA[x / 4, y / 2, 1.0z] for x in 1:23 for y in 1:23 for z in 1:16]
        for I in (Int, Int128)
            alpha = Alpha{I}(points; threshold=Inf)
            field = Mod{2}
            _, columns, _ = PH.zeroth_intervals(alpha, 0.0, false, field, false)
            incidence = PH._initial_alpha_context(alpha, columns, nothing)
            @test incidence isa PH._AlphaTriangleIncidence
            signed(simplex) = (sign(simplex), index(simplex), birth(simplex))
            @test all(columns) do edge
                expected = Tuple{Int,I,Float64}[]
                for triangle in PH.coboundary(alpha, edge)
                    push!(expected, signed(triangle))
                end
                actual = map(signed, collect(PH._indexed_coboundary(incidence, alpha, edge)))
                actual == expected
            end
            geometry(simplex) = simplex === nothing ? nothing : (index(simplex), birth(simplex))
            signature(diagrams) = [[(birth(interval), death(interval),
                geometry(birth_simplex(interval)), geometry(death_simplex(interval)))
                for interval in diagram] for diagram in diagrams]
            for limit in (Inf, 0.7), cutoff in (0.0, 0.05)
                truncated = typeof(alpha)(alpha.dicts, alpha.adj, limit, alpha.points)
                plain = ripserer(truncated; dim_max=2, cutoff)
                represented = ripserer(truncated; dim_max=2, cutoff, reps=2:2)
                @test signature(plain) == signature(represented)
                terminal_h1 = ripserer(truncated; dim_max=1, cutoff)
                @test signature(terminal_h1) == signature(represented[1:2])
            end
        end
    end

    @testset "Ranked and terminal Alpha pairing in higher dimensions" begin
        PH = TDARipserer
        rng = MersenneTwister(87011)
        location(simplex) = simplex === nothing ? nothing : (index(simplex), birth(simplex), sign(simplex))
        signature(diagram) = [(birth(bar), death(bar), location(birth_simplex(bar)),
                               location(death_simplex(bar))) for bar in diagram]

        for (d, I) in ((4, Int), (5, Int128), (6, Int))
            points = [SVector{d}(rand(rng, d)) for _ in 1:34]
            alpha = Alpha{I}(points; threshold=Inf)
            grades = sort!(collect(values(alpha.dicts[end])))
            for limit in (Inf, grades[cld(length(grades), 2)]), cutoff in (0.0, 0.01)
                truncated = typeof(alpha)(alpha.dicts, alpha.adj, limit, alpha.points)
                terminal = d - 1
                ordinary = ripserer(truncated; dim_max=terminal, cutoff, reps=terminal:terminal)
                dual = ripserer(truncated; dim_max=terminal, cutoff)
                @test map(signature, dual) == map(signature, ordinary)
            end

            terminal = d - 2
            ordinary = ripserer(alpha; dim_max=terminal, reps=terminal:terminal)
            _, columns, _ = PH.zeroth_intervals(alpha, 0.0, false, Mod{2}, false)
            ranked = empty(ordinary)
            @test PH._try_ranked_alpha_highdim!(ranked, alpha, columns, 0.0, terminal, false)
            @test map(signature, ranked) == map(signature, ordinary[2:end])
        end

        # Three maximal cofaces incident to the same facet cannot form a dual edge.
        dicts = [Dict{Int,Float64}() for _ in 0:4]
        for vertex in 1:7
            dicts[1][vertex] = 0.0
        end
        face = index((4, 3, 2, 1))
        dicts[4][face] = 1.0
        for vertex in 5:7
            dicts[5][index((vertex, 4, 3, 2, 1))] = 2.0
        end
        alpha = Alpha(dicts, PH._alpha_adjacency_matrix(dicts), Inf, fill(SA[0.0, 0.0, 0.0, 0.0], 7))
        column = Simplex{3,Float64,Int}(face, 1.0)
        @test isnothing(PH._alpha_dual_incidence(alpha, [column]))
    end

    if Int === Int64
        @testset "Native tetrahedron indices in terminal Alpha reduction" begin
            PH = TDARipserer
            n = 110_000
            # A single tetrahedron on high-numbered vertices exercises index packing
            # without triangulating a large point cloud in the test suite.
            a, b, c, d = n, n - 1, n - 2, n - 3
            tetrahedron = index((a, b, c, d))
            dicts = [
                Dict(i => 0.0 for i in 1:n),
                Dict(index(edge) => 1.0 for edge in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))),
                Dict(index(face) => 2.0 for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d))),
                Dict(tetrahedron => 3.0),
            ]
            alpha = Alpha(dicts, PH._alpha_adjacency_matrix(dicts), Inf, fill(SA[0.0, 0.0, 0.0], n))

            @test_throws OverflowError PH.index_overflow_check(alpha, Mod{2}, 2)
            interval = only(ripserer(alpha; dim_max=2)[3])
            @test (birth(interval), death(interval)) == (2.0, 3.0)
            @test index(death_simplex(interval)) === tetrahedron
            @test_throws OverflowError ripserer(alpha; dim_max=2, reps=2:2)
        end
    end

    @testset "Complete Alpha Cartesian grid certificate" begin
        PH = TDARipserer
        points = [SA[x / 4, y / 2, 2.0z] for x in 1:8 for y in 1:8 for z in 1:16]
        ranks = PH._alpha_cartesian_ranks(points)
        @test ranks !== nothing
        @test first(ranks) == SA[1, 1, 1]
        @test last(ranks) == SA[8, 8, 16]
        points[2] = points[1]
        @test PH._alpha_cartesian_ranks(points) === nothing
    end

    @testset "Direct Cartesian Alpha triangulation" begin
        step = SA[0.25, 0.5, 1.0]
        shape = (4, 5, 6)
        points = [SA[x, y, z] .* step .+ SA[-1.0, 0.75, 2.0]
                  for x in 1:shape[1] for y in 1:shape[2] for z in 1:shape[3]]
        shuffle!(MersenneTwister(290311), points)
        direct = Alpha(points; threshold=Inf, triangulation=:cartesian)
        @test direct.points == points
        @test length(direct.dicts[4]) == 6 * prod(shape .- 1)

        function face_grade(points, vertices)
            corners = points[SVector(vertices)]
            extent = reduce((a, b) -> max.(a, b), corners) -
                     reduce((a, b) -> min.(a, b), corners)
            return 2 * sqrt(0.25 * sum(abs2, extent))
        end
        for dimension in 1:3
            @test all(direct.dicts[dimension + 1]) do (id, grade)
                grade == face_grade(points, TDARipserer._vertices(id, Val(dimension + 1)))
            end
        end
        endpoints(diagrams) = [sort!([(birth(bar), death(bar)) for bar in diagram])
                               for diagram in diagrams]
        for threshold in (nothing, 0.6, 1.05, Inf), modulus in (2, 3), cutoff in (0.0, 0.02)
            options = (; threshold, modulus, cutoff, dim_max=3)
            reference = ripserer(Alpha, points; options...)
            alternative = ripserer(Alpha, points; options..., triangulation=:cartesian)
            @test endpoints(alternative) == endpoints(reference)
        end
        represented = ripserer(direct; dim_max=2, reps=true)
        @test endpoints(represented) == endpoints(ripserer(direct; dim_max=2))
        wide = Alpha{Int128}(SVector{3,Float32}.(points); threshold=Inf, triangulation=:cartesian)
        @test wide.dicts == direct.dicts
        @test_throws ArgumentError Alpha(points; triangulation=:invalid)
        @test_throws ArgumentError Alpha(points[1:end - 1]; triangulation=:cartesian)
        @test_throws ArgumentError Alpha(vcat(points[1:end-1], [points[1]]); triangulation=:cartesian)
        @test_throws ArgumentError Alpha([SA[p[1], p[2]] for p in points]; triangulation=:cartesian)
        stretched = [p .* SA[1.5, 1.0, 1.0] for p in points]
        rectilinear = [SA[x, y, z] for x in (-0.5, 0.125, 0.375, 1.0)
                       for y in (-2.0, -0.25, 0.0, 1.25) for z in (0.25, 1.125, 2.75)]
        shuffle!(MersenneTwister(814262), rectilinear)
        for cloud in (stretched, rectilinear)
            grid = Alpha(cloud; threshold=Inf, triangulation=:cartesian)
            @test grid.points == cloud
            @test TDARipserer._alpha_dyadic_grid(cloud) === nothing
            for dimension in 1:3
                @test all(grid.dicts[dimension + 1]) do (id, grade)
                    grade == face_grade(cloud, TDARipserer._vertices(id, Val(dimension + 1)))
                end
            end
            by_dimension = endpoints(ripserer(grid; cutoff=1e-10, dim_max=2))
            reference = endpoints(ripserer(Alpha, cloud; threshold=Inf, cutoff=1e-10, dim_max=2))
            for (actual, expected) in zip(by_dimension, reference)
                @test length(actual) == length(expected)
                @test all(zip(actual, expected)) do (a, b)
                    isapprox(a[1], b[1]; atol=1e-12) && isapprox(a[2], b[2]; atol=1e-12)
                end
            end
        end

        for step in (0x1p-600, 0x1p600)
            cloud = [step * SA[x, y, z] for x in 0:1 for y in 0:1 for z in 0:1]
            grid = Alpha(cloud; threshold=Inf, triangulation=:cartesian)
            @test extrema(values(grid.dicts[2])) == (step, hypot(step, step, step))
            @test all(==(hypot(step, step, step)), values(grid.dicts[4]))
        end
        overflow = [SA[x, y, z] for x in (-floatmax(Float64), floatmax(Float64))
                    for y in 0.0:1.0 for z in 0.0:1.0]
        @test_throws ArgumentError Alpha(overflow; threshold=Inf, triangulation=:cartesian)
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
