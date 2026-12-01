using TDARipserer, Test, Random, Distances, SparseArrays, StaticArrays

endpoints(diagrams) = [sort!([(birth(i), death(i)) for i in d]) for d in diagrams]

@testset "Exact reduced Rips barcodes" begin
    rng = MersenneTwister(230716333)
    grid = [(x, y, z) for x in 0:2 for y in 0:2 for z in 0:2]
    fixtures = [
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        [Tuple(rand(rng, 2)) for _ in 1:45],
        [Tuple(rand(rng, 3)) for _ in 1:60],
        grid,
        shuffle(rng, grid),
        [(i, 0, 0) for i in 1:40],
    ]
    for points in fixtures
        complete = ripserer(points; alg=:reduced_rips)
        # The existing reducer on these same pointwise grades is the exact oracle.
        weights = Matrix(TDARipserer.distance_matrix(complete[1].filtration))
        for limit in (nothing, 0.0, 0.4, 1.0, sqrt(2.0), 3.0, Inf), cutoff in (0, 0.1)
            actual = ripserer(points; alg=:reduced_rips, threshold=limit, cutoff)
            oracle = ripserer(weights; threshold=limit, cutoff)
            @test endpoints(actual) == endpoints(oracle)
            @test threshold.(actual) == threshold.(oracle)
        end
    end

    square = first(fixtures)
    @test endpoints(ripserer(square; alg=:reduced_rips))[2] == [(1.0, sqrt(2.0))]
    @test endpoints(ripserer(square; alg=:reduced_rips, threshold=prevfloat(sqrt(2.0))))[2] ==
        [(1.0, Inf)]
    @test endpoints(ripserer(square; alg=:reduced_rips, threshold=1.0))[2] == [(1.0, Inf)]
    @test isempty(ripserer(square; alg=:reduced_rips, threshold=prevfloat(1.0))[2])
    @test all(isempty, ripserer(square; alg=:reduced_rips, cutoff=Inf))
    @test endpoints(ripserer(square; alg=:reduced_rips, dim_max=0)) ==
        endpoints(ripserer(square; dim_max=0))
    typed = ripserer(Rips{Int32}, square; alg=:reduced_rips)
    interval = only(typed[2])
    @test birth_simplex(interval) isa Simplex{1,Float64,Int32}
    @test death_simplex(interval) isa Simplex{2,Float64,Int32}
    @test birth(death_simplex(interval)) == death(interval)

    shifted = [(3.0 + x, y) for (x, y) in square]
    @test endpoints(ripserer(vcat(square, shifted); alg=:reduced_rips, threshold=1.0))[2] ==
        [(1.0, Inf), (1.0, Inf)]
    @test_logs (:warn, "points not unique") ripserer([square; [(-0.0, 0.0)]];
        alg=:reduced_rips)
    @test endpoints(ripserer([(0f0, 0f0), (1f0, 0f0)]; alg=:reduced_rips)) ==
        [[(0.0, 1.0), (0.0, Inf)], []]
    @test all(isempty, ripserer(NTuple{3,Float64}[]; alg=:reduced_rips))
    @test endpoints(ripserer([(0.0, 0.0)]; alg=:reduced_rips)) == [[(0.0, Inf)], []]

    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, dim_max=2)
    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, modulus=3)
    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, reps=true)
    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, cutoff=-1)
    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, metric=Cityblock())
    @test_throws ArgumentError ripserer(square; alg=:reduced_rips, threshold=NaN)
    @test_throws ArgumentError ripserer([(NaN, 0.0)]; alg=:reduced_rips)
    @test_throws ArgumentError ripserer([(0, 0, 0, 0)]; alg=:reduced_rips)
    @test_throws ArgumentError ripserer(Rips(square); alg=:reduced_rips)
    @test_throws ArgumentError ripserer(TDARipserer.distances(square); alg=:reduced_rips)
end

@testset "Pointwise Euclidean H₀ forest" begin
    rng = MersenneTwister(411718)
    tied = shuffle(rng, [(Float64(x), Float64(y), 0.0, 0.0) for x in 0:5 for y in 0:5])
    tiny = [(0.0, 0.0, 0.0, 0.0), (1e-200, 0.0, 0.0, 0.0), (0.0, 2e-200, 0.0, 0.0)]
    cases = ([(Float64(i),) for i in 0:8], [(x,y,z) for x in 0:2 for y in 0:2 for z in 0:2],
             tied, tiny, [Tuple(rand(rng, 16)) for _ in 1:30])
    locations(diagram) = [(birth(bar), death(bar), index(birth_simplex(bar)),
        isnothing(death_simplex(bar)) ? 0 : index(death_simplex(bar))) for bar in diagram]

    for points in cases, limit in (nothing, 0.0, prevfloat(1.0), 1.0, Inf), cutoff in (0, 0.1)
        actual = only(ripserer(Rips{Int32}, points; alg=:reduced_rips, dim_max=0,
            threshold=limit, cutoff))
        weights = TDARipserer.distance_matrix(actual.filtration)
        expected = only(ripserer(Rips{Int32}, Matrix(weights); dim_max=0, threshold=limit, cutoff))
        @test isequal(locations(actual), locations(expected))
        @test threshold(actual) === threshold(expected)
    end
    @test_throws ArgumentError ripserer([ntuple(_ -> 0.0, 17)]; alg=:reduced_rips, dim_max=0)
end

@testset "Spatial Euclidean H₀ forest" begin
    rng = MersenneTwister(309422)
    grid = shuffle(rng, [SVector{2,Float64}(x, y) for x in 0:16 for y in 0:15])
    line = [SVector{3,Float64}(x, 0, 0) for x in 1:337]
    cloud = [SVector{4,Float64}(randn(rng, 4)) for _ in 1:513]
    cloud5 = [SVector{5,Float64}(randn(rng, 5)) for _ in 1:329]
    # Squared distances of 1 and nextfloat(1) both have grade 1.
    rounding = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(1.0, sqrt(eps()))]
    append!(rounding, [SVector(Float64(x), 0.0) for x in 9:40])
    grades(edges) = [(index(e), birth(e)) for e in edges]

    for points in (grid, line, cloud, cloud5, rounding)
        for level in (nothing, 0.0, prevfloat(1.0), 1.0, Inf)
            expected, radius = TDARipserer._euclidean_h0_forest(Int32, points, level)
            actual, limit = TDARipserer._rips_spatial_forest(Int32, points, level, typemax(Int))
            @test grades(actual) == grades(expected)
            @test limit === radius
        end
        @test TDARipserer._rips_spatial_forest(Int, points, Inf, 0) === nothing
        @test TDARipserer._rips_spatial_forest(Int, points, nothing, 0) === nothing
    end
    edges, _ = TDARipserer._rips_spatial_forest(Int, rounding, 1.0)
    @test any(e -> vertices(e) == (3, 1), edges)
end

@testset "Blocked Euclidean Prim in higher dimensions" begin
    rng = MersenneTwister(704741)
    cloud6 = [SVector{6,Float64}(randn(rng, 6)) for _ in 1:65]
    cloud16 = [SVector{16,Float64}(randn(rng, 16)) * 1e80 for _ in 1:137]
    rounding = [SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(1.0, sqrt(eps()), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    append!(rounding, [SVector(Float64(x), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for x in 9:136])
    grades(edges) = [(index(edge), birth(edge)) for edge in edges]

    for p in (cloud6, cloud16, rounding), level in (nothing, 0.0, prevfloat(1.0), 1.0, Inf)
        width = Val(isnothing(level) ? 0 : length(first(p)) ÷ 2)
        expected, old_level = TDARipserer._euclidean_h0_forest(Int32, p, level, Val(true))
        actual, new_level = TDARipserer._blocked_euclidean_h0_forest(Int32, p, level, width)
        @test grades(actual) == grades(expected)
        @test new_level === old_level
    end
    edges, _ = TDARipserer._blocked_euclidean_h0_forest(Int, rounding, 1.0, Val(4))
    @test any(edge -> vertices(edge) == (3, 1), edges)
    _, radius = TDARipserer._euclidean_h0_forest(Int, rounding, nothing, Val(true))
    @test TDARipserer._dense_euclidean_radius(rounding) === radius
    @test TDARipserer._rips_spatial_radius(TDARipserer._EuclideanRadiusWork(0),
        TDARipserer._RipsSpatialBoxes(rounding)) === nothing
end

@testset "Direct radius graph" begin
    for T in (Float32, Float64)
        points = NTuple{3,T}[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (4, 0, 0)]
        for limit in (zero(T), prevfloat(one(T)), one(T), sqrt(T(2)))
            direct = Rips(points; threshold=limit, radius_graph=true)
            @test issparse(TDARipserer.adjacency_matrix(direct))
            baseline = Rips(points; threshold=limit, sparse=true)
            @test TDARipserer.adjacency_matrix(direct) == TDARipserer.adjacency_matrix(baseline)
            @test endpoints(ripserer(direct; dim_max=2)) ==
                endpoints(ripserer(baseline; dim_max=2))
        end
        @test endpoints(ripserer(points; radius_graph=true, threshold=1, metric=Cityblock())) ==
            endpoints(ripserer(points; sparse=true, threshold=1, metric=Cityblock()))
    end
end
