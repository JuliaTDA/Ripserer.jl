using Test, Random, TDARipserer

# Independently compute Betti numbers from the full signed simplicial boundary
# matrices. Neither the component folds nor the persistence engine is used.
function small_wedge_integral_counts(points, cutoff)
    adjacent = [i != j && sum(abs2, p .- q) <= cutoff for
                (i, p) in enumerate(points), (j, q) in enumerate(points)]
    faces = [(i,) for i in eachindex(points)]
    betti = Int[]
    rank = 0
    while !isempty(faces)
        cofaces = TDARipserer._moore_extend(adjacent, faces)
        next_rank, _ = TDARipserer._integral_boundary(faces, cofaces)
        push!(betti, length(faces) - rank - next_rank)
        faces, rank = cofaces, next_rank
    end
    counts = betti[2:end]
    while !isempty(counts) && iszero(last(counts))
        pop!(counts)
    end
    return counts
end

@testset "All sphere dimensions through twelve labeled sites" begin
    classify(p, t) = planar_small_wedge_type(p; squared_cutoff=t)
    count_spheres(p, t) = only(classify(p, t)).sphere_counts
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    @test isempty(classify(Tuple{Int,Int}[], 0))
    @test count_spheres([(0, 0)], 0) == Int[]
    @test count_spheres(fill((2, -3), 12), 0) == Int[]
    @test count_spheres(square, 1) == [1]
    @test count_spheres(square, 2) == Int[]
    repeated = [square; square[1:2]]
    @test only(classify(repeated, 1)) == (vertices=collect(1:6), sphere_counts=[1])
    @test count_spheres([(x // 3, y // 3) for (x, y) in square], 1//9) == [1]
    @test all(c -> c.sphere_counts == Int[], classify(square, prevfloat(1.0)))
    @test_throws ArgumentError classify(square, -1)
    @test_throws ArgumentError classify(square, Inf)
    @test_throws ArgumentError classify([(0, NaN)], 0)

    # Every site has norm 65. Just below squared diameter 130² the only
    # missing edges are the antipodal pairs, so m pairs give a genuine S^(m-1).
    first_half = [(65, 0), (63, 16), (60, 25), (56, 33), (52, 39), (39, 52)]
    for m in 4:6
        points = [first_half[1:m]; [(-x, -y) for (x, y) in first_half[1:m]]]
        @test count_spheres(points, 130^2 - 1) == [zeros(Int, m - 2); 1]
        @test count_spheres(points, 130^2 - 1) == small_wedge_integral_counts(points, 130^2 - 1)
        @test count_spheres(points, 130^2) == Int[]
    end

    nonagon = [(round(Int, 100cospi(2i/9)), round(Int, 100sinpi(2i/9))) for i in 0:8]
    @test count_spheres(nonagon, 180^2) == [0, 2]
    eleven = [(round(Int, 10000cospi(2i/11)), round(Int, 10000sinpi(2i/11))) for i in 0:10]
    cutoff = maximum(sum(abs2, eleven[i] .- eleven[mod1(i+4, 11)]) for i in eachindex(eleven))
    @test count_spheres(eleven, cutoff) == [0, 0, 1]
    @test count_spheres(eleven, cutoff) == small_wedge_integral_counts(eleven, cutoff)

    disconnected = vcat(nonagon, [(x+1000, y) for (x, y) in nonagon])
    @test classify(disconnected, 180^2) == [
        (vertices=collect(1:9), sphere_counts=[0, 2]),
        (vertices=collect(10:18), sphere_counts=[0, 2]),
    ]
    mixed = vcat([(i, 0) for i in 1:13], [(x+100, y) for (x,y) in square])
    @test classify(mixed, 1) == [(vertices=collect(1:13), sphere_counts=nothing),
                                 (vertices=collect(14:17), sphere_counts=[1])]
    @test isnothing(count_spheres(fill((2, -3), 13), 0))

    # Compare fixed-scale multiplicities with active bars of the separate
    # exact planar H₁ and edge-link H₂ persistence algorithms.
    for points in (square, nonagon, eleven)
        diagrams = (planar_rips_h1(points; squared=true), planar_rips_h2(points; squared=true))
        for grade in unique(sum(abs2, a .- b) for a in points for b in points)
            components = classify(points, grade)
            for (degree, bars) in enumerate(diagrams)
                total = sum(get(c.sphere_counts, degree, 0) for c in components)
                @test total == count(interval -> interval[1] <= grade < interval[2], bars)
            end
        end
    end

    rng = MersenneTwister(27182)
    for n in 5:9
        points = [(rand(rng, -4:4), rand(rng, -4:4)) for _ in 1:n]
        grades = unique(sum(abs2, a .- b) for a in points for b in points)
        for grade in grades, component in classify(points, grade)
            @test component.sphere_counts == small_wedge_integral_counts(points[component.vertices], grade)
        end
    end
end
