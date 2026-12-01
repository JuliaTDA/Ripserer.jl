using TDARipserer, Random, Test

function ordinary_pairs(input)
    p = unique([(Rational{BigInt}(x), Rational{BigInt}(y)) for (x, y) in input])
    length(p) < 4 && return []
    d = [(x[1] - y[1])^2 + (x[2] - y[2])^2 for x in p, y in p]
    levels = sort!(unique(vec(d)))
    ranks = [searchsortedfirst(levels, v) - 1 for v in d]
    diagram = ripserer(ranks; threshold=length(levels) - 1)[2]
    return sort!([(levels[Int(birth(i)) + 1], levels[Int(death(i)) + 1]) for i in diagram])
end

@testset "Implicit planar H₁ from coordinates" begin
    rng = MersenneTwister(2502901)
    grid = [(x, y) for x in 0:3 for y in 0:4]
    slit = [
        (1000, 12),
        (631, 788),
        (-217, 979),
        (-895, 432),
        (-907, -427),
        (-220, -980),
        (622, -792),
        (57, 13),
    ]
    pts = [slit, grid, [(0, 0), (2, 0), (7, 0), (8, 6), (-1, 5)], [(j, 0) for j in 1:17]]
    for n in (11, 15, 24)
        push!(
            pts,
            [
                (
                    round(Int, 10000cospi(2i / n)) + rand(rng, 0:9),
                    round(Int, 10000sinpi(2i / n)) + rand(rng, 0:9),
                ) for i in 1:n
            ],
        )
    end
    for n in (5, 8, 14, 25, 40, 60)
        push!(pts, [(rand(rng, -300:300), rand(rng, -300:300)) for _ in 1:n])
    end
    for p in pts
        expected = ordinary_pairs(p)
        @test planar_rips_h1(p; backend=:subquadratic, squared=true) == expected
        @test planar_rips_h1(shuffle(rng, p); backend=:subquadratic, squared=true) ==
            expected
    end
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    huge = big(2)^1100
    @test planar_rips_h1(
        [(x//huge, y//huge) for (x, y) in square]; backend=:subquadratic, squared=true
    ) == [(1//huge^2, 2//huge^2)]
    @test planar_rips_h1([square; square]; backend=:subquadratic, squared=true) == [(1, 2)]
    @test_throws ArgumentError planar_rips_h1(square; backend=:unknown)
    @test death(only(planar_rips_h1(square; backend=:subquadratic))) == sqrt(2.0)

    # The complete refined edge filtration respects every original strict comparison
    # while separating all ties. Verify this directly on a grid with many ties.
    lattice, _ = TDARipserer._planar_lattice(grid)
    perturbed = TDARipserer._planar_refine(lattice)
    ordered = sort!([
        (
            TDARipserer._planar_dist2(perturbed[i], perturbed[j]),
            TDARipserer._planar_dist2(lattice[i], lattice[j]),
        ) for i in eachindex(lattice) for j in 1:(i - 1)
    ])
    @test allunique(first.(ordered))
    @test issorted(last.(ordered))
end

@testset "Block, slice, and lifted-plane primitives" begin
    p = [(big(x)//1, big(y)//1) for x in -2:2 for y in -2:2]
    for direction in (1, -1)
        # Both groups exceed the linear-scan cutoff and contain vertical hull edges.
        ap = [(big(-2 - i%5)//1, big((7i)%31 - 13)//1) for i in 1:26]
        q = [(big(1 + i%4)//1, big((11i)%37 - 16)//1) for i in 1:32]
        xy = [(direction * x, y) for (x, y) in [ap; q]]
        red = collect(eachindex(ap))
        blue = collect((length(ap) + 1):length(xy))
        for t in (30, 95)
            actual = TDARipserer._planar_group_spans(xy, red, blue, 0//1, t, direction)
            for (k, i) in enumerate(red)
                y = [
                    TDARipserer._planar_line_crossing(xy[i], xy[j], 0//1) for
                    j in blue if TDARipserer._planar_dist2(xy[i], xy[j]) <= t
                ]
                @test actual[k] == (isempty(y) ? nothing : extrema(y))
            end
        end
    end
    # Force true sampled-plane cutting even though tiny batches normally scan directly.
    A, B, C = collect(1:3:25), collect(2:3:25), collect(3:3:25)
    for t in (1, 5, 9)
        output = TDARipserer._PlanarTriangles.marked_triangles(
            p, A, B, C, t, 3, 2; direct_limit=0
        )
        expected = [
            i for i in A if any(
                max(
                    TDARipserer._planar_dist2(p[i], p[j]),
                    TDARipserer._planar_dist2(p[i], p[k]),
                    TDARipserer._planar_dist2(p[j], p[k]),
                ) <= t for j in B for k in C
            )
        ]
        @test output == expected
    end
end

@testset "Original-grade planar H₁" begin
    grid = [(x, y) for x in 0:2 for y in 0:2]
    for mask in 0:(2^length(grid) - 1)
        cloud = [p for (i, p) in enumerate(grid) if isodd(mask >> (i - 1))]
        @test planar_rips_h1(cloud; backend=:real, squared=true) == ordinary_pairs(cloud)
    end

    # Rational points from four arcs of the same circle force a large cocircular
    # face. Include a duplicate, a site on a slit, and alternate coordinate types.
    arc = [((1 - t^2)/(1 + t^2), 2t/(1 + t^2)) for t in (0//1, 1//4, 1//2, 3//4)]
    circle = vcat(arc, [(-y, x) for (x, y) in arc], [(-x, -y) for (x, y) in arc],
        [(y, -x) for (x, y) in arc])
    ring = [(100x, 100y) for (x, y) in circle]
    rng = MersenneTwister(25031)
    fixtures = [
        circle,
        [ring; [(60, 0), (30, 0), (60, 0)]],
        [(float(x), float(y)) for (x, y) in circle],
        [(i//3, 2i//7) for i in -9:9],
        [(x//big(2)^1100, y//big(2)^1100) for (x, y) in grid],
        [(x//5, y//7) for (x, y) in grid],
        [(rand(rng), rand(rng)) for _ in 1:40],
    ]
    for points in fixtures
        expected = ordinary_pairs(points)
        @test planar_rips_h1(points; backend=:real, squared=true) == expected
        @test planar_rips_h1(shuffle(rng, points); backend=:real, squared=true) == expected
        lattice, _ = TDARipserer._planar_lattice(points)
        refined = TDARipserer._planar_refine(lattice)
        index = TDARipserer._PlanarOrder.order_index(refined, 2)
        @test sort!(TDARipserer._planar_scan_rng(lattice)) ==
            TDARipserer._PlanarOrder.rng_edges(index)
    end
    @test death(only(planar_rips_h1(grid[[1, 2, 4, 5]]; backend=:real))) == sqrt(2.0)
    @test_throws ArgumentError planar_rips_h1([(Inf, 1.0)]; backend=:real)
end

@testset "Automatic planar H₁ grid dispatch" begin
    for side in (8, 16)
        grid = [(x//3, y//3) for x in 1:side for y in 1:side]
        @test TDARipserer._planar_auto_grid(first(TDARipserer._planar_lattice(grid)))
        @test planar_rips_h1(grid; squared=true) == ordinary_pairs(grid)
        grid[end] = (grid[end][1], grid[end][2] + 1//7)
        @test !TDARipserer._planar_auto_grid(first(TDARipserer._planar_lattice(grid)))
    end
    smaller = [(x, y) for x in 1:7 for y in 1:7]
    @test !TDARipserer._planar_auto_grid(first(TDARipserer._planar_lattice(smaller)))
end
