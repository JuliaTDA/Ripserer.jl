using TDARipserer, Random, Test

# The ordinary reducer sees only ordinal grades here, so its Float64 endpoints are
# small exact integers even for huge or nearly coincident Euclidean inputs.
function reference_squared(input)
    p = unique([(Rational{BigInt}(x), Rational{BigInt}(y)) for (x, y) in input])
    n = length(p)
    n < 4 && return []
    distances = [(a[1]-b[1])^2+(a[2]-b[2])^2 for a in p, b in p]
    grades = sort!(unique(vec(distances)))
    rank = [searchsortedfirst(grades, d)-1 for d in distances]
    dgm = ripserer(rank; threshold=length(grades)-1)[2]
    return sort!([
        (grades[Int(birth(bar)) + 1], grades[Int(death(bar)) + 1]) for bar in dgm
    ])
end

@testset "Planar diameter-Rips H₁" begin
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    @test planar_rips_h1(square; squared=true) == [(1, 2)]
    @test [(birth(i), death(i)) for i in planar_rips_h1(square)] == [(1.0, sqrt(2.0))]
    @test dim(planar_rips_h1(square)) == 1
    @test planar_rips_h1([square; square]; squared=true) == [(1, 2)]
    @test planar_rips_h1([(x//3, y//3) for (x, y) in square]; squared=true) == [(1//9, 2//9)]
    # The package's floating presentation rounds square roots independently of the
    # active BigFloat precision. Include opposite round-to-nearest-even midpoints.
    for x in (1.0, nextfloat(1.0))
        a, b = Rational{BigInt}(x), Rational{BigInt}(nextfloat(x))
        middle = ((a+b)/2)^2
        wanted = iseven(reinterpret(UInt64, x)) ? x : nextfloat(x)
        @test TDARipserer._planar_float_distance(middle) == wanted
    end
    setprecision(BigFloat, 8) do
        @test death(only(planar_rips_h1(square))) == sqrt(2.0)
    end
    @test isempty(planar_rips_h1(Tuple{Int,Int}[]))
    @test isempty(planar_rips_h1([[1, 2], [2, 3], [7, 1]]))
    @test isempty(planar_rips_h1([(i^2, 0) for i in 1:20]; squared=true))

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
    dent = [(1001, 12), (487, 496), (-12, 997), (-1009, 15), (13, -989)]
    separated = [
        (0, 0), (106, 1), (101, 97), (-3, 102), (305, 2), (397, 5), (404, 99), (310, 101)
    ]
    hexagon = [(-141, -2), (-68, -74), (54, -86), (139, 3), (54, 84), (-62, 93)]
    fixtures = [slit, dent, separated, hexagon, [(x, y) for x in 1:4 for y in 1:5]]
    rng = MersenneTwister(25025)
    push!(
        fixtures, [(1000i+rand(rng, 1:48), 1000j+rand(rng, 1:48)) for i in 1:4 for j in 1:4]
    )
    for n in 5:22, _ in 1:3
        push!(fixtures, [(rand(rng, 1:10000), rand(rng, 1:10000)) for _ in 1:n])
    end
    for pts in fixtures
        expected = reference_squared(pts)
        @test planar_rips_h1(pts; squared=true) == expected
        @test planar_rips_h1(shuffle(rng, pts); squared=true) == expected
    end

    # Ties in the edge lengths are separate from angular/circumcircle degeneracy.
    collinear_triple = [(0, 0), (2, 0), (7, 0), (8, 6), (-1, 5)]
    circle = [((1-t^2)/(1+t^2), 2t/(1+t^2)) for t in (0//1, 1//10, 3//5, 2//1, -7//9)]
    for pts in (collinear_triple, circle)
        lattice, _ = TDARipserer._planar_lattice(pts)
        _, _, has_ties = TDARipserer._planar_grades(lattice)
        @test !has_ties
        @test planar_rips_h1(pts; squared=true) == reference_squared(pts)
    end

    # The bridge occurs twice in this walk, once on each bank.
    sites, _ = TDARipserer._planar_lattice(slit)
    rank, _, tied = TDARipserer._planar_grades(sites)
    @test !tied
    walks, _ = TDARipserer._planar_faces(sites, TDARipserer._planar_rng(sites, rank))
    @test length(only(walks)) > length(unique(only(walks)))
    @test length(planar_rips_h1(fixtures[6])) >= 5

    a = big(2)^1100
    huge = [(a*x, a*y) for (x, y) in square]
    @test planar_rips_h1(huge; squared=true) == [(a^2, 2a^2)]
    @test_throws ArgumentError planar_rips_h1(huge)
    # Adjacent endpoints collapse in Float64 distance units.
    close = [(0, 0), (a, 0), (a, 1), (0, 1)]
    @test planar_rips_h1(close; squared=true) == [(a^2, a^2+1)]
    @test_throws ArgumentError planar_rips_h1(close)
    tiny = [(x//a, y//a) for (x, y) in square]
    @test planar_rips_h1(tiny; squared=true) == [(1//a^2, 2//a^2)]
    @test_throws ArgumentError planar_rips_h1(tiny)
    shifted = [(typemax(Int)-x, typemin(Int)+y) for (x, y) in square]
    @test planar_rips_h1(shifted; squared=true) == [(1, 2)]
    across = [(typemin(Int), 0), (typemax(Int), 0), (typemax(Int), 1), (typemin(Int), 1)]
    @test planar_rips_h1(across; squared=true) == reference_squared(across)
    dyadic = [(0.1x, 0.1y) for (x, y) in square]
    @test planar_rips_h1(dyadic; squared=true) == reference_squared(dyadic)
    @test_throws ArgumentError planar_rips_h1([(0, 1, 2)])
    @test_throws ArgumentError planar_rips_h1([(NaN, 0.0)])
    @test_throws ArgumentError planar_rips_h1([(0.0, Inf)])
end
