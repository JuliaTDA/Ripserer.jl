using Test
using TDARipserer

const hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]

@testset "Six-site supports and exact grades" begin
    expected = (
        opposite_pairs=((1, 4), (2, 5), (3, 6)), squared_birth=324//1, squared_death=400//1
    )
    g = only(planar_h2_generators(hexagon))
    @test g == expected
    @test g.squared_birth isa Rational{BigInt}
    @test only(planar_h2_generators([(x//3, y//3) for (x, y) in hexagon])) == merge(expected, (; squared_birth=36, squared_death=400//9))
    scale = big(1) << 90
    @test only(planar_h2_generators([(x*scale, y*scale) for (x, y) in hexagon])).squared_death == 400*scale^2
    @test only(planar_h2_generators([(x/8, y/8) for (x, y) in hexagon])).squared_birth == 324//64

    # The longest edges tie with each other, which preserves the interval. A tie
    # between a cross edge and the shortest opposite edge instead closes the gap.
    zero_width = copy(hexagon)
    zero_width[1] = (8, 0)
    @test isempty(planar_h2_generators(zero_width))
    @test isempty(planar_h2_generators([(i, 0) for i in 1:7]))
    @test isempty(planar_h2_generators(Tuple{Int,Int}[]))
    @test isempty(planar_h2_generators(hexagon[1:5]))
    @test_throws ArgumentError planar_h2_generators([(1.0, NaN)])
    @test_throws ArgumentError planar_h2_generators([(0, Inf)])
    @test_throws ArgumentError planar_h2_generators([[1, 2, 3]])

    copies = planar_h2_generators([hexagon; hexagon[1:1]])
    @test length(copies) == 2
    @test copies[1] == g
    @test copies[2] == merge(expected, (; opposite_pairs=((2, 5), (3, 6), (4, 7))))
    ranks, values, _ = TDARipserer._planar_grades(hexagon)
    @test only(TDARipserer._planar_h2_generators(ranks, values)).squared_birth === 324
    @test only(TDARipserer._planar_h2_generators(ranks, big.(values))).squared_birth isa
        BigInt
end

@testset "Signed generator and filling by another site" begin
    pts = [hexagon; [(0, 0)]]
    g = only(planar_h2_generators(pts))
    terms = Dict{NTuple{3,Int},Int}()
    boundary = Dict{NTuple{2,Int},Int}()
    for i in 1:2, j in 1:2, k in 1:2
        a, b, c = g.opposite_pairs[1][i], g.opposite_pairs[2][j], g.opposite_pairs[3][k]
        sign = isodd((i-1)+(j-1)+(k-1)) ? -1 : 1
        terms[(a, b, c)] = sign
        for (u, v, coefficient) in ((b, c, sign), (a, c, -sign), (a, b, sign))
            edge = minmax(u, v)
            boundary[edge] = get(boundary, edge, 0) + (u < v ? coefficient : -coefficient)
        end
        tetrahedron = (a, b, c, 7)
        @test all(
            sum(abs2, pts[u] .- pts[v]) <= g.squared_birth for u in tetrahedron for
            v in tetrahedron
        )
    end
    @test length(terms) == 8
    @test all(iszero, values(boundary))
    # Coning the cycle to label 7 gives a tetrahedral filling already at birth.
    @test g.squared_death > g.squared_birth
end

@testset "All Rips grades against direct induced graphs" begin
    clouds = [
        hexagon,
        [hexagon; [(0, 0), hexagon[2]]],
        [(11, 1), (6, 9), (-4, 10), (-10, -1), (-6, -10), (5, -8), (1, 3), (0, 5)],
        [(round(Int, 100*cospi(2i/9)), round(Int, 100*sinpi(2i/9))) for i in 0:8],
    ]
    for pts in clouds
        n = length(pts)
        d = [sum(abs2, pts[i] .- pts[j]) for i in 1:n, j in 1:n]
        records = planar_h2_generators(pts)
        for t in unique(vec(d))
            actual = Set(
                g.opposite_pairs for g in records if g.squared_birth <= t < g.squared_death
            )
            expected = Set{NTuple{3,Tuple{Int,Int}}}()
            for mask in 1:((1 << n) - 1)
                count_ones(mask) == 6 || continue
                vertices = [i for i in 1:n if !iszero(mask & (1<<(i-1)))]
                all(count(j -> d[i, j] > t, vertices) == 1 for i in vertices) || continue
                missing = [
                    (i, j) for i in vertices for j in vertices if i < j && d[i, j] > t
                ]
                push!(expected, Tuple(missing))
            end
            @test actual == expected
            @test length(actual) ==
                count(g -> g.squared_birth <= t < g.squared_death, records)
        end
    end
end

@testset "Ambient cycle images over the two-element field" begin
    function insert_column!(basis, col)
        while !iszero(col)
            pivot = ndigits(col; base=2)
            if !haskey(basis, pivot)
                basis[pivot] = col
                return nothing
            end
            col ⊻= basis[pivot]
        end
    end

    nonagon = [(round(Int, 100*cospi(2i/9)), round(Int, 100*sinpi(2i/9))) for i in 0:8]
    fixtures = (
        (nonagon, 180^2, 2),
        ([hexagon; hexagon[1:1]], 324, 1),
        ([hexagon; [(0, 0)]], 324, 0),
    )
    for (pts, cutoff, expected) in fixtures
        n = length(pts)
        faces = [Int[] for _ in 1:4]
        for s in 1:((1 << n) - 1)
            k = count_ones(s)
            k > 4 && continue
            ids = [i for i in 1:n if !iszero(s & (1<<(i-1)))]
            if all(sum(abs2, pts[i] .- pts[j]) <= cutoff for i in ids for j in ids)
                push!(faces[k], s)
            end
        end
        bases = [Dict{Int,BigInt}() for _ in 1:2]
        triangle_rows = Dict(f => j for (j, f) in enumerate(faces[3]))
        for k in 3:4
            rows = Dict(f => j for (j, f) in enumerate(faces[k - 1]))
            for face in faces[k]
                column = big(0)
                for i in 1:n
                    bit = 1 << (i-1)
                    if !iszero(face & bit)
                        column ⊻= big(1) << (rows[face ⊻ bit]-1)
                    end
                end
                insert_column!(bases[k - 2], column)
            end
        end
        boundaries = length(bases[2])
        @test length(faces[3])-length(bases[1])-boundaries == expected
        for g in planar_h2_generators(pts)
            g.squared_birth <= cutoff < g.squared_death || continue
            cycle = big(0)
            for a in g.opposite_pairs[1], b in g.opposite_pairs[2], c in g.opposite_pairs[3]
                face = (1<<(a-1)) | (1<<(b-1)) | (1<<(c-1))
                cycle ⊻= big(1) << (triangle_rows[face]-1)
            end
            insert_column!(bases[2], cycle)
        end
        @test length(bases[2])-boundaries == expected
    end
end

@testset "Tied shortest diagonals and six-label order" begin
    # All three diameters have length 10. Distinct copies can supply each of
    # the six vertices independently, without duplicating its anchor choices.
    hex = [(5, 0), (3, 4), (-3, 4), (-5, 0), (-3, -4), (3, -4)]
    records = planar_h2_generators(repeat(hex, 2))
    @test length(records) == 2^6
    @test all(g -> (g.squared_birth, g.squared_death) == (80, 100), records)
    labels = [Tuple(sort!([i for pair in g.opposite_pairs for i in pair])) for g in records]
    expected = sort!([Tuple(sort!(collect(s))) for
                      s in Iterators.product(((i, i + 6) for i in 1:6)...)][:])
    @test labels == expected
end

@testset "Large lens with coincident and projection-tied sites" begin
    # Between the two poles, the three clusters on each side give 18
    # nonisolated labels. Coincident labels independently lift each of the
    # base site's appearances in an octahedral support.
    base = [(-50, 0), (50, 0), [(x, y) for y in (-49, 49) for x in (-24, 0, 24)]...]
    labels = [1, 2, repeat(3:8, 6)...]
    records = planar_h2_generators(base[labels])
    counts = Dict()
    for g in records
        pairs = Tuple(sort!([minmax(labels[i], labels[j]) for (i, j) in g.opposite_pairs]))
        key = (pairs, g.squared_birth, g.squared_death)
        counts[key] = get(counts, key, 0) + 1
    end
    expected = Dict(
        (g.opposite_pairs, g.squared_birth, g.squared_death) =>
            prod(count(==(label), labels) for pair in g.opposite_pairs for label in pair)
        for g in planar_h2_generators(base)
    )
    @test sum(values(expected)) == 3 * 6^4
    @test counts == expected
    sites = [Tuple(sort!([i for pair in g.opposite_pairs for i in pair])) for g in records]
    @test issorted(sites) && allunique(sites)
    @test isempty(planar_h2_generators([(i, y) for y in (-25, 25) for i in 0:34]))
end
