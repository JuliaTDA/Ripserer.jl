using Test
using TDARipserer

@testset "Exact inputs and singleton grades" begin
    e = planar_edge_link([(0, 0), (4, 0)], 2, 1)
    @test e.squared_distance == 16//1
    @test !e.homotopy_equivalence
    @test only(e.generators) == (relative_degree=1, opposite_pairs=[(1, 2)])
    pair = [(big(1) << 100, 0), (0, 0)]
    @test planar_edge_link(pair, 1, 2).squared_distance == big(1) << 200
    @test planar_edge_link([(0.0, 0), (0.1, 0)], 1, 2).squared_distance ==
        Rational{BigInt}(0.1)^2
    @test planar_edge_link([[0//1, 0//1], [1//3, 0//1]], 1, 2).squared_distance == 1//9
    for (cloud, a, b) in (
        ([(0, 0), (0, 0)], 1, 2),
        ([(1, 0), (0, 0), (0, 1)], 1, 2),
        ([(0, 0), (1, 0)], 0, 1),
        ([(0, 0), (1, 0)], 1, 1),
        ([(0, 0), (Inf, 0)], 1, 2),
        ([(0, 0, 0), (1, 0, 0)], 1, 2),
    )
        @test_throws ArgumentError planar_edge_link(cloud, a, b)
    end
end

@testset "Link connectivity and compact sphere supports" begin
    for v in ((1, 0), (2, 1))
        c = planar_edge_link([(0, 0), (4, 0), v], 1, 2)
        @test c.homotopy_equivalence && isempty(c.generators)
    end
    diamond = [(0, 0), (10, 0), (5, 6), (5, -6)]
    event = planar_edge_link(diamond, 1, 2)
    @test !event.homotopy_equivalence
    @test only(event.generators) == (relative_degree=2, opposite_pairs=[(1, 2), (3, 4)])
    # The first formerly opposite pair in a near-regular octagon kills the old 3-sphere.
    pts = [
        (103, 0), (69, 72), (-2, 99), (-70, 73), (-97, 1), (-72, -68), (1, -101), (69, -69)
    ]
    ds(i, j) = sum(abs2, pts[i] .- pts[j])
    grade, a, b = minimum((ds(i, i+4), i, i+4) for i in 1:4)
    c = planar_edge_link(pts, a, b)
    @test c.squared_distance == grade
    g = only(c.generators)
    @test g.relative_degree == 4
    @test sort(first.(g.opposite_pairs) ∪ last.(g.opposite_pairs)) == 1:8
    for (i, p) in enumerate(g.opposite_pairs)
        @test ds(p...) >= grade
        @test all(ds(u, v)<grade for q in g.opposite_pairs[1:(i - 1)] for u in p for v in q)
    end
end

@testset "Relative chain oracle at each grade" begin
    pts = [(7, 2), (1, 8), (-6, 4), (-8, -2), (-2, -8), (5, -7), (11, 5), (13, 9)]
    n = length(pts)
    d = [sum(abs2, pts[i] .- pts[j]) for i in 1:n, j in 1:n]
    distances = [d[i, j] for j in 1:n for i in 1:(j - 1)]
    for j in 1:n, i in 1:(j - 1)
        t = d[i, j]
        count(==(t), distances) == 1 || continue
        c = planar_edge_link(pts, i, j)
        edge = 1<<(i-1) | 1<<(j-1)
        faces = Int[]
        for s in 1:((1 << n) - 1)
            (s & edge) == edge || continue
            selected = [k for k in 1:n if !iszero(s & (1<<(k-1)))]
            maximum(d[u, v] for u in selected for v in selected) <= t && push!(faces, s)
        end
        labels = Dict(f=>k for (k, f) in enumerate(faces))
        pivots = Dict{Int,BigInt}()
        for f in faces
            v = big(0)
            for k in 1:n
                b = 1<<(k-1)
                if !iszero(f & b) && haskey(labels, f ⊻ b)
                    v |= big(1) << (labels[f ⊻ b]-1)
                end
            end
            while !iszero(v)
                k = ndigits(v; base=2)
                if !haskey(pivots, k)
                    pivots[k]=v
                    break
                end
                v ⊻= pivots[k]
            end
        end
        ranks = count_ones.(faces[collect(keys(pivots))])
        for degree in 1:n
            expected =
                count(f->count_ones(f)==degree+1, faces) - count(==(degree), ranks) -
                count(==(degree+1), ranks)
            @test expected == count(g->g.relative_degree==degree, c.generators)
        end
        @test c.homotopy_equivalence == (length(faces)==2*length(pivots))
    end
end

@testset "Large compact support" begin
    # Shift one site of a large near-regular polygon inward. Its opposite pair
    # now has the first opposite distance, while all nonopposite pairs are shorter.
    n = 140
    radius = 1_000_000
    points = [
        (round(Int, radius*cospi(2i/n)), round(Int, radius*sinpi(2i/n))) for i in 0:(n - 1)
    ]
    points[1] = (radius-12, 0)
    half = n ÷ 2
    grade = sum(abs2, points[1] .- points[1 + half])
    @test all(
        (sum(abs2, points[i] .- points[j]) >= grade) == (j-i == half) for j in 1:n for
        i in 1:(j - 1)
    )
    c = planar_edge_link(points, 1, 1+half)
    g = only(c.generators)
    @test g.relative_degree == half
    @test Set(minmax(a, b) for (a, b) in g.opposite_pairs) ==
        Set((i, i+half) for i in 1:half)
end
