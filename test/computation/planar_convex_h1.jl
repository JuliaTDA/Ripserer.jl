using TDARipserer, Random, Test

@testset "Monotone convex half-arcs" begin
    rng = MersenneTwister(1025)
    for n in (1, 7, 24, 25, 113), _ in 1:3
        keys = rand(rng, -10:15, n)
        weights = rand(rng, 1:11, n)
        expanded = sort([v for (v, w) in zip(keys, weights) for _ in 1:w])
        @test TDARipserer._planar_weighted_median(keys, weights) ==
            expanded[cld(length(expanded), 2)]
    end

    accepted = rejected = 0
    for n in 4:23, shape in (:round, :ellipse, :dent)
        points = map(1:n) do i
            angle = 2pi * i / n
            x = round(Int, 100000 * cos(angle)) + rand(rng, -7:7)
            y = round(Int, 100000 * sin(angle)) + rand(rng, -7:7)
            shape == :ellipse && (x *= 5)
            shape == :dent && i == 1 && return (0, 0)
            return (x, y)
        end
        shuffle!(rng, points)
        hull = TDARipserer._planar_strict_hull(points)
        expected =
            length(hull) == n && all(
                issorted([
                    TDARipserer._planar_dist2(hull[i], hull[mod1(i+sign*k, n)]) for
                    k in 0:(n ÷ 2)
                ]) for i in 1:n for sign in (-1, 1)
            )
        answer = TDARipserer._planar_convex_pairs(points)
        @test (answer !== nothing) == expected
        if expected
            accepted += 1
            distance = [TDARipserer._planar_dist2(p, q) for p in points, q in points]
            # Integer squared distances here are exactly representable by Float64.
            ordinary = ripserer(distance; threshold=maximum(distance))[2]
            @test answer == [(Int(birth(x)), Int(death(x))) for x in ordinary]
        else
            rejected += 1
        end
    end
    @test accepted >= 20
    @test rejected >= 20

    # The circular search has to work even when equivalent lengths occur in many rows.
    @test TDARipserer._planar_convex_pairs([(0, 0), (2, 0), (2, 2), (0, 2)]) == [(4, 8)]
    # This ring would require over eight million pair entries on the generic path.
    ring = [
        (round(Int, 10^11*cospi(2i/4096)), round(Int, 10^11*sinpi(2i/4096))) for i in 1:4096
    ]
    answer = planar_rips_h1(ring; squared=true)
    @test length(answer) == 1 && first(answer)[1] < first(answer)[2]
end
