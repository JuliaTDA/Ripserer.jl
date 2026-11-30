using TDARipserer, Test, Random

function ordinary_h2(points)
    sites = unique([(Rational{BigInt}(x), Rational{BigInt}(y)) for (x, y) in points])
    length(sites) < 6 && return Tuple{Rational{BigInt},Rational{BigInt}}[]
    distances = [sum(abs2, p .- q) for p in sites, q in sites]
    values = sort!(unique(vec(distances)))
    ranks = [searchsortedfirst(values, x) - 1 for x in distances]
    diagram = ripserer(ranks; dim_max=2, threshold=length(values) - 1)[3]
    return sort!([(values[Int(birth(i)) + 1], values[Int(death(i)) + 1]) for i in diagram])
end

# Separate F₂ reducer on bit masks. It only deals with unlabelled column spaces.
function bit_rank(columns)
    pivots = Dict{Int,BigInt}()
    for column in columns
        z = big(column)
        while !iszero(z)
            pivot = ndigits(z; base=2)
            if !haskey(pivots, pivot)
                pivots[pivot] = z
                break
            end
            z ⊻= pivots[pivot]
        end
    end
    return length(pivots)
end

# Independent persistent-image calculation. Compute all 2-cycles in the source
# from ordinary triangle boundaries, then quotient by tetrahedron boundaries at target.
function image_ranks_match(points, intervals, grades)
    n = length(points)
    dist = [sum(abs2, p .- q) for p in points, q in points]
    edges = [(i, j) for i in 1:n for j in (i + 1):n]
    triangles = [(i, j, k) for (i, j) in edges for k in (j + 1):n]
    tetrahedra = [(i, j, k, l) for (i, j, k) in triangles for l in (k + 1):n]
    edge_labels = Dict(e=>k for (k, e) in enumerate(edges))
    triangle_labels = Dict(e=>k for (k, e) in enumerate(triangles))
    grade(cell) = maximum(dist[i, j] for i in cell for j in cell)
    bit(i) = big(1) << (i - 1)
    triangle_boundaries = [
        bit(edge_labels[(a, b)]) | bit(edge_labels[(a, c)]) | bit(edge_labels[(b, c)]) for
        (a, b, c) in triangles
    ]
    tetra_boundaries = [
        bit(triangle_labels[(a, b, c)]) | bit(triangle_labels[(a, b, d)]) |
        bit(triangle_labels[(a, c, d)]) | bit(triangle_labels[(b, c, d)]) for
        (a, b, c, d) in tetrahedra
    ]
    for (at, a) in enumerate(grades)
        source_basis = Dict{Int,Tuple{BigInt,BigInt}}()
        cycles = BigInt[]
        for (i, t) in enumerate(triangles)
            grade(t) <= a || continue
            boundary, chain = triangle_boundaries[i], bit(i)
            while !iszero(boundary)
                pivot = ndigits(boundary; base=2)
                if !haskey(source_basis, pivot)
                    source_basis[pivot] = (boundary, chain)
                    break
                end
                other, representative = source_basis[pivot]
                boundary ⊻= other
                chain ⊻= representative
            end
            iszero(boundary) && push!(cycles, chain)
        end
        for s in grades[at:end]
            boundaries = [
                tetra_boundaries[i] for (i, t) in enumerate(tetrahedra) if grade(t) <= s
            ]
            actual = bit_rank(vcat(boundaries, cycles)) - bit_rank(boundaries)
            actual == count(z -> z[1] <= a && s < z[2], intervals) || return false
        end
    end
    return true
end

@testset "Tag-prefix reduction" begin
    basis = Dict{Int,Tuple{Int,Vector{Int}}}()
    @test isnothing(TDARipserer._h2_insert!(basis, [2, 3], 1))
    @test isnothing(TDARipserer._h2_insert!(basis, [1, 2], 2))
    @test isnothing(TDARipserer._h2_insert!(basis, [1], 3))
    # This single boundary displaces a column at each of three distinct ages.
    @test TDARipserer._h2_insert!(basis, [3], 0) == 3
    @test [basis[i][1] for i in 1:3] == [2, 1, 0]
    rng = MersenneTwister(27121)
    for _ in 1:30
        empty!(basis)
        originals = Tuple{Int,Int}[]
        for grade in 1:8
            for tag in vcat(zeros(Int, rand(rng, 0:3)), fill(grade, rand(rng, 1:3)))
                support = filter(_ -> rand(rng, Bool), 1:10)
                push!(originals, (tag, sum((1 << (i - 1) for i in support); init=0)))
                TDARipserer._h2_insert!(basis, support, tag)
            end
            @test all(
                t ->
                    count(e -> e[1] <= t, values(basis)) ==
                    bit_rank([z for (age, z) in originals if age <= t]),
                0:grade,
            )
        end
    end
end

@testset "Ambient planar H₂ barcode" begin
    hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    cap = vcat(hexagon, [(0, 0)])
    delayed = vcat(hexagon, [(8, 3)])
    distinct_copies = vcat(hexagon, [(10, 1)])
    mixed = vcat(
        hexagon, [(28, 0), (46, 0), (46, 18), (28, 18)], [(x + 74, y) for (x, y) in hexagon]
    )
    @test planar_rips_h2(hexagon; squared=true) == [(324, 400)]
    @test isempty(planar_rips_h2(cap; squared=true))
    @test planar_rips_h2(delayed; squared=true) == [(324, 333)]
    @test planar_rips_h2(mixed; squared=true) == [(324, 400), (324, 400)]
    @test planar_rips_h2(vcat(hexagon, hexagon); squared=true) == [(324, 400)]
    @test planar_rips_h2(reverse(delayed); squared=true) == [(324, 333)]
    @test isempty(planar_rips_h2([(3k, 5k) for k in 1:2048]; squared=true))
    @test isempty(planar_rips_h2(Tuple{Int,Int}[]; squared=true))
    diagram = planar_rips_h2(hexagon)
    @test dim(diagram) == 2 && (birth(only(diagram)), death(only(diagram))) == (18.0, 20.0)
    # Uniform scaling can make Float64 Euclidean endpoints unrepresentable.
    for scale in (big(2)^1100, 1//(big(2)^1100))
        stretched = [(scale * x, scale * y) for (x, y) in hexagon]
        @test planar_rips_h2(stretched; squared=true) == [(324scale^2, 400scale^2)]
        @test_throws ArgumentError planar_rips_h2(stretched)
    end
    translated = [(x + big(2)^300, y - big(2)^305) for (x, y) in hexagon]
    @test planar_rips_h2(translated; squared=true) == [(324, 400)]
    @test_throws ArgumentError planar_rips_h2([(0, Inf)]; squared=true)
    for cloud in (hexagon, cap, delayed, distinct_copies, mixed)
        @test planar_rips_h2(cloud; squared=true) == ordinary_h2(cloud)
    end
    for cloud in (hexagon, cap, delayed, distinct_copies)
        grades = sort!(unique([sum(abs2, p .- q) for p in cloud for q in cloud]))
        @test image_ranks_match(cloud, planar_rips_h2(cloud; squared=true), grades)
    end
    # An actual nine-site example where a displaced older column takes a later-born
    # positive pivot during a tetrahedron insertion. Its two intervals overlap.
    interacting = [
        (-147, 41),
        (-138, -48),
        (-70, -119),
        (-68, 125),
        (20, -148),
        (39, 154),
        (106, -83),
        (110, 97),
        (160, 11),
    ]
    bars = planar_rips_h2(interacting; squared=true)
    @test bars == ordinary_h2(interacting) == [(69800, 79056), (72133, 73540)]
    @test image_ranks_match(
        interacting, bars, [0, 69799, 69800, 72132, 72133, 73539, 73540, 79055, 79056]
    )
    rng = MersenneTwister(27120)
    clouds = [[(rand(rng, -3:3), rand(rng, -3:3)) for i in 1:rand(rng, 6:11)] for _ in 1:20]
    for _ in 1:24
        ring = [(4x + rand(rng, -3:3), 4y + rand(rng, -3:3)) for (x, y) in hexagon]
        for i in 1:rand(rng, 0:4)
            p = rand(rng, ring)
            push!(ring, (p[1] + rand(rng, -8:8), p[2] + rand(rng, -8:8)))
        end
        push!(clouds, ring)
    end
    @test all(p -> planar_rips_h2(p; squared=true) == ordinary_h2(p), clouds)
end

@testset "Compressed edge links and selected generators" begin
    hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    clustered = [(3x + dx, 3y) for (x, y) in hexagon for dx in 0:1]
    @test_throws ArgumentError planar_h2_generators(hexagon; selection=:unknown)
    @test_throws ArgumentError planar_rips_h2(hexagon; backend=:unknown)
    @test length(planar_h2_generators(clustered; selection=:births)) <
          length(planar_h2_generators(clustered))
    clouds = [hexagon, clustered, vcat(hexagon, hexagon[1:2]), reverse(clustered)]
    rng = MersenneTwister(27145)
    append!(clouds, [[(rand(rng, -4:4), rand(rng, -4:4)) for _ in 1:n]
                    for n in 6:12 for _ in 1:5])
    for pts in clouds
        all_supports = planar_h2_generators(pts)
        selected = planar_h2_generators(pts; selection=:births)
        @test all(in(all_supports), selected) && length(selected) <= binomial(length(pts), 2)
        exact = ordinary_h2(pts)
        @test planar_rips_h2(pts; squared=true) == exact
        @test planar_rips_h2(pts; squared=true, backend=:octahedral) == exact
        sites = TDARipserer._planar_exact_sites(pts)
        ranks, vals, _ = TDARipserer._planar_grades(sites)
        pairs = TDARipserer._planar_h2_pairs(ranks, vals, copy(selected))
        @test [(vals[a], vals[b]) for (a, b) in pairs] == exact
    end
end
