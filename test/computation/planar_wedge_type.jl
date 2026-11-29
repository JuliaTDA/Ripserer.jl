using Random, Test, TDARipserer

function modular_rank!(matrix, modulus)
    rank = 0
    for col in axes(matrix, 2)
        pivot = findfirst(
            i -> !iszero(mod(matrix[i, col], modulus)), (rank + 1):size(matrix, 1)
        )
        isnothing(pivot) && continue
        pivot += rank
        rank += 1
        matrix[[rank, pivot], :] = matrix[[pivot, rank], :]
        unit = invmod(matrix[rank, col], modulus)
        for row in (rank + 1):size(matrix, 1)
            factor = mod(matrix[row, col] * unit, modulus)
            for j in col:size(matrix, 2)
                matrix[row, j] = mod(matrix[row, j] - factor * matrix[rank, j], modulus)
            end
        end
    end
    return rank
end

# Independently enumerate all simplices, including higher ones, and use signed boundaries.
function full_flag_betti(adjacency, vertices, modulus)
    n = length(vertices)
    simplices = [Int[] for _ in 1:n]
    for mask in 1:((1 << n) - 1)
        selected = [k for k in 1:n if !iszero(mask & (1 << (k - 1)))]
        all(
            adjacency[vertices[k], vertices[l]] for k in selected for l in selected if k < l
        ) || continue
        push!(simplices[length(selected)], mask)
    end
    ranks = zeros(Int, n + 1)
    for size in 2:n
        previous = Dict(mask => k for (k, mask) in enumerate(simplices[size - 1]))
        matrix = zeros(Int, length(previous), length(simplices[size]))
        for (col, mask) in enumerate(simplices[size])
            sign = 1
            for i in 1:n
                bit = 1 << (i - 1)
                if !iszero(mask & bit)
                    matrix[previous[mask ⊻ bit], col] = sign
                    sign = -sign
                end
            end
        end
        ranks[size] = modular_rank!(matrix, modulus)
    end
    return [length(simplices[k]) - ranks[k] - ranks[k + 1] for k in 1:n]
end

function square_valid(adjacency, cycle, transversal)
    a, b, c, d = cycle
    return allunique(cycle) &&
           all(v -> v ∉ transversal, cycle) &&
           adjacency[a, b] &&
           adjacency[b, c] &&
           adjacency[c, d] &&
           adjacency[d, a] &&
           !adjacency[a, c] &&
           !adjacency[b, d]
end

@testset "Wedge classification and witnesses" begin
    pentagon = [(0, 3), (3, 1), (2, -2), (-2, -2), (-3, 1)]
    graph_result = planar_wedge_type(pentagon; squared_cutoff=16)
    @test graph_result.induced_square === nothing
    @test only(graph_result.components) == (vertices=1:5, circles=1, two_spheres=0)
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    @test planar_wedge_type(square; squared_cutoff=1).induced_square == (1, 2, 3, 4)
    @test planar_wedge_type(square; squared_cutoff=1, transversal=[1, 3]).components ==
        [(vertices=1:4, circles=1, two_spheres=0)]
    two = vcat(square, [(x + 20, y) for (x, y) in pentagon], [(40, 40)])
    @test planar_wedge_type(two; squared_cutoff=16).components == [
        (vertices=1:4, circles=0, two_spheres=0),
        (vertices=5:9, circles=1, two_spheres=0),
        (vertices=[10], circles=0, two_spheres=0),
    ]
    @test planar_wedge_type(
        vcat(square, [(10, 0)]); squared_cutoff=1, transversal=Set((2, 5))
    ).components == [
        (vertices=1:4, circles=1, two_spheres=0), (vertices=[5], circles=0, two_spheres=0)
    ]
    hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    octa = [sum(abs2, p .- q) <= 324 for p in hexagon, q in hexagon]
    for t in ((), (1,), (1, 4), (2, 5), (3, 6))
        result = planar_wedge_type(hexagon; squared_cutoff=324, transversal=t)
        @test result.components === nothing && square_valid(octa, result.induced_square, t)
    end
    # Independent full flags detect a 2-sphere even though the sufficient criterion fails.
    @test full_flag_betti(octa, 1:6, 3) == [1, 0, 1, 0, 0, 0]
    @test isempty(planar_wedge_type(Tuple{Int,Int}[]; squared_cutoff=0).components)
    repeated = [(0, 0), (1, 1), (0, 0)]
    @test planar_wedge_type(repeated; squared_cutoff=0, transversal=(1, 2)).components == [
        (vertices=[1, 3], circles=0, two_spheres=0),
        (vertices=[2], circles=0, two_spheres=0),
    ]
    @test length(
        planar_wedge_type([(0.0, 0), (0.1, 0)]; squared_cutoff=1//100).components
    ) == 2
    @test length(
        planar_wedge_type([(0.0, 0), (0.1, 0)]; squared_cutoff=Rational{BigInt}(0.1)^2).components,
    ) == 1
    @test length(
        planar_wedge_type(
            [(typemin(Int), 0), (typemax(Int), 0)]; squared_cutoff=(big(2)^64-1)^2
        ).components,
    ) == 1
    # A simplex on 90 sites has more than 2^89 faces.
    clique = [(x, 0) for x in 1:90]
    @test only(
        planar_wedge_type(clique; squared_cutoff=89^2, transversal=[3]).components
    ).circles == 0
    for t in ([1, 2], [1, 1], [0], [5], [1.0], [true])
        @test_throws ArgumentError planar_wedge_type(
            square; squared_cutoff=1, transversal=t
        )
    end
    for points in ([(Inf, 0)], [(0, NaN)], [(0, 1, 2)], [missing], [Set((0, 1))])
        @test_throws ArgumentError planar_wedge_type(points; squared_cutoff=1)
    end
    for cutoff in (-1, Inf, NaN, "x")
        @test_throws ArgumentError planar_wedge_type(square; squared_cutoff=cutoff)
    end
end

@testset "Euler count on the abstract suspension of a pentagon" begin
    # This is the graph-level counting step; the fixture has no asserted planar realization.
    adjacency = falses(7, 7)
    for i in 1:5
        j = mod1(i + 1, 5)
        adjacency[i, j] = adjacency[j, i] = true
        for apex in 6:7
            adjacency[i, apex] = adjacency[apex, i] = true
        end
    end
    marked = [i > 5 for i in 1:7]
    component = TDARipserer._wedge_component(adjacency, collect(1:7), marked, true)
    @test (component.circles, component.two_spheres) == (0, 1)
    @test full_flag_betti(adjacency, 1:7, 3) == [1, 0, 1, 0, 0, 0, 0]
end

@testset "Full signed flag-complex oracle" begin
    rng = MersenneTwister(27072)
    for _ in 1:24
        n = rand(rng, 3:8)
        points = [(rand(rng, -4:4), rand(rng, -4:4)) for _ in 1:n]
        grade = rand(rng, 4:35)
        adjacency = [sum(abs2, p .- q) <= grade for p in points, q in points]
        for transversal in (
            Int[],
            [rand(rng, 1:n)],
            [i for i in 1:n if all(j -> !adjacency[i, j], 1:(i - 1))],
        )
            result = planar_wedge_type(
                points; squared_cutoff=grade, transversal=transversal
            )
            if !isnothing(result.induced_square)
                @test isnothing(result.components) &&
                    square_valid(adjacency, result.induced_square, transversal)
                continue
            end
            @test sort!(vcat((v.vertices for v in result.components)...)) == 1:n
            for component in result.components, modulus in (2, 3)
                betti = full_flag_betti(adjacency, component.vertices, modulus)
                @test betti == [
                    if k == 1
                        1
                    elseif k == 2
                        component.circles
                    elseif k == 3
                        component.two_spheres
                    else
                        0
                    end for k in eachindex(betti)
                ]
            end
        end
    end
end

@testset "Octahedron transversal" begin
    hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
    circle = [(28, 0), (46, 0), (46, 18), (28, 18)]
    points = vcat(hexagon, circle, [(x + 74, y) for (x, y) in hexagon])
    classify(p, t=()) = planar_wedge_type(
        p; squared_cutoff=324, transversal=t, obstruction=:octahedron
    )
    @test classify(circle).components == [(vertices=1:4, circles=1, two_spheres=0)]
    @test classify(hexagon, [1]).components == [(vertices=1:6, circles=0, two_spheres=1)]
    @test classify(points, [1, 11]).components == [(vertices=1:16, circles=1, two_spheres=2)]
    @test classify(points, [1]).components === nothing
    pairs = classify(points, [1]).induced_octahedron
    @test length(unique(vcat(collect.(pairs)...))) == 6
    @test all(ij -> 1 ∉ ij && sum(abs2, points[ij[1]] .- points[ij[2]]) > 324, pairs)
    @test all(sum(abs2, points[i] .- points[j]) <= 324 for
              (a, p) in enumerate(pairs) for q in pairs[(a + 1):end] for i in p for j in q)
    @test isempty(classify(Tuple{Int,Int}[]).components)
    @test_throws ArgumentError classify(points, [1, 2])
    @test_throws ArgumentError planar_wedge_type(circle; squared_cutoff=324, obstruction=:unknown)
end
