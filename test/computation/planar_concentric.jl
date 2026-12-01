using Test, TDARipserer, SparseArrays

@testset "Concentric wedge criteria and edge conventions" begin
    two = [(2, 0), (0, 3)]
    @test isnothing(planar_concentric_wedge_type(two; squared_cutoff=13))
    @test isnothing(planar_concentric_homology(two; squared_cutoff=13, degree=2))
    certificate = planar_concentric_wedge_type(two; squared_cutoff=13, closed=false)
    @test certificate.criterion == :radial_gap
    @test certificate.components == [[1], [2]]
    @test certificate.squared_radii == [4, 9]

    no_tie = [(2, 0), (3, 0)]
    @test planar_concentric_wedge_type(no_tie; squared_cutoff=13).components == [[1, 2]]
    @test planar_concentric_homology(no_tie; squared_cutoff=13, degree=2).betti == 0

    three = [(5, 0), (9, 0), (15, 0)]
    @test planar_concentric_wedge_type(three; squared_cutoff=100, closed=false).criterion ==
          :radial_gap
    @test isnothing(planar_concentric_wedge_type(three; squared_cutoff=100))
    @test isnothing(planar_concentric_homology(three; squared_cutoff=100, degree=2))
    @test isnothing(planar_concentric_wedge_type(three; squared_cutoff=101, closed=false))
    @test planar_concentric_wedge_type(three; squared_cutoff=99).components == [[1, 2, 3]]
    irrational_gap = [(1, 0), (2, 0), (1, 3)]
    @test planar_concentric_wedge_type(irrational_gap; squared_cutoff=4.6).criterion ==
          :radial_gap
    @test isnothing(planar_concentric_wedge_type(irrational_gap; squared_cutoff=4.7))

    centered = [(4, 7), (-4, 7), (0, 10), (0, 4), (4, 7)]
    cert = planar_concentric_wedge_type(centered; center=(0, 7), squared_cutoff=1)
    @test cert.layers == [[3, 4], [1, 2, 5]]
    @test cert.components == [[1, 5], [2], [3], [4]]
    @test planar_concentric_wedge_type(centered; center=(0, 7), squared_cutoff=0,
                                        closed=false).components == [[1], [2], [3], [4], [5]]
    @test isnothing(planar_concentric_wedge_type([(0, 0), (1, 0)]; squared_cutoff=1))
    @test isempty(planar_concentric_wedge_type(Tuple{Int,Int}[]; squared_cutoff=1).components)
    @test_throws ArgumentError planar_concentric_wedge_type(two; squared_cutoff=Inf)
    @test_throws ArgumentError planar_concentric_wedge_type(two; center=(0, NaN), squared_cutoff=1)
end

@testset "Separated two-circle wedge criterion at every cutoff" begin
    inner, outer = 517638 // 10^6, 1
    points = [(inner, 0), (-inner, 0), (outer, 0), (-outer, 0), (0, outer)]
    cutoffs = unique([sum(abs2, p .- q) for p in points for q in points])
    for closed in (false, true), cutoff in vcat(cutoffs, [10])
        cert = planar_concentric_wedge_type(points; squared_cutoff=cutoff, closed=closed)
        @test cert.criterion == (iszero(cutoff) ? :zero_cutoff : :separated_two_circles)
    end
    @test isnothing(planar_concentric_wedge_type([(0.517639, 0), (1, 0)]; squared_cutoff=2))
    @test isnothing(planar_concentric_homology(points; squared_cutoff=2, degree=2))
end

@testset "Exact integral high-degree homology on the innermost layer" begin
    half = [(5, 0), (3, 4), (0, 5), (-3, 4)]
    circle = vcat(half, [(-x, -y) for (x, y) in half])
    extra = [(9, 0), (0, 9), (-9, 0), (15, 0), (0, 15), (100, 0)]
    points = vcat(circle, extra)
    for closed in (false, true)
        precedes = closed ? (<=) : (<)
        distances = [Int(precedes(sum(abs2, p .- q), 99)) for p in points, q in points]
        for i in axes(distances, 1)
            distances[i, i] = 0
        end
        diagrams = ripserer(Rips(sparse(distances); threshold=1); dim_max=5, modulus=2)
        for degree in 2:5
            reduced = planar_concentric_homology(points; squared_cutoff=99, degree, closed)
            @test reduced == (betti=Int(degree == 3), torsion_orders=BigInt[])
            @test reduced.betti == length(diagrams[degree + 1])
        end
    end
    @test planar_concentric_homology(vcat(points, circle); squared_cutoff=99, degree=3).betti == 1
    octahedron = circle[[1, 2, 4, 5, 6, 8]]
    @test planar_concentric_homology(vcat(octahedron, extra); squared_cutoff=99, degree=2) ==
          (betti=1, torsion_orders=BigInt[])
    @test planar_concentric_homology(circle; squared_cutoff=100, degree=3).betti == 0
    @test planar_concentric_homology(circle; squared_cutoff=100, degree=3, closed=false).betti == 1
    @test_throws ArgumentError planar_concentric_homology(points; squared_cutoff=99, degree=1)
end
