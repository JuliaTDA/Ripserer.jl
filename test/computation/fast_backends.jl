using TDARipserer
using Distances: Cityblock, Euclidean, evaluate
using Random
using SparseArrays
using Test

const PH = TDARipserer
const TestRNG = isdefined(Random, :Xoshiro) ? Random.Xoshiro : MersenneTwister
_signature(diagrams) = [sort!([(birth(b), death(b)) for b in d]) for d in diagrams]

@testset "Edge collapse with short thresholds and vertex grades" begin
    edgeless = Rips([(0.0,), (1.0,)]; radius_graph=true, threshold=0.5)
    @test _signature(ripserer(EdgeCollapsedRips(edgeless); dim_max=0)) ==
        [[(0.0, Inf), (0.0, Inf)]]
    for sparse_input in (false, true)
        partial = Rips([1.0 4.0; 4.0 3.0]; threshold=2.0, sparse=sparse_input)
        @test _signature(ripserer(EdgeCollapsedRips(partial); dim_max=0)) == [[(1.0, Inf)]]
    end
    for D in ([1.0 4.0; 4.0 3.0],
              [-4.0 -2 -1; -2 -3 -2; -1 -2 -2],
              [-2.0 0.5 1.5 2.5; 0.5 -1 2 2; 1.5 2 0 1; 2.5 2 1 1])
        for threshold in (-3.0, -2.0, -1.0, 0.25, 1.5, 2.5, 4.0), adj in (D, sparse(D))
            f = Rips(adj; threshold)
            collapsed = EdgeCollapsedRips(f)
            @test PH.births(collapsed) == PH.births(f)
            @test EdgeCollapsedRips(collapsed).adj === collapsed.adj
            @test PH.threshold(collapsed) == PH.threshold(f)
            dim_max = size(D, 1) - 2
            @test _signature(ripserer(f; dim_max)) == _signature(ripserer(collapsed; dim_max))
        end
    end
end

@testset "Indexed radius graphs" begin
    for T in (Float32, Float64)
        points = [(T(i), T(j)) for i in 1:4 for j in 1:4]
        for radius in T[0, prevfloat(one(T)), 1, sqrt(T(2)), 10]
            graph = Rips(points; radius_graph=true, threshold=radius)
            @test issparse(graph.adj)
            metric = Euclidean(1e-12)
            oracle = [let d = evaluate(metric, points[i], points[j])
                        d <= radius ? d : zero(T)
                      end for i in eachindex(points), j in eachindex(points)]
            @test Matrix(graph.adj) == oracle
            @test _signature(ripserer(points; radius_graph=true, threshold=radius, dim_max=2)) ==
                _signature(ripserer(oracle |> sparse; threshold=radius, dim_max=2))
        end
    end
    points = [(0.3, 0.5), (0.6, 0.1), (1.0, 2.0)]
    r = evaluate(Euclidean(1e-12), points[1], points[2])
    @test Rips(points; threshold=r, radius_graph=true).adj[1, 2] == r
    @test iszero(Rips(points; threshold=prevfloat(r), radius_graph=true).adj[1, 2])
    @test Rips(points; radius_graph=true, threshold=1, metric=Cityblock()).adj ==
        Rips(points; sparse=true, threshold=1, metric=Cityblock()).adj
end

@testset "Paired radius queries preserve the ordered sparse graph" begin
    rng = TestRNG(8157)
    for T in (Float32, Float64), dim in (2, 3)
        side = dim == 2 ? 32 : 11
        points = [ntuple(k -> T(cell[k]), dim) for cell in CartesianIndices(ntuple(_ -> side, dim))][:]
        shuffle!(rng, points)
        X = PH.to_matrix(points)
        tree = PH.KDTree(X)
        metric = Euclidean(1e-12)
        for cutoff in (prevfloat(one(T)), one(T), prevfloat(sqrt(T(2))), sqrt(T(2)))
            reference = PH._radius_adjacency(tree, X, metric, cutoff, PH._radius_search_bound(cutoff, dim))
            for mode in (true, :auto)
                filtration = Rips{Int32}(points; threshold=cutoff, radius_graph=mode, verbose=true)
                actual = filtration.adj
                @test issparse(actual) && actual.colptr == reference.colptr &&
                      rowvals(actual) == rowvals(reference) && isequal(nonzeros(actual), nonzeros(reference))
                @test threshold(filtration) === cutoff
            end
        end
    end
end

@testset "Tight bounds preserve radius graphs in higher dimensions" begin
    rng = TestRNG(4365)
    metric = Euclidean(1e-12)
    for T in (Float32, Float64), dim in (5, 8, 12, 16)
        points = [ntuple(_ -> T(1000) + rand(rng, T), dim) for _ in 1:2048]
        X = PH.to_matrix(points)
        tree = PH.KDTree(X)
        cutoff = minimum(1:16) do i
            distances = [evaluate(metric, view(X, :, i), view(X, :, j)) for j in axes(X, 2) if i != j]
            partialsort!(distances, 4)
        end
        for radius in (prevfloat(cutoff), cutoff, nextfloat(cutoff))
            search_radius = PH._radius_search_bound(radius, dim)
            @test PH._sparse_radius_sample(tree, X, search_radius)
            reference = PH._radius_adjacency(tree, X, metric, radius, search_radius)
            for mode in (true, :auto)
                actual = Rips(points; threshold=radius, radius_graph=mode).adj
                @test issparse(actual) && actual.colptr == reference.colptr &&
                      rowvals(actual) == rowvals(reference) && isequal(nonzeros(actual), nonzeros(reference))
            end
        end
    end

    points = [ntuple(_ -> rand(rng), 5) for _ in 1:2048]
    X = PH.to_matrix(points)
    tree = PH.KDTree(X)
    search_radius = PH._radius_search_bound(0.5, 5)
    @test !PH._sparse_radius_sample(tree, X, search_radius)
    reference = PH._radius_adjacency(tree, X, metric, 0.5, search_radius)
    actual = Rips(points; threshold=0.5, radius_graph=true).adj
    @test actual.colptr == reference.colptr && rowvals(actual) == rowvals(reference) &&
          isequal(nonzeros(actual), nonzeros(reference))
end

@testset "RedZeD endpoint and simplex parity" begin
    rng = MersenneTwister(19)
    square = [0.0 1 2 1; 1 0 1 2; 2 1 0 1; 1 2 1 0]
    @test _signature(ripserer(Rips(square); dim_max=9, alg=:redzed))[2] == [(1, 2)]
    @test _signature(ripserer(Rips(zeros(1, 1)); dim_max=0, alg=:redzed)) == [[(0, Inf)]]
    for T in (Float32, Float64), fixture in (:ties, :metric, :nonmetric)
        D = if fixture == :ties
            T.(square)
        elseif fixture == :metric
            PH.distances([Tuple(p) for p in eachcol(rand(rng, T, 4, 24))])
        else
            A = rand(rng, T, 24, 24)
            [i == j ? zero(T) : A[min(i, j), max(i, j)] for i in 1:24, j in 1:24]
        end
        for limit in T[0, 0.7, 1, Inf], cutoff in (0.0, 0.3)
            dim = min(3, size(D, 1) - 2)
            f = Rips(D; threshold=limit)
            actual = ripserer(f; alg=:redzed, dim_max=dim, cutoff)
            @test _signature(actual) == _signature(ripserer(f; dim_max=dim, cutoff))
            for bar in Iterators.flatten(actual)
                @test birth(birth_simplex(bar)) == birth(bar)
                @test death_simplex(bar) === nothing ? !isfinite(bar) :
                    birth(death_simplex(bar)) == death(bar)
            end
        end
    end
    @test_throws ArgumentError ripserer(square; alg=:redzed, reps=true)
    @test_throws ArgumentError ripserer(square; alg=:redzed, modulus=3)
    @test_throws ArgumentError ripserer(sparse(square); alg=:redzed)
    @test_throws ArgumentError ripserer(square; alg=:redzed, cutoff=-1)
end

@testset "RedZeD active edges with tied and neighboring grades" begin
    rng = MersenneTwister(9147)
    for T in (Float32, Float64), n in (5, 11, 17)
        levels = T[1, nextfloat(T(1)), 1.5, 2, 3]
        sample = rand(rng, levels, n, n)
        distances = [i == j ? zero(T) : sample[min(i,j), max(i,j)] for i in 1:n, j in 1:n]
        for threshold in (zero(T), levels[1], levels[2], levels[3], T(Inf)), cutoff in (0, 0.3)
            f = Rips(distances; threshold)
            actual = ripserer(f; alg=:redzed, dim_max=1, cutoff)
            @test _signature(actual) == _signature(ripserer(f; dim_max=1, cutoff))
            for bar in Iterators.flatten(actual)
                @test birth(birth_simplex(bar)) == birth(bar)
                ds = death_simplex(bar)
                @test isnothing(ds) ? death(bar) == Inf : birth(ds) == death(bar)
            end
        end
    end
end

@testset "Cubical union-find with tied grades and truncated grids" begin
    rng = MersenneTwister(47)
    for shape in ((2, 3), (4, 5), (1, 8), (3, 4, 5), (3, 4, 1))
        for _ in 1:6, t in (-3, -1, 0, 2)
            f = Cubical(rand(rng, -2:2, shape...); threshold=t)
            dim = length(shape) - 1
            actual = ripserer(f; alg=:cubical_union_find, dim_max=dim)
            @test _signature(actual) == _signature(ripserer(f; dim_max=dim))
            for bar in Iterators.flatten(actual)
                @test birth(birth_simplex(bar)) == birth(bar)
                @test death_simplex(bar) === nothing ? !isfinite(bar) :
                    birth(death_simplex(bar)) == death(bar)
            end
        end
    end
    hollow = zeros(Int, 3, 3, 3)
    hollow[2, 2, 2] = 1
    @test _signature(ripserer(Cubical, hollow; alg=:cubical_union_find, dim_max=2))[3] == [(0, 1)]
    @test _signature(ripserer(Cubical, hollow; alg=:cubical_union_find, dim_max=2, threshold=0))[3] ==
        [(0, Inf)]
    @test _signature(ripserer(Cubical, hollow; alg=:cubical_union_find, reps=true)) ==
        _signature(ripserer(Cubical, hollow; reps=true))

    tunnel = zeros(Float64, 5, 4, 3)
    tunnel[3, 2, :] .= 2
    for dim_max in (1, 2), threshold in (0.0, 2.0)
        f = Cubical(tunnel; threshold)
        actual = ripserer(f; alg=:cubical_union_find, dim_max)
        expected = ripserer(f; dim_max)
        @test _signature(actual) == _signature(expected)
        @test only(_signature(actual)[2]) == (0, threshold == 0 ? Inf : 2)
        @test isempty(ripserer(f; alg=:cubical_union_find, dim_max, cutoff=Inf)[2])
    end
    @test _signature(ripserer(Cubical, tunnel; alg=:cubical_union_find, implicit=false)) ==
        _signature(ripserer(Cubical, tunnel; implicit=false))
end

@testset "Automatic radius graph selection" begin
    for T in (Float32, Float64)
        points = [(T(i), T(i % 2)) for i in 1:512]
        for radius in (prevfloat(sqrt(T(2))), sqrt(T(2)), nextfloat(sqrt(T(2))))
            indexed = Rips(points; radius_graph=true, threshold=radius)
            automatic = Rips(points; radius_graph=:auto, threshold=radius)
            pairwise = Rips(points; radius_graph=false, sparse=true, threshold=radius)
            @test issparse(automatic.adj)
            @test automatic.adj == indexed.adj == pairwise.adj
            @test _signature(ripserer(automatic)) == _signature(ripserer(indexed))
        end
        @test Rips(points; radius_graph=:auto, threshold=T(1024)).adj ==
            Rips(points; radius_graph=false, threshold=T(1024)).adj
        @test !issparse(Rips(points; radius_graph=:auto, threshold=T(1024)).adj)
        @test Rips(points; metric=Cityblock(), radius_graph=:auto, threshold=1).adj ==
            Rips(points; metric=Cityblock(), threshold=1).adj
    end
    @test_throws ArgumentError Rips([(0.0,), (1.0,)]; radius_graph=:unknown)
end

@testset "Parallel apparent pairs" begin
    rng = MersenneTwister(812)
    for n in (8, 12, 24), format in (:dense, :sparse, :collapse), threshold in (2, 3, 5)
        distances = zeros(Int, n, n)
        for j in 2:n, i in 1:(j - 1)
            distances[i, j] = distances[j, i] = rand(rng, 1:5)
        end
        f = Rips(distances; threshold, sparse=format == :sparse)
        f = format == :collapse ? EdgeCollapsedRips(f) : f
        @test _signature(ripserer(f; dim_max=3)) ==
            _signature(ripserer(f; dim_max=3, alg=:parallel_cohomology))
    end
    @test_throws ArgumentError ripserer([(0.0,), (1.0,)]; alg=:parallel_cohomology, modulus=3)
end

# Interval equality compares endpoints. Include simplex indices to check how
# ties are broken, especially when an equal-grade pair is recovered on demand.
function _simplex_signature(diagram)
    return map(diagram) do b
        death_index = isnothing(death_simplex(b)) ? nothing : index(death_simplex(b))
        (birth(b), death(b), index(birth_simplex(b)), death_index)
    end
end

@testset "Streamed cubical grade maps" begin
    rng = MersenneTwister(62561)
    for shape in ((1, 1), (7, 5), (1, 4, 7), (4, 1, 3), (5, 7, 9))
        for levels in (Int16[-4, 3, 1, 9], Float32[-0.0, 0.0, 3, -7, Inf, -Inf, NaN],
                       Float64[-0.0, 0.0, 3, -7, Inf, -Inf, NaN])
            image = rand(rng, levels, shape...)
            @test isequal(PH._cubemap(image), PH._cubemap_separable(image))
        end
    end
end

@testset "Cubical lower-star sweeps in 2D" begin
    rng = MersenneTwister(3322)
    images = [
        [0 0 0; 0 2 0; 0 0 0],
        [2 0; 0 2],
        rand(rng, -2:3, 2, 7),
        rand(rng, -2:3, 7, 2),
        rand(rng, -2:3, 3, 7),
        rand(rng, -3:3, 8, 4),
        rand(rng, Float32, 7, 6),
        rand(rng, 0:255, 10, 9) ./ 255,
        [0.0 -0.0 0.001; 0.0 2.001 0.0; -0.0 0.0 0.0],
    ]
    for image in images, threshold in (minimum(image), maximum(image)), cutoff in (0, 0.15)
        f = Cubical(image; threshold)
        dim_max = length(image) < 8 ? 1 : 2
        result = ripserer(f; alg=:cubical_union_find, dim_max, cutoff)
        @test _signature(result) == _signature(ripserer(f; dim_max, cutoff))
        for bar in Iterators.flatten(result)
            bs = birth_simplex(bar)
            ds = death_simplex(bar)
            @test birth(bs) == birth(bar) == birth(simplex(f, Val(dim(bs)), vertices(bs)))
            if ds === nothing
                @test isinf(death(bar))
            else
                @test birth(ds) == death(bar) == birth(simplex(f, Val(dim(ds)), vertices(ds)))
            end
        end
    end
    palette = reshape(Float32.(0:255) ./ 255, 16, 16)
    keys = PH._cubical_packed_keys(Cubical(palette))
    @test PH._cubical_grade_key.(Ref(keys), vec(palette)) == UInt32.(0:255)
    palette[35] = nextfloat(palette[35])
    @test isnothing(PH._cubical_packed_keys(Cubical(palette)))
end

@testset "Deferred cubemap for 2D lower-star sweeps" begin
    rng = MersenneTwister(77472)
    for data in (rand(rng, Float32[-1, -0.0, 0.0, 0.25, 1], 93, 91),
                 rand(rng, Float64, 91, 93), rand(rng, UInt8, 91, 93))
        threshold = eltype(data) === UInt8 ? UInt8(145) : eltype(data)(0.5)
        options = (; alg=:cubical_union_find, dim_max=2, cutoff=0.15)
        eager = Cubical(copy(data); threshold)
        expected = ripserer(eager; options...)
        actual = ripserer(Cubical, data; threshold, options...)
        @test isequal(map(_simplex_signature, actual), map(_simplex_signature, expected))
        filtration = actual[1].filtration
        @test all(diagram -> diagram.filtration === filtration, actual)
        @test filtration.data === data
        storage = getfield(filtration, :cubemap)
        @test storage isa PH._CubicalImageMap
        @test !storage.expanded[]
        fill!(data, zero(eltype(data)))
        first = Threads.@spawn filtration.cubemap
        second = Threads.@spawn filtration.cubemap
        @test fetch(first) === fetch(second)
        @test isequal(fetch(first), eager.cubemap)
    end
end

@testset "Cubical row strips preserve lower-star inputs" begin
    rng = MersenneTwister(13895)
    for data in (rand(rng, Float32[-1, -0.0, 0.0, 0.25, 1], 515, 521),
                 rand(rng, Float64, 521, 515), rand(rng, UInt8, 513, 513))
        limit = eltype(data) === UInt8 ? UInt8(175) : eltype(data)(0.5)
        filtration = Cubical(data; threshold=limit)
        primal, dual, masks, events = PH._prepare_cubical_lower_stars(filtration)
        p, d, m, e = PH._prepare_cubical_lower_stars(filtration, nothing)
        @test p == primal
        @test all(i -> (d.parent[i] <= 0 ? i : d.parent[i]) == dual.parent[i], eachindex(d.parent))
        @test m == masks
        @test e == events
        exterior = lastindex(dual.parent)
        @test all(1:(exterior - 1)) do square
            square == dual.parent[square] || return true
            latest = PH._cubical_image_dual_grade(d, data, square)
            grade = PH._cubical_image_dual_death(d, data, latest, square, size(data, 1))
            return isequal(grade, dual.grades[square])
        end
    end
end

@testset "Cubical image scratch stays private across repeated and concurrent calls" begin
    rng = MersenneTwister(140397)
    images = (rand(rng, Float32[-0.75, -0.0, 0.0, 0.13, 0.57, 1.1], 513, 515),
              rand(rng, Float32, 513, 515), rand(rng, UInt8, 515, 513))
    options = (; alg=:cubical_union_find, dim_max=2, cutoff=0.15)
    thresholds = (0.66f0, 0.83f0, UInt8(194))
    ordered(diagrams) = map(_simplex_signature, diagrams)
    expected = map(images, thresholds) do image, threshold
        ordered(ripserer(Cubical(image; threshold); options...))
    end
    first = ripserer(Cubical, images[1]; threshold=thresholds[1], options...)
    tasks = map(images, thresholds) do image, threshold
        Threads.@spawn ripserer(Cubical, image; threshold, options...)
    end
    @test isequal(map(task -> ordered(fetch(task)), tasks), expected)
    @test isequal(ordered(first), expected[1])
end

@testset "Compact 2D cubical pairs retain exact interval order and locations" begin
    rng = MersenneTwister(60283)
    floating = rand(rng, Float32[-1.125, -0.0, 0.0, 0.57, 0.83, 1.1], 259, 255)
    tied = [iseven(i + j) ? -0.668 : 0.789 for i in 1:370, j in 1:373]
    wide = rand(rng, 8193, 8)
    cell_signature(c) = isnothing(c) ? nothing : (index(c), birth(c))
    signature(d) = [(birth(bar), death(bar), cell_signature(birth_simplex(bar)),
                     cell_signature(death_simplex(bar))) for bar in d]
    for (data, threshold) in ((floating, 0.7f0), (tied, 0.789), (wide, 0.8))
        reference = Cubical(data; threshold)
        @test isnothing(PH._cubical_packed_keys(reference, length(data)))
        h0, h1 = PH._cubical_lower_stars(reference, 0.0)
        if data === tied
            @test length(h0) > 65536
        end
        expected = [PH._cubical_diagram(reference, PH.Mod{2}, 0, h0),
                    PH._cubical_diagram(reference, PH.Mod{2}, 1, h1)]
        actual = ripserer(Cubical, data; threshold, alg=:cubical_union_find)
        @test isequal(map(signature, actual), map(signature, expected))
        interval, original = first(actual[1]), first(expected[1])
        packed = PH._CUBICAL_METADATA_PACKING && data !== wide
        @test (getfield(interval, :meta) isa NamedTuple) == !packed
        @test isequal(interval.meta, original.meta)
        @test propertynames(interval, true) == propertynames(original, true)
        fill!(data, zero(eltype(data)))
        @test isequal(map(signature, actual), map(signature, expected))
    end
end

@testset "Cubical order buffers handle changing lengths and ties" begin
    rng = MersenneTwister(53923)
    levels = [-2.5, -0.0, 0.0, 1.0, nextfloat(1.0), 100.0]
    data = rand(rng, levels, 70_001)
    workspace = (words=UInt64[], scratch=UInt64[])
    key(i) = (iszero(data[i]) ? 0.0 : data[i], i)
    for n in (70_001, 6_000, 66_000, 70_001)
        events = collect(Int32, 1:n)
        expected = sort(events; by=key)
        @test PH._sort_cubical_lower_stars!(events, data, nothing, workspace) == expected
    end
end

@testset "Packed 2D cubical grades preserve ties and essential intervals" begin
    rng = MersenneTwister(99648)
    bytes = rand(rng, UInt8, 259, 257)
    normalized = Float64.(bytes) ./ 255
    normalized[1, 1] = -0.0
    shifted = Float64.(bytes) .- 96
    location(c) = isnothing(c) ? nothing : (index(c), birth(c))
    signature(d) = [(birth(b), death(b), location(birth_simplex(b)), location(death_simplex(b)))
                    for b in d]
    for (data, threshold) in ((bytes, UInt8(165)), (normalized, 165 / 255), (shifted, 69.0))
        eager = Cubical(data; threshold)
        keys = PH._cubical_packed_keys(eager, length(data))
        @test !isnothing(keys)
        events = collect(Int32, 1:2:length(data))
        key(i) = (iszero(data[i]) ? zero(eltype(data)) : data[i], i)
        expected_events = sort(events; by=key)
        @test PH._sort_cubical_lower_stars!(events, data, keys) == expected_events
        for cutoff in (0.0, 2.5 / 255)
            h0, h1 = PH._cubical_lower_stars(eager, cutoff)
            expected = [PH._cubical_diagram(eager, PH.Mod{2}, 0, h0),
                        PH._cubical_diagram(eager, PH.Mod{2}, 1, h1)]
            actual = ripserer(Cubical, data; threshold, cutoff, alg=:cubical_union_find)
            @test isequal(map(signature, actual), map(signature, expected))
            if PH._CUBICAL_METADATA_PACKING
                @test getfield(first(actual[1]), :meta) isa PH._CubicalImageMetadata{0,eltype(data)}
            end
        end
    end

    extremes = fill(0xff, 259, 257)
    extremes[1, 1] = extremes[end, end] = 0x00
    result = ripserer(Cubical, extremes; alg=:cubical_union_find)
    @test Tuple.(result[1]) == [(0.0, 255.0), (0.0, Inf)]
end

@testset "Normalized cubical durations preserve exact ties" begin
    for T in (Float32, Float64)
        data = reshape(T[code / 255 for code in 0:255], 16, 16)
        data[1] = -zero(T)
        ranks = PH._cubical_normalized_duration_ranks(T)
        @test ranks === PH._cubical_normalized_duration_ranks(T)
        durations = Float64[]
        slots = Int[]
        for d in 2:256, b in 1:d-1
            pair = PH._CubicalImagePair((UInt64(b) << 33) | UInt64(4), data[d])
            push!(durations, Float64(data[d]) - Float64(data[b]))
            push!(slots, PH._cubical_normalized_duration_slot(ranks, data, pair))
        end
        @test slots == ranks.slots
        order = sortperm(durations)
        @test sortperm(slots) == order
        @test all(2:length(order)) do i
            b, d = order[i - 1], order[i]
            return (slots[b] == slots[d]) == (durations[b] == durations[d])
        end
        essential = PH._CubicalImagePair(UInt64(1) << 33, data[1])
        @test PH._cubical_normalized_duration_slot(ranks, data, essential) == maximum(slots) + 1
    end
end

@testset "Packed floating-point cubical event order" begin
    rng = MersenneTwister(65301)
    signed = randn(rng, 6000)
    signed[1:2] .= (0.0, -0.0)
    prefix_ties = rand(rng, [-2.0, 0.0, -0.0, 1.0, nextfloat(1.0), 1000.0], 70000)
    for data in (signed, randn(rng, Float32, 6000),
                 round.(randn(rng, 6000); digits=2), 1 .+ 1e-13 .* randn(rng, 6000),
                 prefix_ties)
        events = collect(Int32, eachindex(data))
        expected = sort(events; by=i -> (iszero(data[i]) ? zero(eltype(data)) : data[i], i))
        @test PH._sort_cubical_lower_stars!(events, data, nothing) == expected
        for reverse_grade in (false, true), reverse_id in (false, true)
            grade(i) = iszero(data[i]) ? zero(eltype(data)) : data[i]
            expected = sort(events; by=i -> (reverse_grade ? -grade(i) : grade(i),
                reverse_id ? -i : i))
            order = PH._sort_cubical_float_indices!(copy(events), data, Val(reverse_grade),
                Val(reverse_id))
            @test order == expected
        end
    end
end

@testset "Packed cubical pivot keys" begin
    values = reshape([mod(i * i + 13i, 256) for i in 1:210], 7, 6, 5)
    for data in (UInt8.(values), Float64.(values)), threshold in (160, 255)
        f = Cubical(data; threshold)
        primal = falses(size(f.cubemap))
        dual = falses(size(f.cubemap))
        PH._cubical_h0(f, 0, primal)
        PH._cubical_dual(f, 0, dual)
        expected = PH._cubical_middle(f, 0, false, primal, dual, nothing, Int)
        actual = ripserer(f; alg=:cubical_union_find, dim_max=2)
        @test _simplex_signature(actual[2]) == _simplex_signature(expected)
        @test _signature(actual) == _signature(ripserer(f; dim_max=2))
    end
end

@testset "Native byte volumes preserve ordered cubical intervals" begin
    rng = MersenneTwister(210435)
    for shape in ((17, 19, 23), (13, 1, 17))
        data = rand(rng, UInt8, shape...)
        for threshold in (UInt8(0), UInt8(134), typemax(UInt8)), cutoff in (0.0, 0.5, 12.0)
            filtration = Cubical(data; threshold)
            options = (; alg=:cubical_union_find, dim_max=2, cutoff)
            reference = PH._cubical_3d_diagrams(filtration, cutoff, false, Mod{2}, 2)
            actual = ripserer(filtration; options...)
            @test map(_simplex_signature, actual) == map(_simplex_signature, reference)
            @test all(diagram -> diagram.filtration === filtration, actual)
            @test all(diagram -> diagram.threshold === Float64(threshold), actual)
            @test all(d -> all(bar -> birth_simplex(bar) isa Cube{d - 1,UInt8,3}, actual[d]), 1:3)
        end
    end
    data = rand(rng, UInt8, 21, 19, 23)
    options = (; alg=:cubical_union_find, dim_max=2, cutoff=1.5)
    actual = ripserer(Cubical, data; threshold=UInt8(170), options...)
    constructed = ripserer(Cubical(data; threshold=UInt8(170)); options...)
    @test map(_simplex_signature, actual) == map(_simplex_signature, constructed)
end

@testset "Cubical pivot tree and projected apparent pairs" begin
    rng = MersenneTwister(3248)
    for shape in ((1, 5, 6), (4, 7, 5), (21, 20, 20)), data in (
        rand(rng, -7:-3, shape...), rand(rng, 0:4, shape...), rand(rng, shape...) .- 0.5
    )
        for threshold in (minimum(data) - 1, zero(eltype(data)), maximum(data))
            f = Cubical(data; threshold)
            primal = falses(size(f.cubemap))
            dual = falses(size(f.cubemap))
            PH._cubical_h0(f, 0, primal)
            PH._cubical_dual(f, 0, dual)
            heap = PH._cubical_middle(f, 0, false, primal, dual, nothing, Int)
            keys = PH._cubical_packed_keys(f)
            tree = PH._cubical_middle_tree(f, 0, false, primal, dual, keys)
            @test _simplex_signature(tree) == _simplex_signature(heap)
            actual = ripserer(f; alg=:cubical_union_find, dim_max=2)
            @test _simplex_signature(actual[2]) == _simplex_signature(heap)
            @test _signature(actual) == _signature(ripserer(f; dim_max=2))
        end
    end
end

@testset "Initial cubical supports over F₂" begin
    function occupied_rows(tree)
        result = Int32[]
        while true
            row = PH._first_cubical_row(tree, 1)
            iszero(row) && return result
            push!(result, row)
            PH._flip_cubical_row!(tree, row)
        end
    end

    offsets = (1, 2, 3, 4, 5, 6)
    for incident in 0:4, rows in Iterators.product(ntuple(_ -> 0:4, incident)...)
        links = UInt8[(1 << incident) - 1]
        ranks = UInt32[0, rows...]
        expected = Int32[row for row in 1:4 if isodd(count(==(row), rows))]
        expected_pivot = isempty(expected) ? 0 : first(expected)
        for busy in (false, true)
            tree = PH._CubicalPivotTree(4)
            tag = PH._cubical_tail_tag(tree)
            pivots = zeros(Int32, 4)
            supports = NTuple{3,Int32}[]
            if busy && !iszero(expected_pivot)
                pivots[expected_pivot] = tag
            end
            pivot, finalized =
                PH._cubical_begin_column!(tree, pivots, supports, 1, links, offsets, ranks, tag)
            @test pivot == expected_pivot
            if isempty(expected)
                @test finalized && isempty(occupied_rows(tree))
            elseif busy
                @test !finalized && occupied_rows(tree) == expected
            else
                @test finalized && isempty(occupied_rows(tree))
                entry = pivots[pivot]
                tail = if entry == tag
                    Int32[]
                elseif entry > tag
                    Int32[entry - tag]
                else
                    filter(!iszero, collect(supports[-entry]))
                end
                @test tail == expected[2:end]
            end
        end
    end
end

@testset "Cubical row redirects preserve chains, ties and rollback" begin
    grades = PH._CubicalGradeWords(zeros(UInt32, 125))
    links = PH._CubicalLinkWords(grades.words)
    offsets = (-25, -5, -1, 1, 5, 25)
    links[62], links[22] = 0x12, 0x10
    links[67], links[68] = 0x03, 0x2c
    links[69], links[64] = 0x05, 0x30
    grades[57] = grades[66] = grades[67] = grades[68] = 1
    grades[69] = grades[70] = 2
    grades[89] = grades[93] = 3
    original = copy(grades.words)
    @test isnothing(PH._cubical_resolved_rows(Int32[62, 22], grades, links, offsets, 5, 5))
    @test grades.words == original
    rows, pivots, supports = PH._cubical_resolved_rows(Int32[62], grades, links, offsets, 5, 5)
    @test rows == Int32[67, 57, 93, 89]
    @test pivots == Int32[-1, 0, 0, 0]
    @test supports == [(Int32(4), Int32(3), Int32(0))]
    @test grades[69] == grades[89] == 4
    @test links[64] == 0x30 && links[67] == 0x03 && links[69] == 0x05
end

@testset "Compact cubical reduction tails" begin
    tree = PH._CubicalPivotTree(4200)
    reduced = Int32[]
    starts = [1]
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) == PH._CUBICAL_PIVOT_TREE_LIMIT
    PH._flip_cubical_row!(tree, 4097)
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) == PH._CUBICAL_PIVOT_TREE_LIMIT + 4097
    @test isempty(reduced) && starts == [1]
    for row in (65, 66, 4097)
        PH._flip_cubical_row!(tree, row)
    end
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) == 1
    @test reduced == [65, 66, 4097] && starts == [1, 4]
    @test PH._first_cubical_row(tree, 1) == 0
end

@testset "Packed cubical tail masks" begin
    tree = PH._CubicalPivotTree(4200)
    reduced = UInt32[]
    starts = [1]
    PH._flip_cubical_row!(tree, 4097)
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) == PH._CUBICAL_PIVOT_TREE_LIMIT + 4097
    @test isempty(reduced) && starts == [1]
    rows = (9, 16, 64, 65, 66, 4097)
    for row in rows
        PH._flip_cubical_row!(tree, row)
    end
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) == 1
    @test length(reduced) == 4 && starts == [1, 5]
    @test PH._first_cubical_row(tree, 1) == 0
    for code in reduced
        PH._apply_cubical_tail_entry!(tree, code)
    end
    for row in rows
        @test PH._first_cubical_row(tree, 1) == row
        PH._flip_cubical_row!(tree, row)
    end
    @test PH._first_cubical_row(tree, 1) == 0
end

@testset "Wide cubical pivot summaries and tail tags" begin
    limit = PH._CUBICAL_PIVOT_TREE_LIMIT
    rows = (17, limit - 1, limit + 1, limit + 65)
    tree = PH._CubicalPivotTree(last(rows))
    for row in reverse(rows)
        PH._flip_cubical_row!(tree, row)
    end
    current = 1
    for row in rows
        @test PH._first_cubical_row(tree, current) == row
        PH._flip_cubical_row!(tree, row)
        current = row
    end
    @test PH._first_cubical_row(tree, current) == 0

    PH._flip_cubical_row!(tree, last(rows))
    starts, reduced = [1], Int32[]
    @test PH._store_cubical_tail!(reduced, starts, tree, 1) ==
        PH._CUBICAL_WIDE_PIVOT_TREE_LIMIT + last(rows)
    @test isempty(reduced) && starts == [1]
    @test PH._first_cubical_row(tree, 1) == 0
end

@testset "Shared cubical rank and link words" begin
    words = UInt32[0]
    grades = PH._CubicalGradeWords(words)
    links = PH._CubicalLinkWords(words)
    grades[1] = UInt32(1) << 25
    links[1] = UInt8(0x3f)
    @test grades[1] == UInt32(1) << 25
    @test links[1] == UInt8(0x3f)
    grades[1] = PH._CUBICAL_GRADE_MASK
    @test grades[1] == PH._CUBICAL_GRADE_MASK
    @test links[1] == UInt8(0x3f)
    links[1] = UInt8(0)
    @test grades[1] == PH._CUBICAL_GRADE_MASK
    @test iszero(links[1])
end

@testset "Cubical pivot tree capacity follows the square ranks" begin
    @test PH._cubical_square_ranks_fit((144, 144, 144), 287^3)
    @test PH._cubical_square_ranks_fit((192, 192, 192), 383^3)
    @test PH._cubical_square_ranks_fit((208, 208, 208), 415^3)
    @test !PH._cubical_square_ranks_fit((1, 1, 1), Int64(typemax(Int32)) + 1)
end

@testset "Packed cubical forests" begin
    rng = MersenneTwister(995)
    for shape in ((92, 91), (21, 21, 21), (24, 3, 117)), threshold in (-3, 7)
        f = Cubical(rand(rng, -7:7, shape...); threshold)
        primal = falses(size(f.cubemap))
        generic_primal = copy(primal)
        packed_h0 = PH._cubical_h0(f, 0, primal)
        generic_h0 = PH._cubical_h0(f, 0, generic_primal, nothing)
        @test primal == generic_primal
        @test _simplex_signature(packed_h0) == _simplex_signature(generic_h0)

        dual = falses(size(f.cubemap))
        generic_dual = copy(dual)
        cleared = length(shape) == 2 ? primal : nothing
        packed_top = PH._cubical_dual(f, 0, dual, cleared)
        generic_top = PH._cubical_dual(f, 0, generic_dual, cleared, shape .- 1, nothing)
        @test dual == generic_dual
        @test _simplex_signature(packed_top) == _simplex_signature(generic_top)
        if length(shape) == 3
            parallel_primal = falses(size(f.cubemap))
            parallel_dual = falses(size(f.cubemap))
            h0, h2 = PH._cubical_forests!(f, 0, 0, parallel_primal, parallel_dual, true)
            @test parallel_primal == primal
            @test parallel_dual == dual
            @test _simplex_signature(h0) == _simplex_signature(packed_h0)
            @test _simplex_signature(h2) == _simplex_signature(packed_top)
        end
    end
end

@testset "Wide byte keys for 3D cubical forests and reduction" begin
    data = rand(MersenneTwister(95812), UInt8, 23, 19, 21)
    for threshold in (UInt8(134), typemax(UInt8))
        f = Cubical(data; threshold)
        narrow = PH._cubical_packed_keys(f)
        wide = PH._cubical_packed_keys(f, 1 << 24)
        @test PH._cubical_key_type(narrow) === UInt32
        @test PH._cubical_key_type(wide) === UInt64
        primal = falses(size(f.cubemap))
        dual = falses(size(f.cubemap))
        wide_primal = copy(primal)
        wide_dual = copy(dual)
        h0, h2 = PH._cubical_forests!(f, 0, 0, primal, dual, false, narrow)
        wide_h0, wide_h2 = PH._cubical_forests!(f, 0, 0, wide_primal, wide_dual, false, wide)
        @test wide_primal == primal
        @test wide_dual == dual
        @test _simplex_signature(wide_h0) == _simplex_signature(h0)
        @test _simplex_signature(wide_h2) == _simplex_signature(h2)
        wide_tree = PH._cubical_middle_tree(f, 0, false, wide_primal, wide_dual, wide)
        wide_heap = PH._cubical_middle(f, 0, false, wide_primal, wide_dual, wide, UInt64)
        heap = PH._cubical_middle(f, 0, false, primal, dual, nothing, Int)
        @test _simplex_signature(wide_tree) == _simplex_signature(heap)
        @test _simplex_signature(wide_heap) == _simplex_signature(heap)
    end
end

@testset "Packed primal edges with a singleton cubical axis" begin
    rng = MersenneTwister(16109)
    for shape in ((1, 3, 17), (11, 1, 3), (9, 22, 1))
        data = rand(rng, UInt8(0):UInt8(7), shape...)
        f = Cubical(data; threshold=UInt8(4))
        forest = falses(size(f.cubemap))
        expected_forest = copy(forest)
        keys = PH._cubical_packed_keys(f)
        actual = PH._cubical_h0_linear(f, 0.5, forest, keys)
        expected = PH._cubical_h0(f, 0.5, expected_forest, nothing)
        @test forest == expected_forest
        @test _simplex_signature(actual) == _simplex_signature(expected)
    end
end

@testset "Linear cubical forests with floating-point grades" begin
    rng = MersenneTwister(84916)
    shape = (20, 21, 20)
    for data in (rand(rng, Float32, shape...),
                 rand(rng, [-2.5, -0.0, 0.0, 0.5, 1024.0], shape...))
        f = Cubical(data; threshold=0.25)
        primal = falses(size(f.cubemap))
        dual = copy(primal)
        expected_primal = copy(primal)
        expected_dual = copy(dual)
        h0, h2 = PH._cubical_forests!(f, 0, 0, primal, dual, true)
        expected_h0 = PH._cubical_h0(f, 0, expected_primal, nothing)
        expected_h2 = PH._cubical_dual(f, 0, expected_dual, nothing, shape .- 1, nothing)
        @test primal == expected_primal
        @test dual == expected_dual
        @test _simplex_signature(h0) == _simplex_signature(expected_h0)
        @test _simplex_signature(h2) == _simplex_signature(expected_h2)
    end
end

@testset "Shared ordered squares across cubemap lines" begin
    rng = MersenneTwister(4651)
    for vertex_shape in ((2, 3, 2), (33, 9, 5), (65, 4, 3)), limit in (UInt32(17), UInt32(47))
        ranked = rand(rng, UInt32(1):UInt32(47), vertex_shape...)
        saved = copy(ranked)
        f = Cubical(ranked; threshold=limit)
        grades = vec(f.cubemap)
        cells = CartesianIndices(f.cubemap)
        dual = falses(size(f.cubemap))
        for i in eachindex(grades)
            if count(iseven, Tuple(cells[i])) == 2 && limit < 47
                dual[i] = rand(rng, Bool)
            end
        end
        expected = Int32[i for i in eachindex(grades)
            if count(iseven, Tuple(cells[i])) == 2 && grades[i] <= limit && !dual[i]]
        sort!(expected; by=i -> (grades[i], -i))
        capacity = length(ranked) + prod(vertex_shape .- 1)
        # The real top forest clears a square for each cube. Limit this
        # synthetic mask to the same number of remaining rows.
        for i in splice!(expected, (min(capacity, length(expected)) + 1):length(expected))
            dual[i] = true
        end
        keys = PH._CubicalRankKeys{true}(47, Vector{Int32}(undef, 47))
        rows = PH._cubical_ordered_squares(f, dual, grades, keys, nothing, Val(true))
        @test rows isa PH._CubicalSquareList
        @test [rows[i] for i in 1:length(rows)] == expected
        seen = Int32[]
        PH._foreach_ordered_cubical_row(rows) do position, id
            @test position == length(rows) - length(seen)
            push!(seen, id)
        end
        @test seen == reverse(expected)
        @test ranked == saved
    end
end

@testset "Compact cubical square ranks" begin
    for shape in ((1, 3, 13), (2, 7, 4), (6, 4, 3)), T in (Int16, Float64)
        data = reshape(T.(mod.(1:prod(shape), 9) .- 4), shape)
        f = Cubical(data; threshold=T(2))
        dual = falses(size(f.cubemap))
        grades = vec(f.cubemap)
        keys = PH._cubical_packed_keys(f)
        expected = [id for (id, cell) in enumerate(CartesianIndices(f.cubemap))
            if count(iseven, Tuple(cell)) == 2 && grades[id] <= 2]
        sort!(expected; by=id -> (grades[id], -id))
        for encoding in (nothing, keys)
            rows, ranks = PH._cubical_ranked_rows(f, dual, grades, encoding)
            @test rows == expected
            @test length(ranks) == cld(length(grades), 2)
            @test [ranks[PH._cubical_square_slot(id)] for id in rows] == 1:length(rows)
        end
        rows, ranks = PH._cubical_tree_rows(f, dual, grades, keys)
        @test rows == expected
        @test length(ranks.ranks) == length(rows)
        @test [PH._cubical_rank_slot(ranks, id) for id in sort(rows)] == 1:length(rows)
    end
end

@testset "Exact cubical vertex ranks across grade buckets" begin
    for T in (Float32, Float64)
        # Distinguish neighboring grades and ties on both sides of zero.
        grades = collect(range(T(-31), T(31); length=64))
        append!(grades, [prevfloat(T(1)), one(T), nextfloat(T(1)), one(T)])
        tiny = nextfloat(zero(T))
        for values in (grades, [T(-floatmax(T)), grades..., floatmax(T)],
                       T[zero(T), tiny, 2tiny, tiny],
                       T[1, 0, 1 / 255, 47 / 255, 1 / 255, 0],
                       T[0, 1 / 255, nextfloat(T(1 / 255)), 47 / 255],
                       T[fill(T(0.5), 63)..., T(10)],
                       fill(T(0.5), 64))
            data = reshape(values, 1, 1, length(values))
            ranks, levels = PH._rank_cubical_volume(data)
            @test levels == sort!(unique(values))
            @test levels[vec(ranks)] == values
        end
    end
end

@testset "Cubical packed column order across bitset words" begin
    rng = MersenneTwister(7821)
    for shape in ((1, 5, 7), (32, 11, 9), (33, 11, 9), (65, 5, 6)), threshold in (-1, 7)
        f = Cubical(rand(rng, Int16(-6):Int16(7), shape...); threshold)
        primal = falses(size(f.cubemap))
        dual = falses(size(f.cubemap))
        PH._cubical_h0(f, 0, primal)
        PH._cubical_dual(f, 0, dual)
        keys = PH._cubical_packed_keys(f)
        grades = vec(f.cubemap)
        columns, links, offsets = PH._cubical_middle_columns(f, primal, dual)
        PH._sort_cubical_middle_columns!(columns, grades, keys)
        @test PH._cubical_sorted_columns(f, primal, dual, grades, keys) == (columns, links, offsets)
        buckets = PH._CubicalColumnBuckets(PH._cubical_positions(keys), keys)
        streaming = PH._cubical_columns_in_cell_order(
            f, primal, dual, grades, keys, zeros(UInt8, length(grades)), buckets
        )
        @test streaming == (columns, links, offsets)
        tree = PH._cubical_middle_tree(f, 0, false, primal, dual, keys)
        heap = PH._cubical_middle(f, 0, false, primal, dual, nothing, Int)
        @test _simplex_signature(tree) == _simplex_signature(heap)
    end
end

@testset "Lossless byte cubemaps for floating point volumes" begin
    rng = MersenneTwister(93914)
    for T in (Float32, Float64)
        data = T.(rand(rng, -5:7, 21, 21, 21))
        limit = prevfloat(T(2))
        options = (; alg=:cubical_union_find, dim_max=2, cutoff=1.25)
        baseline = Cubical(data; threshold=limit)
        expected = ripserer(baseline; options...)
        actual = ripserer(Cubical, data; threshold=limit, options...)
        f = actual[1].filtration
        @test typeof(f) === typeof(baseline)
        @test f.data === data
        @test getfield(f, :cubemap) isa PH._CubicalByteMap
        @test !getfield(f, :cubemap).expanded[]
        @test size(getfield(f, :cubemap).values) == size(data)
        @test _signature(actual) == _signature(expected)
        for d in eachindex(expected)
            @test _simplex_signature(actual[d]) == _simplex_signature(expected[d])
            @test actual[d].filtration === f
            @test actual[d].threshold === expected[d].threshold
            @test all(b -> birth_simplex(b) isa Cube{d - 1,T,3}, actual[d])
        end

        # Expansion is based on the filtration snapshot, even when the input
        # array is edited after computing persistence.
        data[1] = T(255)
        maps = fetch.([Threads.@spawn f.cubemap for _ in 1:4])
        @test getfield(f, :cubemap).expanded[]
        @test all(m -> m === first(maps), maps)
        @test first(maps) isa Array{T,3}
        @test isequal(first(maps), baseline.cubemap)
    end

    data = ones(Float64, 21, 21, 21)
    for value in (-0.0, 0.5, 256.0)
        data[1] = value
        data[2] = 0.0
        result = ripserer(Cubical, data; alg=:cubical_union_find, dim_max=0)
        @test getfield(result[1].filtration, :cubemap) isa Array{Float64,3}
    end
end

@testset "Direct cubical byte intervals with offsets and cutoffs" begin
    rng = MersenneTwister(27462)
    for T in (Float32, Float64)
        large = T === Float32 ? T(2)^24 : T(2)^52
        for (shape, offset) in (((21, 23, 19), T(-128)),
                                ((21, 23, 19), large - T(256)),
                                ((33, 263, 1), -large))
            data = T.(rand(rng, 0:255, shape...)) .+ offset
            for (dim_max, limit, cutoff) in ((0, prevfloat(offset + T(128)), 3.5),
                                             (1, offset + T(49), 1.25),
                                             (2, offset + T(129), 2.75),
                                             (4, T(Inf), 0.0))
                options = (; alg=:cubical_union_find, dim_max, cutoff)
                expected = ripserer(Cubical(data; threshold=limit); options...)
                actual = ripserer(Cubical, data; threshold=limit, options...)
                f = actual[1].filtration
                @test getfield(f, :cubemap) isa PH._CubicalByteMap
                @test length(actual) == dim_max + 1
                for (d, diagram) in enumerate(actual)
                    @test diagram.filtration === f && diagram.threshold === Float64(limit)
                    @test isequal(_simplex_signature(diagram), _simplex_signature(expected[d]))
                    @test all(diagram) do b
                        bs, ds = birth_simplex(b), death_simplex(b)
                        bs isa Cube{d - 1,T,3} && birth(bs) == birth(b) &&
                            (isnothing(ds) || (ds isa Cube{d,T,3} && birth(ds) == death(b)))
                    end
                end
            end
        end
    end
end

@testset "Counted cubical forest candidates with tied ranks" begin
    rng = MersenneTwister(37422)
    ranks = rand(rng, UInt32(1):UInt32(48), 23, 19, 21)
    levels = [(i - 1)^2 / 7 - 31 for i in 1:48]
    encoding = PH._CubicalRankKeys(length(levels))
    for limit in (UInt32(17), UInt32(48)), parallel in (false, true)
        f = Cubical(ranks; threshold=limit)
        original = Cubical(levels[ranks]; threshold=levels[limit])
        primal = falses(size(f.cubemap))
        dual = copy(primal)
        expected_primal, expected_dual = copy(primal), copy(dual)
        h0, h2 = PH._cubical_forests!(f, 0.125, 0.125, primal, dual, parallel, encoding, levels)
        reference_h0 = PH._cubical_h0(original, 0.125, expected_primal, nothing)
        reference_h2 = PH._cubical_dual(original, 0.125, expected_dual, nothing, size(ranks) .- 1, nothing)
        @test primal == expected_primal
        @test dual == expected_dual
        @test _simplex_signature(h0) == _simplex_signature(reference_h0)
        @test _simplex_signature(h2) == _simplex_signature(reference_h2)
    end
end

@testset "Byte forest contact counting preserves ties and switches queues" begin
    keys = PH._cubical_packed_keys(Cubical(reshape(UInt8[0, 255], 2, 1, 1)))
    cells = 1 << 18
    scratch = PH._cubical_forest_scratch(keys, cells)
    full = [(UInt8(255), UInt32(1)), (UInt8(2), UInt32(2)), (UInt8(0), UInt32(3)),
            (UInt8(2), UInt32(4)), (UInt8(255), UInt32(5))]
    for descending in (true, false), roots in (0, cells ÷ 2, 0), candidates in (full, full[1:3], empty(full))
        groups = PH._cubical_sparse_groups(keys, Val(descending), scratch, roots, cells) do visit
            for (grade, code) in candidates
                visit(grade, code)
            end
        end
        order = sortperm(first.(candidates); rev=descending)
        @test collect(Iterators.flatten(groups)) == last.(candidates[order])
    end
end

@testset "Reuse ranked cubemap storage for H₁" begin
    rng = MersenneTwister(48132)
    for (T, shape) in ((Float32, (13, 11, 9)), (Float64, (9, 12, 14)))
        data = T.(rand(rng, -23:47, shape...)) ./ T(7)
        ranks, levels = PH._rank_cubical_volume(data)
        saved = copy(ranks)
        for limit in (UInt32(0), UInt32(39), UInt32(length(levels))), cutoff in (0.0, 0.125)
            grade = iszero(limit) ? T(-Inf) : levels[limit]
            f = Cubical(ranks; threshold=limit)
            output = Cubical(data; threshold=grade)
            primal = falses(size(f.cubemap))
            dual = copy(primal)
            reference_keys = PH._CubicalRankKeys(length(levels))
            PH._cubical_forests!(f, cutoff, cutoff, primal, dual, false, reference_keys, levels)
            expected = PH._cubical_middle_tree(
                f, cutoff, false, primal, dual, reference_keys, levels, output
            )

            keys = PH._CubicalRankKeys{true}(length(levels), Vector{Int32}(undef, length(levels)))
            packed = Cubical(ranks; threshold=limit)
            actual = PH._cubical_middle_tree(packed, cutoff, false, primal, dual, keys, levels, output)
            @test isequal(_simplex_signature(actual), _simplex_signature(expected))
            @test actual.filtration === output

            # A parallel reduction keeps links separate while assembling the rows.
            f = Cubical(ranks; threshold=limit)
            grades = vec(f.cubemap)
            rows, row_ranks = PH._cubical_tree_rows(f, dual, grades, keys)
            plan = PH._cubical_sorted_columns(f, primal, dual, grades, keys)
            separate_links = PH._reduce_cubical_middle_tree(
                f, cutoff, false, primal, dual, keys, levels, output,
                grades, plan, rows, row_ranks, size(f.cubemap, 1)
            )
            separate_links = PH._cubical_materialize_middle(separate_links, output, levels, size(f.cubemap))
            @test isequal(_simplex_signature(separate_links), _simplex_signature(expected))
            @test ranks == saved
        end
    end
end

@testset "Ranked cubical forest records preserve endpoints and locations" begin
    rng = MersenneTwister(3819)
    for T in (Float32, Float64)
        volume = T.(rand(rng, -7:11, 11, 9, 13)) ./ T(6)
        ranks, levels = PH._rank_cubical_volume(volume)
        keys = PH._CubicalRankKeys{true}(length(levels), nothing)
        for limit in (UInt32(8), UInt32(length(levels))), cutoff in (0.0, 0.125, Inf)
            grid = Cubical(ranks; threshold=limit)
            output = Cubical(volume; threshold=levels[limit])
            primal = falses(size(grid.cubemap))
            dual = copy(primal)
            expected = PH._cubical_forests!(grid, cutoff, cutoff, primal, dual, false, keys, levels)
            actual_primal = falses(size(grid.cubemap))
            actual_dual = copy(actual_primal)
            buffers = (PH._CubicalForestPairs{0}(NTuple{4,UInt32}[]),
                       PH._CubicalForestPairs{2}(NTuple{4,UInt32}[]))
            result = PH._cubical_forests!(grid, cutoff, cutoff, actual_primal, actual_dual,
                true, keys, levels, buffers)
            @test actual_primal == primal
            @test actual_dual == dual
            for (d, got, want) in zip((0, 2), result, expected)
                actual = PH._cubical_forest_diagram(output, Mod{2}, d, got, levels)
                reference = PH._cubical_forest_diagram(output, Mod{2}, d, want, levels)
                @test isequal(_simplex_signature(actual), _simplex_signature(reference))
                @test actual.filtration === output
            end
        end
    end
end

@testset "Packed locations for ranked cubical volumes" begin
    levels = Float32[-0.0, 0.5]
    packed = PH._cubical_pack_volume_locations(Float32, levels, (1023, 1023, 1023))
    @test PH._cubical_pack_volume_locations(Float32, levels, (1025, 1023, 1023)) === Val(false)
    @test PH._cubical_pack_volume_locations(Float64, levels, (5, 5, 5)) === Val(false)
    for d in 0:2, essential in (false, true)
        dim = Val(d)
        first_cell = CartesianIndex(ntuple(i -> i <= d ? 1022 : 1023, 3))
        last_cell = essential ? nothing : CartesianIndex(ntuple(i -> i <= d + 1 ? 1022 : 1023, 3))
        b, e = first(levels), essential ? nothing : last(levels)
        actual = PH._cubical_volume_interval(first_cell, last_cell, b, e, Float32, dim, packed)
        reference = PH._cubical_volume_interval(first_cell, last_cell, b, e, Float32, dim, Val(false))
        @test (getfield(actual, :meta) isa NamedTuple) == !PH._CUBICAL_METADATA_PACKING
        @test isequal((birth(actual), death(actual)), (birth(reference), death(reference)))
        @test isequal(actual.meta, reference.meta)
        @test isequal(birth(birth_simplex(actual)), b)
        @test isequal(essential ? nothing : birth(death_simplex(actual)), e)
        @test propertynames(actual, true) == propertynames(reference, true)
    end
end

@testset "Radix order of ranked cubical interval durations" begin
    levels = [-floatmax(Float64), -1.0, 0.0, nextfloat(0.0), 0.5,
              nextfloat(0.5), 1.0, floatmax(Float64)]
    endpoints = [(3, 5), (3, 6), (1, 8), (2, 3), (5, 7), (3, 4), (3, 0), (3, 5)]
    for n in (65535, 65536, 70001)
        pairs = [NTuple{4,UInt32}((i, d, b, d)) for (i, (b, d)) in
                 enumerate(Iterators.take(Iterators.cycle(endpoints), n))]
        durations = [iszero(d) ? Inf : levels[d] - levels[b] for (_, _, b, d) in pairs]
        order = PH._cubical_persistence_order(pairs, levels)
        @test PH._cubical_persistence_index.(order) == sortperm(durations)
    end
end

@testset "Byte-ranked cubical volume pairs preserve duration ties" begin
    endpoints = ((0, 255), (16, 17), (17, 18), (30, nothing), (43, 74),
                 (177, 200), (0, 1), (1, 2), (22, nothing), (16, 17))
    pairs = NTuple{4,UInt32}[
        (i, isnothing(d) ? 0 : i + 70000, b, something(d, 0))
        for (i, (b, d)) in enumerate(Iterators.take(Iterators.cycle(endpoints), 70001))
    ]
    for T in (Float32, Float64), palette in (T.(0:255) ./ 255, T.(-73:182))
        normalized = first(palette) == 0
        levels = normalized ? PH._CubicalByteLevels(palette) : PH._CubicalByteLevels(first(palette))
        durations = [iszero(cell) ? Inf : Float64(palette[d + 1]) - Float64(palette[b + 1])
                     for (_, cell, b, d) in pairs]
        @test PH._cubical_interval_order(pairs, levels) == sortperm(durations)
    end
end

@testset "Byte cubical row buffers stay private across reductions" begin
    rng = MersenneTwister(271044)
    input = Float64.(rand(rng, UInt8, 64, 64, 64))
    shifted = reverse(input; dims=2)
    options = (; alg=:cubical_union_find, dim_max=2)
    signature(result) = map(_simplex_signature, result)
    expected = signature(ripserer(Cubical(input); options...))
    expected_shifted = signature(ripserer(Cubical(shifted; threshold=96); options...))
    retained = ripserer(Cubical, input; options...)
    @test signature(retained) == expected
    for _ in 1:2
        first = Threads.@spawn ripserer(Cubical, input; options...)
        second = Threads.@spawn ripserer(Cubical, shifted; options..., threshold=96)
        @test signature(fetch(first)) == expected
        @test signature(fetch(second)) == expected_shifted
    end
    @test signature(retained) == expected
end

@testset "Exact cubical grade ranks" begin
    rng = MersenneTwister(163141)
    for T in (Float32, Float64), shape in ((64, 64, 128), (22, 21, 19), (5, 4, 3))
        data = rand(rng, T, shape...) .- T(0.5)
        data[1, 1, 1] = zero(T)
        for position in ((2, 1, 1), (1, 2, 1), (1, 1, 2))
            data[position...] = T(0.375)
        end
        limit = T === Float32 ? -zero(T) : prevfloat(T(0.25))
        options = (; alg=:cubical_union_find, dim_max=2, cutoff=0.03125)
        baseline = Cubical(data; threshold=limit)
        expected = ripserer(baseline; options...)
        actual = ripserer(Cubical, data; threshold=limit, options...)
        f = actual[1].filtration
        storage = getfield(f, :cubemap)
        @test storage isa PH._CubicalRankMap
        @test typeof(f) === typeof(baseline) && f.data === data
        @test !storage.expanded[]
        @test size(storage.values) == size(data)
        for d in eachindex(expected)
            @test isequal(_simplex_signature(actual[d]), _simplex_signature(expected[d]))
            @test actual[d].filtration === f
            @test actual[d].threshold === expected[d].threshold
            @test all(b -> birth_simplex(b) isa Cube{d - 1,T,3}, actual[d])
        end

        data[1] = -zero(T)
        config, kwargs = PH._unpack_kwargs(; options..., threshold=limit)
        @test PH._try_ranked_cubical(data, config, kwargs) === nothing
        maps = fetch.([Threads.@spawn f.cubemap for _ in 1:4])
        @test storage.expanded[] && isempty(storage.levels)
        @test all(m -> m === first(maps), maps)
        @test isequal(first(maps), baseline.cubemap)
    end
end

@testset "Exact cubical byte palettes preserve grades and locations" begin
    rng = MersenneTwister(86133)
    codes = rand(rng, 0:63, 23, 19, 21)
    for T in (Float32, Float64), denominator in (255, 317)
        data = T.(codes ./ denominator)
        limit = T(39 / denominator)
        reference = Cubical(data; threshold=limit)
        for cutoff in (0.0, 0.005)
            options = (; alg=:cubical_union_find, dim_max=2, cutoff)
            expected = ripserer(reference; options...)
            computed = ripserer(Cubical, data; threshold=limit, options...)
            @test getfield(computed[1].filtration, :cubemap).values isa Array{UInt8,3}
            for d in eachindex(computed)
                @test isequal(_simplex_signature(computed[d]), _simplex_signature(expected[d]))
                @test computed[d].threshold === expected[d].threshold
            end
        end
        snapshot = ripserer(Cubical, data; alg=:cubical_union_find, dim_max=2)[1].filtration
        data[1] = T(1024)
        @test snapshot.cubemap == reference.cubemap
    end
end

@testset "Ranked cubical scratch is independent of returned filtrations" begin
    rng = MersenneTwister(41769)
    inputs = (rand(rng, Float64, 22, 21, 19), rand(rng, Float64, 22, 21, 19),
              rand(rng, Float32, 23, 21, 19))
    options = (; alg=:cubical_union_find, dim_max=2, threshold=0.8)
    references = map(inputs) do data
        ripserer(Cubical(data; options.threshold); alg=options.alg, dim_max=options.dim_max)
    end
    serial = map(data -> ripserer(Cubical, data; options...), inputs)
    parallel = fetch.(map(data -> Threads.@spawn(ripserer(Cubical, data; options...)), inputs))
    for results in (serial, parallel), i in eachindex(inputs)
        @test map(_simplex_signature, results[i]) == map(_simplex_signature, references[i])
        @test results[i][1].filtration.cubemap == references[i][1].filtration.cubemap
    end
end

@testset "Forward collapse summarizes multiple neighborhood word groups" begin
    total = 4100
    labels = [1, 3, 64, 65, 4095, 4096, 4097, 4100]
    sources, targets = Int[], Int[]
    weights = Float32[]
    for j in eachindex(labels), i in 1:(j - 1)
        u, v = labels[i], labels[j]
        weight = Float32(1 + mod(i + 3j, 4))
        push!(sources, u, v)
        push!(targets, v, u)
        push!(weights, weight, weight)
    end
    input = sparse(sources, targets, weights, total, total)
    filtration = Rips(input; threshold=4f0)
    edges = sort!(PH.edges(filtration))
    endpoints = [minmax(Int.(PH.vertices(e))...) for e in edges]
    result = PH._packed_core_graph(zeros(Float32, total), edges, endpoints, false,
                                  PH._ForwardWordSummary(total))
    @test result == PH.adjacency_matrix(EdgeCollapsedRips(filtration; backend=:packed))
    @test PH._prefer_wide_packed_collapse(12288, 16 * 12288)
    @test !PH._prefer_wide_packed_collapse(12288, 16 * 12288 - 1)
    @test !PH._prefer_wide_packed_collapse(16385, 16 * 16385)
end

@testset "Backward edge collapse and components" begin
    # Interleave components so local simplex indices differ from global ones.
    D = fill(8, 11, 11)
    for i in axes(D, 1)
        D[i, i] = i == 11 ? 6 : i % 2 - 1
    end
    for vertices in ((1, 3, 5, 7), (2, 4, 6, 8))
        a, b, c, d = vertices
        for (u, v) in ((a, b), (b, c), (c, d), (d, a))
            D[u, v] = D[v, u] = 1
        end
        D[a, c] = D[c, a] = 3
        D[b, d] = D[d, b] = 4
    end
    for threshold in (-2, 1, 3, 5), input in (D, sparse(D)), passes in (1, 3)
        f = Rips{Int32}(input; threshold)
        collapsed = EdgeCollapsedRips(f; backend=:backward, passes)
        @test PH.births(collapsed) == PH.births(f)
        for modulus in (2, 3)
            @test _signature(ripserer(collapsed; dim_max=2, modulus)) ==
                _signature(ripserer(f; dim_max=2, modulus))
        end
        if threshold >= 1
            reps = 0:1
            serial = ripserer(collapsed; dim_max=2, reps)
            parallel = PH._component_cohomology(collapsed, 0, Mod{2}, 2, reps)
            @test !isnothing(parallel)
            for d in eachindex(serial)
                @test sort(_simplex_signature(parallel[d])) ==
                    sort(_simplex_signature(serial[d]))
                if d <= 2
                    by_birth = Dict(index(birth_simplex(bar)) => representative(bar)
                                    for bar in serial[d])
                    for bar in parallel[d]
                        @test representative(bar) == by_birth[index(birth_simplex(bar))]
                    end
                end
            end
        end
    end
    @test_throws ArgumentError EdgeCollapsedRips(D; backend=:backward, passes=0)
end

@testset "Local native Rips indices preserve wide public metadata" begin
    @test PH._component_index_type(Int128, 8192, 3) === Int64
    @test PH._component_index_type(Int128, 8193, 3) === Int128
    @test PH._component_index_type(Int128, 8192, 4) === Int128
    D = fill(8f0, 8, 8)
    for i in axes(D, 1)
        D[i, i] = 0
    end
    for (a, b, c, d) in ((1, 3, 5, 7), (2, 4, 6, 8))
        for (u, v) in ((a, b), (b, c), (c, d), (d, a))
            D[u, v] = D[v, u] = 1
        end
        D[a, c] = D[c, a] = 2
    end
    filtration = EdgeCollapsedRips{Int128}(D; threshold=2f0, backend=:backward, passes=3)
    reps = 0:1
    serial = ripserer(filtration; dim_max=3, reps)
    actual = PH._component_cohomology(filtration, 0, Mod{2}, 3, reps)
    wide = PH._component_cohomology(filtration, 0, Mod{2}, 4, reps)
    @test length(actual[2]) == 2
    @test all(bar -> death(bar) == 2f0, actual[2])
    @test _simplex_signature.(actual) == _simplex_signature.(wide[1:4])
    if Threads.nthreads() > 1
        diagrams = ripserer(filtration; dim_max=3, reps, alg=:parallel_cohomology)
        @test _simplex_signature.(diagrams) == _simplex_signature.(actual)
    end
    for (d, (a, b)) in enumerate(zip(actual, serial))
        @test sort(_simplex_signature(a)) == sort(_simplex_signature(b))
        by_birth = Dict(index(birth_simplex(bar)) => bar for bar in b)
        for bar in a
            @test index(birth_simplex(bar)) isa Int128
            @test isnothing(death_simplex(bar)) || index(death_simplex(bar)) isa Int128
            if d <= 2
                rep = representative(bar)
                reference = representative(by_birth[index(birth_simplex(bar))])
                @test rep == reference && typeof(rep) === typeof(reference)
            end
        end
    end
end

@testset "Iterated backward collapse preserves tied edge order" begin
    for (T, n, threshold) in ((Int, 24, 4), (Float32, 144, 5.0f0))
        grades = rand(MersenneTwister(305), -2:5, n, n)
        D = fill(T(10), n, n)
        for u in 1:n
            D[u, u] = -3
            for v in (u + 2):2:n
                grade = grades[u, v]
                D[u, v] = D[v, u] = iszero(grade) ? 1 : grade
            end
        end
        f = Rips{Int32}(D; threshold)
        if T === Float32
            edges = PH.edges(f)
            @test length(edges) >= 4096
            signature(s) = (birth(s), index(s))
            @test signature.(PH._sort_collapse_edges!(copy(edges))) ==
                signature.(sort!(edges))
        end
        reference = EdgeCollapsedRips(f; backend=:backward)
        for passes in 2:5
            previous = Rips{Int32,T,typeof(reference.adj)}(reference.adj, threshold)
            reference = EdgeCollapsedRips(previous; backend=:backward)
            collapsed = EdgeCollapsedRips(f; backend=:backward, passes)
            @test collapsed.adj == reference.adj
            if n == 24 && passes <= 3
                @test collapsed.adj != previous.adj
            end
        end
    end
end

@testset "Backward collapse updates the current grade within ties" begin
    D = [0 1 4 3
         1 0 4 3
         4 4 0 2
         3 3 2 0]
    expected = sparse([0 1 0 0
                       1 0 0 3
                       0 0 0 2
                       0 3 2 0])
    for input in (D, sparse(D))
        f = Rips(input; threshold=4)
        collapsed = EdgeCollapsedRips(f; backend=:backward)
        @test collapsed.adj == expected
        @test _signature(ripserer(collapsed; dim_max=2)) ==
            _signature(ripserer(f; dim_max=2))
    end
end

@testset "Direct packed backward edges from Float32 matrices" begin
    rng = MersenneTwister(579)
    n = 265
    D = fill(Inf32, n, n)
    for v in 1:n
        D[v, v] = -8 - mod(v, 5)
    end
    for ids in (1:2:255, 2:2:256, 257:260)
        for (i, v) in enumerate(ids), j in 1:(i - 1)
            u = ids[j]
            D[u, v] = D[v, u] = rand(rng, (-7f0, -3f0, 1f0, 2f0, 4f0))
        end
    end
    for cutoff in (-Inf32, -3f0, -0.0f0, 2f0, Inf32)
        expected = PH._collect_backward_edge_keys(D, cutoff, 2:n)
        left = PH._collect_backward_edge_keys(D, cutoff, 2:128, true)
        right = PH._collect_backward_edge_keys(D, cutoff, 129:n, true)
        @test PH._merge_backward_edge_keys(left, right) == expected
    end
    function check_collapse(D, cutoff, passes, ::Type{I}=Int32) where {I}
        f = Rips{I}(D; threshold=cutoff)
        @test !isnothing(PH._backward_dense_edge_keys(f))
        actual = EdgeCollapsedRips(f; backend=:backward, passes).adj
        expected = EdgeCollapsedRips(
            Float64.(D); threshold=Float64(cutoff), backend=:backward, passes
        ).adj
        @test actual.colptr == expected.colptr
        @test rowvals(actual) == rowvals(expected)
        @test nonzeros(actual) == nonzeros(expected)
    end
    # Interleaved components include a small one and isolated nonzero births.
    for cutoff in (-Inf32, -3f0, 2f0), passes in (1, 3)
        check_collapse(D, cutoff, passes)
    end
    # The connected graph takes the early return from component grouping.
    for v in 2:n
        D[v - 1, v] = D[v, v - 1] = 1f0
    end
    check_collapse(D, 2f0, 3)
    check_collapse(D, 2f0, 3, Int128)
end

@testset "Stable grade sorting of dense backward edge keys" begin
    n = 515
    weights = (-Inf32, -7.25f0, -0f0, 0f0, 0.125f0, 1f0, 7.3f0, Inf32, NaN32)
    distances = [weights[mod1(3u + v, length(weights))] for u in 1:n, v in 1:n]
    for cutoff in (2f0, Inf32, NaN32)
        reference = PH._collect_backward_edge_keys(distances, cutoff, 2:n)
        @test length(reference) >= 1 << 16
        @test PH._collect_backward_edge_keys(distances, cutoff, 2:n, true) == reference
    end
end

@testset "Packed backward edge merges" begin
    n = 1 << 20
    left = collect(UInt64(1):UInt64(2):UInt64(n))
    right = collect(UInt64(2):UInt64(2):UInt64(n))
    @test PH._merge_backward_edge_keys(left, right) == UInt64(1):UInt64(n)
    short = UInt64[0, n ÷ 2, n + 1]
    long = collect(UInt64(1):UInt64(n))
    @test PH._merge_backward_edge_keys(short, long) == sort!(vcat(short, long))
    quarter_runs = (UInt64[], UInt64[0, 8, 8, 17], UInt64[2, 8, 10], UInt64[3, 7, 11, 17])
    @test PH._merge_backward_key_quarters(quarter_runs) == sort!(vcat(quarter_runs...))
    @test isempty(PH._merge_backward_key_quarters(ntuple(_ -> UInt64[], 4)))
end

@testset "Backward sparse assembly preserves interleaved columns" begin
    adj = sparse([0 0 2 0 4 0
                  0 1 0 3 0 0
                  2 0 -1 0 0 0
                  0 3 0 0 0 0
                  4 0 0 0 0 0
                  0 0 0 0 0 5])
    f = Rips(adj; threshold=4)
    collapsed = EdgeCollapsedRips(f; backend=:backward, passes=3).adj
    @test collapsed.colptr == adj.colptr
    @test rowvals(collapsed) == rowvals(adj)
    @test nonzeros(collapsed) == nonzeros(adj)
end

@testset "Backward collapse reuses arrivals across successive grades" begin
    D = [0 4 5 3 4 6 1
         4 0 3 2 2 6 7
         5 3 0 1 1 7 1
         3 2 1 0 6 3 5
         4 2 1 6 0 2 5
         6 6 7 3 2 0 5
         1 7 1 5 5 5 0]
    # A pendant path makes the component sparse without changing the local jumps.
    expanded = spzeros(Int, 64, 64)
    expanded[1:7, 1:7] = sparse(D)
    for v in 7:63
        expanded[v, v + 1] = expanded[v + 1, v] = 7
    end
    for input in (D, sparse(D), expanded)
        collapsed = EdgeCollapsedRips(input; threshold=7, backend=:backward)
        # Two neighbors arrive at grade 5, then a third invalidates the next dominator.
        @test collapsed.adj[1, 5] == 6
    end
end

@testset "Sparse backward frontier skips empty words" begin
    frontier = zeros(UInt64, 64, 4096)
    vertices = (1, 65, 130, 4096)
    for u in vertices, v in vertices
        frontier[PH._collapse_word(u), v] |= PH._collapse_bit(u)
    end
    occupied = zeros(UInt64, size(frontier, 2))
    PH._summarize_frontier!(occupied, frontier)
    @test occupied[65] == 0x8000000000000007
    common = zeros(UInt64, size(frontier, 1))
    @test PH._sparse_frontier_dominator!(frontier, occupied, common, 1, 65) == 130
    @test common == frontier[:, 1] .& frontier[:, 65]

    PH._erase_collapse_edge!(frontier, 130, 4096, occupied)
    @test occupied[130] == 0x0000000000000007
    @test occupied[4096] == 0x8000000000000003
    @test PH._sparse_frontier_dominator!(frontier, occupied, common, 1, 65) == 0
    @test common == frontier[:, 1] .& frontier[:, 65]
end

@testset "Later common neighbors across bitset words" begin
    adjacency = zeros(UInt64, 3, 130)
    ranks = fill(typemax(Int32), 130, 130)
    common = UInt64[0x07, 0, 0]
    adjacency[:, 1] .= common .| UInt64[0, 3, 2]
    adjacency[:, 2] .= common .| UInt64[0, 1, 2]
    ranks[65, 1:3] .= (7, 3, 9)
    ranks[130, 1:3] .= (4, 5, 5)
    future_words = fill(typemax(UInt64), 3)
    arrivals = Vector{Tuple{Int32,Int32}}(undef, 130)

    fail(cache) = PH._frontier_failure!(cache, adjacency, ranks, common, future_words, 1, 2, 3)
    @test fail(nothing) === (Int32(7), nothing)
    @test fail(arrivals) === (Int32(7), 2)
    @test arrivals[1:2] == [(7, 65), (5, 130)]
    @test future_words == UInt64[0, 1, 2]

    common .= view(adjacency, :, 1) .& view(adjacency, :, 2)
    @test fail(nothing) === (typemax(Int32), nothing)
    @test fail(arrivals) === (typemax(Int32), 0)
    @test all(iszero, future_words)
end

@testset "Compact backward edge ranks" begin
    @test PH._prefer_compact_backward_ranks(1025, 4090)
    @test !PH._prefer_compact_backward_ranks(1024, 66_517, true)
    @test PH._prefer_compact_backward_ranks(2048, 265_426, true)
    @test PH._prefer_compact_backward_ranks(4096, 335_003)
    @test !PH._prefer_compact_backward_ranks(4096, 886_437)
    @test !PH._prefer_compact_backward_ranks(4096, 1_061_000)
    @test PH._prefer_compact_backward_ranks(4096, 1_061_000, true)
    @test !PH._prefer_compact_backward_ranks(4096, 1_587_481, true)
    @test !PH._prefer_compact_backward_ranks(6144, 2_389_000, true)
    n = 1025
    rows, cols, grades = Int[], Int[], Float32[]
    for u in 1:n, v in (u + 1):min(u + 4, n)
        grade = Float32(1 + mod(u + v, 5))
        push!(rows, u, v)
        push!(cols, v, u)
        push!(grades, grade, grade)
    end
    filtration = Rips(sparse(rows, cols, grades, n, n); threshold=5.0f0)
    simplices = PH._sort_collapse_edges!(PH.edges(filtration))
    endpoints = [minmax(Int.(vertices(edge))...) for edge in simplices]
    births = PH.births(filtration)
    for passes in (1, 3)
        dense = PH._backward_component(n, simplices, endpoints, false, passes, births, Val(false))
        compact = PH._backward_component(n, simplices, endpoints, false, passes, births, Val(true))
        automatic = EdgeCollapsedRips(filtration; backend=:backward, passes).adj
        @test dense.colptr == compact.colptr == automatic.colptr
        @test rowvals(dense) == rowvals(compact) == rowvals(automatic)
        @test nonzeros(dense) == nonzeros(compact) == nonzeros(automatic)
    end
end

@testset "Tiled ranks and immutable first-sweep grades" begin
    n = 65
    endpoints = [(u, v) for u in 1:n for v in (u + 1):min(u + 5, n)]
    simplices = sort!([PH._pack_backward_graded_edge(Float32(1 + mod(u + v, 4)), u, v)
                       for (u, v) in endpoints])
    order = PH._PackedBackwardEndpoints(simplices)
    absent = typemax(Int32)
    function sweep(ranks, initial_grades)
        adjacency = zeros(UInt64, cld(n, 64), n)
        for v in 1:n
            adjacency[PH._collapse_word(v), v] |= PH._collapse_bit(v)
            ranks[v, v] = 0
        end
        last_tie = length(order)
        for i in length(order):-1:1
            u, v = PH._backward_edge_vertices(order[i])
            if PH._backward_edge_grade(simplices[i]) != PH._backward_edge_grade(simplices[last_tie])
                last_tie = i
            end
            PH._set_backward_edge_rank!(ranks, u, v, last_tie)
            adjacency[PH._collapse_word(u), v] |= PH._collapse_bit(u)
            adjacency[PH._collapse_word(v), u] |= PH._collapse_bit(v)
        end
        common = zeros(UInt64, size(adjacency, 1))
        future = Vector{Tuple{Int32,Int32}}(undef, n)
        changed = PH._backward_sweep!(ranks, adjacency, similar(adjacency), common, similar(common),
            Int32[], future, order, false, future, nothing, nothing, initial_grades)
        return changed, adjacency, [ranks[u, v] for u in 1:n, v in 1:n]
    end
    expected = sweep(fill(absent, n, n), nothing)
    @test sweep(PH._TiledBackwardRanks(n), nothing) == expected
    @test sweep(PH._TiledBackwardRanks(n), simplices) == expected
end

@testset "Dense distance input for edge collapse" begin
    D = Float64[-2 1 3 2
                1 -1 2 3
                3 2 0 2
                2 3 2 0]
    for threshold in (nothing, 2.0), sparse_input in (false, true),
            backend in (:auto, :packed, :sparse, :backward)
        input = copy(D)
        f = Rips{Int32}(D; threshold, sparse=sparse_input)
        expected = EdgeCollapsedRips(f; backend, passes=3)
        actual = EdgeCollapsedRips{Int32}(input; threshold, sparse=sparse_input, backend, passes=3)
        @test input == D
        input[1, 1] = -10
        @test actual.adj == expected.adj
        @test PH.threshold(actual) == PH.threshold(expected)
    end
    # The first invalid pair in the original order is in a later tile.
    invalid = fill(3.0f0, 34, 34)
    invalid[34, 1] = invalid[1, 34] = 0
    invalid[3, 2] = 4
    @test_throws ArgumentError("zero edges in input matrix") EdgeCollapsedRips(invalid)
    @test_throws DimensionMismatch EdgeCollapsedRips(ones(Float32, 2, 3))
end

@testset "Dense floating-point distances with zero vertex births" begin
    for T in (Float32, Float64), n in (15, 16, 17, 33)
        distances = fill(T(2), n, n)
        for i in 1:n
            distances[i, i] = -zero(T)
        end
        distances[1, n] = distances[n, 1] = T(Inf)
        @test isnothing(PH._check_distance_matrix(distances))
        for (a, b, message) in ((-zero(T), -zero(T), "zero edges in input matrix"),
                                (-one(T), -one(T), "edges with birth value lower than vertex births in input matrix"),
                                (T(2), T(3), "input matrix not symmetric"),
                                (T(NaN), T(NaN), "input matrix not symmetric"))
            distances[1, n] = a
            distances[n, 1] = b
            @test_throws ArgumentError(message) PH._check_distance_matrix(distances)
        end
    end
    # Even with zero diagonal, use the original pair order for errors.
    invalid = ones(Float32, 33, 33)
    for i in axes(invalid, 1)
        invalid[i, i] = 0.0f0
    end
    invalid[1, 33] = invalid[33, 1] = 0.0f0
    invalid[3, 2] = 4.0f0
    @test_throws ArgumentError("zero edges in input matrix") Rips(invalid)
end

@testset "Threaded dense distance validation preserves error order" begin
    # Exercise the rectangular kernel with a partial tile after the split.
    n = 65
    distances = fill(2f0, n, n)
    for i in 1:n
        distances[i, i] = 0f0
    end
    @test PH._parallel_positive_symmetric_distances(distances, n, Val(32))
    distances[n, n - 1] = 3f0
    @test !PH._parallel_positive_symmetric_distances(distances, n, Val(32))
    distances[n, n - 1] = 2f0
    distances[32, 31] = 3f0
    @test !PH._parallel_positive_symmetric_distances(distances, n, Val(32))

    n = 259
    distances = fill(2f0, n, n)
    for i in 1:n
        distances[i, i] = 0f0
    end
    @test PH._positive_symmetric_distance_quarters(distances, n, Val(32))
    for j in (127, 145, 177, 259)
        distances[j, j - 1] = 3f0
        @test !PH._positive_symmetric_distance_quarters(distances, n, Val(32))
        distances[j, j - 1] = 2f0
    end

    for T in (Float32, Float64)
        n = 4097
        distances = fill(T(2), n, n)
        for i in 1:n
            distances[i, i] = -zero(T)
        end
        distances[1, n] = distances[n, 1] = T(Inf)
        @test isnothing(PH._check_distance_matrix(distances))

        # The earlier invalid pair by row order is in the later column range.
        distances[n, 1] = zero(T)
        distances[3, 2] = -one(T)
        @test_throws ArgumentError("zero edges in input matrix") PH._check_distance_matrix(distances)
        distances[n, 1] = T(Inf)
        @test_throws ArgumentError("edges with birth value lower than vertex births in input matrix") PH._check_distance_matrix(distances)
    end
end

@testset "Dense H₀ spanning forest" begin
    D = [-3 -2 -2  5  5  5
         -2 -2 -2  5  5  5
         -2 -2 -3  5  5  5
          5  5  5  1  2  2
          5  5  5  2  2  2
          5  5  5  2  2  1]
    for limit in (-4, -3, -2, 1, 2, 5), cutoff in (-1, 0, 1)
        f = Rips{Int32}(D; threshold=limit)
        reference = first(PH.zeroth_intervals(f, cutoff, false, Mod{3}, true))
        for alg in (:cohomology, :involuted, :homology)
            result = only(ripserer(f; dim_max=0, alg, cutoff, modulus=3, reps=true))
            @test _simplex_signature(result) == _simplex_signature(reference)
            @test representative.(result) == representative.(reference)
        end
    end

    rng = MersenneTwister(20261201)
    for T in (Float32, Float64), n in (127, 129, 257)
        distances = Matrix{T}(undef, n, n)
        for u in 1:n
            distances[u, u] = T(-4)
            for v in 1:(u - 1)
                grade = v <= n ÷ 2 < u ? T(Inf) : rand(rng, T[-3, -2, 1, 2, 3, Inf])
                distances[v, u] = distances[u, v] = grade
            end
        end
        for limit in T[-2, 3, Inf]
            filtration = Rips{Int32}(distances; threshold=limit)
            reference = first(PH.zeroth_intervals(filtration, 0.5, false, Mod{2}, true))
            result = only(ripserer(filtration; dim_max=0, cutoff=0.5, reps=true))
            @test _simplex_signature(result) == _simplex_signature(reference)
            @test representative.(result) == representative.(reference)
        end
    end
end

@testset "Implicit terminal Rips pairs" begin
    rng = MersenneTwister(2026)
    # Cross 64-bit word boundaries, with isolated vertices between the cliques.
    active = [1, 2, 3, 4, 5, 31, 62, 63, 64, 65, 66, 126, 127, 128, 129, 130]
    D = fill(6.0f0, 130, 130)
    for i in axes(D, 1)
        D[i, i] = rand(rng, -1:1)
    end
    for u in active, v in active
        u > v && (D[u, v] = D[v, u] = rand(rng, 1:4))
    end
    for limit in (1, 2, 4), dim_max in 1:3, cutoff in (0, 1)
        dense = Rips(D; threshold=limit)
        ref = ripserer(Rips(sparse(D); threshold=limit); dim_max, cutoff)
        result = ripserer(dense; dim_max, cutoff)
        @test _simplex_signature.(result) == _simplex_signature.(ref)
    end
    f = Rips{Int32}(D[active, active]; threshold=4)
    for dim_max in 1:4
        ref = ripserer(f; dim_max, reps=true)
        @test _simplex_signature.(ripserer(f; dim_max)) == _simplex_signature.(ref)
    end
end

@testset "Packed terminal pairs on sparse Rips" begin
    n = 70
    D = zeros(Float32, n, n)
    for u in 1:(n - 1)
        D[u, u] = -mod(u, 3)
        for v in (u + 1):(n - 1)
            min(v - u, n - 1 + u - v) <= 16 || continue
            D[u, v] = D[v, u] = 1 + mod(u + 2v, 4)
        end
    end
    D[end, end] = 5
    f = Rips{Int32}(sparse(D); threshold=3)
    collapsed = EdgeCollapsedRips{Int32,Float32}(f.adj, PH.threshold(f))
    for input in (f, collapsed), dim_max in (1, 2)
        @test !isnothing(PH._terminal_rips_pairs(input, false))
        ref = ripserer(input; dim_max, reps=true)
        for alg in (:cohomology, :parallel_cohomology)
            actual = ripserer(input; dim_max, alg, reps=0:(dim_max - 1))
            @test _simplex_signature.(actual) == _simplex_signature.(ref)
            @test all(d -> d.filtration === input, actual)
            @test map(d -> representative.(d), actual[1:dim_max]) ==
                map(d -> representative.(d), ref[1:dim_max])
        end
    end
end


@testset "Sparse terminal apparent pairs retain ordered locations" begin
    n = 1024
    D = zeros(Float32, n, n)
    for u in 1:(n - 1)
        D[u, u] = -mod(u, 3)
        for v in (u + 1):n
            min(v - u, n + u - v) <= 16 || continue
            D[u, v] = D[v, u] = 1 + mod(u + 2v, 4)
        end
    end
    f = Rips{Int128}(sparse(D); threshold=4f0)
    collapsed = EdgeCollapsedRips{Int128,Float32}(f.adj, PH.threshold(f))
    for input in (f, collapsed), dim_max in (1, 2)
        @test PH._terminal_rips_pairs(input, false) isa PH._SparseRipsApparentPairs
        ref = ripserer(input; dim_max, reps=true)
        for alg in (:cohomology, :parallel_cohomology)
            actual = ripserer(input; dim_max, alg, reps=0:(dim_max - 1))
            @test _simplex_signature.(actual) == _simplex_signature.(ref)
            @test all(d -> d.filtration === input, actual)
            @test map(d -> representative.(d), actual[1:dim_max]) ==
                map(d -> representative.(d), ref[1:dim_max])
        end
    end
end

@testset "Dense Rips column assembly preserves ordered faces" begin
    n = 38
    data = zeros(Float32, n, n)
    for u in 1:(n - 1), v in (u + 1):n
        data[u, v] = data[v, u] = 1 + mod(u + 2v, 5)
    end
    filtration = Rips{Int32}(data; threshold=4f0)
    _, to_reduce, to_skip = PH.zeroth_intervals(filtration, 0, false, Mod{2}, false)
    matrix = PH.CoboundaryMatrix{true}(Mod{2}, filtration, to_reduce, to_skip)
    PH.compute_intervals!(matrix, 0, false, false)
    for apparent in (nothing, PH._terminal_rips_pairs(filtration, false))
        source = isnothing(apparent) ? filtration : apparent
        expected = PH.next_matrix(matrix, false, apparent)
        C = eltype(expected.columns_to_reduce)
        nfaces = length(to_reduce) + length(to_skip)
        @test !isempty(expected.columns_to_skip)
        for keep in (Val(false), Val(true))
            reduced, cleared = PH._threaded_rips_columns(C, matrix, source, nfaces, keep)
            @test reduced == expected.columns_to_reduce
            @test cleared == (keep === Val(true) ? expected.columns_to_skip : C[])
            terminal = PH.next_matrix(matrix, false, apparent, keep)
            @test terminal.columns_to_reduce == reduced
            @test terminal.columns_to_skip == cleared
        end
    end
end


@testset "Parallel cohomology reuses packed terminal pairs on dense Rips" begin
    n = 38
    data = zeros(Float32, n, n)
    for u in 1:(n - 1), v in (u + 1):n
        data[u, v] = data[v, u] = 1 + mod(u + 2v, 5)
    end
    filtration = Rips{Int32}(data; threshold=4f0)
    @test PH._terminal_rips_pairs(filtration, true) isa PH._RipsApparentPairs
    for dim_max in (2, 3)
        baseline = ripserer(filtration; dim_max, reps=0:1)
        parallel = ripserer(filtration; dim_max, reps=0:1, alg=:parallel_cohomology)
        @test _simplex_signature.(parallel) == _simplex_signature.(baseline)
        @test map(d -> representative.(d), parallel[1:2]) ==
            map(d -> representative.(d), baseline[1:2])
    end
end

@testset "Packed cofacets preserve intermediate edge-collapsed reduction" begin
    n = 128
    data = zeros(Float32, n, n)
    for u in 1:n
        data[u, u] = -mod(u, 3)
        for v in (u + 1):n
            min(v - u, n + u - v) <= 4 || continue
            data[u, v] = data[v, u] = 1 + mod(u + 2v, 4)
        end
    end
    for I in (Int32, Int64, Int128)
        reference = Rips{I}(sparse(data); threshold=4f0)
        collapsed = EdgeCollapsedRips{I,Float32}(reference.adj, 4f0)
        @test isnothing(PH._terminal_rips_pairs(reference, false))
        pairs = PH._terminal_rips_pairs(collapsed, false)
        if I === Int32
            @test isnothing(pairs)
        else
            @test pairs isa PH._RipsApparentPairs
            # Exercise CSC construction with stored grades above the cutoff.
            grades = Matrix(reference.adj)
            lower = Rips{I,Float32,typeof(grades)}(grades, 3f0)
            @test PH._packed_rips_from_csc(lower, reference.adj).neighbors ==
                PH._terminal_rips_pairs(lower, false).neighbors
            context = PH._rips_coboundary_index(pairs)
            cells = PH.edges(reference)
            signature(s) = (index(s), birth(s), sign(s))
            @test signature.(collect(PH.columns_to_reduce(reference, cells))) ==
                signature.(collect(PH.columns_to_reduce(context, cells)))
        end
        for options in ((; dim_max=3), (; dim_max=3, reps=0:2), (; dim_max=2, cutoff=-1))
            ordinary = ripserer(reference; options...)
            packed = ripserer(collapsed; options...)
            @test _simplex_signature.(packed) == _simplex_signature.(ordinary)
            @test all(diagram -> diagram.filtration === collapsed, packed)
            if haskey(options, :reps)
                @test map(diagram -> representative.(diagram), packed[1:3]) ==
                    map(diagram -> representative.(diagram), ordinary[1:3])
            end
        end
    end
end

@testset "Packed cofacets on larger edge-collapsed graphs" begin
    n = 1088
    data = spzeros(Float32, n, n)
    for vertex in 1:n, step in 1:8
        neighbor = mod1(vertex + step, n)
        data[vertex, neighbor] = data[neighbor, vertex] = 1 + mod(vertex + 2neighbor, 4)
    end
    for I in (Int64, Int128), threshold in (3f0, 4f0)
        reference = Rips{I,Float32,typeof(data)}(data, threshold)
        collapsed = EdgeCollapsedRips{I,Float32}(data, threshold)
        @test isnothing(PH._terminal_rips_pairs(reference, false))
        pairs = PH._terminal_rips_pairs(collapsed, false)
        @test pairs isa PH._RipsApparentPairs
        for reps in (0:2, true)
            actual = ripserer(collapsed; dim_max=3, reps)
            expected = ripserer(reference; dim_max=3, reps)
            @test _simplex_signature.(actual) == _simplex_signature.(expected)
            @test representative.(actual[2]) == representative.(expected[2])
        end
    end
    narrow = EdgeCollapsedRips{Int32,Float32}(data, 4f0)
    @test isnothing(PH._terminal_rips_pairs(narrow, false))
end

@testset "Packed Rips cofacets respect the dense grade footprint" begin
    n = 2304
    grades = spzeros(Float32, n, n)
    for vertex in 1:n, step in 1:8
        neighbor = mod1(vertex + step, n)
        grades[vertex, neighbor] = grades[neighbor, vertex] = 1 + mod(vertex + 2neighbor, 4)
    end
    for T in (Float32, Float64)
        adj = SparseMatrixCSC{T,Int}(grades)
        threshold = T(3)
        collapsed = EdgeCollapsedRips{Int64,T}(adj, threshold)
        pairs = PH._terminal_rips_pairs(collapsed, false)
        if T === Float32
            @test pairs isa PH._RipsApparentPairs
        else
            @test isnothing(pairs)
        end
        sparse_rips = Rips{Int64,T,typeof(adj)}(adj, threshold)
        actual = ripserer(collapsed; dim_max=3, reps=0:2)
        expected = ripserer(sparse_rips; dim_max=3, reps=0:2)
        @test _simplex_signature.(actual) == _simplex_signature.(expected)
        @test representative.(actual[2]) == representative.(expected[2])
    end
    grades[1, 2] = grades[2, 1] = 0
    dropzeros!(grades)
    @test isnothing(PH._terminal_rips_pairs(EdgeCollapsedRips{Int64,Float32}(grades, 3f0), false))
end

@testset "Adaptive backward collapse preserves exact barcodes" begin
    rng = TestRNG(73619)
    cloud = randn(rng, 4, 144)
    cloud ./= sqrt.(sum(abs2, cloud; dims=1))
    D = Float32.(sqrt.(sum(abs2, reshape(cloud, 4, 144, 1) .- reshape(cloud, 4, 1, 144); dims=1))[1, :, :])
    threshold = 1.2f0
    filtration = Rips(D; threshold)
    adaptive = EdgeCollapsedRips(filtration; passes=:auto)
    @test EdgeCollapsedRips(D; threshold, backend=:backward, passes=:auto).adj == adaptive.adj
    @test _signature(ripserer(adaptive; dim_max=3)) ==
        _signature(ripserer(EdgeCollapsedRips(filtration); dim_max=3))
    @test _signature(ripserer(EdgeCollapsedRips, D; threshold, passes=:auto, dim_max=3)) ==
        _signature(ripserer(adaptive; dim_max=3))
    match = findfirst(1:12) do passes
        adaptive.adj == EdgeCollapsedRips(filtration; backend=:backward, passes).adj
    end
    @test !isnothing(match)
    if !isnothing(match)
        fixed = EdgeCollapsedRips(filtration; backend=:backward, passes=match)
        roots = ripserer(adaptive; dim_max=3, reps=1:2)
        reference = ripserer(fixed; dim_max=3, reps=1:2)
        @test _simplex_signature.(roots) == _simplex_signature.(reference)
        @test map(diagram -> representative.(diagram), roots[2:3]) ==
            map(diagram -> representative.(diagram), reference[2:3])
    end
    @test_throws ArgumentError EdgeCollapsedRips(filtration; backend=:packed, passes=:auto)
    @test_throws ArgumentError EdgeCollapsedRips(filtration; passes=:invalid)
    @test_throws ArgumentError EdgeCollapsedRips(filtration; passes=0)

    path = Float32[abs(u-v) for u in 1:84, v in 1:84]
    low_degree = Rips{Int32}(path; threshold=1f0)
    @test EdgeCollapsedRips(low_degree; passes=:auto).adj ==
        EdgeCollapsedRips(low_degree; backend=:backward, passes=1).adj
end


@testset "Cubical sparse column buffer and dense fallback" begin
    PH = TDARipserer
    data = rand(MersenneTwister(982149), 8, 9, 10)
    ranks, levels = PH._rank_cubical_volume(data)
    f = Cubical(ranks)
    grades = vec(f.cubemap)
    primal = falses(size(f.cubemap))
    dual = falses(size(f.cubemap))
    keys = PH._CubicalRankKeys(length(levels))
    for level in (nothing, UInt32(length(levels) ÷ 2))
        reference, links, _ = PH._cubical_columns_in_cell_order(
            f, primal, dual, grades, keys, zeros(UInt8, length(grades)), Int32[], level
        )
        @test length(reference) > 8
        for cap in (4, length(reference) + 1)
            columns = PH._CubicalAdaptiveColumns(Int32[], nothing, cap, keys)
            actual, alt_links, _ = PH._cubical_columns_in_cell_order(
                f, primal, dual, grades, keys, zeros(UInt8, length(grades)), columns, level
            )
            @test actual == reference
            @test alt_links == links
            @test isnothing(columns.positions) == (cap > length(reference))
        end
    end
end



@testset "Cubical arithmetic prefixes preserve exact ranks" begin
    for T in (Float32, Float64)
        # Neighbors on either side of a boundary can share a prefix.
        samples = T[-2, -1, -0.3, 0, 0.1, 0.5, 1.25, 2]
        ordinary = sort!(unique(vcat(samples, nextfloat.(samples), prevfloat.(samples))))
        wide = vcat(ordinary, T[-floatmax(T), floatmax(T)])
        for grades in (ordinary, wide)
            data = reshape([grades[mod1(11i, length(grades))] for i in 1:8*9*7], 8, 9, 7)
            ranks, levels = PH._rank_cubical_volume(data)
            expected = sort!(unique(vec(data)))
            @test levels == expected
            @test all(i -> ranks[i] == searchsortedfirst(expected, data[i]), eachindex(data))
        end
    end
end

@testset "Cubical recorded forest buckets and streaming fallback" begin
    # The limit is two records with eight levels. Exercise both outcomes.
    keys = PH._CubicalRankKeys(8)
    for contacts in ([(8, 0x01), (1, 0x02)], [(4, 0x01), (1, 0x02), (4, 0x04)])
        scan(visit) = foreach(p -> visit(p...), contacts)
        for order in (Val(false), Val(true))
            expected = PH._cubical_candidate_groups(scan, keys, order, nothing)
            selected = PH._cubical_candidate_groups(scan, keys, order, nothing, Val(true))
            @test selected == expected
        end
    end
end



@testset "Cubical large contact buffers preserve the bucket order" begin
    n = (1 << 20) + 8
    keys = PH._CubicalRankKeys(4n)
    scans = Ref(0)
    function scan(visit)
        scans[] += 1
        for i in 1:n
            visit(UInt32(1 + iseven(i)), UInt32(i))
        end
    end
    (codes,) = PH._cubical_candidate_groups(scan, keys, Val(true), nothing, Val(true))
    @test scans[] == 1
    @test codes == vcat(UInt32.(2:2:n), UInt32.(1:2:n))
end

@testset "Cubical reachable rows with separate links" begin
    data = [sin(x / 3) + cos(y / 4) + sin(z / 5) for x in 1:14, y in 1:15, z in 1:16]
    ranks, levels = PH._rank_cubical_volume(data)
    f = Cubical(ranks)
    keys = PH._CubicalRankKeys{true}(length(levels), nothing)
    primal, dual = falses(size(f.cubemap)), falses(size(f.cubemap))
    PH._cubical_forests!(f, 0.0, 0.0, primal, dual, false, keys, levels)
    function plan(independent; wide=false)
        words = copy(vec(f.cubemap))
        row_grades = independent ? words : PH._CubicalGradeWords{wide}(words)
        links = independent ? zeros(UInt8, length(words)) : PH._CubicalLinkWords(words)
        columns, links, offsets = PH._cubical_columns_in_cell_order(f, primal, dual, row_grades, keys, links)
        return PH._cubical_resolved_rows(columns, row_grades, links, offsets, size(f.cubemap, 1), 2length(data))
    end
    shared = plan(false)
    @test shared !== nothing
    @test plan(true) == shared
    @test plan(false; wide=true) == shared

    full_id = PH._CUBICAL_GRADE_MASK + UInt32(42)
    reps = PH._CubicalRowRepresentatives(UInt32[full_id], UInt8[PH._CUBICAL_ROW_REDIRECT])
    @test reps[1] == full_id

    words = zeros(UInt32, 1)
    packed = PH._CubicalGradeWords(words)
    links = PH._CubicalLinkWords(words)
    packed_reps = PH._CubicalRowRepresentatives(packed, links)
    for id in (0, 1, full_id, 2 * Int(PH._CUBICAL_GRADE_MASK) - 1)
        packed[1] = PH._cubical_redirect_value(packed, id)
        links[1] = PH._CUBICAL_ROW_REDIRECT
        @test packed_reps[1] == id
    end

    wide = PH._CubicalGradeWords{true}(zeros(UInt32, 1))
    wide_links = PH._CubicalLinkWords(wide.words)
    wide_reps = PH._CubicalRowRepresentatives(wide, wide_links)
    narrow_max = 2 * Int(PH._CUBICAL_GRADE_MASK) - 1
    previous_wide_max = (1 << 28) - 3
    for id in (0, 1, narrow_max, narrow_max + 2, previous_wide_max, previous_wide_max + 2,
               PH._CUBICAL_WIDE_REDIRECT_MAX)
        code = PH._cubical_redirect_value(wide, id)
        wide[1] = code
        wide_links[1] = UInt8(6) | PH._cubical_redirect_link(wide, code)
        @test wide_reps[1] == id
        @test wide_links[1] & UInt8(7) == 6
    end

    words = copy(vec(f.cubemap))
    packed = PH._CubicalGradeWords(words)
    columns, links, offsets = PH._cubical_columns_in_cell_order(f, primal, dual, packed, keys, PH._CubicalLinkWords(words))
    before = copy(words)
    @test PH._cubical_resolved_rows(columns, packed, links, offsets, size(f.cubemap, 1), 5) === nothing
    @test words == before

    words = copy(vec(f.cubemap))
    packed = PH._CubicalGradeWords{true}(words)
    columns, links, offsets = PH._cubical_columns_in_cell_order(f, primal, dual, packed, keys, PH._CubicalLinkWords(words))
    before = copy(words)
    @test PH._cubical_resolved_rows(columns, packed, links, offsets, size(f.cubemap, 1), 5) === nothing
    @test words == before
end


@testset "Cubical link unpacking preserves shared square IDs" begin
    shape = (5, 7, 9)
    n = prod(shape)
    words = Vector{UInt32}(undef, n)
    expected_grades = similar(words)
    expected_links = zeros(UInt8, n)
    for (i, location) in enumerate(CartesianIndices(shape))
        dimension = count(iseven, Tuple(location))
        if dimension in (1, 2)
            expected_grades[i] = UInt32(i)
            expected_links[i] = UInt8(mod(19i, 64))
            words[i] = expected_grades[i] | (UInt32(expected_links[i]) << PH._CUBICAL_LINK_SHIFT)
        else
            # A shared row ID may use the bits otherwise reserved for links.
            words[i] = expected_grades[i] = (UInt32(1) << 28) + UInt32(i)
        end
    end
    @test PH._unpack_cubical_links!(words, shape) == expected_links
    @test words == expected_grades
end

@testset "Cubical rank workspace preserves owned ranks and levels" begin
    for T in (Float32, Float64)
        close = T[-1, -0.3, 0, 0.5, nextfloat(T(0.5)), 1, 2]
        extreme = T[-floatmax(T), -0.1, 0, 0.1, floatmax(T)]
        for sample in (close, extreme)
            data = reshape([sample[mod1(11i, length(sample))] for i in 1:8*9*7], 8,9,7)
            buffer = zeros(UInt32, 2length(data)+2)
            workspace = reinterpret(UInt64, view(buffer, 1:2length(data)))
            ranks, levels = PH._rank_cubical_volume(data, workspace)
            fill!(buffer, typemax(UInt32))
            @test (ranks, levels) == PH._rank_cubical_volume(data)
        end
    end
end
