using TDARipserer, Test

marked_hexagon = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)]
marked_nonagon = [
    (100, 0),
    (77, 64),
    (17, 98),
    (-50, 87),
    (-94, 34),
    (-94, -34),
    (-50, -87),
    (17, -98),
    (77, -64),
]
marked_octagon = [(10, 0), (7, 7), (0, 10), (-7, 7), (-10, 0), (-7, -7), (0, -10), (7, -7)]
function marked_adj(points, t)
    return [
        i != j && sum(abs2, points[i] .- points[j]) <= t for
        i in eachindex(points), j in eachindex(points)
    ]
end

function valid_pairs(adj, pairs)
    labels = collect(Iterators.flatten(pairs))
    return allunique(labels) &&
           all(p -> !adj[p...], pairs) &&
           all(
               adj[a, b] for i in eachindex(pairs) for j in 1:(i - 1) for a in pairs[i] for
               b in pairs[j]
           )
end

function valid_blocked_family(adj, sites, family)
    isempty(family) && return false
    supports = [Set(Iterators.flatten(q)) for q in family]
    allunique(supports) || return false
    for (i, q) in enumerate(family)
        length(q) == 3 && valid_pairs(adj, q) || return false
        for triangle in Iterators.product(q...)
            shared = any(j -> j != i && all(in(supports[j]), triangle), eachindex(family))
            blocked = any(
                v -> all(u -> adj[v, u], triangle) && !all(u -> adj[v, u], supports[i]),
                sites,
            )
            shared || blocked || return false
        end
    end
    return true
end

# Enumerate the actual flag simplices on these small fixtures, omit exactly the
# returned open faces and reduce all binary simplicial boundary maps.
function marked_betti(adj, sites, cuts=())
    isempty(sites) && return Int[]
    dims = [Int[] for _ in sites]
    for mask in 1:((1 << length(sites)) - 1)
        labels = [sites[j] for j in eachindex(sites) if !iszero(mask & (1 << (j-1)))]
        all(adj[i, j] for j in labels for i in labels if i < j) || continue
        Tuple(labels) in cuts && continue
        push!(dims[length(labels)], mask)
    end
    ranks = zeros(Int, length(dims) + 1)
    for d in 2:length(dims)
        rows = Dict(face => i-1 for (i, face) in enumerate(dims[d - 1]))
        pivots = Dict{Int,BigInt}()
        for face in dims[d]
            vector = big(0)
            for j in eachindex(sites)
                bit = 1 << (j-1)
                iszero(face & bit) && continue
                vector |= big(1) << rows[xor(face, bit)]
            end
            while !iszero(vector)
                k = ndigits(vector; base=2)
                if !haskey(pivots, k)
                    pivots[k] = vector
                    break
                end
                vector = xor(vector, pivots[k])
            end
        end
        ranks[d] = length(pivots)
    end
    return [length(dims[d])-ranks[d]-ranks[d + 1] for d in eachindex(dims)]
end

@testset "Marked octahedral wedge certificates" begin
    classify(pts, t) = planar_marked_wedge_type(pts; squared_cutoff=t)
    @test isempty(classify(Tuple{Int,Int}[], 0))
    @test only(classify([(0, 0), (0, 0)], 0)).decomposition.two_spheres == 0
    @test only(classify(marked_hexagon, 400)).decomposition.two_spheres == 0
    @test only(classify(vcat(marked_hexagon, [(0, 0)]), 324)).decomposition.two_spheres == 0
    @test all(isnothing(c.obstruction) for c in classify(marked_hexagon, 0))
    for (points, t) in [([(0, 0, 0)], 1), ([(Inf, 0)], 1), ([(0, 0)], -1)]
        @test_throws ArgumentError classify(points, t)
    end

    for (pts, expected) in (
        (marked_hexagon, ((1, 4), (2, 5), (3, 6))),
        (marked_hexagon[[4, 1, 5, 2, 6, 3]], ((1, 2), (3, 4), (5, 6))),
    )
        sphere = only(only(classify(pts, 324)).decomposition.marked_spheres)
        @test sphere.opposite_pairs == expected
        @test sphere.removable_triangle == Tuple(first.(expected))
    end
    ring = [(28, 0), (46, 0), (46, 18), (28, 18)]
    joined = vcat(marked_hexagon, ring, [(x+74, y) for (x, y) in marked_hexagon])
    for pts in (joined, vcat(joined, [(0, 0)]))
        component = only(classify(pts, 324))
        dec = component.decomposition
        @test isnothing(component.obstruction)
        @test dec.circles == 1 && dec.two_spheres == length(dec.marked_spheres)
        @test dec.two_spheres == (length(pts) == 16 ? 2 : 1)
        @test last(dec.marked_spheres).opposite_pairs == ((11, 14), (12, 15), (13, 16))
        adj = marked_adj(pts, 324)
        for sphere in dec.marked_spheres
            @test valid_pairs(adj, sphere.opposite_pairs)
            @test all(
                p -> count(in(sphere.removable_triangle), p) == 1, sphere.opposite_pairs
            )
            @test !any(
                v -> all(u -> adj[v, u], sphere.removable_triangle), component.vertices
            )
        end
    end

    # A three-sphere and a classified circle coexist with original global labels.
    mixed = vcat(
        [(x+100, y) for (x, y) in marked_octagon], [(0, 0), (18, 0), (18, 18), (0, 18)]
    )
    rejected, good = classify(mixed, 360)
    @test isnothing(rejected.decomposition)
    @test rejected.obstruction.kind === :induced_cross_polytope
    @test rejected.obstruction.opposite_pairs == ((1, 5), (2, 6), (3, 7), (4, 8))
    @test valid_pairs(marked_adj(mixed, 360), rejected.obstruction.opposite_pairs)
    @test good.vertices == 9:12 && good.decomposition.circles == 1
    @test good.decomposition.two_spheres == 0 && isnothing(good.obstruction)

    for (pts, t, expected_size) in
        ((marked_nonagon, 32000, 3), (vcat(marked_hexagon, [(11, 0)]), 351, 2))
        r = only(classify(pts, t))
        @test isnothing(r.decomposition) && r.obstruction.kind === :blocked_octahedra
        @test length(r.obstruction.octahedra) == expected_size
        @test valid_blocked_family(marked_adj(pts, t), r.vertices, r.obstruction.octahedra)
        @test !valid_blocked_family(
            marked_adj(pts, t), r.vertices, [first(r.obstruction.octahedra)]
        )
    end
end

@testset "Returned triangle cuts and independent simplicial homology" begin
    pts = vcat(marked_hexagon, [(2, 9), (22, 1), (25, 10)])
    for t in (0, 100, 200, 270, 320, 324, 350, 398, 400)
        adj = marked_adj(pts, t)
        for c in planar_marked_wedge_type(pts; squared_cutoff=t)
            if isnothing(c.decomposition)
                @test c.obstruction.kind === :blocked_octahedra &&
                    valid_blocked_family(adj, c.vertices, c.obstruction.octahedra)
                continue
            end
            d = c.decomposition
            cuts = [s.removable_triangle for s in d.marked_spheres]
            b = marked_betti(adj, c.vertices)
            y = marked_betti(adj, c.vertices, cuts)
            expected = [1, d.circles, d.two_spheres, zeros(Int, length(c.vertices))...]
            @test b == expected[eachindex(b)]
            expected[3] = 0
            @test y == expected[eachindex(y)]
        end
    end
end

@testset "An exposed face becomes private during the ordering" begin
    # Abstract flag graph for the combinatorial queue. Two octahedra share a
    # face. Seven degree-three neighbors extend every other face of the second.
    first_pairs = ((1, 4), (2, 5), (3, 6))
    second_pairs = ((1, 7), (2, 8), (3, 9))
    adj = falses(16, 16)
    for pairs in (first_pairs, second_pairs), j in 1:3, i in 1:(j - 1)
        for a in pairs[i], b in pairs[j]
            adj[a, b] = adj[b, a] = true
        end
    end
    v = 9
    for face in Iterators.product(second_pairs...)
        face == (1, 2, 3) && continue
        v += 1
        for u in face
            adj[v, u] = adj[u, v] = true
        end
    end
    result = TDARipserer._marked_component(adj, collect(1:16))
    @test isnothing(result.obstruction)
    spheres = result.decomposition.marked_spheres
    @test [s.opposite_pairs for s in spheres] == [first_pairs, second_pairs]
    @test first(spheres).removable_triangle != (1, 2, 3)
    @test last(spheres).removable_triangle == (1, 2, 3)
end
