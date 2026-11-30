using TDARipserer
using TDAPersistenceDiagrams
using Test
using Random
include("zigzag_oracle.jl")

@testset "Online zigzag persistence" begin
    events = [:add => (1,), :add => (2,), :add => (1, 2), :remove => (1, 2)]
    d = only(zigzag_persistence(events; dim_max=0))
    @test sort([(birth(x), death(x)) for x in d]) == [(1, Inf), (2, 3), (4, Inf)]
    state = ZigzagPersistence(; initial=[(1, 2, 3)], dim_max=2)
    push!(state, :remove => (1, 2, 3))
    @test birth(only(zigzag_diagrams(state)[2])) == 1
    push!(state, :remove => (1, 2))
    @test (birth(only(zigzag_diagrams(state)[2])), death(only(zigzag_diagrams(state)[2]))) == (1, 2)
    @test_throws ArgumentError push!(state, :remove => (1,))
    @test_throws ArgumentError push!(state, :add => (1,))
    @test_throws ArgumentError push!(state, :add => (1, 2, 3))
    @test state.steps == 2
    @test_throws ArgumentError ZigzagEvent(:wrong, (1,))
    @test_throws ArgumentError ZigzagEvent(:add, (1, 1))
    stream = ZigzagPersistence(initial=[(1, 2), (2, 3), (1, 3)])
    for i in 1:2000
        push!(stream, ZigzagEvent(isodd(i) ? :add : :remove, (1, 2, 3)))
    end
    @test stream.next_id - 1 == stream.max_active_simplices == 7
    @test length(zigzag_diagrams(stream)[2]) == 1001

    # S^2 -> filled tetrahedron -> S^2: dimensions above H1 are supported.
    sphere = [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4)]
    state = ZigzagPersistence(; initial=sphere, dim_max=2)
    @test birth(only(zigzag_diagrams(state)[3])) == 0
    push!(state, :add => (1, 2, 3, 4))
    push!(state, :remove => (1, 2, 3, 4))
    @test sort([(birth(x), death(x)) for x in zigzag_diagrams(state)[3]]) == [(0, 1), (2, Inf)]

    # Compare all subinterval ranks to a dense limit-to-colimit construction
    # on independently computed homology spaces, not just Betti numbers.
    for seed in 1:4
        rng = MersenneTwister(seed)
        universe = TDARipserer._simplex_closure([(1, 2, 3, 4)])
        active = Set{Tuple}(seed <= 2 ? universe[1:(end - 1)] : Tuple[])
        events = ZigzagEvent[]
        snapshots = [copy(active)]
        for _ in 1:22
            additions = [s for s in universe if !(s in active) &&
                all(f -> f in active, TDARipserer._facets(s))]
            removals = [s for s in active if !any(t -> length(t) > length(s) &&
                all(v -> v in t, s), active)]
            choices = vcat([ZigzagEvent(:add, s) for s in additions],
                           [ZigzagEvent(:remove, s) for s in sort(removals)])
            event = rand(rng, choices)
            push!(events, event)
            event.operation == :add ? push!(active, event.simplex) : delete!(active, event.simplex)
            push!(snapshots, copy(active))
        end
        opts = (; dim_max=2, initial=collect(first(snapshots)))
        diagrams = zigzag_persistence(events; opts..., reps=true)
        @test diagrams == zigzag_persistence(events; opts...)
        directions = [e.operation == :add for e in events]
        for dimension in 0:2
            spaces = [oracle_homology(c, dimension) for c in snapshots]
            maps = [directions[i] ? oracle_inclusion(spaces[i], spaces[i + 1]) :
                oracle_inclusion(spaces[i + 1], spaces[i]) for i in eachindex(events)]
            for a in eachindex(snapshots), b in a:length(snapshots)
                expected = oracle_generalized_rank(spaces, maps, directions, a, b)
                actual = count(x -> birth(x) <= a - 1 && death(x) > b - 1, diagrams[dimension + 1])
                @test actual == expected
            end

            bases = [zeros(Bool, size(H.reps, 2), 0) for H in spaces]
            for bar in diagrams[dimension + 1]
                path = representative(bar)
                @test path isa ZigzagRepresentative
                @test firstindex(path) == birth(bar)
                @test lastindex(path) == (isfinite(bar) ? death(bar) - 1 : length(events))
                coords = Dict{Int,Vector{Bool}}()
                for t in firstindex(path):lastindex(path)
                    H = spaces[t + 1]
                    chain = path[t]
                    @test all(s -> s in H.cells, chain)
                    lower = [s for s in snapshots[t + 1] if length(s) == dimension]
                    boundary = oracle_boundary(lower, H.cells)
                    vector = [s in chain for s in H.cells]
                    @test all(iseven, Int.(boundary) * vector)
                    coords[t] = oracle_coordinates(H.span, vector)[(H.nb + 1):end]
                    bases[t + 1] = hcat(bases[t + 1], coords[t])
                end
                for (i, forward) in enumerate(directions)
                    source, target = forward ? (i - 1, i) : (i, i - 1)
                    haskey(coords, source) || continue
                    expected = get(coords, target, falses(size(maps[i], 1)))
                    @test isodd.(Int.(maps[i]) * coords[source]) == expected
                end
            end
            for (B, H) in zip(bases, spaces)
                @test oracle_rank(B) == size(B, 2) == size(H.reps, 2)
            end
        end
    end
end


@testset "Batch zigzag across repeated cell lifetimes" begin
    initial = [(1, 2, 3, 4)]
    events = [
        :remove => (1, 2, 3, 4), :remove => (1, 2, 3), :remove => (1, 2, 4),
        :remove => (1, 2), :add => (1, 2), :add => (1, 2, 3), :add => (1, 2, 4),
        :add => (1, 2, 3, 4), :remove => (1, 2, 3, 4), :remove => (1, 2, 3),
        :add => (5,), :add => (4, 5), :remove => (4, 5), :remove => (5,),
        :add => (5,), :add => (4, 5),
    ]
    signature(diagrams) = [
        (d.dim, d.kind, d.steps, [(birth(b), death(b), hasproperty(b, :right_censored)) for b in d])
        for d in diagrams
    ]
    for dim_max in 0:3
        online = zigzag_persistence((event for event in events); initial, dim_max)
        batch = zigzag_persistence(events; initial, dim_max)
        @test signature(batch) == signature(online)
    end
    @test signature(zigzag_persistence(ZigzagEvent[]; initial, dim_max=2)) ==
        signature(zigzag_persistence((); initial, dim_max=2))
    @test_throws ArgumentError zigzag_persistence([:add => (1, 2)])
    @test_throws ArgumentError zigzag_persistence([:remove => (1,)]; initial)
    @test_throws ArgumentError zigzag_persistence([:remove => (5,)]; initial)
    @test_throws ArgumentError zigzag_persistence([:add => (1,)]; initial)
end

@testset "Batch zigzag on a graph with spanning forest exchanges" begin
    initial = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
    events = [
        :remove => (2, 3), :add => (1, 4), :remove => (1, 2), :add => (2, 3),
        :remove => (3, 4), :remove => (2, 4), :remove => (1, 4), :remove => (4,),
        :add => (4,), :add => (3, 4), :add => (2, 4), :add => (1, 2),
    ]
    signature(diagrams) = [
        [(birth(b), death(b), hasproperty(b, :right_censored)) for b in d] for d in diagrams
    ]
    for steps in 0:length(events), dim_max in 0:2
        prefix = @view events[1:steps]
        batch = zigzag_persistence(prefix; initial, dim_max)
        online = zigzag_persistence((event for event in prefix); initial, dim_max)
        @test signature(batch) == signature(online)
    end
end

@testset "Cycle histories survive boundary deletion and reuse" begin
    state = ZigzagPersistence(; initial=[(1, 2), (2, 3), (3, 4)], reps=true)
    events = [:remove => (2, 3), :add => (1, 4), :add => (2, 3), :remove => (1, 2),
              :remove => (3, 4), :add => (1, 2), :add => (3, 4), :remove => (1, 4)]
    for event in events
        push!(state, event)
    end
    h0, h1 = zigzag_diagrams(state)
    @test [(birth(bar), death(bar)) for bar in h0] == [(0, Inf), (1, 2), (5, 6)]
    @test [(birth(bar), death(bar)) for bar in h1] == [(3, 4), (7, 8)]
    @test representative(h0[2])[1] == [(2,), (3,)]
    @test representative(h0[3])[5] == [(1,), (2,)]
    loop = [(1, 2), (1, 4), (2, 3), (3, 4)]
    @test representative(h1[1])[3] == representative(h1[2])[7] == loop
end
