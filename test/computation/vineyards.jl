using TDARipserer
using TDAPersistenceDiagrams
using Test
using Random

endpoints(diagrams) = [sort([(birth(x), death(x)) for x in d]) for d in diagrams]

function verify_factorization(state)
    n = length(state.simplices)
    positions = Dict(s => i for (i, s) in enumerate(state.simplices))
    d = [BitSet([positions[f] for f in TDARipserer._facets(s)]) for s in state.simplices]
    for j in 1:n
        result = BitSet()
        for i in state.basis[j]
            symdiff!(result, d[i])
        end
        @test result == state.reduced[j]
        @test all(i -> i <= j, state.basis[j])
        @test j in state.basis[j]
    end
    lows = [maximum(c) for c in state.reduced if !isempty(c)]
    @test allunique(lows)
end

@testset "Incremental persistence and continuous vines" begin
    simplices = TDARipserer._simplex_closure([(1, 2, 3, 4)])
    rng = MersenneTwister(31)
    initial_values = Dict(s => 2 * (length(s) - 1) + rand(rng) for s in simplices)
    state = Vineyard(collect(initial_values); dim_max=2)
    ids = Set(keys(state.vines))
    for frame in 1:12
        target = Dict(s => 2 * (length(s) - 1) + rand(rng) for s in simplices)
        update_vineyard!(state, target; time=frame)
        expected = ripserer(Custom(collect(target)); dim_max=2)
        @test endpoints(vineyard_diagrams(state)) == endpoints(expected)
        @test Set(keys(state.vines)) == ids
        verify_factorization(state)
    end
    @test state.transpositions > 0
    @test issorted([swap.time for swap in state.swaps])
    # At every crossing, a vine may change its defining simplices but cannot
    # jump in diagram coordinates. Consecutive knots at equal times coincide.
    for knots in values(state.vines), i in 2:length(knots)
        if knots[i].time == knots[i - 1].time
            @test knots[i].birth ≈ knots[i - 1].birth
            @test knots[i].death ≈ knots[i - 1].death
        end
    end
    additions = state.column_additions
    update_vineyard!(state, Dict(s => v + 1 for (s, v) in state.values))
    @test state.column_additions == additions
    @test_throws ArgumentError update_vineyard!(state, Dict((1, 2) => -1))
    @test_throws ArgumentError update_vineyard!(state, Dict((5,) => 0))
    @test_throws ArgumentError update_vineyard!(state, Dict(); time=0)
    @test_throws ArgumentError Vineyard([(1,) => 2, (1, 2) => 1])
    @test endpoints(vineyard_diagrams(Vineyard(Custom([(1, 2, 3) => 2, (1, 2) => 1])))) ==
        endpoints(ripserer(Custom([(1, 2, 3) => 2, (1, 2) => 1])))

    # Cell dimensions need not occupy separate value ranges. These lower-star
    # frames contain simultaneous ties and crossings between unrelated cells
    # of different dimensions, including a completely collapsed filtration.
    tied = Vineyard([s => 0.0 for s in simplices]; dim_max=2)
    for frame in 1:6
        vertex_values = 8 .* rand(rng, 4)
        target = Dict(s => maximum(vertex_values[collect(s)]) for s in simplices)
        update_vineyard!(tied, target; time=frame)
        @test endpoints(vineyard_diagrams(tied)) ==
            endpoints(ripserer(Custom(collect(target)); dim_max=2))
        verify_factorization(tied)
    end
    update_vineyard!(tied, zeros(length(tied.simplices)); time=7)
    @test endpoints(vineyard_diagrams(tied)) ==
        endpoints(ripserer(Custom([s => 0.0 for s in simplices]); dim_max=2))
    verify_factorization(tied)
    for knots in values(tied.vines), i in 2:length(knots)
        if knots[i].time == knots[i - 1].time
            @test knots[i].birth ≈ knots[i - 1].birth
            @test knots[i].death ≈ knots[i - 1].death
        end
    end
end

@testset "Leftmost transposition at simultaneous crossings" begin
    state = Vineyard([(i,) => 0.0 for i in 1:3]; dim_max=0)
    update_vineyard!(state, [3.0, 2.0, 1.0]; time=1)
    @test [(swap.time, swap.left, swap.right) for swap in state.swaps] ==
        [(0.0, (1,), (2,)), (0.0, (1,), (3,)), (0.0, (2,), (3,))]
    @test all(i -> state.vine_ids[((i,), nothing)] == i, 1:3)
    @test all(vine -> [knot.time for knot in vine] == [0.0, 1.0], values(state.vines))
    verify_factorization(state)
end

function verify_vineyard_cycles(state)
    positions = Dict(s => i for (i, s) in enumerate(state.simplices))
    for diagram in vineyard_diagrams(state; include_zero=true, reps=true), bar in diagram
        cycle = representative(bar)
        birth_index = positions[bar.birth_simplex]
        @test !isempty(cycle)
        @test all(s -> length(s) == length(bar.birth_simplex) && positions[s] <= birth_index, cycle)
        @test bar.birth_simplex in cycle
        boundary = BitSet()
        for simplex in cycle
            symdiff!(boundary, BitSet(positions[f] for f in TDARipserer._facets(simplex)))
        end
        @test isempty(boundary)

        # Reduce the cycle against boundaries in prefixes ending immediately
        # before and at its death simplex.
        death_index = isnothing(bar.death_simplex) ? length(state.simplices) + 1 :
            positions[bar.death_simplex]
        remainder = BitSet(positions[s] for s in cycle)
        pivots = Dict(maximum(c) => c for c in state.reduced[1:(death_index - 1)] if !isempty(c))
        while !isempty(remainder) && haskey(pivots, maximum(remainder))
            symdiff!(remainder, pivots[maximum(remainder)])
        end
        @test !isempty(remainder)
        if !isnothing(bar.death_simplex)
            @test remainder == state.reduced[death_index]
        end
    end
end

@testset "SiRUP repairs the factorization and interval representatives" begin
    initial = [(1, 2, 3) => 4, (1, 2) => 1, (1, 3) => 2, (2, 3) => 3,
        (4,) => 0, (9,) => 0]
    state = Vineyard(initial)
    original = only(vineyard_diagrams(state; reps=true)[2])
    @test (birth(original), death(original)) == (3, 4)
    verify_vineyard_cycles(state)

    keep = state.vine_ids[((9,), nothing)]
    ended = original.vine_id
    @test remove_simplex!(state, (3, 2, 1); time=2) === state
    infinite = only(vineyard_diagrams(state; reps=true)[2])
    @test (birth(infinite), death(infinite)) == (3, Inf)
    @test infinite.vine_id != ended
    @test state.vine_ids[((9,), nothing)] == keep
    @test last(state.vines[ended]).time == first(state.vines[infinite.vine_id]).time == 2
    @test state.transpositions == 0
    verify_factorization(state)
    verify_vineyard_cycles(state)

    snapshot = deepcopy(state)
    @test_throws ArgumentError remove_simplices!(state, [(4,), (10,)])
    @test_throws ArgumentError remove_observations!(state, [1]; time=2)
    @test remove_simplices!(state, []) === state
    @test state.simplices == snapshot.simplices
    @test state.basis == snapshot.basis
    @test state.reduced == snapshot.reduced
    @test state.values == snapshot.values
    @test state.time == snapshot.time

    remove_observations!(state, [2, 2])
    @test state.simplices == [s for s in snapshot.simplices if 2 ∉ s]
    @test isempty(vineyard_diagrams(state)[2])
    @test representative(original) == [(1, 2), (1, 3), (2, 3)]
    verify_factorization(state)
    verify_vineyard_cycles(state)
    remove_observations!(state, [1, 3, 4, 9])
    @test all(isempty, vineyard_diagrams(state))
    verify_factorization(state)
    update_vineyard!(state, Float64[])
    @test state.time == 5
end

@testset "Batched SiRUP agrees with fresh reductions through ties and value updates" begin
    rng = MersenneTwister(67)
    closure = TDARipserer._simplex_closure([(1, 2, 3, 4), (2, 3, 4, 5), (1, 5, 6, 7),
        (1, 4, 6), (3, 6, 7)])
    total_additions = 0
    for _ in 1:12
        values = Dict(s => 2 * (length(s) - 1) + rand(rng, 0:2) for s in closure)
        state = Vineyard(values; dim_max=2)
        for _ in 1:3
            length(state.simplices) < 4 && break
            target = Dict(s => 2 * (length(s) - 1) + rand(rng, 0:2) for s in state.simplices)
            update_vineyard!(state, target)
            selected = shuffle(rng, state.simplices)[1:2]
            remaining = [s for s in state.simplices if
                !any(τ -> all(v -> v in s, τ), selected)]
            additions = state.column_additions
            remove_simplices!(state, selected)
            total_additions += state.column_additions - additions
            @test state.simplices == remaining
            @test state.values == Dict(s => target[s] for s in remaining)
            fresh = Vineyard(state.values; dim_max=2)
            @test Set(keys(state.vine_ids)) == Set(keys(fresh.vine_ids))
            @test endpoints(vineyard_diagrams(state; include_zero=true)) ==
                endpoints(vineyard_diagrams(fresh; include_zero=true))
            verify_factorization(state)
            verify_vineyard_cycles(state)
        end
    end
    @test total_additions > 0
end
