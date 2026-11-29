using Random, TDARipserer, Test

# Independent graph construction: enumerate the Cartesian product only in the oracle.
function row_graph(rows, heights, cutoff)
    feasible(state) = all(
        (rows[i][state[i]] - rows[j][state[j]])^2 + (heights[i] - heights[j])^2 <= cutoff for i in eachindex(rows) for j in 1:(i - 1)
    )
    states = Set(s for s in Iterators.product(eachindex.(rows)...) if feasible(s))
    return Dict(
        s => [
            next for i in eachindex(rows) for delta in (-1, 1) for
            next in (Base.setindex(s, s[i] + delta, i),) if
            next in states && (rows[i][s[i]] - rows[i][next[i]])^2 <= cutoff
        ] for s in states
    )
end

function row_distances(graph, start)
    queue = [start]
    distances = Dict(start => 0)
    for state in queue
        for next in graph[state]
            if !haskey(distances, next)
                push!(queue, next)
                distances[next] = distances[state] + 1
            end
        end
    end
    return distances
end

# A pair certificate separates all four half-rows independent of the path search.
function row_cut_separates(cut, rows, heights, start, goal, cutoff)
    if cut.kind == :row_gap
        i, k = cut.row, cut.left
        return min(start[i], goal[i]) <= k < max(start[i], goal[i]) &&
               (rows[i][k + 1] - rows[i][k])^2 > cutoff
    end
    cut.kind == :row_pair || return false
    i, j = cut.rows
    a, b = cut.left
    i != j && 1 <= a < length(rows[i]) && 1 <= b < length(rows[j]) || return false
    start_low = start[i] <= a && start[j] <= b
    goal_low = goal[i] <= a && goal[j] <= b
    start_high = start[i] > a && start[j] > b
    goal_high = goal[i] > a && goal[j] > b
    (start_low && goal_high || start_high && goal_low) || return false
    for x in eachindex(rows[i]), y in eachindex(rows[j])
        (x <= a) == (y <= b) && continue
        (rows[i][x] - rows[j][y])^2 + (heights[i] - heights[j])^2 > cutoff || return false
    end
    return true
end

function row_result_matches(graph, distances, rows, heights, start, goal, cutoff)
    result = planar_row_path(rows, heights, start, goal; squared_cutoff=cutoff)
    if !haskey(distances, goal)
        return isnothing(result.moves) &&
               !isnothing(result.obstruction) &&
               row_cut_separates(result.obstruction, rows, heights, start, goal, cutoff)
    end
    isnothing(result.obstruction) && !isnothing(result.moves) || return false
    length(result.moves) == distances[goal] || return false
    state = start
    for (i, delta) in result.moves
        1 <= i <= length(rows) && abs(delta) == 1 || return false
        next = Base.setindex(state, state[i] + delta, i)
        next in graph[state] || return false
        state = next
    end
    return state == goal
end

@testset "Row paths and exact cuts" begin
    rows = [[0, 2], [0, 2]]
    start, goal = [1, 1], [2, 2]
    result(t) = planar_row_path(rows, [0, 1], start, goal; squared_cutoff=t)
    @test result(5) == (moves=[(1, 1), (2, 1)], obstruction=nothing)
    @test result(prevfloat(5.0)).obstruction == (kind=:row_pair, rows=(1, 2), left=(1, 1))
    @test result(4).moves === nothing
    @test planar_row_path(rows, [0, 1], goal, start; squared_cutoff=5).moves ==
        [(2, -1), (1, -1)]
    @test planar_row_path(rows, [0, 1], [2, 1], [1, 2]; squared_cutoff=5).moves ==
        [(1, -1), (2, 1)]
    @test planar_row_path(rows, [1, 0], goal, goal; squared_cutoff=1).moves == []
    @test planar_row_path(((0, 1//3, 2//3),), (3,), (3,), (1,); squared_cutoff=1//9).moves ==
        [(1, -1), (1, -1)]
    @test planar_row_path([[0.1, 0.2]], [0], [1], [2]; squared_cutoff=1//100).obstruction ==
        (kind=:row_gap, row=1, left=1)
    @test planar_row_path(
        [[typemin(Int), typemax(Int)]], [0], [1], [2]; squared_cutoff=typemax(Int)
    ).obstruction.kind == :row_gap
    @test planar_row_path([[0]], [0], [1], [1]; squared_cutoff=0).moves == []
    # Exhaustive enumeration here would require 2^42 tuple vertices.
    @test length(
        planar_row_path(
            fill([0, 1], 42), 1:42, ones(Int, 42), fill(2, 42); squared_cutoff=1700
        ).moves,
    ) == 42
end

@testset "Invalid row input" begin
    for (rows, heights, start, goal, cutoff) in (
        ([], [], [], [], 1),
        ([Int[]], [0], [1], [1], 1),
        ([[1, 0]], [0], [1], [2], 1),
        ([[1, 1]], [0], [1], [2], 1),
        ([[1]], [], [1], [1], 1),
        ([[1]], [0], [], [1], 1),
        ([[1]], [0], [0], [1], 1),
        ([[1]], [0], [1], [big(2)^100], 1),
        ([[1]], [0], [1.0], [1], 1),
        ([[1]], [0], [1], [1], -1),
        ([[1]], [0], [1], [1], Inf),
        ([[Inf]], [0], [1], [1], 1),
        ([[0]], [NaN], [1], [1], 1),
        ([[0], [1]], [0, 0], [1, 1], [1, 1], 1),
        ([[0, 3], [0]], [0, 1], [2, 1], [1, 1], 1),
        ([[0, 3], [0]], [0, 1], [1, 1], [2, 1], 1),
        ([3], [0], [1], [1], 1),
    )
        @test_throws ArgumentError planar_row_path(
            rows, heights, start, goal; squared_cutoff=cutoff
        )
    end
end

@testset "Tuple graph breadth-first comparison" begin
    rng = MersenneTwister(27060)
    fixtures = [
        ([[0, 2], [0, 2]], [0, 1], 4),
        ([[0, 2], [0, 2]], [0, 1], 5),
        ([[0, 1, 5], [0, 2, 5], [0, 2, 5]], [0, 2, 1], 8),
        ([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]], [3, 1, 2, 0], 10),
    ]
    for _ in 1:36
        q = rand(rng, 1:4)
        rows = [sort!(randperm(rng, 7)[1:rand(rng, 1:3)]) for _ in 1:q]
        heights = randperm(rng, q)
        push!(fixtures, (rows, heights, rand(rng, 1:30)))
    end
    for (rows, heights, cutoff) in fixtures
        graph = row_graph(rows, heights, cutoff)
        for start in keys(graph)
            distances = row_distances(graph, start)
            @test all(
                goal -> row_result_matches(
                    graph, distances, rows, heights, start, goal, cutoff
                ),
                keys(graph),
            )
        end
    end
end
