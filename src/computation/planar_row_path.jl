# Compute comparisons on the exact supplied coordinates, including binary floats.
function _row_path_number(x)
    x isa Union{Integer,Rational,AbstractFloat} && isfinite(x) || throw(
        ArgumentError("row coordinates, heights and squared_cutoff must be finite numbers"),
    )
    return Rational{BigInt}(x)
end

function _row_path_indices(indices, rows, label)
    length(indices) == length(rows) ||
        throw(ArgumentError("expected one $label index per row"))
    result = Int[]
    for (i, index) in enumerate(indices)
        index isa Integer && !(index isa Bool) && 1 <= index <= length(rows[i]) ||
            throw(ArgumentError("invalid $label index for row $i"))
        push!(result, Int(index))
    end
    return result
end

# In each increasing sweep, a failed move identifies two incompatible mixed quadrants.
function _row_path_sweep!(moves, rows, heights, low, high, cutoff, descending)
    gaps = Tuple{Rational{BigInt},Int,Int}[]
    for row in eachindex(rows), left in low[row]:(high[row] - 1)
        x, next_x = rows[row][left], rows[row][left + 1]
        if (next_x - x)^2 > cutoff
            return (kind=:row_gap, row=row, left=left)
        end
        push!(gaps, (x + next_x, row, left))
    end
    sort!(gaps; alg=Base.Sort.MergeSort)
    current = copy(low)
    for (_, row, left) in gaps
        x = rows[row][left + 1]
        for other in eachindex(rows)
            other == row && continue
            y = rows[other][current[other]]
            # Moving to the right preserves every constraint from a site to the right.
            if x > y && (x - y)^2 + (heights[row] - heights[other])^2 > cutoff
                # The feasible high tuple forces this other row to have a next gap.
                # Its midpoint is at least the midpoint just crossed. Both mixed
                # choices of banks are therefore too far apart for this pair of rows.
                return (kind=:row_pair, rows=(row, other), left=(left, current[other]))
            end
        end
        current[row] = left + 1
    end
    if descending
        append!(moves, ((row, -1) for (_, row, _) in Iterators.reverse(gaps)))
    else
        append!(moves, ((row, 1) for (_, row, _) in gaps))
    end
    return nothing
end

"""
    planar_row_path(xs_by_row, heights, start_indices, goal_indices; squared_cutoff)

Find a shortest path of one-index moves between two cliques with one selected site
on each horizontal row. Row `i` has height `heights[i]` and strictly increasing
horizontal coordinates `xs_by_row[i]`. Supply one 1-based site index per row for
each endpoint. Heights must be distinct. Coordinates, heights and the nonnegative
squared cutoff may be integers, rationals or finite floating-point values.

A move changes one index by one. All sites before and after the move together must
have squared diameter at most `squared_cutoff`. Infeasible endpoints and malformed
rows raise an `ArgumentError`. Comparisons use the exact supplied numeric values.

On success, `result.moves` is a vector of `(row, direction)` pairs with directions
`-1` or `1`, and `result.obstruction === nothing`. Its length is the sum of the
absolute differences of the endpoint indices. An idle path has no moves.

On failure, `result.moves === nothing` and `result.obstruction` identifies a cut
separating the endpoints. A `:row_gap` gives `row` and the `left` index of an adjacent
gap exceeding the cutoff distance. A `:row_pair` gives two `rows` and their two `left`
gap indices. Each mixed choice of banks across those gaps violates the row-pair
distance bound, and the endpoints lie on opposite common banks.

With `N` input sites, `q` rows, and index distance `M`, validation and path search
use O(N + q² + qM + M log(2+M)) exact arithmetic operations and O(N + q + M) storage.
"""
function planar_row_path(xs_by_row, heights, start_indices, goal_indices; squared_cutoff)
    cutoff = _row_path_number(squared_cutoff)
    cutoff >= 0 || throw(ArgumentError("squared_cutoff must be nonnegative"))
    all(
        x -> x isa Union{AbstractVector,Tuple},
        (xs_by_row, heights, start_indices, goal_indices),
    ) || throw(ArgumentError("expected collections of rows, heights and endpoint indices"))
    isempty(xs_by_row) && throw(ArgumentError("expected at least one horizontal row"))
    length(heights) == length(xs_by_row) ||
        throw(ArgumentError("expected one height per row"))
    rows = Vector{Rational{BigInt}}[]
    for (i, row) in enumerate(xs_by_row)
        row isa Union{AbstractVector,Tuple} && !isempty(row) ||
            throw(ArgumentError("row $i must contain at least one site"))
        xs = Rational{BigInt}[_row_path_number(x) for x in row]
        all(j -> xs[j - 1] < xs[j], 2:length(xs)) ||
            throw(ArgumentError("horizontal coordinates must strictly increase in row $i"))
        push!(rows, xs)
    end
    ys = Rational{BigInt}[_row_path_number(y) for y in heights]
    start = _row_path_indices(start_indices, rows, "start")
    goal = _row_path_indices(goal_indices, rows, "goal")
    for i in eachindex(rows), j in 1:(i - 1)
        ys[i] != ys[j] || throw(ArgumentError("rows $i and $j must have distinct heights"))
        dy_squared = (ys[i] - ys[j])^2
        for (indices, label) in ((start, "start"), (goal, "goal"))
            dx = rows[i][indices[i]] - rows[j][indices[j]]
            dx^2 + dy_squared <= cutoff ||
                throw(ArgumentError("$label is infeasible on rows $i and $j"))
        end
    end
    # The coordinatewise minimum is feasible because a horizontal separation
    # between its selected sites is bounded by one of the two endpoint separations.
    low = min.(start, goal)
    moves = Tuple{Int,Int}[]
    for (high, descending) in ((start, true), (goal, false))
        obstruction = _row_path_sweep!(moves, rows, ys, low, high, cutoff, descending)
        isnothing(obstruction) || return (moves=nothing, obstruction=obstruction)
    end
    return (moves=moves, obstruction=nothing)
end
