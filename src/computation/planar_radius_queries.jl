module _PlanarRadius
using .._PlanarOrder: first_failure, squared_distance

# Compare a+√u with b+√v for nonnegative rational u,v, exactly without radicals.
function compare_fronts(a, u, b, v)
    a < b && return -compare_fronts(b, v, a, u)
    a == b && return cmp(u, v)
    delta = a - b
    gap = v - u - delta^2
    gap < 0 && return 1
    return cmp(4delta^2 * u, gap^2)
end

# All targets lie on or to the right of all centers after x reflection by x_sign.
function cross_batch!(hit, queries, centers, sites, radius_squared, x_sign)
    (isempty(queries) || isempty(centers)) && return nothing
    centers = sort(centers; alg=Base.Sort.MergeSort, by=i -> (sites[i][2], i))
    queries = sort(queries; alg=Base.Sort.MergeSort, by=i -> (sites[i][2], i))
    valid = Tuple{Int,Int,Int}[]
    for target in queries
        hit[target] && continue
        y = sites[target][2]
        left = first_failure(
            length(centers), k -> begin
                offset = y - sites[centers[k]][2]
                offset > 0 && offset^2 > radius_squared
            end
        )
        right =
            first_failure(
                length(centers), k -> begin
                    offset = sites[centers[k]][2] - y
                    offset <= 0 || offset^2 <= radius_squared
                end
            ) - 1
        left <= right && push!(valid, (target, left, right))
    end
    # The rightmost maximizing center moves monotonically with the target ordinate.
    # Scanning a midpoint row leaves two column intervals that share only its winner.
    function rows(first_row, last_row, first_column, last_column)
        first_row > last_row && return nothing
        row_index = first_row + (last_row - first_row) ÷ 2
        target, left, right = valid[row_index]
        winner = max(first_column, left)
        stop = min(last_column, right)
        @assert winner <= stop
        center = centers[winner]
        winner_radicand = radius_squared - (sites[center][2] - sites[target][2])^2
        for j in (winner + 1):stop
            candidate = centers[j]
            candidate_radicand = radius_squared - (sites[candidate][2] - sites[target][2])^2
            if compare_fronts(
                x_sign * sites[candidate][1],
                candidate_radicand,
                x_sign * sites[center][1],
                winner_radicand,
            ) >= 0
                center, winner, winner_radicand = candidate, j, candidate_radicand
            end
        end
        hit[target] |= squared_distance(sites[target], sites[center]) <= radius_squared
        rows(first_row, row_index - 1, first_column, winner)
        rows(row_index + 1, last_row, winner, last_column)
        return nothing
    end
    return rows(1, length(valid), 1, length(centers))
end

# Mark targets with a center inside the closed radius. Compact the sublists so that
# callers with small residual batches are charged only for their own populations.
function radius_batch(points, targets, centers, radius_squared)
    radius_squared >= 0 || throw(ArgumentError("expected squared radius"))
    sites = [points[i] for i in Iterators.flatten((targets, centers))]
    relevant = sortperm(sites; alg=Base.Sort.MergeSort, by=identity)
    target_count = length(targets)
    hit = falses(length(sites))
    function split(first_index, last_index)
        first_index >= last_index && return nothing
        middle = first_index + (last_index - first_index) ÷ 2
        low = view(relevant, first_index:middle)
        high = view(relevant, (middle + 1):last_index)
        cross_batch!(
            hit,
            filter(i -> i <= target_count, high),
            filter(i -> i > target_count, low),
            sites,
            radius_squared,
            1,
        )
        cross_batch!(
            hit,
            filter(i -> i <= target_count, low),
            filter(i -> i > target_count, high),
            sites,
            radius_squared,
            -1,
        )
        split(first_index, middle)
        return split(middle + 1, last_index)
    end
    split(1, length(relevant))
    return [targets[i] for i in 1:target_count if hit[i]]
end

end
