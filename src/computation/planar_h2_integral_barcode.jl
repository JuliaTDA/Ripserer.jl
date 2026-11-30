# A new column with unit leading coefficient can replace its leading row in
# an integral, filtered change of basis. A different coefficient only signals
# that this particular fine-order reduction cannot supply the certificate.
function _h2_unit_pairs(row_grades, columns, column_grades)
    basis = Dict{Int,Dict{Int,BigInt}}()
    pairs = Tuple{Int,Int}[]
    for (original, death) in zip(columns, column_grades)
        column = copy(original)
        while !isempty(column)
            row = maximum(keys(column))
            pivot = column[row]
            if !haskey(basis, row)
                abs(pivot) == 1 || return nothing
                if pivot < 0
                    for i in keys(column)
                        column[i] = -column[i]
                    end
                end
                basis[row] = column
                birth = row_grades[row]
                birth < death && push!(pairs, (birth, death))
                break
            end
            _h2_add_signed!(column, basis[row], -pivot)
        end
    end
    return sort!(pairs)
end

# Restrict the target's signed relations to the coordinates younger than the
# source. Nonunit factors detect torsion in the cokernel of the homology map.
# The matrix changes only when a relation enters or a row leaves.
function _h2_map_obstruction(row_grades, columns, column_grades)
    sources = [0; unique(row_grades)]
    for target in unique(column_grades)
        last_column = searchsortedlast(column_grades, target)
        for source in sources
            source >= target && break
            first_row = searchsortedlast(row_grades, source) + 1
            first_row > length(row_grades) && continue
            restricted = (
                Dict{Int,BigInt}(i => x for (i, x) in columns[j] if i >= first_row)
                for j in 1:last_column
            )
            _, orders = _integral_columns(length(row_grades), restricted; smith=true)
            isempty(orders) || return (; source, target, torsion_orders=orders)
        end
    end
    return nothing
end

function _h2_certified_pairs(row_grades, columns, column_grades)
    pairs = _h2_unit_pairs(row_grades, columns, column_grades)
    isnothing(pairs) || return (intervals=pairs, obstruction=nothing)
    obstruction = _h2_map_obstruction(row_grades, columns, column_grades)
    isnothing(obstruction) || return (; intervals=nothing, obstruction)
    # The coarse module splits integrally. Its intervals can now be read over F₂.
    basis = zeros(BigInt, length(row_grades))
    pairs = Tuple{Int,Int}[]
    for (column, grade) in zip(columns, column_grades)
        bits = big(0)
        for (row, coefficient) in column
            isodd(coefficient) && (bits |= big(1) << (row - 1))
        end
        _h2_reduce_relation!(basis, row_grades, pairs, bits, grade)
    end
    return (intervals=sort!(pairs), obstruction=nothing)
end

"""
    planar_h2_integral_barcode(points; squared=false)

Decide whether the integral second homology of a finite closed planar Euclidean
Rips filtration decomposes as a direct sum of intervals with coefficient group
`ℤ`. On success, return `(intervals=..., obstruction=nothing)`. The intervals
use the same format as [`planar_rips_h2`](@ref): a degree-two persistence diagram
in Euclidean distances, or sorted exact squared endpoint pairs when `squared=true`.

If a persistence map has a cokernel with torsion, return `intervals=nothing` and
an `obstruction` with fields `squared_source`, `squared_target`, and
`torsion_orders`. These grades always use exact rational squared distances.
A source grade of zero also detects torsion in an individual homology group.

Coordinates may be finite integers, rationals, or floating-point numbers.
Coincident sites are coalesced. Signed reduction first checks whether all leading
pivots are units over the integers. If this check is inconclusive, Smith reduction
tests the maps between the original grades with all equal-distance edges present.
The fallback can require many integral matrix reductions.

# Examples

```julia
julia> pts = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)];

julia> planar_h2_integral_barcode(pts; squared=true)
(intervals = Tuple{Rational{BigInt}, Rational{BigInt}}[(324, 400)], obstruction = nothing)
```
"""
function planar_h2_integral_barcode(input::AbstractVector; squared::Bool=false)
    points, scale = _planar_lattice(input)
    intervals = Tuple{Rational{BigInt},Rational{BigInt}}[]
    if length(points) >= 6 &&
        any(p -> !iszero(_planar_turn(first(points), last(points), p)), points)
        ranks, values, ties = _planar_grades(points)
        cone_grade = minimum(maximum(column) for column in eachcol(ranks))
        data = _h2_integral_chains(points, ranks, ties, cone_grade; project_edges=false)
        result = _h2_certified_pairs(data.row_grades, data.relations, data.relation_grades)
        scale2 = scale^2
        grade(t) = iszero(t) ? big(0) // 1 : big(values[t]) // scale2
        if !isnothing(result.obstruction)
            q = result.obstruction
            obstruction = (
                squared_source=grade(q.source), squared_target=grade(q.target),
                torsion_orders=q.torsion_orders,
            )
            return (; intervals=nothing, obstruction)
        end
        for (birth, death) in result.intervals
            push!(intervals, (grade(birth), grade(death)))
        end
    end
    result = squared ? intervals : _planar_distance_diagram(intervals, 2)
    return (intervals=result, obstruction=nothing)
end
