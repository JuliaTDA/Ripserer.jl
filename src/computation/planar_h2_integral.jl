# Coordinates are stored with triangles in increasing label order. All signed
# tree identities below use the vertex order given by their arguments.
@inline _h2_triangle_sign(a, b, c) = isodd((a > b) + (a > c) + (b > c)) ? -1 : 1

function _h2_add_triangle!(target, columns, a, b, c, factor)
    source = get(columns, TupleTools.sort((a, b, c)), nothing)
    isnothing(source) && return target
    sign = factor * _h2_triangle_sign(a, b, c)
    for (row, coeff) in source
        value = get(target, row, 0) + sign * coeff
        if iszero(value)
            delete!(target, row)
        else
            target[row] = value
        end
    end
    return target
end

function _h2_signed_star!(columns, side, a, b, root, root_value)
    for x in side
        value = copy(root_value)
        if x != root
            _h2_add_triangle!(value, columns, a, root, x, 1)
            _h2_add_triangle!(value, columns, b, root, x, -1)
        end
        isempty(value) && continue
        if _h2_triangle_sign(a, b, x) < 0
            for row in keys(value)
                value[row] = -value[row]
            end
        end
        columns[TupleTools.sort((a, b, x))] = value
    end
end

function _h2_integral_at_grade(points, ranks, ties, last_grade)
    columns = Dict{NTuple{3,Int},Dict{Int,BigInt}}()
    relations = Dict{Int,BigInt}[]
    row_count = 0
    cycles = 0
    _h2_visit_links!(points, ranks, ties, last_grade) do a, b, grade, event, fine, upper, lower, reps
        root = isempty(reps) ? first(upper) : first(reps)[1]
        root_value = Dict{Int,BigInt}()
        _h2_signed_star!(columns, upper, a, b, root, root_value)
        isempty(lower) && return
        if isempty(reps)
            # The second component leaves a row. A six-site witness detects
            # whether its boundary on the remaining edges is already spanned.
            row_count += 1
            if !isnothing(_h2_birth_support(fine, a, b, event, upper, lower))
                cycles += 1
            end
            root_value[row_count] = 1
            _h2_signed_star!(columns, lower, a, b, first(lower), root_value)
            return
        end
        _, bottom = first(reps)
        _h2_add_triangle!(root_value, columns, a, root, bottom, 1)
        _h2_add_triangle!(root_value, columns, b, root, bottom, -1)
        _h2_signed_star!(columns, lower, a, b, bottom, root_value)
        for j in 2:length(reps)
            x, y = reps[j]
            column = Dict{Int,BigInt}()
            _h2_add_triangle!(column, columns, b, x, y, 1)
            _h2_add_triangle!(column, columns, a, x, y, -1)
            _h2_add_triangle!(column, columns, a, b, y, 1)
            _h2_add_triangle!(column, columns, a, b, x, -1)
            isempty(column) || push!(relations, column)
        end
    end
    rank, orders = _integral_columns(row_count, relations; smith=true)
    return (betti=cycles - rank, torsion_orders=orders)
end

"""
    planar_h2_integral(points; squared_cutoff)

Compute the integral second homology group of the closed Euclidean planar Rips
complex at one squared diameter cutoff. Return `(betti, torsion_orders)`, where
`betti` is the free rank. Each invariant factor `d` in `torsion_orders` gives a
cyclic summand of order `d`. The result combines all connected components.

Supply finite integer, rational, or floating-point coordinates and a finite
nonnegative squared cutoff. Comparisons use the exact supplied values.
Coincident locations are coalesced. The signed edge-link algorithm cancels
triangle and tetrahedron pairs and reduces the remaining integral relations
in Smith normal form. All edges tied at the cutoff are included.

# Examples

```julia
julia> pts = [(10, 0), (5, 9), (-5, 9), (-10, 0), (-5, -9), (5, -9)];

julia> planar_h2_integral(pts; squared_cutoff=324)
(betti = 1, torsion_orders = BigInt[])
```
"""
function planar_h2_integral(input::AbstractVector; squared_cutoff)
    squared_cutoff isa Union{Integer,Rational,AbstractFloat} &&
    isfinite(squared_cutoff) && squared_cutoff >= 0 ||
        throw(ArgumentError("expected a finite nonnegative squared_cutoff"))
    points, scale = _planar_lattice(input)
    trivial = (betti=0, torsion_orders=BigInt[])
    length(points) < 6 && return trivial
    all(p -> iszero(_planar_turn(first(points), last(points), p)), points) && return trivial
    ranks, values, ties = _planar_grades(points)
    last_grade = searchsortedlast(values, Rational{BigInt}(squared_cutoff) * scale^2)
    iszero(last_grade) && return trivial
    any(col -> maximum(col) <= last_grade, eachcol(ranks)) && return trivial
    return _h2_integral_at_grade(points, ranks, ties, last_grade)
end
