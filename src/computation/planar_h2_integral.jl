# Coordinates are stored with triangles in increasing label order. All signed
# tree identities below use the vertex order given by their arguments.
@inline _h2_triangle_sign(a, b, c) = isodd((a > b) + (a > c) + (b > c)) ? -1 : 1

function _h2_add_signed!(target, source, sign)
    isnothing(source) && return target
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

function _h2_add_triangle!(target, columns, a, b, c, factor)
    source = get(columns, TupleTools.sort((a, b, c)), nothing)
    return _h2_add_signed!(target, source, factor * _h2_triangle_sign(a, b, c))
end

function _h2_add_edge!(target, columns, a, b, factor)
    return _h2_add_signed!(target, columns[minmax(a, b)], a < b ? factor : -factor)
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

function _h2_integral_chains(points, ranks, ties, last_grade; project_edges=true)
    columns = Dict{NTuple{3,Int},Dict{Int,BigInt}}()
    relations = Dict{Int,BigInt}[]
    edges = Dict{Tuple{Int,Int},Dict{Int,BigInt}}()
    triangle_boundaries = Dict{Int,BigInt}[]
    row_grades, relation_grades = Int[], Int[]
    edge_count = 0
    _h2_visit_links!(points, ranks, ties, last_grade; empty_links=project_edges) do a, b, grade, event, fine, upper, lower, reps
        if isempty(upper)
            edge_count += 1
            edges[(a, b)] = Dict(edge_count => big(1))
            return
        end
        root = isempty(reps) ? first(upper) : first(reps)[1]
        # Cancelling the first triangle sets [a,b] = [a,root] - [b,root].
        if project_edges
            edge = Dict{Int,BigInt}()
            _h2_add_edge!(edge, edges, a, root, 1)
            _h2_add_edge!(edge, edges, b, root, -1)
            edges[(a, b)] = edge
        end
        root_value = Dict{Int,BigInt}()
        _h2_signed_star!(columns, upper, a, b, root, root_value)
        isempty(lower) && return
        if isempty(reps)
            # The second root leaves a triangle with signed boundary
            # [b,bottom] - [a,bottom] + [a,b] in earlier edge coordinates.
            bottom = first(lower)
            if project_edges
                boundary = copy(edges[(a, b)])
                _h2_add_edge!(boundary, edges, b, bottom, 1)
                _h2_add_edge!(boundary, edges, a, bottom, -1)
                push!(triangle_boundaries, boundary)
            end
            push!(row_grades, grade)
            root_value[length(row_grades)] = 1
            _h2_signed_star!(columns, lower, a, b, bottom, root_value)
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
            if !isempty(column)
                push!(relations, column)
                push!(relation_grades, grade)
            end
        end
    end
    return (; edge_count, triangle_boundaries, relations, row_grades, relation_grades)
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
edge–triangle and triangle–tetrahedron pairs. It takes the rank of the
remaining triangle boundary and the Smith factors of the tetrahedron boundary. All edges tied at the cutoff are included.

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
    edge_count, triangles, relations = _h2_integral_chains(points, ranks, ties, last_grade)
    rank2, _ = _integral_columns(edge_count, triangles)
    rank3, orders = _integral_columns(length(triangles), relations; smith=true)
    return (betti=length(triangles) - rank2 - rank3, torsion_orders=orders)
end
