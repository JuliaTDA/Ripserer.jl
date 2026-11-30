# Infinitesimally displace site i horizontally by ε·2^i. Only equal distances need
# their linear and quadratic coefficients compared. Distinct pairs have distinct
# absolute differences of powers of two. The new edge order refines every old grade.
function _h2_edge_refinement(points, ranks, ties)
    n = length(points)
    edges = [(a, b) for b in 2:n for a in 1:(b - 1)]
    coarse(e) = ranks[e...]
    sort!(edges; by=coarse)
    ties || return edges, ranks, BigInt[]
    shift = [big(1) << i for i in 1:n]
    function perturbation(e)
        a, b = e
        dx = points[b][1] - points[a][1]
        delta = shift[b] - shift[a]
        return dx * delta, delta
    end
    fine = zeros(Int, n, n)
    i = 1
    while i <= length(edges)
        j = i
        while j < length(edges) && coarse(edges[j + 1]) == coarse(edges[i])
            j += 1
        end
        j > i && sort!(view(edges, i:j); by=perturbation)
        for k in i:j
            a, b = edges[k]
            fine[a, b] = fine[b, a] = k
        end
        i = j + 1
    end
    return edges, fine, shift
end

# Each half of the two-disk lens is a clique at this refined edge event.
function _h2_edge_lens!(upper, lower, a, b, event, points, fine, shift)
    empty!(upper)
    empty!(lower)
    for w in eachindex(points)
        max(fine[a, w], fine[b, w]) < event || continue
        turn = _planar_turn(points[a], points[b], points[w])
        above = if iszero(turn) && !isempty(shift)
            (shift[b] - shift[a]) * (points[w][2] - points[a][2]) >=
                (shift[w] - shift[a]) * (points[b][2] - points[a][2])
        else
            turn >= 0
        end
        push!(above ? upper : lower, w)
    end
end

# Each connected component of the graph of cross edges supplies one representative.
# Along a chain of incident cross edges, successive edges differ modulo boundaries
# of link triangles by an edge internal to a side clique.
function _h2_edge_crossings!(reps, upper, lower, fine, event, seen, queue)
    empty!(reps)
    (isempty(upper) || isempty(lower)) && return
    fill!(seen, false)
    for root in upper
        seen[root] && continue
        seen[root] = true
        empty!(queue)
        push!(queue, root)
        i = 1
        while i <= length(queue)
            v = queue[i] # Negative entries belong to the lower half.
            i += 1
            other = v > 0 ? lower : upper
            for w in other
                if !seen[w] && fine[abs(v), w] < event
                    seen[w] = true
                    length(queue) == 1 && push!(reps, (root, w))
                    push!(queue, v > 0 ? -w : w)
                end
            end
        end
    end
end

@inline function _h2_triangle_column(columns, a, b, c, zero_column)
    return get(columns, TupleTools.sort((a, b, c)), zero_column)
end

# Collapse the triangle rows across a spanning star on a side of the lens.
# For an internal edge rx, the tetrahedron boundary identifies abx with
# abr + arx + brx over F₂. Only nonzero coordinates are stored.
function _h2_project_star!(columns, side, a, b, root, root_value, zero_column)
    for x in side
        value = root_value
        if x != root
            value = value ⊻ _h2_triangle_column(columns, a, root, x, zero_column) ⊻
                    _h2_triangle_column(columns, b, root, x, zero_column)
        end
        iszero(value) || (columns[TupleTools.sort((a, b, x))] = value)
    end
end

function _h2_reduce_relation!(basis, grades, result, column, grade)
    while !iszero(column)
        row = ndigits(column; base=2)
        if iszero(basis[row])
            basis[row] = column
            grades[row] < grade && push!(result, (grades[row], grade))
            return
        end
        column ⊻= basis[row]
    end
end

# Close every fine event up to the requested original grade. Empty links
# have only a degree-one generator. The buffers belong to the traversal.
function _h2_visit_links!(visit, points, ranks, ties, last_grade; empty_links=false)
    edges, fine, shift = _h2_edge_refinement(points, ranks, ties)
    upper, lower, queue = Int[], Int[], Int[]
    seen = falses(length(points))
    reps = Tuple{Int,Int}[]
    for (event, (a, b)) in enumerate(edges)
        grade = ranks[a, b]
        grade > last_grade && break
        _h2_edge_lens!(upper, lower, a, b, event, points, fine, shift)
        if isempty(upper)
            if isempty(lower)
                if empty_links
                    empty!(reps)
                    visit(a, b, grade, event, fine, upper, lower, reps)
                end
                continue
            end
            upper, lower = lower, upper
        end
        _h2_edge_crossings!(reps, upper, lower, fine, event, seen, queue)
        visit(a, b, grade, event, fine, upper, lower, reps)
    end
    return nothing
end

function _h2_compressed_pairs(points, ranks, ties)
    cone_grade = minimum(maximum(column) for column in eachcol(ranks))
    columns = Dict{NTuple{3,Int},BigInt}()
    grades = Int[]
    basis = BigInt[]
    result = Tuple{Int,Int}[]
    zero_column = big(0)
    _h2_visit_links!(points, ranks, ties, cone_grade) do a, b, grade, event, fine, upper, lower, reps
        root = isempty(reps) ? first(upper) : first(reps)[1]
        # Pair the new edge ab with the root triangle in its first link component.
        _h2_project_star!(columns, upper, a, b, root, zero_column, zero_column)
        isempty(lower) && return
        if isempty(reps)
            # A second link component leaves one triangle row after cancellation.
            push!(grades, grade)
            push!(basis, zero_column)
            value = big(1) << (length(grades) - 1)
            _h2_project_star!(columns, lower, a, b, first(lower), value, zero_column)
            return
        end
        _, bottom = first(reps)
        # The tetrahedron on the first crossing joins the two spanning stars.
        value = _h2_triangle_column(columns, a, root, bottom, zero_column) ⊻
                _h2_triangle_column(columns, b, root, bottom, zero_column)
        _h2_project_star!(columns, lower, a, b, bottom, value, zero_column)
        for j in 2:length(reps)
            x, y = reps[j]
            column = _h2_triangle_column(columns, a, b, x, zero_column) ⊻
                     _h2_triangle_column(columns, a, b, y, zero_column) ⊻
                     _h2_triangle_column(columns, a, x, y, zero_column) ⊻
                     _h2_triangle_column(columns, b, x, y, zero_column)
            _h2_reduce_relation!(basis, grades, result, column, grade)
        end
    end
    return sort!(result)
end

# With two components in the common link, an octahedron crossing them has
# primitive relative class. Choose one such sphere at the entering edge ab.
function _h2_birth_support(fine, a, b, event, upper, lower)
    for x in axes(fine, 1)
        (fine[b, x] < event < fine[a, x]) || continue
        for y in axes(fine, 1)
            (fine[a, y] < event < fine[b, y] && fine[x, y] < event) || continue
            neighbor(w) = max(fine[x, w], fine[y, w]) < event
            k = findfirst(neighbor, upper)
            isnothing(k) && continue
            l = findfirst(neighbor, lower)
            isnothing(l) && continue
            return TupleTools.sort((minmax(a, x), minmax(b, y), minmax(upper[k], lower[l])))
        end
    end
    return nothing
end

function _h2_selected_generators(points, ranks, values::AbstractVector{T}, ties) where {T}
    record = NamedTuple{
        (:opposite_pairs, :squared_birth, :squared_death),
        Tuple{NTuple{3,Tuple{Int,Int}},T,T},
    }
    out = record[]
    length(points) < 6 && return out
    edges, fine, shift = _h2_edge_refinement(points, ranks, ties)
    upper, lower = Int[], Int[]
    for (event, (a, b)) in enumerate(edges)
        _h2_edge_lens!(upper, lower, a, b, event, points, fine, shift)
        (isempty(upper) || isempty(lower)) && continue
        any(x -> any(y -> fine[x, y] < event, lower), upper) && continue
        pairs = _h2_birth_support(fine, a, b, event, upper, lower)
        isnothing(pairs) && continue
        birth, death = ranks[a, b], minimum(pair -> ranks[pair...], pairs)
        birth == death && continue # The sphere lived entirely within one tie block.
        push!(out, (opposite_pairs=pairs, squared_birth=values[birth], squared_death=values[death]))
    end
    return out
end
