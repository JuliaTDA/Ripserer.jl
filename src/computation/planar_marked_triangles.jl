module _PlanarTriangles
using .._PlanarRadius: radius_batch, squared_distance
using .._PlanarOrder: compact_sorted!
# The sign of a disk plane at a lifted point decides membership in that disk.
const Q = Rational{BigInt}
const Point3 = NTuple{3,Q}
const Plane = NTuple{4,Q}
lift(p) = (p[1], p[2], p[1]^2 + p[2]^2)
dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
function cross3(a, b)
    return (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
end
sub3(a, b) = ntuple(i -> a[i] - b[i], 3)
evaluate(h, p) = dot3(h, p) + h[4]
disk_plane(p, t) = (-2p[1], -2p[2], Q(1), p[1]^2 + p[2]^2 - t)

function boxplanes(bounds)
    h = Plane[]
    for axis in 1:3, v in bounds[axis]
        push!(h, ntuple(k -> k == 4 ? -v : Q(k == axis), 4))
    end
    return h
end

# Intersect independent triples of constraint planes in the bounding box.
function arrangement_vertices(planes, bounds)
    constraints = vcat(planes, boxplanes(bounds))
    points = Point3[]
    for k in 3:length(constraints), j in 2:(k - 1), i in 1:(j - 1)
        first_plane, second_plane, third_plane = constraints[i],
        constraints[j],
        constraints[k]
        cross_bc = cross3(second_plane, third_plane)
        determinant = dot3(first_plane, cross_bc)
        iszero(determinant) && continue
        cross_ca = cross3(third_plane, first_plane)
        cross_ab = cross3(first_plane, second_plane)
        point = ntuple(
            axis ->
                -(
                    first_plane[4] * cross_bc[axis] +
                    second_plane[4] * cross_ca[axis] +
                    third_plane[4] * cross_ab[axis]
                ) / determinant,
            3,
        )
        if all(axis -> bounds[axis][1] <= point[axis] <= bounds[axis][2], 1:3)
            push!(points, point)
        end
    end
    return compact_sorted!(sort!(points; alg=Base.Sort.MergeSort))
end

function plane_sign_masks(v, planes)
    return map(v) do x
        pos = neg = big(0)
        for (k, h) in enumerate(planes)
            a = evaluate(h, x)
            a > 0 && (pos |= big(1) << (k - 1))
            a < 0 && (neg |= big(1) << (k - 1))
        end
        return (pos, neg)
    end
end

function corner_masks(s, i, j, k, l)
    return (s[i][1] | s[j][1] | s[k][1] | s[l][1], s[i][2] | s[j][2] | s[k][2] | s[l][2])
end

# A candidate tetrahedron is heavy if more than the allowed number of planes take both signs
# at its corners. Greedily hitting every such range ensures all sample-empty
# tetrahedra have bounded conflicts, including any used for target assignment.
function sample_planes(planes, bounds, divisor)
    plane_count = length(planes)
    sign_patterns = compact_sorted!(
        sort!(
            plane_sign_masks(arrangement_vertices(planes, bounds), planes);
            alg=Base.Sort.MergeSort,
        ),
    )
    # Include also degenerate four-tuples of vertex sign patterns. This adds ranges and
    # preserves the guarantee. Actual tetrahedra may have repeated sign patterns.
    heavy = BigInt[]
    for l in eachindex(sign_patterns), k in 1:l, j in 1:k, i in 1:j
        positive, negative = corner_masks(sign_patterns, i, j, k, l)
        mask = positive & negative
        count_ones(mask) * divisor > plane_count && push!(heavy, mask)
    end
    compact_sorted!(sort!(heavy; alg=Base.Sort.MergeSort))
    sample = Int[]
    while !isempty(heavy)
        hits = [
            count(mask -> !iszero(mask & (big(1) << (i - 1))), heavy) for i in 1:plane_count
        ]
        i = argmax(hits)
        push!(sample, i)
        filter!(mask -> iszero(mask & (big(1) << (i - 1))), heavy)
    end
    return sample
end

function inward_facet(a, b, c, inside)
    normal = cross3(sub3(b, a), sub3(c, a))
    t = dot3(normal, sub3(inside, a))
    iszero(t) && return nothing
    if t < 0
        normal = ntuple(i -> -normal[i], 3)
    end
    return (normal..., -dot3(normal, a))
end

# Lower the lifted target infinitesimally in z for location only. An exact
# disk boundary then belongs to the closed disk, even on a tetrahedron wall.
function contains_lowered_site(faces, q)
    return all(faces) do f
        s = evaluate(f, q)
        return s > 0 || (iszero(s) && f[3] <= 0)
    end
end

struct Cell
    pos::BigInt
    conflict::BigInt
    blue::Vector{Int}
    red::Vector{Int}
end

# Each bounded arrangement cell is covered by tetrahedra on its vertices.
# Overlapping tetrahedra are allowed; each target uses its first containing one.
function assign_light_cells(planes, sample, bounds, lifted_sites, blue, red)
    chosen = foldl(|, (big(1) << (i - 1) for i in sample); init=big(0))
    corners = arrangement_vertices(planes[sample], bounds)
    masks = plane_sign_masks(corners, planes)
    cells = Cell[]
    unassigned_blue = copy(blue)
    unassigned_red = copy(red)
    for l in 4:length(corners), k in 3:(l - 1), j in 2:(k - 1), i in 1:(j - 1)
        pos, neg = corner_masks(masks, i, j, k, l)
        conflict = pos & neg
        iszero(conflict & chosen) || continue
        a, b, c, d = corners[i], corners[j], corners[k], corners[l]
        first_facet = inward_facet(a, b, c, d)
        isnothing(first_facet) && continue
        faces = (
            first_facet,
            inward_facet(b, c, d, a),
            inward_facet(c, d, a, b),
            inward_facet(d, a, b, c),
        )
        selected_blue = filter(
            i -> contains_lowered_site(faces, lifted_sites[i]), unassigned_blue
        )
        selected_red = filter(
            i -> contains_lowered_site(faces, lifted_sites[i]), unassigned_red
        )
        if !isempty(selected_blue) || !isempty(selected_red)
            push!(cells, Cell(pos, conflict, selected_blue, selected_red))
            filter!(i -> !contains_lowered_site(faces, lifted_sites[i]), unassigned_blue)
            filter!(i -> !contains_lowered_site(faces, lifted_sites[i]), unassigned_red)
            isempty(unassigned_blue) && isempty(unassigned_red) && return cells
        end
    end
    return error("unassigned lifted site")
end

# Mark witnesses from fully inside cells first, then query each apex’s crossed cells.
function mark_block!(
    marked, points, lifted_sites, apices, red, blue, radius_squared, bounds, divisor
)
    planes = Plane[disk_plane(points[i], radius_squared) for i in apices]
    sample = sample_planes(planes, bounds, divisor)
    cells = assign_light_cells(planes, sample, bounds, lifted_sites, blue, red)
    residual_red = [Int[] for _ in apices]
    residual_blue = [Int[] for _ in apices]
    for cell in cells
        @assert count_ones(cell.conflict) * divisor <= length(apices)
        full = [
            apices[k] for k in eachindex(apices) if iszero(cell.pos & (big(1) << (k - 1)))
        ]
        for (targets, group) in ((red, cell.blue), (blue, cell.red))
            if !isempty(group) && !isempty(full)
                available = radius_batch(points, targets, group, radius_squared)
                for v in radius_batch(points, full, available, radius_squared)
                    marked[v] = true
                end
            end
        end
        for k in eachindex(apices)
            iszero(cell.conflict & (big(1) << (k - 1))) && continue
            for (out, group) in ((residual_red[k], cell.red), (residual_blue[k], cell.blue))
                for q in group
                    squared_distance(points[apices[k]], points[q]) <= radius_squared &&
                        push!(out, q)
                end
            end
        end
    end
    for k in eachindex(apices)
        v = apices[k]
        if !marked[v] &&
            !isempty(radius_batch(points, residual_red[k], residual_blue[k], radius_squared))
            marked[v] = true
        end
    end
end

function mark_small_block!(marked, points, apices, red, blue, radius_squared)
    for apex in apices
        red_neighbors = filter(
            site -> squared_distance(points[apex], points[site]) <= radius_squared, red
        )
        blue_neighbors = filter(
            site -> squared_distance(points[apex], points[site]) <= radius_squared, blue
        )
        if !isempty(red_neighbors) && !isempty(blue_neighbors)
            marked[apex] =
                !isempty(
                    radius_batch(points, red_neighbors, blue_neighbors, radius_squared)
                )
        end
    end
end

# Return every apex of a red-blue triangle whose three edges meet the closed threshold.
function marked_triangles(
    points, apices, red, blue, radius_squared, block_size, divisor; direct_limit=4
)
    sites = [(Q(x), Q(y)) for (x, y) in points]
    lifted_sites = lift.(sites)
    marked = falses(length(sites))
    (isempty(apices) || isempty(red) || isempty(blue)) && return Int[]
    bounds = ntuple(
        k -> (
            minimum(i -> lifted_sites[i][k], Iterators.flatten((red, blue))) - 1,
            maximum(i -> lifted_sites[i][k], Iterators.flatten((red, blue))) + 1,
        ),
        3,
    )
    for j in 1:block_size:length(apices)
        block = apices[j:min(j + block_size - 1, length(apices))]
        if length(block) <= direct_limit
            mark_small_block!(marked, sites, block, red, blue, radius_squared)
        else
            mark_block!(
                marked,
                sites,
                lifted_sites,
                block,
                red,
                blue,
                Q(radius_squared),
                bounds,
                min(divisor, length(block)),
            )
        end
    end
    return [i for i in apices if marked[i]]
end

end
