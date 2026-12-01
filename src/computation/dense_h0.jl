const _EUCLIDEAN_PRIM_BLOCK = 64

mutable struct _EuclideanRadiusWork
    remaining::Int
end

function _dense_euclidean_radius(points)
    budget = Int(min(widemul(length(points), 64), typemax(Int)))
    return _rips_spatial_radius(_EuclideanRadiusWork(budget), _RipsSpatialBoxes(points))
end

@inline function _euclidean_prim_squared(coords::NTuple{D}, p, v) where {D}
    q = SVector(ntuple(k -> @inbounds(coords[k][v]), Val(D)))
    return sum(abs2, p - q)
end

# The full and projected sums contain at most sixteen nonnegative terms.
# Leave room for rounding in both sums as well as the rounded square root.
@inline _euclidean_prim_cut(distance) = _rips_squared_upper(distance) * (1 + 32 * eps(Float64))

function _euclidean_prim_axes(coords, n, ::Val{K}) where {K}
    count = min(n, 256)
    sample = Vector{Float64}(undef, count)
    spread = map(coords) do coordinate
        @inbounds for i in 1:count
            sample[i] = coordinate[1 + Int(widemul(i - 1, n) ÷ count)]
        end
        sort!(sample)
        lower = max(1, count ÷ 4)
        upper = max(lower, 3count ÷ 4)
        return (sample[upper] - sample[lower], sample[end] - sample[1])
    end
    selected = sort!(partialsortperm(collect(spread), 1:K; rev=true))
    return ntuple(i -> selected[i], Val(K))
end

function _blocked_euclidean_h0_forest(
    ::Type{I}, points::Vector{SVector{D,Float64}}, threshold, width::Val{K}
) where {I,D,K}
    n = length(points)
    compute_radius = isnothing(threshold)
    level = compute_radius ? Inf : threshold
    coords = ntuple(k -> [p[k] for p in points], Val(D))
    axes = compute_radius ? () : _euclidean_prim_axes(coords, n, width)
    projected = compute_radius ? () : ntuple(k -> coords[axes[k]], Val(K))
    forest = Simplex{1,Float64,I}[]
    sizehint!(forest, n - 1)
    infinity = reinterpret(UInt64, Inf)
    grades = fill(infinity, n)
    cuts = fill(_euclidean_prim_cut(level), n)
    parents = zeros(Int, n)
    labels = collect(1:n)
    eccentricities = compute_radius ? zeros(UInt64, n) : UInt64[]
    block_size = _EUCLIDEAN_PRIM_BLOCK
    squared = compute_radius ? Vector{Float64}(undef, block_size) : Float64[]
    minima = Vector{UInt64}(undef, cld(n, block_size))
    radius = infinity
    slot = n
    u = n
    @inbounds for step in 1:(compute_radius ? n : n - 1)
        last = n - step + 1
        farthest = compute_radius ? eccentricities[slot] : zero(UInt64)
        for coordinate in coords
            coordinate[slot] = coordinate[last]
        end
        grades[slot] = grades[last]
        cuts[slot] = cuts[last]
        parents[slot] = parents[last]
        labels[slot] = labels[last]
        compute_radius && (eccentricities[slot] = eccentricities[last])
        p = points[u]
        q = compute_radius ? nothing : SVector(ntuple(k -> p[axes[k]], Val(K)))
        nearest = infinity
        blocks = cld(last - 1, block_size)
        for block in 1:blocks
            offset = (block - 1) * block_size
            count = min(block_size, last - 1 - offset)
            candidates = UInt64(0)
            minimum_grade = infinity
            @simd for j in 1:count
                i = offset + j
                lower = if compute_radius
                    weight = _euclidean_prim_squared(coords, p, i)
                    key = reinterpret(UInt64, weight)
                    farthest = max(farthest, key)
                    eccentricities[i] = max(eccentricities[i], key)
                    squared[j] = weight
                    weight
                else
                    _euclidean_prim_squared(projected, q, i)
                end
                candidates |= ifelse(lower <= cuts[i], UInt64(1) << (j - 1), UInt64(0))
                minimum_grade = min(minimum_grade, grades[i])
            end
            while !iszero(candidates)
                j = trailing_zeros(candidates) + 1
                candidates &= candidates - UInt64(1)
                i = offset + j
                weight = compute_radius ? squared[j] : _euclidean_prim_squared(coords, p, i)
                weight <= cuts[i] || continue
                distance = Core.Intrinsics.sqrt_llvm(weight)
                distance <= level || continue
                grade = reinterpret(UInt64, distance)
                previous = grades[i]
                if grade < previous || (grade == previous && u > parents[i])
                    grades[i], parents[i] = grade, u
                    cuts[i] = _euclidean_prim_cut(distance)
                    minimum_grade = min(minimum_grade, grade)
                end
            end
            minima[block] = minimum_grade
            nearest = min(nearest, minimum_grade)
        end
        compute_radius && (radius = min(radius, farthest))
        step == n && break
        if nearest == infinity
            # No remaining point is joined to the current component at this threshold.
            slot = last - 1
        else
            high = low = 0
            # Only blocks with the winning grade can change the simplex tie-break.
            for block in 1:blocks
                minima[block] == nearest || continue
                start = (block - 1) * block_size + 1
                for i in start:min(start + block_size - 1, last - 1)
                    if grades[i] == nearest
                        a, b = minmax(labels[i], parents[i])
                        if (b, a) > (high, low)
                            low, high, slot = a, b, i
                        end
                    end
                end
            end
            push!(forest, Simplex{1}(I.((high, low)), reinterpret(Float64, nearest)))
        end
        u = labels[slot]
    end
    # The minimum of the squared eccentricities gives the same rounded radius.
    limit = compute_radius ? Core.Intrinsics.sqrt_llvm(reinterpret(Float64, radius)) : level
    compute_radius && filter!(edge -> birth(edge) <= limit, forest)
    return sort!(forest), limit
end
