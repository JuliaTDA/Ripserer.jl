module TDARipsererCUDAExt

using CUDA: CUDA, CuArray, @cuda, blockDim, blockIdx, threadIdx
using SparseArrays: SparseMatrixCSC, rowvals, nonzeros
using TDARipserer: TDARipserer, Rips, EdgeCollapsedRips, Cubical, Cube, Simplex,
    AbstractRipsFiltration, SVector, adjacency_matrix, birth, dim, nv, vertices,
    _cohomology, _indexed_cofacet, _next_common, simplex_type, threshold

const CUDAGrade = Union{
    Bool,Int8,Int16,Int32,Int64,UInt8,UInt16,UInt32,UInt64,Float16,Float32,Float64
}

struct CUDAApparentPairs{G}
    graph::G
end

TDARipserer._apparent_batch_size(::CUDAApparentPairs, count) = min(count, 65_536)

function TDARipserer._cuda_cohomology(
    filtration::Union{Rips,EdgeCollapsedRips,Cubical}, cutoff, verbose, field, dim_max, reps,
)
    CUDA.functional() || throw(ArgumentError("CUDA cohomology requires a functional NVIDIA GPU"))
    threshold(filtration) isa CUDAGrade ||
        throw(ArgumentError("CUDA cohomology does not support grade type $(typeof(threshold(filtration)))"))
    if iszero(dim_max)
        return _cohomology(filtration, cutoff, verbose, field, dim_max, reps, true, false)
    end
    if filtration isa AbstractRipsFiltration && nv(filtration) > typemax(Int32)
        throw(ArgumentError("CUDA cohomology supports at most $(typemax(Int32)) Rips vertices"))
    end
    host = filtration isa AbstractRipsFiltration ? adjacency_matrix(filtration) : filtration.cubemap
    return with_device_data(host) do device
        _cohomology(filtration, cutoff, verbose, field, dim_max, reps, true, false;
            discover_apparent=CUDAApparentPairs(device))
    end
end

with_device_data(run, data) = CuArray(run, data)

function with_device_data(run, graph::SparseMatrixCSC)
    return CuArray(graph.colptr) do offsets
        CuArray(rowvals(graph)) do rows
            CuArray(nonzeros(graph)) do grades
                run((offsets, rows, grades))
            end
        end
    end
end

function pair_locations(graph, columns::Vector, context, ::Type{R}) where {R}
    count = length(columns)
    return CuArray(columns) do input
        CuArray{R}(undef, count) do output
            threads = min(count, 128)
            @cuda threads=threads blocks=cld(count, threads) pair_kernel!(output, graph, input, count, context)
            Array(output)
        end
    end
end

function pair_kernel!(output, graph, columns, count, context)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= count
        @inbounds output[i] = apparent_location(graph, columns[i], context)
    end
    return nothing
end

function (discover::CUDAApparentPairs)(
    filtration::AbstractRipsFiltration, columns::AbstractVector{<:Simplex{D,T,I}},
) where {D,T,I}
    n = nv(filtration)
    packed = map(columns) do column
        return (Int32.(vertices(column)), birth(column))
    end
    locations = pair_locations(discover.graph, packed, Int32(n), Int32)
    C = simplex_type(filtration, D + 1)
    matches = Vector{Union{Nothing,C}}(undef, length(columns))
    @inbounds for i in eachindex(matches)
        vertex = locations[i]
        matches[i] = iszero(vertex) ? nothing :
            _indexed_cofacet(filtration, columns[i], I.(packed[i][1]), I(vertex))
    end
    return matches
end

@inline rips_grade(graph, v, w) = @inbounds graph[v, w]

@inline function rips_grade(graph::Tuple, v, w)
    offsets, rows, grades = graph
    @inbounds lo, hi = offsets[w], offsets[w + 1] - 1
    @inbounds while lo <= hi
        mid = lo + ((hi - lo) >>> 1)
        row = rows[mid]
        row == v && return grades[mid]
        if row < v
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return zero(eltype(grades))
end

# A facet obtained by dropping a vertex larger than the new vertex has a
# smaller simplex index. It is younger if it still contains an edge of
# the same grade. The cofacet is apparent only when no such facet exists.
@inline function youngest_rips_facet(graph, vertices, grade, vertex, new_grades)
    @inbounds for drop in eachindex(vertices)
        vertices[drop] <= vertex && break
        for a in eachindex(vertices)
            a == drop && continue
            new_grades[a] == grade && return false
            for b in 1:(a - 1)
                b == drop && continue
                rips_grade(graph, vertices[a], vertices[b]) == grade && return false
            end
        end
    end
    return true
end

@inline function apparent_location(graph, column::Tuple, n)
    vertices, grade = column
    for vertex in n:-one(n):one(n)
        vertex in vertices && continue
        weights = map(v -> rips_grade(graph, vertex, v), vertices)
        all(w -> !iszero(w) && w <= grade, weights) || continue
        return youngest_rips_facet(graph, vertices, grade, vertex, weights) ? vertex : zero(n)
    end
    return zero(n)
end

@inline function apparent_location(graph::Tuple, column::Tuple, n)
    offsets, rows, grades = graph
    vertices, grade = column
    @inbounds starts = SVector(map(v -> Int(offsets[v]), vertices))
    @inbounds ptrs = SVector(map(v -> Int(offsets[v + 1]), vertices))
    @inbounds while true
        next_ptrs, vertex = _next_common(ptrs, starts, rows)
        ptrs = next_ptrs
        iszero(first(ptrs)) && return zero(n)
        vertex in vertices && continue
        weights = ntuple(i -> grades[next_ptrs[i]], Val(length(vertices)))
        all(w -> w <= grade, weights) || continue
        return youngest_rips_facet(graph, vertices, grade, vertex, weights) ? Int32(vertex) : zero(n)
    end
end

function (discover::CUDAApparentPairs)(
    filtration::Cubical, columns::AbstractVector{C},
) where {D,C<:Cube{D}}
    cubemap = filtration.cubemap
    locations = pair_locations(discover.graph, collect(columns), strides(cubemap), Int)
    roots = CartesianIndices(cubemap)
    S = simplex_type(filtration, D + 1)
    matches = Vector{Union{Nothing,S}}(undef, length(columns))
    @inbounds for i in eachindex(matches)
        location = locations[i]
        matches[i] = iszero(location) ? nothing : S(roots[location], cubemap[location])
    end
    return matches
end

@inline function apparent_location(cubemap, column::Cube, strides)
    root = column.root
    grade = birth(column)
    center = 1
    for axis in eachindex(root)
        center += (root[axis] - 1) * strides[axis]
    end

    # Linear indices sort in the same order as CartesianIndex on this grid.
    # Among equal-grade cofacets the largest index is the oldest.
    cofacet = 0
    added_axis = 0
    @inbounds for axis in eachindex(root)
        isodd(root[axis]) || continue
        step = strides[axis]
        if root[axis] < size(cubemap, axis) && center + step > cofacet &&
                cubemap[center + step] == grade
            cofacet = center + step
            added_axis = axis
        end
        if root[axis] > 1 && center - step > cofacet && cubemap[center - step] == grade
            cofacet = center - step
            added_axis = axis
        end
    end
    iszero(cofacet) && return 0
    @inbounds for axis in eachindex(root)
        (iseven(root[axis]) || axis == added_axis) || continue
        step = strides[axis]
        if (cofacet - step < center && cubemap[cofacet - step] == grade) ||
                (cofacet + step < center && cubemap[cofacet + step] == grade)
            return 0
        end
    end
    return cofacet
end

end
