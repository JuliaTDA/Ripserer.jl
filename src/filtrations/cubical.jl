# We get cube diameters from a cubemap. The cubemap of a 3 × 3 image is an array with the
# following structure,
#
#      1 2 3 4 5
#    1 ⋅ — ⋅ — ⋅
#    2 | □ | □ |
#    3 ⋅ — ⋅ — ⋅
#    4 | □ | □ |
#    5 ⋅ — ⋅ — ⋅
#
# where `⋅` are the vertices, `—` and `|` are 1-cubes and `□` are 2-cubes. Each value in the
# resulting array is equal to the birth time of a cube, which is equal to the `maximum` of
# the birth times of cofaces.
#
# See https://link.springer.com/chapter/10.1007%2F978-3-642-23175-9_7 for more info.
function _cubemap(input::Array{T,N}) where {T,N}
    if N in (2, 3) && isbitstype(T)
        return _stream_cubemap(input)
    end
    return _cubemap_separable(input)
end

function _cubemap_separable(input::Array{T,N}) where {T,N}
    result = similar(input, size(input) .* 2 .- 1)
    vertex_offset = oneunit(CartesianIndex{N})
    @inbounds for vertex in CartesianIndices(input)
        result[2 * vertex - vertex_offset] = input[vertex]
    end
    # Fill the even coordinates of one axis at a time. Its two neighbours
    # already store the maximum along every previously expanded axis.
    for axis in 1:N
        step = _one_hot(axis, Val(N))
        ranges = ntuple(Val(N)) do i
            first = i == axis ? 2 : 1
            stride = i < axis ? 1 : 2
            first:stride:size(result, i)
        end
        @inbounds for cell in CartesianIndices(ranges)
            result[cell] = max(result[cell - step], result[cell + step])
        end
    end
    return result
end

# Write complete lines along the contiguous axis. Combining the axes keeps
# the order of the pairwise maxima and avoids revisiting the output grid.
@inline function _write_cubemap_line!(output, start, input, width, line)
    @inbounds begin
        left = input[line + 1]
        for x in 1:(width - 1)
            right = input[line + x + 1]
            output[start + 2x - 1] = left
            output[start + 2x] = max(left, right)
            left = right
        end
        output[start + 2width - 1] = left
    end
    return nothing
end

@inline function _write_cubemap_line!(output, start, input, width, line, adjacent)
    @inbounds begin
        a, b = input[line + 1], input[adjacent + 1]
        for x in 1:(width - 1)
            c, d = input[line + x + 1], input[adjacent + x + 1]
            output[start + 2x - 1] = max(a, b)
            output[start + 2x] = max(max(a, c), max(b, d))
            a, b = c, d
        end
        output[start + 2width - 1] = max(a, b)
    end
    return nothing
end

@inline function _write_cubemap_line!(output, start, input, width, line, adjacent, above, opposite)
    @inbounds begin
        a, b, c, d = input[line + 1], input[adjacent + 1], input[above + 1], input[opposite + 1]
        for x in 1:(width - 1)
            e, f, g, h = input[line + x + 1], input[adjacent + x + 1],
                         input[above + x + 1], input[opposite + x + 1]
            output[start + 2x - 1] = max(max(a, b), max(c, d))
            output[start + 2x] = max(max(max(a, e), max(b, f)), max(max(c, g), max(d, h)))
            a, b, c, d = e, f, g, h
        end
        output[start + 2width - 1] = max(max(a, b), max(c, d))
    end
    return nothing
end

# Unsigned grades have exact, associative maxima. Independent iterations
# let the compiler vectorize the interleaved stores along each line.
@inline function _write_cubemap_line!(output, start, input::Array{<:Unsigned}, width, line)
    @inbounds @simd for x in 1:(width - 1)
        left, right = input[line + x], input[line + x + 1]
        output[start + 2x - 1] = left
        output[start + 2x] = max(left, right)
    end
    @inbounds output[start + 2width - 1] = input[line + width]
    return nothing
end

@inline function _write_cubemap_line!(output, start, input::Array{<:Unsigned}, width, line, adjacent)
    @inbounds @simd for x in 1:(width - 1)
        left = max(input[line + x], input[adjacent + x])
        right = max(input[line + x + 1], input[adjacent + x + 1])
        output[start + 2x - 1] = left
        output[start + 2x] = max(left, right)
    end
    @inbounds output[start + 2width - 1] = max(input[line + width], input[adjacent + width])
    return nothing
end

@inline function _write_cubemap_line!(output, start, input::Array{<:Unsigned}, width, line, adjacent, above, opposite)
    @inbounds @simd for x in 1:(width - 1)
        left = max(input[line + x], input[adjacent + x], input[above + x], input[opposite + x])
        right = max(input[line + x + 1], input[adjacent + x + 1], input[above + x + 1], input[opposite + x + 1])
        output[start + 2x - 1] = left
        output[start + 2x] = max(left, right)
    end
    @inbounds output[start + 2width - 1] = max(input[line + width], input[adjacent + width],
                                               input[above + width], input[opposite + width])
    return nothing
end

function _stream_cubemap(input)
    output = similar(input, size(input) .* 2 .- 1)
    return _stream_cubemap!(output, input)
end

function _stream_cubemap!(output, input)
    width = size(input, 1)
    plane = width * size(input, 2)
    sx, sy, sz = size(output, 1), size(output, 2), size(output, 3)
    for z in 1:sz, y in 1:sy
        line = ((y - 1) >>> 1) * width + ((z - 1) >>> 1) * plane
        start = ((z - 1) * sy + (y - 1)) * sx
        if iseven(z) && iseven(y)
            _write_cubemap_line!(output, start, input, width,
                                 line, line + width, line + plane, line + plane + width)
        elseif iseven(z)
            _write_cubemap_line!(output, start, input, width, line, line + plane)
        elseif iseven(y)
            _write_cubemap_line!(output, start, input, width, line, line + width)
        else
            _write_cubemap_line!(output, start, input, width, line)
        end
    end
    return output
end

_one_hot(i, ::Val{N}) where {N} = CartesianIndex{N}(ntuple(isequal(i), Val(N)))

@inline _map(_, ::Tuple{}) = ()
@inline _map(f, t) = tuple(f(t[1]), _map(f, TupleTools.tail(t))...)

# Convenience functions from converting cubemap index to vertices and back.
@inline function _from_cubemap(root::CartesianIndex{K}, ::Val{N}) where {K,N}
    2^count(iseven, Tuple(root)) == N || throw(ArgumentError("invalid N"))
    result = ntuple(_ -> root, Val(N))
    for (i, j) in enumerate(Tuple(root))
        if iseven(j)
            result = result .+ ntuple(Val(N)) do k
                ifelse(isodd(k), 1, -1) * _one_hot(i, Val(K))
            end
        end
        result = TupleTools.sort(result; by=Base.Fix2(getindex, i))
    end
    result = TupleTools.sort(result)
    return _map(result) do c
        CartesianIndex{K}((Tuple(c) .+ 1) .÷ 2)
    end
end

function _to_cubemap(vertices::NTuple{N}) where {N}
    K = length(first(vertices))
    result = ntuple(Val(K)) do i
        sum(2 .* getindex.(vertices, i) .- 1) ÷ N
    end
    return CartesianIndex{K}(result)
end

function _is_valid(vertices::Tuple{})
    return false
end
function _is_valid(vertices::NTuple{1})
    return true
end
function _is_valid(vertices::NTuple{N}) where {N}
    floor(log2(N)) == log2(N) || return false
    allunique(vertices) || return false
    K = length(first(vertices))
    for i in 1:K
        l, h = extrema(getindex.(vertices, i))
        h - l ≤ 1 || return false
    end
    return true
end

"""
    Cube{D, T, K} <: AbstractCell{D, T, CartesianIndex{K}}

A `Cube` is similar to a `Simplex`, but it has `2^D` vertices instead of `D+1`. The vertices
are encoded as the position in the CubeMap (see reference in [`Cubical`](@ref)). A `Cube`'s
vertices are of type `CartesianIndex{K}`.

# Example

```jldoctest
julia> Cube{1}(CartesianIndex(1, 2), 1.0)
Cube{1, Float64, 2}((1, 2), 1.0)

```
"""
struct Cube{D,T,K} <: AbstractCell{D,T,CartesianIndex{K}}
    root::NTuple{K,Int32}
    birth::T

    function Cube{D,T,K}(root::CartesianIndex{K}, birth) where {D,T,K}
        D < 0 && throw(DomainError("dimension must be a non-negative integer"))
        return new{D,T,K}(Int32.(Tuple(root)), convert(T, birth))
    end
end
function Cube{D}(root::CartesianIndex{K}, birth::T) where {D,T,K}
    return Cube{D,T,K}(root, birth)
end
function Cube{D}(vertices, birth) where {D}
    vs = tuple(CartesianIndex.(vertices)...)
    _is_valid(vs) || throw(ArgumentError("invalid vertices"))
    root = _to_cubemap(vs)
    return Cube{D}(root, birth)
end

birth(cube::Cube) = cube.birth
index(cube::Cube) = CartesianIndex(cube.root)
Base.sign(cube::Cube) = 1
Base.:-(cube::Cube) = cube
Base.abs(cube::Cube) = cube

@generated Base.length(::Type{<:Cube{D}}) where {D} = :($(2^D))
vertices(cube::Cube{D}) where {D} = _from_cubemap(index(cube), Val(length(cube)))

mutable struct _CubicalByteMap{K,T}
    values::Union{Array{UInt8,K},Array{T,K}}
    first_grade::T
    lock::ReentrantLock
    expanded::Threads.Atomic{Bool}
end

function _CubicalByteMap(values::Array{UInt8,K}, first_grade::T) where {K,T}
    return _CubicalByteMap{K,T}(values, first_grade, ReentrantLock(), Threads.Atomic{Bool}(false))
end

function _materialize_cubemap(map::_CubicalByteMap{K,T}, vertex_shape) where {K,T}
    # Publish the decoded array once. Later readers can use it without
    # locking, and the packed grades are released after expansion.
    map.expanded[] && return map.values::Array{T,K}
    return lock(map.lock) do
        if !map.expanded[]
            values = map.values::Array{UInt8,K}
            decoded = T.(values) .+ map.first_grade
            # Older serialized maps store encoded grades for every cell.
            map.values = size(values) == vertex_shape ? _cubemap(decoded) : decoded
            map.expanded[] = true
        end
        return map.values::Array{T,K}
    end
end

mutable struct _CubicalRankMap{K,T}
    values::Union{Array{UInt8,K},Array{UInt32,K},Array{T,K}}
    levels::Vector{T}
    lock::ReentrantLock
    expanded::Threads.Atomic{Bool}
end

function _CubicalRankMap(values::Array{R,K}, levels::Vector{T}) where {K,T,R<:Union{UInt8,UInt32}}
    return _CubicalRankMap{K,T}(values, levels, ReentrantLock(), Threads.Atomic{Bool}(false))
end

function _decode_cubical_rank_snapshot(ranks::Array{R}, levels::Vector{T}) where {R,T}
    shift = R === UInt8 ? 1 : 0
    decoded = similar(ranks, T)
    @inbounds for i in eachindex(ranks)
        decoded[i] = levels[Int(ranks[i]) + shift]
    end
    return decoded
end

function _materialize_cubemap(map::_CubicalRankMap{K,T}, vertex_shape) where {K,T}
    map.expanded[] && return map.values::Array{T,K}
    return lock(map.lock) do
        if !map.expanded[]
            ranks = map.values::Union{Array{UInt8,K},Array{UInt32,K}}
            decoded = _decode_cubical_rank_snapshot(ranks, map.levels)
            map.values = size(ranks) == vertex_shape ? _cubemap(decoded) : decoded
            map.levels = T[]
            map.expanded[] = true
        end
        return map.values::Array{T,K}
    end
end

mutable struct _CubicalImageMap{T}
    values::Matrix{T}
    lock::ReentrantLock
    expanded::Threads.Atomic{Bool}
end

function _CubicalImageMap(data::Matrix{T}) where {T}
    # Keep the same snapshot as an eager cubemap if the caller edits data.
    return _CubicalImageMap(copy(data), ReentrantLock(), Threads.Atomic{Bool}(false))
end

function _materialize_cubemap(map::_CubicalImageMap, _)
    map.expanded[] && return map.values
    return lock(map.lock) do
        if !map.expanded[]
            map.values = _cubemap(map.values)
            map.expanded[] = true
        end
        return map.values
    end
end

"""
    Cubical{T, K} <: AbstractFiltration{CartesianIndex{K}, T}

`Cubical` is used to compute sublevel persistent homology on `N`-dimensional images, which
are of type `AbstractArray{T, N}`.

This type uses the CubeMap structure to find birth times of cubes (see reference).

# Constructor

* `Cubical(image::AbstractArray{T, N}, threshold=maximum(image))`

# Reference

Wagner, H., Chen, C., & Vuçini, E. (2012). [Efficient computation of persistent homology for
cubical data.](https://link.springer.com/chapter/10.1007/978-3-642-23175-9_7) In Topological
methods in data analysis and visualization II (pp. 91-106). Springer, Berlin, Heidelberg.

# Example

```jldoctest
julia> image = [1 0 0; 0 2 0; 0 0 0];

julia> ripserer(Cubical(image))[1]
1-element 0-dimensional PersistenceDiagram:
 [0.0, ∞)

julia> ripserer(Cubical(image))[2]
1-element 1-dimensional PersistenceDiagram:
 [1.0, 2.0)

```
"""
struct Cubical{K,T,A<:AbstractArray{T,K}} <: AbstractFiltration{CartesianIndex{K},T}
    data::A
    cubemap::Union{A,_CubicalByteMap{K,T},_CubicalRankMap{K,T},_CubicalImageMap{T}}
    threshold::T
end

@inline function Base.getproperty(f::Cubical{K,T,A}, name::Symbol) where {K,T,A}
    value = getfield(f, name)
    if name === :cubemap
        return (value isa A ? value : _materialize_cubemap(value, size(getfield(f, :data))))::A
    end
    return value
end

function Cubical(
    data::AbstractArray{T,K}; threshold=maximum(data), verbose=false
) where {T,K}
    return Cubical{K,T,typeof(data)}(data, _cubemap(data), T(threshold))
end

nv(cf::Cubical) = length(cf.data)
threshold(cf::Cubical) = cf.threshold
simplex_type(::Type{<:Cubical{K,T}}, D) where {K,T} = Cube{D,T,K}

# when working with vertices, we don't cubemap them.
births(cf::Cubical) = cf.data
vertices(cf::Cubical) = CartesianIndices(cf.data)

function edges(cf::Cubical{K}) where {K}
    result = edge_type(cf)[]
    for i in CartesianIndices(cf.cubemap)
        if count(iseven, Tuple(i)) == 1
            edge = unsafe_simplex(cf, Val(1), i, 1)
            if !isnothing(edge)
                push!(result, edge)
            end
        end
    end
    return result
end

function simplex(cf::Cubical{N,T}, ::Val{D}, vertices, sign=1) where {D,T,N}
    if _is_valid(vertices)
        root = _to_cubemap(vertices)
        return unsafe_simplex(cf, Val(D), root, sign)
    else
        return nothing
    end
end

function unsafe_simplex(cf::Cubical{N,T}, ::Val{D}, new_root, _) where {D,T,N}
    birth = get(cf.cubemap, new_root, missing)
    if ismissing(birth) || birth > cf.threshold
        return nothing
    else
        return Cube{D,T,N}(new_root, birth)
    end
end

struct CubeCoboundary{K,D,F<:Cubical{K},C<:Cube{D}}
    filtration::F
    cube::C
end

function coboundary(filtration::Cubical{K}, cube::Cube{D}) where {K,D}
    return CubeCoboundary{K,D,typeof(filtration),typeof(cube)}(filtration, cube)
end

function Base.iterate(cob::CubeCoboundary{K,D}, (i, sign)=(K, 1)) where {K,D}
    orig_root = index(cob.cube)
    while i ≤ K
        # To get coboundary in decreasing root order, we have to traverse i from K to 1 and
        # then back to K with sign reversed.
        next_i = i - sign
        next_sign = sign
        if next_i ≤ 0
            next_sign = -1
            next_i = 1
        end

        if isodd(orig_root[i])
            new_root = orig_root + sign * _one_hot(i, Val(K))
            cofacet = unsafe_simplex(cob.filtration, Val(D + 1), new_root, sign)
            if !isnothing(cofacet)
                _cofacet::simplex_type(cob.filtration, D + 1) = cofacet
                return _cofacet, (next_i, next_sign)
            end
        end

        i, sign = next_i, next_sign
    end
    return nothing
end

struct CubeBoundary{K,D,F<:Cubical{K},C<:Cube{D}}
    filtration::F
    cube::C
end

function boundary(filtration::Cubical{K}, cube::Cube{D}) where {K,D}
    return CubeBoundary{K,D,typeof(filtration),typeof(cube)}(filtration, cube)
end

function Base.iterate(bnd::CubeBoundary{K,D}, (i, sign)=(K, -1)) where {K,D}
    orig_root = index(bnd.cube)
    while i ≤ K
        next_i = i + sign
        next_sign = sign
        if next_i ≤ 0
            next_sign = 1
            next_i = 1
        end

        if iseven(orig_root[i])
            new_root = orig_root + sign * _one_hot(i, Val(K))
            facet = unsafe_simplex(bnd.filtration, Val(D - 1), new_root, sign)
            if !isnothing(facet)
                _facet::simplex_type(bnd.filtration, D - 1) = facet
                return _facet, (next_i, next_sign)
            end
        end

        i, sign = next_i, next_sign
    end
    return nothing
end

struct CubicalColumnsToReduce{D,K,F<:Cubical{K}}
    filtration::F
end

function columns_to_reduce(filtration::Cubical{K}, itr) where {K}
    D = dim(eltype(itr)) + 1
    return CubicalColumnsToReduce{D,K,typeof(filtration)}(filtration)
end

Base.eltype(::CubicalColumnsToReduce{D,<:Any,F}) where {D,F} = simplex_type(F, D)

function Base.iterate(cols::CubicalColumnsToReduce{D,K}, i=1) where {D,K}
    last_i = lastindex(cols.filtration.cubemap)
    cart = CartesianIndices(cols.filtration.cubemap)
    while i < last_i
        root = cart[i]
        if count(iseven, Tuple(root)) == D
            simplex = unsafe_simplex(cols.filtration, Val(D), root, 1)
            if !isnothing(simplex)
                _simplex::simplex_type(cols.filtration, D) = simplex
                return simplex, i + 1
            end
        end
        i += 1
    end
    return nothing
end

struct CubicalDist{C} <: AbstractMatrix{Int}
    filtration::C
end

Base.size(cd::CubicalDist) = (nv(cd.filtration), nv(cd.filtration))
function Base.getindex(cd::CubicalDist, i::Integer, j::Integer)
    ci = CartesianIndices(cd.filtration.data)[i]
    cj = CartesianIndices(cd.filtration.data)[j]
    return sum(abs, Tuple(ci) .- Tuple(cj))
end

distance_matrix(cf::Cubical) = CubicalDist(cf)
