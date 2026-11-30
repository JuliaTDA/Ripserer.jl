# Clear previously chosen unit pivots. A newer pivot column is zero at every earlier
# pivot row, so eliminating the oldest present pivot never restores a cleared row.
function _clear_unit_pivots!(column, pivot_order, units)
    while !isempty(column)
        oldest = length(units) + 1
        pivot = 0
        for row in keys(column)
            order = pivot_order[row]
            if 0 < order < oldest
                oldest, pivot = order, row
            end
        end
        iszero(pivot) && break
        factor = column[pivot]
        for (row, coefficient) in units[oldest]
            value = get(column, row, 0) - factor * coefficient
            if iszero(value)
                delete!(column, row)
            else
                column[row] = value
            end
        end
    end
    return column
end

# Euclidean row and column operations diagonalize the remaining integer presentation.
# For Smith form, each finalized pivot must also divide its entire trailing block.
function _integer_diagonal!(matrix::Matrix{BigInt}; smith::Bool)
    rows, columns = size(matrix)
    diagonal = BigInt[]
    for k in 1:min(rows, columns)
        block = view(matrix, k:rows, k:columns)
        first_nonzero = findfirst(!iszero, block)
        isnothing(first_nonzero) && break
        i, j = Tuple(first_nonzero) .+ (k - 1)
        if i != k
            matrix[[k, i], :] = matrix[[i, k], :]
        end
        if j != k
            matrix[:, [k, j]] = matrix[:, [j, k]]
        end
        while true
            # A nonzero remainder replaces the pivot by a smaller absolute value.
            i = findnext(r -> !iszero(matrix[r, k]), 1:rows, k + 1)
            if !isnothing(i)
                quotient = div(matrix[i, k], matrix[k, k])
                for col in k:columns
                    matrix[i, col] -= quotient * matrix[k, col]
                end
                if !iszero(matrix[i, k])
                    matrix[[k, i], :] = matrix[[i, k], :]
                end
                continue
            end
            j = findnext(c -> !iszero(matrix[k, c]), 1:columns, k + 1)
            if !isnothing(j)
                quotient = div(matrix[k, j], matrix[k, k])
                for row in k:rows
                    matrix[row, j] -= quotient * matrix[row, k]
                end
                if !iszero(matrix[k, j])
                    matrix[:, [k, j]] = matrix[:, [j, k]]
                end
                continue
            end
            if smith
                offending = findfirst(x -> !iszero(rem(x, matrix[k, k])), block)
                if !isnothing(offending)
                    # Bring the offending entry into the pivot row to trigger Euclid again.
                    row = k - 1 + offending[1]
                    for col in k:columns
                        matrix[k, col] += matrix[row, col]
                    end
                    continue
                end
            end
            push!(diagonal, abs(matrix[k, k]))
            break
        end
    end
    return diagonal
end

# Split integral unit summands while streaming signed boundary columns. The
# input columns are work buffers and may be changed by reduction.
function _integral_columns(row_count, columns; smith::Bool=false)
    pivot_order = zeros(Int, row_count)
    units = Dict{Int,BigInt}[]
    residual = Dict{Int,BigInt}[]
    for column in columns
        _clear_unit_pivots!(column, pivot_order, units)
        isempty(column) && continue
        pivot = 0
        for (row, value) in column
            abs(value) == 1 && row > pivot && (pivot = row)
        end
        if iszero(pivot)
            push!(residual, column)
        else
            if column[pivot] == -1
                for row in keys(column)
                    column[row] = -column[row]
                end
            end
            push!(units, column)
            pivot_order[pivot] = length(units)
        end
    end
    for column in residual
        _clear_unit_pivots!(column, pivot_order, units)
    end
    filter!(!isempty, residual)
    isempty(residual) && return (length(units), BigInt[])
    remaining_rows = sort!(unique([row for column in residual for row in keys(column)]))
    matrix = zeros(BigInt, length(remaining_rows), length(residual))
    for (j, column) in enumerate(residual), (row, value) in column
        matrix[searchsortedfirst(remaining_rows, row), j] = value
    end
    diagonal = _integer_diagonal!(matrix; smith=smith)
    return length(units) + length(diagonal), smith ? filter(>(1), diagonal) : BigInt[]
end

function _integral_simplex_column(simplex, labels, ::Val{N}) where {N}
    column = Dict{Int,BigInt}()
    for k in eachindex(simplex)
        face = ntuple(j -> simplex[j + (j >= k)], N)
        column[labels[face]] = isodd(k) ? big(1) : big(-1)
    end
    return column
end

function _integral_boundary(faces::Vector{NTuple{N,Int}}, cofaces; smith=false) where {N}
    isempty(cofaces) && return (0, BigInt[])
    labels = Dict(face => i for (i, face) in enumerate(faces))
    columns = (_integral_simplex_column(simplex, labels, Val(N)) for simplex in cofaces)
    return _integral_columns(length(faces), columns; smith=smith)
end
