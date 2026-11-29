using TDARipserer
using SparseArrays
using Test

include("../testdatasets.jl")
include("interfacetest.jl")

@testset "Result equal to Rips" begin
    for m in (2, 3)
        for t in (2, 3)
            for data in (projective_plane, [tuple(3 .* rand(5)...) for _ in 1:20])
                rips = Rips(data; threshold=t)
                col1 = EdgeCollapsedRips(rips)
                col2 = EdgeCollapsedRips(data; threshold=t)
                col3 = EdgeCollapsedRips{Int32}(EdgeCollapsedRips(data); threshold=t)
                res_rips = ripserer(rips; modulus=m, dim_max=2)
                res_col1 = ripserer(col1; modulus=m, dim_max=2)
                res_col2 = ripserer(col2; modulus=m, dim_max=2)
                res_col3 = ripserer(col3; modulus=m, dim_max=2)

                ne_rips = length(TDARipserer.edges(rips))
                ne_col1 = length(TDARipserer.edges(col1))
                ne_col2 = length(TDARipserer.edges(col2))
                ne_col3 = length(TDARipserer.edges(col3))

                @test TDARipserer.simplex_type(col3, 2) == Simplex{2,eltype(rips.adj),Int32}

                @test ne_rips > ne_col1
                @test ne_col1 == ne_col2 == ne_col3
                @test res_rips == res_col1 == res_col2 == res_col3
            end
        end
    end
end

@testset "Interface" begin
    test_filtration(EdgeCollapsedRips, projective_plane; modulus=3)
end


@testset "Large automatic forward collapse preserves the weighted graph" begin
    for n in (4097, 8193)
        stride = (n - 1) ÷ 16
        rows = collect(1:n)
        cols = copy(rows)
        grades = Float32[-1 - mod(i, 3) for i in 1:n]
        for first in 1:stride
            ids = first:stride:(n - 1)
            for v in ids, u in ids
                u < v || continue
                push!(rows, u, v)
                push!(cols, v, u)
                weight = 1f0 + mod(u + 2v, 4)
                push!(grades, weight, weight)
            end
        end
        D = sparse(rows, cols, grades, n, n)
        for passes in (1, 3)
            expected = EdgeCollapsedRips{Int32}(D; threshold=4f0, backend=:sparse, passes)
            actual = EdgeCollapsedRips{Int32}(D; threshold=4f0, passes)
            @test actual.adj.colptr == expected.adj.colptr
            @test rowvals(actual.adj) == rowvals(expected.adj)
            @test nonzeros(actual.adj) == nonzeros(expected.adj)
            @test threshold(actual) == threshold(expected)
        end
    end
end
