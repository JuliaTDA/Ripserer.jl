using Test
using TDARipserer

const PH = TDARipserer
const square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

@test_throws ArgumentError ripserer(square; alg=:cuda_cohomology)

using CUDA

CUDA.functional(true) || error("The CUDA parity tests require a functional GPU")
CUDA.allowscalar(false)

cell_key(cell) = (index(cell), birth(cell))
cell_key(::Nothing) = nothing
bar_key(bar) = (birth(bar), death(bar), cell_key(birth_simplex(bar)), cell_key(death_simplex(bar)))
representative_key(cell::PH.AbstractCell) = index(cell)
representative_key(c::PH.ChainElement) = (index(simplex(c)), Int(coefficient(c)))
cocycle_key(bar) = Set(representative_key.(representative(bar)))

function check_diagrams(actual, expected; reps=false)
    @test length(actual) == length(expected)
    for (diagram, reference) in zip(actual, expected)
        @test dim(diagram) == dim(reference)
        @test threshold(diagram) == threshold(reference)
        @test diagram.filtration === reference.filtration
        @test length(diagram) == length(reference)
        @test Set(bar_key.(diagram)) == Set(bar_key.(reference))
        if reps
            @test Dict(bar_key(b) => cocycle_key(b) for b in diagram) ==
                Dict(bar_key(b) => cocycle_key(b) for b in reference)
        end
    end
end

@testset "CUDA Rips" begin
    gpu = ripserer(square; alg=:cuda_cohomology)
    @test only([(birth(b), death(b)) for b in gpu[2]]) == (1.0, sqrt(2.0))
    for filtration in (Rips(square), Rips(square; sparse=true, threshold=1.0))
        for cutoff in (-1, 0, 1), reps in (false, true)
            check_diagrams(ripserer(filtration; alg=:cuda_cohomology, cutoff, reps),
                ripserer(filtration; cutoff, reps); reps)
        end
    end

    # The boundary of the four-dimensional cross-polytope has one H₃ class.
    D = Float32[i == j ? 0 : (cld(i, 2) == cld(j, 2) ? 2 : 1) for i in 1:8, j in 1:8]
    for filtration in (Rips(D), Rips(D; sparse=true), EdgeCollapsedRips(Rips(D)))
        result = ripserer(filtration; alg=:cuda_cohomology, dim_max=3)
        reference = ripserer(filtration; dim_max=3)
        check_diagrams(result, reference)
        check_diagrams(ripserer(filtration; alg=:parallel_cohomology, dim_max=3), reference)
        @test only([(birth(b), death(b)) for b in result[4]]) == (1.0, 2.0)
    end

    weighted = [-2.0 -1 1 3; -1 -2 2 2; 1 2 0 1; 3 2 1 0]
    for sparse in (false, true)
        filtration = Rips(weighted; sparse, threshold=2.0)
        check_diagrams(ripserer(filtration; alg=:cuda_cohomology, dim_max=2, cutoff=-1),
            ripserer(filtration; dim_max=2, cutoff=-1))
    end
    @test_throws ArgumentError ripserer(square; alg=:cuda_cohomology, modulus=3)
    @test_throws ArgumentError ripserer(square; alg=:cuda_cohomology, implicit=false)
end

@testset "CUDA cubical" begin
    image = [1.0 0 0; 0 2 0; 0 0 0]
    volume = fill(UInt8(1), 3, 3, 3)
    volume[2, 2, 2] = 2
    @test only([(birth(b), death(b)) for b in
        ripserer(Cubical, image; alg=:cuda_cohomology)[2]]) == (1.0, 2.0)
    @test only([(birth(b), death(b)) for b in
        ripserer(Cubical, volume; alg=:cuda_cohomology, dim_max=2)[3]]) == (1.0, 2.0)

    for filtration in (Cubical(image), Cubical(volume), Cubical(volume; threshold=1),
                       Cubical(reshape(image, 1, 3, 3)))
        for dim_max in (0, 2), cutoff in (-1, 0)
            check_diagrams(ripserer(filtration; alg=:cuda_cohomology, dim_max, cutoff),
                ripserer(filtration; dim_max, cutoff))
        end
    end
    @test_throws ArgumentError ripserer(Cubical, [1, 2, 3]; alg=:cuda_cohomology)
end

struct SmallBatches{D}
    discover::D
end
(b::SmallBatches)(filtration, columns) = b.discover(filtration, columns)
PH._apparent_batch_size(::SmallBatches, count) = min(2, count)

@testset "CUDA apparent pairs across batches" begin
    ext = Base.get_extension(PH, :TDARipsererCUDAExt)
    filtration = Rips(NTuple{3,Float64}[(i, j, k) for i in 1:2 for j in 1:2 for k in 1:2])
    result = ext.with_device_data(filtration.adj) do graph
        discover = SmallBatches(ext.CUDAApparentPairs(graph))
        PH._cohomology(filtration, -1, false, Mod{2}, 3, false, true, false;
            discover_apparent=discover)
    end
    check_diagrams(result, ripserer(filtration; dim_max=3, cutoff=-1))
end
