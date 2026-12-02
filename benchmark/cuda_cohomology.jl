using CUDA
using LinearAlgebra: BLAS
using Printf
using TDARipserer

include("utils.jl")

const PH = TDARipserer
const DATA = joinpath(@__DIR__, "data")
const CUDA_ALG = :cuda_cohomology

barcodes(diagrams) = [sort!([(birth(bar), death(bar)) for bar in diagram]) for diagram in diagrams]

function measure(run, gpu)
    if gpu
        timing = CUDA.@timed run()
        return timing.value, timing.time, timing.cpu_bytes, timing.gpu_bytes
    end
    timing = @timed run()
    return timing.value, timing.time, timing.bytes, 0
end

function compare(label, stage, paths, signature, repeats)
    expected = signature(first(paths).second())
    for (_, run) in paths
        signature(run()) == expected || error("Warm-up output mismatch in $label/$stage")
    end
    for sample in 1:repeats
        order = isodd(sample) ? paths : reverse(paths)
        for (algorithm, run) in order
            GC.gc()
            value, seconds, host_bytes, device_bytes = measure(run, algorithm === CUDA_ALG)
            signature(value) == expected || error("Output mismatch in $label/$stage/$algorithm")
            @printf("%s,%s,%s,%d,%.6f,%d,%d\n",
                label, stage, algorithm, sample, 1e3 * seconds, host_bytes, device_bytes)
            flush(stdout)
        end
    end
end

function apparent_columns(filtration, dimension)
    field = Mod{2}
    _, reduce, skip = PH.zeroth_intervals(filtration, 0, false, field, false)
    matrix = PH.CoboundaryMatrix{true}(field, filtration, reduce, skip)
    for _ in 1:(dimension - 1)
        PH.compute_intervals!(matrix, 0, false, false)
        matrix = PH.next_matrix(matrix, false)
    end
    return matrix.columns_to_reduce
end

function compare_apparent(label, filtration, dimension, host, repeats)
    columns = apparent_columns(filtration, dimension)
    ext = Base.get_extension(PH, :TDARipsererCUDAExt)
    stage = "apparent_H$(dimension)_$(length(columns))"
    paths = (
        :cpu_discovery => () -> PH._discover_apparent_pairs(filtration, columns),
        CUDA_ALG => () -> ext.with_device_data(host) do graph
            discover = ext.CUDAApparentPairs(graph)
            batch_size = PH._apparent_batch_size(discover, length(columns))
            return mapreduce(vcat, 1:batch_size:length(columns)) do lo
                discover(filtration, view(columns, lo:min(lo + batch_size - 1, length(columns))))
            end
        end,
    )
    compare(label, stage, paths, identity, repeats)
end

function rips_case(filename, n, dimension, radius, repeats; layout=:dense, probe=false)
    name = first(splitext(filename))
    label = "$(name)_$(n)_$(layout)"
    points = load_points(joinpath(DATA, filename), Float64)[1:n]
    input = if layout === :sparse
        Rips(points; threshold=radius, radius_graph=true).adj
    else
        Float32.(PH.distances(points))
    end
    filtration_type = layout === :collapsed ? EdgeCollapsedRips : Rips
    algorithms = layout === :dense ?
        (:cohomology, :parallel_cohomology, :redzed, CUDA_ALG) :
        (:cohomology, :parallel_cohomology, CUDA_ALG)
    paths = map(algorithms) do alg
        alg => () -> ripserer(filtration_type, input; alg, dim_max=dimension, threshold=radius)
    end
    compare(label, "full", paths, barcodes, repeats)
    if probe
        filtration = filtration_type(input; threshold=radius)
        compare_apparent(label, filtration, dimension, filtration.adj, repeats)
    end
end

function cubical_case(filename, side, dimension, repeats; probe=false)
    data = load_dipha(joinpath(DATA, filename))
    label = "$(first(splitext(filename)))_$(side)"
    input = copy(view(data, ntuple(_ -> 1:side, ndims(data))...))
    paths = map((:cohomology, :cubical_union_find, CUDA_ALG)) do alg
        alg => () -> ripserer(Cubical, input; alg, dim_max=dimension)
    end
    compare(label, "full", paths, barcodes, repeats)
    if probe
        filtration = Cubical(input)
        compare_apparent(label, filtration, dimension, filtration.cubemap, repeats)
    end
end

function main()
    length(ARGS) <= 1 || error("Usage: julia cuda_cohomology.jl [repeats]")
    repeats = isempty(ARGS) ? 7 : parse(Int, only(ARGS))
    repeats > 0 || error("repeats must be positive")
    CUDA.functional(true) || error("A functional CUDA GPU is required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    println(stderr, "Julia $VERSION, CUDA.jl $(Base.pkgversion(CUDA)), ",
        "$(Threads.nthreads()) Julia thread(s), $(CUDA.name(CUDA.device()))")
    println("case,stage,algorithm,sample,milliseconds,host_allocated_bytes,device_allocated_bytes")

    rips_case("klein500.pts", 128, 2, 1.5f0, repeats)
    rips_case("klein500.pts", 256, 2, 1.5f0, repeats; probe=true)
    rips_case("klein500.pts", 384, 2, 1.5f0, repeats)
    rips_case("o3_1024.pts", 160, 3, 2.2f0, repeats; probe=true)
    rips_case("torus10k.pts", 768, 2, 0.4, repeats; layout=:sparse)
    cubical_case("lena1024.dipha", 128, 1, repeats)
    cubical_case("lena1024.dipha", 256, 1, repeats; probe=true)
    cubical_case("bonsai64.dipha", 24, 2, repeats)
    cubical_case("bonsai64.dipha", 40, 2, repeats)
    rips_case("klein500.pts", 256, 2, 1.5f0, repeats; layout=:collapsed)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
