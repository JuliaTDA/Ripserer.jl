# Run from the package directory: julia --project=. benchmark/sirup.jl
using Random
using TDARipserer

function measure(prepare, operation; repeats=5)
    operation(prepare())
    samples = map(1:repeats) do _
        input = prepare()
        GC.gc()
        trial = @timed operation(input)
        (trial.time, trial.bytes)
    end
    return minimum(first, samples), minimum(last, samples)
end

function run_sirup_benchmark(; n=180, seed=67)
    rng = MersenneTwister(seed)
    points = [rand(rng, 2) for _ in 1:n]
    full = Vineyard(Rips(points; threshold=0.20))
    removal_order = randperm(rng, n)
    println("seed=", seed, " observations=", n, " original_simplices=", length(full.simplices))
    println("requested_fraction,removed_observations,removed_simplices,removed_simplex_fraction,sirup_seconds,fresh_seconds,sirup_bytes,fresh_bytes,sirup_additions,fresh_additions")
    for fraction in (0.01, 0.05, 0.10, 0.25, 0.50)
        labels = removal_order[1:round(Int, fraction * n)]
        removed = Set(labels)
        surviving = [s => full.values[s] for s in full.simplices if !any(in(removed), s)]
        prune! = state -> remove_observations!(state, labels)
        retained = prune!(deepcopy(full))
        rebuilt = Vineyard(surviving)
        @assert retained.simplices == rebuilt.simplices
        @assert Set(keys(retained.vine_ids)) == Set(keys(rebuilt.vine_ids))

        # The starting state is already available to SiRUP. Copying it and
        # identifying the reference input are setup shared by all repetitions.
        prune_seconds, prune_bytes = measure(() -> deepcopy(full), prune!)
        fresh_seconds, fresh_bytes = measure(() -> surviving, Vineyard)
        removed_cells = length(full.simplices) - length(retained.simplices)
        println(join((fraction, length(labels), removed_cells,
            removed_cells / length(full.simplices), prune_seconds, fresh_seconds,
            prune_bytes, fresh_bytes, retained.column_additions - full.column_additions,
            rebuilt.column_additions), ','))
    end
end

run_sirup_benchmark()
