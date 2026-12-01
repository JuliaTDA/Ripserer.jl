# Run from the repository root with JULIA_NUM_THREADS=1 julia --project benchmark/planar_rips_h1.jl
using TDARipserer, Random, Printf

function exact_reference(points)
    sites = unique([(Rational{BigInt}(x), Rational{BigInt}(y)) for (x, y) in points])
    distances = [(x[1] - y[1])^2 + (x[2] - y[2])^2 for x in sites, y in sites]
    grades = sort!(unique(vec(distances)))
    ranks = [searchsortedfirst(grades, d) - 1 for d in distances]
    diagram = ripserer(ranks; threshold=length(grades) - 1)[2]
    return sort!([(grades[1 + Int(birth(bar))], grades[1 + Int(death(bar))]) for bar in diagram])
end

function previous_default(input)
    points, scale = TDARipserer._planar_lattice(input)
    pairs = TDARipserer._planar_convex_pairs(points)
    isnothing(pairs) && (pairs = TDARipserer._planar_general_pairs(points))
    scale_squared = scale^2
    return [(big(a)//scale_squared, big(b)//scale_squared) for (a, b) in pairs]
end

function measure(f, expected)
    @assert f() == expected
    samples = map(1:3) do _
        GC.gc()
        sample = @timed f()
        @assert sample.value == expected
        return sample
    end
    sample = sort!(samples; by=s -> s.time)[2]
    return sample.time, sample.bytes
end

function compare_cloud(label, points)
    expected = exact_reference(points)
    paths = (
        :reference => () -> exact_reference(points),
        :previous_default => () -> previous_default(points),
        :auto => () -> planar_rips_h1(points; backend=:auto, squared=true),
        :real => () -> planar_rips_h1(points; backend=:real, squared=true),
        :subquadratic => () -> planar_rips_h1(points; backend=:subquadratic, squared=true),
    )
    for (name, perform) in paths
        time, bytes = measure(perform, expected)
        @printf(
            "%s,%d,%d,%s,%.3f,%.3f\n",
            label, length(points), length(expected), name, 1e3 * time, bytes / 2.0^20
        )
        flush(stdout)
    end
end

function benchmark_planar_h1()
    rng = MersenneTwister(25031)
    println("cloud,points,positive_bars,backend,milliseconds,allocated_MiB")
    for side in (8, 16)
        compare_cloud("grid", [(x, y) for x in 1:side for y in 1:side])
    end
    for n in (16, 24)
        compare_cloud("contour", [(cospi(2i/n), 0.85sinpi(2i/n)) for i in 1:n])
    end
    for n in (64, 144)
        compare_cloud("irregular", [(rand(rng), rand(rng)) for _ in 1:n])
    end
    return nothing
end

benchmark_planar_h1()
