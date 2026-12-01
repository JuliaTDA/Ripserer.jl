using SafeTestsets
using Test

@safetestset "primefield" begin
    include("base/primefield.jl")
end
@safetestset "simplex" begin
    include("base/simplex.jl")
end
@safetestset "chainelement" begin
    include("base/chainelement.jl")
end
@safetestset "chain" begin
    include("base/chain.jl")
end
@safetestset "plotting" begin
    include("base/plotting.jl")
end

@safetestset "reducedmatrix" begin
    include("computation/reducedmatrix.jl")
end
@safetestset "zerodimensional" begin
    include("computation/zerodimensional.jl")
end
@safetestset "reduced Rips" begin
    include("computation/reduced_rips.jl")
end
@safetestset "implicit planar Rips H₁" begin
    include("computation/planar_subquadratic_h1.jl")
end
@safetestset "planar Rips H₁" begin
    include("computation/planar_rips_h1.jl")
    include("computation/planar_convex_h1.jl")
end
if VERSION >= v"1.10" && !isnothing(Base.find_package("AbstractAlgebra"))
    @safetestset "planar one-loop types" begin
        include("computation/planar_one_loop_type.jl")
    end
end
@safetestset "planar Rips H₂" begin
    include("computation/planar_rips_h2.jl")
    include("computation/planar_h2_integral.jl")
end
@safetestset "planar Moore types" begin
    include("computation/planar_moore_type.jl")
end
@safetestset "planar wedge types" begin
    include("computation/planar_wedge_type.jl")
    include("computation/planar_small_wedge_type.jl")
end
@safetestset "concentric planar wedges and homology" begin
    include("computation/planar_concentric.jl")
end
@safetestset "marked planar wedge types" begin
    include("computation/planar_marked_wedge_type.jl")
end
@safetestset "planar row paths" begin
    include("computation/planar_row_path.jl")
end
@safetestset "planar edge links" begin
    include("computation/planar_edge_link.jl")
end
@safetestset "planar H₂ generator intervals" begin
    include("computation/planar_h2_generators.jl")
end
@safetestset "zigzag" begin
    include("computation/zigzag.jl")
end
@safetestset "vineyards" begin
    include("computation/vineyards.jl")
end

@safetestset "rips" begin
    include("filtrations/rips.jl")
end
@safetestset "cubical" begin
    include("filtrations/cubical.jl")
end
@safetestset "custom" begin
    include("filtrations/custom.jl")
end
@safetestset "alpha" begin
    include("filtrations/alpha.jl")
end
@safetestset "edgecollapse" begin
    include("filtrations/edgecollapse.jl")
end
@safetestset "fast backends" begin
    include("computation/fast_backends.jl")
end
@safetestset "witness" begin
    include("filtrations/witness.jl")
end
@safetestset "new filtrations" begin
    include("filtrations/newfiltrations.jl")
end

@safetestset "cycles" begin
    include("extra/cycles.jl")
end
@safetestset "circularcoordinates" begin
    include("extra/circularcoordinates.jl")
end
@safetestset "mlj" begin
    include("extra/mlj.jl")
end

@safetestset "differentiable persistence forward" begin
    include("extra/differentiable_forward.jl")
end

@safetestset "P2 workflows" begin
    include("extra/p2_workflows.jl")
end

if VERSION>=v"1.9"
    @safetestset "P2 optional extensions" begin
        include("extra/p2_extensions.jl")
    end
end

@safetestset "aqua" begin
    include("aqua.jl")
end
@safetestset "doctests" begin
    include("doctests.jl")
end
