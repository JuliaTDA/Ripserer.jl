@info "build started."
using Documenter
using Distances
using Literate
using TDARipserer
using TDAPersistenceDiagrams
ENV["GKSwstype"] = "100"
using Plots
gr()

EXAMPLES_INPUT = joinpath(@__DIR__, "src/examples")
EXAMPLES_OUTPUT = joinpath(@__DIR__, "src/generated")

for example in readdir(EXAMPLES_INPUT; join=true)
    endswith(example, ".jl") || continue
    Literate.markdown(example, EXAMPLES_OUTPUT; documenter=true)
end

makedocs(;
    root=@__DIR__,
    sitename="TDARipserer.jl",
    format=Documenter.HTML(
        # Use clean URLs, unless built as a "local" build;
        ;
        prettyurls=!("local" in ARGS),
        assets=["assets/favicon.ico"],
        edit_link="master",
    ),
    pages=[
        "Home" => "index.md",
        "How long does the ring last?" => "generated/m87.md",
        "Usage Guide" => "generated/basics.md",
        "API" => "api.md",
        "Differentiable persistence" => "differentiable.md",
        "P2 workflows" => "p2_workflows.md",
        "Witness and dynamic persistence" => "dynamic.md",
        "Examples" =>
            ["generated/stability.md", "generated/cocycles.md", "generated/cubical.md"],
        "Benchmarks" => "benchmarks.md",
        "Related Julia Packages" => "related-work.md",
        "Acknowledgements and References" => "references.md",
    ],
    doctest=false, # Doctests are run as part of testing -- no need to run them twice.
)

deploydocs(; repo="github.com/JuliaTDA/Ripserer.jl.git")
