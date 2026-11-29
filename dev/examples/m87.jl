# # How long does the ring last?
#
# Start with the brightest pixels in the Event Horizon Telescope image of M87*.
# As the brightness threshold falls, the bright crescent closes around a dark
# region. It eventually fills in, and the corresponding loop disappears.
#
# This example uses the 240 × 240 square crop bundled with the documentation.
# Image by the [EHT Collaboration](https://www.eso.org/public/images/eso1907a/),
# [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The threshold
# panels use a false-color palette.
#
# With the documentation environment instantiated, run
# `julia --project=docs docs/src/examples/m87.jl m87-thresholds.png` from the checkout root.
# FileIO and ImageIO read the JPEG, ImageCore supplies Gray, and Plots renders the panels.

using TDARipserer
using FileIO: load
using ImageCore: Gray
using Plots

photo = load(joinpath(@__DIR__, "../assets/data/240px-Black_hole_-_Messier_87_crop_max_res.jpg"))
brightness = round.(Int, 255 .* Float64.(Gray.(photo)))

# Cubical persistence uses a vertex lower-star filtration. Negate the brightness
# to add vertices from brightest to darkest. An edge or square enters when all
# of its vertices qualify. Request homology representatives to obtain a cycle that
# can be drawn on the image. The cutoff retains intervals longer than 25 levels
# on the 0–255 brightness scale.

_, h1 = ripserer(Cubical(-brightness); reps=true, alg=:homology, cutoff=25)
ring = only(h1)
closes_at = -birth(ring)
fills_at = -death(ring)
(closes_at=closes_at, fills_at=fills_at, lifetime=persistence(ring))

# The bright region encloses a loop at level 66. The class is present while
# `27 < threshold ≤ 66`, and disappears at level 27. This interval describes
# the measured pixels in this crop. The displayed edge chain is one
# representative of its homology class.

@assert (closes_at, fills_at) == (66, 27) # hide
edges = [TDARipserer.vertices(TDARipserer.simplex(term))
         for term in representative(ring)]
xs = Float64[]
ys = Float64[]
for (a, b) in edges
    append!(xs, (a[2], b[2], NaN))
    append!(ys, (a[1], b[1], NaN))
end

function threshold_panel(level, title)
    mask = ifelse.(brightness .>= level, 0.24 .+ 0.76 .* brightness ./ 255, 0.0)
    heatmap(
        mask; title, yflip=true, aspect_ratio=:equal, framestyle=:none, colorbar=false,
        xlims=(0.5, 240.5), ylims=(0.5, 240.5), clims=(0, 1),
        c=cgrad(["#161022", "#794971", "#e6aa81", "#fff1ba"]),
    )
end

original = plot(photo; title="EHT image", framestyle=:none, aspect_ratio=:equal)
before = threshold_panel(88, "88  ·  Open")
during = threshold_panel(50, "50  ·  Cycle alive")
plot!(during, xs, ys; linewidth=2, color="#a9f9e7", label=false)
after = threshold_panel(27, "27  ·  Filled")

fig = plot(
    original, before, during, after; layout=(1, 4), size=(1060, 285),
    background_color="#21192d", foreground_color="#f9f2ff", titlefontsize=12,
)
fig

# For the compact image calculation above, we kept a representative.
# When you need just the diagram at scale, compare it against the specialized
# 2D backend without requesting representatives.

fast_h1 = ripserer(Cubical(-brightness); alg=:cubical_union_find, cutoff=25)[2]
@assert fast_h1 == h1

# Try the [longer cubical walkthrough](cubical.md) for examples of H₀ on a signal
# and the difference between a cohomology representative and a cycle.

if abspath(PROGRAM_FILE) == (@__FILE__) && length(ARGS) == 1 # hide
    savefig(fig, only(ARGS)) # hide
end # hide
