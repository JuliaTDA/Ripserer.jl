@setup_workload begin
    let
        grid = reshape([sin(i) + cos(i ÷ 11) for i in 1:21^3], 21, 21, 21)
        quantized = floor.(128 .+ 24 .* grid)
        normalized = quantized ./ 255
        palette = quantized ./ 317
        small = grid[1:3, 1:3, 1:3]
        @compile_workload begin
            for T in (Float32, Float64)
                volume = T.(grid)
                ripserer(Cubical, T.(small); alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical, volume; alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical(volume); alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical, T.(quantized); alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical, T.(normalized); alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical, T.(palette); alg=:cubical_union_find, dim_max=2)
            end
        end
    end
end
