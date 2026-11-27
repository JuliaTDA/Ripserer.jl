@setup_workload begin
    let
        grid = reshape([sin(i) + cos(i ÷ 11) for i in 1:21^3], 21, 21, 21)
        quantized = floor.(128 .+ 24 .* grid)
        @compile_workload begin
            options, _ = _unpack_kwargs(; alg=:cubical_union_find, dim_max=2)
            for T in (Float32, Float64)
                volume = T.(grid)
                ripserer(Cubical, volume; alg=:cubical_union_find, dim_max=2)
                ripserer(Cubical, T.(quantized); alg=:cubical_union_find, dim_max=2)
                # Exercise the large-volume kernels on a small working grid.
                _ranked_cubical(volume, options, T(Inf), true, Val(false))
                _ranked_cubical(volume, options, T(Inf), true, Val(true))
            end
        end
    end
end
