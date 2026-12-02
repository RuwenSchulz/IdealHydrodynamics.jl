#!/usr/bin/env julia
# make_animation.jl: the animation at the top of the README.
#
#   julia --project=examples docs/make_animation.jl
#
# Two blast waves run into each other. Writes docs/figures/blast_waves.gif.

using IdealHydrodynamics, StaticArrays, Printf
include(joinpath(@__DIR__, "..", "examples", "plot_style.jl"))

sys  = SRHD(5/3)
grid = Grid(1200)
U0 = Matrix{Float64}(undef, 3, grid.Nx)
for i in 1:grid.Nx
    x = grid.x[i]
    p = x < 0.1 ? 1000.0 : x > 0.9 ? 100.0 : 0.01
    U0[:, i] .= prim2cons(sys, SVector(1.0, p, 0.0))
end

times = collect(range(0, 0.8; length = 161))
r = simulate(sys, grid, U0; solver = hllc_flux, t_final = last(times), snapshot_times = times)
@printf("%d snapshots, %d steps, safeguard %d + %d\n", length(r.snapshots), r.steps, r.nfallback, r.nreduce)

ts = first.(r.snapshots)
prims = [primitives(sys, U) for (_, U) in r.snapshots]
lgn = reduce(hcat, (log10.(q[1]) for q in prims))          # log10 n[x, t]
clim = extrema(lgn)

function frame(j)
    shown = copy(lgn); shown[:, j+1:end] .= NaN
    a = heatmap(grid.x, ts, shown'; color = :viridis, clims = clim, xlims = (0, 1), ylims = (0, last(ts)),
                xlabel = L"x", ylabel = L"t", colorbar_title = L"\log_{10} n", colorbar_titlefontsize = 15,
                background_color_inside = :white)
    hline!(a, [ts[j]]; color = :white, lw = 1.2, label = "")
    n, p, v = prims[j]
    b = plot(grid.x, p; color = BLUE, yscale = :log10, ylims = (3e-3, 3e3), xlims = (0, 1),
             xlabel = L"x", label = L"p", legend = :top, legend_column = 3,
             title = @sprintf("t = %.3f", ts[j]))
    plot!(b, grid.x, n; color = GOLD, label = L"n")
    plot!(b, grid.x, 1 ./ sqrt.(1 .- v .^ 2); color = PURPLE, label = L"W")
    return plot(a, b; layout = (1, 2), size = (1100, 440), left_margin = 6mm, bottom_margin = 7mm,
                right_margin = 3mm, dpi = 90)
end

mkpath(joinpath(@__DIR__, "figures"))
anim = @animate for j in vcat(1:length(ts), fill(length(ts), 25))       # hold the last frame
    frame(j)
end
gif(anim, joinpath(@__DIR__, "figures", "blast_waves.gif"); fps = 20)
