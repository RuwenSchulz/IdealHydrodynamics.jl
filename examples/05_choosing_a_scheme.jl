#!/usr/bin/env julia
# 05_choosing_a_scheme.jl: accuracy against cost for the limiters, solvers and integrators.
#
#   julia --project=examples examples/05_choosing_a_scheme.jl
#
# Every run solves the shock tube of Sod and is compared with the exact solution. The errors are
# deterministic, the wall times depend on the machine and its load. Takes about a minute.
# Writes examples/figures/05_schemes.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "plot_style.jl"))

const Γ = 5/3
const L, R, TEND = (1.0, 1.0, 0.0), (0.125, 0.1, 0.0), 0.35
sys = SRHD(Γ)
ex  = solve_riemann_ur(L..., R...; Γ)

"L1 error of p and the shorter wall time of two runs."
function score(Nx; solver = hllc_flux, limiter = :mc, integrator = :ssprk2,
               limiter_space = :characteristic)
    g = Grid(Nx); U0 = riemann_ic(sys, g, L, R)
    run() = simulate(sys, g, U0; solver, limiter, integrator, limiter_space, CFL = 0.4, t_final = TEND)
    r = run()
    wall = minimum(@elapsed(run()) for _ in 1:2)
    _, p, _ = primitives(sys, r.U)
    pex = sample_riemann_ur(ex, (g.x .- 0.5) ./ r.t)[2]
    return sum(abs, p .- pex) / sum(abs, pex), wall
end

# ---- solvers, limiters and integrators at Nx = 800 ----------------------------------------------
println("Nx = 800, L1 error of p (wall time in ms)\n")
@printf("%-14s", "")
for lim in LIMITERS; @printf("%20s", lim); end
println()
for (name, sv) in (("Rusanov", rusanov_flux), ("HLL", hll_flux), ("HLLC", hllc_flux)),
    integ in (:ssprk2, :ssprk3)
    @printf("%-14s", "$name $integ")
    for lim in LIMITERS
        e, w = score(800; solver = sv, limiter = lim, integrator = integ)
        @printf("%11.2e (%5.1f)", e, 1e3w)
    end
    println()
end
e1, w1 = score(800; limiter_space = :primitive)
e2, w2 = score(800)
@printf("\nHLLC + mc, limited in primitive variables       %.2e (%.1f ms)\n", e1, 1e3w1)
@printf("HLLC + mc, limited in characteristic variables  %.2e (%.1f ms)\n", e2, 1e3w2)

# ---- convergence ----------------------------------------------------------------------------
Nxs = [200, 400, 800, 1600, 3200, 6400]
println("\nHLLC, SSPRK2: L1 error of p against the number of cells")
@printf("%-9s", "Nx"); foreach(N -> @printf("%10d", N), Nxs); println()
res = Dict()
for lim in LIMITERS
    res[lim] = [score(N; limiter = lim) for N in Nxs]
    @printf("%-9s", lim); foreach(r -> @printf("%10.2e", r[1]), res[lim]); println()
end
k = findfirst(r -> r[1] < res[:mc][2][1], res[:none])
println(k === nothing ?
    "\nThe first-order scheme does not reach the error of mc at Nx = 400 on any of these grids." :
    "\nThe first-order scheme needs Nx = $(Nxs[k]) for the error of mc at Nx = 400.")

# ---- figure ---------------------------------------------------------------------------------
style = Dict(:none => (BLACK, :circle), :minmod => (GOLD, :diamond),
             :vanleer => (PURPLE, :utriangle), :mc => (BLUE, :rect))
a = plot(; xscale = :log10, yscale = :log10, xlabel = "cells", ylabel = L"L_1" * " error of " * L"p",
         legend = :bottomleft, xticks = (Nxs, string.(Nxs)))
b = plot(; xscale = :log10, yscale = :log10, xlabel = "wall time [s]", ylabel = L"L_1" * " error of " * L"p",
         legend = false)
for lim in LIMITERS
    c, m = style[lim]
    plot!(a, Nxs, first.(res[lim]); color = c, marker = m, ms = 6, label = String(lim))
    plot!(b, last.(res[lim]), first.(res[lim]); color = c, marker = m, ms = 6)
end
save_panels(joinpath(FIGDIR, "05_schemes.png"), a, b)
