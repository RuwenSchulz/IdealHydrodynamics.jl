#!/usr/bin/env julia
# 02_shock_tube_gallery.jl — the five canonical 1-D relativistic Riemann problems, each solved and
# each overlaid on its EXACT solution.  This is the example to look at first: it exercises every
# wave configuration the solver has to handle, from a textbook Sod to an ultrarelativistic
# collision at W = 22, and it shows what the numbers look like next to the analytic answer.
#
#   julia --project=examples examples/02_shock_tube_gallery.jl
#
# Writes examples/figures/gallery.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_ur.jl")); using .ExactRiemannUR

ENV["GKSwstype"] = "100"
using Plots
gr(); default(framestyle = :box, grid = true, lw = 2, dpi = 150, legend = :best,
              titlefontsize = 10, guidefontsize = 9, legendfontsize = 7,
              left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)

const Γ = 5/3
sys = SRHD(Γ)

# name, left (n,p,v), right (n,p,v), final time
const PROBLEMS = (
    ("Sod  —  rarefaction | contact | shock",  (1.0, 1.0,   0.0),   (0.125, 0.1, 0.0),   0.35),
    ("blast  —  pressure ratio 10³",           (1.0, 1.0e3, 0.0),   (1.0,   1.0, 0.0),   0.10),
    ("collision  —  v = ±0.9, two shocks",     (1.0, 1.0,   0.9),   (1.0,   1.0, -0.9),  0.20),
    ("double rarefaction  —  v = ∓0.9",        (1.0, 1.0,  -0.9),   (1.0,   1.0,  0.9),  0.20),
    ("ultrarelativistic  —  v = ±0.999, W=22", (1.0, 1.0,   0.999), (1.0,   1.0, -0.999), 0.15),
)

const NX = 800
l1(a, b) = sum(abs.(a .- b)) / length(a) / max(sum(abs.(b)) / length(b), 1e-300)

@printf("%-42s %11s %11s %11s %8s %6s\n",
        "problem", "exact p*", "exact v*", "L1(p)", "waves", "f.back")
println("-"^96)

panels = Any[]
for (name, L, R, tend) in PROBLEMS
    grid = Grid(NX)
    r = simulate(sys, grid, riemann_ic(sys, grid, L, R);
                 solver = hllc_flux, integrator = :ssprk2, limiter = :mc,
                 CFL = 0.3, t_final = tend)
    n, p, v = primitives(sys, r.U)

    ex = solve_riemann_ur(L..., R...; Γ)
    nex, pex, vex = sample_riemann_ur(ex, (grid.x .- 0.5) ./ r.t)

    @printf("%-42s %11.5g %+11.6f %11.3e %8s %6d\n", name, ex.pstar, ex.vstar, l1(p, pex),
            (ex.left_is_shock ? "S" : "R") * "|C|" * (ex.right_is_shock ? "S" : "R"), r.nfallback)

    ttl = split(name, "  —  ")[1]
    pp = plot(grid.x, pex; label = "exact", color = :black, lw = 2.4,
              xlabel = "x", ylabel = "p", title = "$ttl   (t = $tend)",
              yscale = maximum(pex) / max(minimum(pex), 1e-30) > 50 ? :log10 : :identity)
    plot!(pp, grid.x, p; label = "HLLC + mc, Nx=$NX", color = :firebrick, ls = :dash, lw = 1.6)
    pv = plot(grid.x, vex; label = "exact", color = :black, lw = 2.4,
              xlabel = "x", ylabel = "v", title = "velocity")
    plot!(pv, grid.x, v; label = "numerics", color = :steelblue, ls = :dash, lw = 1.6)
    push!(panels, pp); push!(panels, pv)
end

FIG = joinpath(@__DIR__, "figures"); isdir(FIG) || mkpath(FIG)
savefig(plot(panels...; layout = (length(PROBLEMS), 2), size = (1150, 300 * length(PROBLEMS))),
        joinpath(FIG, "gallery.png"))
println("\nwrote examples/figures/gallery.png")
