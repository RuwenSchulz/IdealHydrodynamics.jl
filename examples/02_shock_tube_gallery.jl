#!/usr/bin/env julia
# 02_shock_tube_gallery.jl: five relativistic Riemann problems against their exact solutions.
#
#   julia --project=examples examples/02_shock_tube_gallery.jl
#
# The problems cover every wave pattern, from the shock tube of Sod to two streams that collide at
# W = 22. Writes examples/figures/02_gallery.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "plot_style.jl"))

const Γ = 5/3
sys = SRHD(Γ)

# name, left (n, p, v), right (n, p, v), final time
problems = [
    ("Sod",                       (1.0, 1.0,   0.0),   (0.125, 0.1,  0.0),   0.35),
    ("blast wave",                (1.0, 1.0e3, 0.0),   (1.0,   1.0,  0.0),   0.10),
    ("collision at v = ±0.9",     (1.0, 1.0,   0.9),   (1.0,   1.0, -0.9),   0.20),
    ("two rarefactions",          (1.0, 1.0,  -0.9),   (1.0,   1.0,  0.9),   0.20),
    ("collision at v = ±0.999",   (1.0, 1.0,   0.999), (1.0,   1.0, -0.999), 0.15),
]

grid = Grid(800)
waves(ex) = (ex.left_is_shock ? "S" : "R") * " C " * (ex.right_is_shock ? "S" : "R")
logscale(y, lab) = lab == L"p" && maximum(y) / minimum(y) > 100 ? :log10 : :identity

@printf("%-26s %6s %10s %10s %10s %9s\n", "problem", "waves", "exact p*", "exact v*", "L1(p)", "safeguard")
panels = []
for (name, L, R, tend) in problems
    r = simulate(sys, grid, riemann_ic(sys, grid, L, R);
                 solver = hllc_flux, integrator = :ssprk2, limiter = :mc, CFL = 0.3, t_final = tend)
    n, p, v = primitives(sys, r.U)
    ex = solve_riemann_ur(L..., R...; Γ)
    nex, pex, vex = sample_riemann_ur(ex, (grid.x .- 0.5) ./ r.t)
    @printf("%-26s %6s %10.5g %+10.6f %10.2e %9d\n", name, waves(ex), ex.pstar, ex.vstar,
            sum(abs, p .- pex) / sum(abs, pex), r.nfallback + r.nreduce)

    for (y, yex, lab) in ((n, nex, L"n"), (p, pex, L"p"), (v, vex, L"v"))
        pl = plot(grid.x, yex; color = BLACK, label = "exact", ylabel = lab, yscale = logscale(yex, lab),
                  legend = isempty(panels) ? :topright : false,
                  title = lab == L"p" ? "$name,  t = $tend" : "")
        scatter!(pl, thin(grid.x, 4), thin(y, 4); color = BLUE, ms = 2.8, label = "HLLC + mc")
        push!(panels, pl)
    end
end
foreach(pl -> xlabel!(pl, L"x"), panels[end-2:end])
save_panels(joinpath(FIGDIR, "02_gallery.png"), panels...; ncol = 3, width = 440, height = 300)
