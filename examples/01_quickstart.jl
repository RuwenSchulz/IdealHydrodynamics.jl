#!/usr/bin/env julia
# 01_quickstart.jl: the relativistic shock tube of Sod, against its exact solution.
#
#   julia --project=examples examples/01_quickstart.jl
#
# Writes examples/figures/01_sod.png.

using IdealHydrodynamics, Printf

sys  = SRHD(5/3)                                     # p = (Γ-1)e
grid = Grid(400)                                     # 400 cells on [0, 1]
U0   = riemann_ic(sys, grid, (1.0, 1.0, 0.0),        # (n, p, v) left of x = 0.5
                             (0.125, 0.1, 0.0))      # (n, p, v) right of it

r = simulate(sys, grid, U0;
             solver     = hllc_flux,                 # rusanov_flux, hll_flux, hllc_flux
             integrator = :ssprk2,                   # :euler, :ssprk2, :ssprk3
             limiter    = :mc,                       # :none, :minmod, :mc, :vanleer
             CFL        = 0.4,
             t_final    = 0.35)

n, p, v = primitives(sys, r.U)

# ---- what came out --------------------------------------------------------------------------
include(joinpath(@__DIR__, "plot_style.jl"))
ex = solve_riemann_ur(1.0, 1.0, 0.0, 0.125, 0.1, 0.0; Γ = sys.Γ)
nex, pex, vex = sample_riemann_ur(ex, (grid.x .- 0.5) ./ r.t)

i = round(Int, 0.6 * grid.Nx)                        # a cell between the contact and the shock
@printf("%s on %s\n", sys, grid)
@printf("t = %.2f after %d steps\n", r.t, r.steps)
@printf("between contact and shock  p = %.6f  v = %.6f\n", p[i], v[i])
@printf("exact                      p = %.6f  v = %.6f\n", ex.pstar, ex.vstar)
@printf("L1 error of p              %.2e\n", sum(abs, p .- pex) / sum(abs, pex))

# The scheme is conservative. The total charge changes only by what crosses the two ends,
# and nothing has reached them yet.
@printf("change of the total charge %.1e\n",
        sum(@view r.U[3, 2:end-1]) / sum(@view U0[3, 2:end-1]) - 1)

# every second cell as a marker, so that the exact line stays visible
panel(y, yex, lab; kw...) = (plot(grid.x, yex; color = BLACK, label = "exact", xlabel = L"x",
                                  ylabel = lab, kw...);
                             scatter!(thin(grid.x, 2), thin(y, 2); color = BLUE, label = "HLLC + mc"))
save_panels(joinpath(FIGDIR, "01_sod.png"), panel(n, nex, L"n"),
            panel(p, pex, L"p"; legend = false), panel(v, vex, L"v"; legend = false);
            width = 440, height = 360)
