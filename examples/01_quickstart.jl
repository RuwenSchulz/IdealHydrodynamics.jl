#!/usr/bin/env julia
# 01_quickstart.jl — the shortest useful program you can write with this package.
#
#   julia --project=examples examples/01_quickstart.jl
#
# Solve the relativistic Sod shock tube and compare the captured star state against the exact one.

using IdealHydrodynamics, Printf

sys  = SRHD(5/3)                                     # p = (Γ-1)e, c_s = √(Γ-1)
grid = Grid(400)                                     # 400 cells on x ∈ [0,1]
U0   = riemann_ic(sys, grid, (1.0, 1.0, 0.0),        # (n, p, v) on the left
                             (0.125, 0.1, 0.0))      # (n, p, v) on the right

r = simulate(sys, grid, U0;
             solver     = hllc_flux,                 # rusanov_flux | hll_flux | hllc_flux
             integrator = :ssprk2,                   # :euler | :ssprk2 | :ssprk3
             limiter    = :mc,                       # :none (1st order) | :minmod | :mc | :vanleer
             CFL        = 0.4,
             t_final    = 0.35)

n, p, v = primitives(sys, r.U)

@printf("%s on %s\n", sys, grid)
@printf("  reached t = %.6f in %d steps (%d right-hand-side evaluations)\n", r.t, r.steps, r.nrhs)
@printf("  the safeguard intervened %d times and cut dt %d times\n", r.nfallback, r.nreduce)
@printf("  star region: p = %.6f, v = %.6f     (exact: 0.315872, 0.511358)\n",
        p[round(Int, 0.6 * grid.Nx)], v[round(Int, 0.6 * grid.Nx)])
@printf("  positivity: min p = %.4e, min n = %.4e, max|v| = %.6f\n",
        minimum(p), minimum(n), maximum(abs.(v)))

# Conservation is exact to round-off away from the boundaries, which is worth checking on any run:
mass0 = sum(@view U0[3, 2:grid.Nx-1]); mass1 = sum(@view r.U[3, 2:grid.Nx-1])
@printf("  ∫J⁰dx drift: %.2e (relative)\n", abs(mass1 - mass0) / abs(mass0))
