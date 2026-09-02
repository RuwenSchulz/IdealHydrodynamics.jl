#!/usr/bin/env julia
# 05_choosing_a_scheme.jl — accuracy against cost, so the defaults are a choice and not a habit.
#
#   julia --project=examples examples/05_choosing_a_scheme.jl
#
# Every combination of Riemann solver × limiter × integrator on the same Sod problem, scored
# against the exact solution and timed.  Writes examples/figures/scheme_tradeoff.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_ur.jl")); using .ExactRiemannUR

ENV["GKSwstype"] = "100"
using Plots
gr(); default(framestyle = :box, grid = true, dpi = 150, legend = :topright,
              left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)

const Γ = 5/3; const L = (1.0, 1.0, 0.0); const R = (1.0e-1, 0.1, 0.0); const TEND = 0.35
sys = SRHD(Γ)
ex  = solve_riemann_ur(L..., R...; Γ)
l1(a, b) = sum(abs.(a .- b)) / length(a) / (sum(abs.(b)) / length(b))

function score(solver, lim, integ, Nx)
    g = Grid(Nx); U0 = riemann_ic(sys, g, L, R)
    simulate(sys, g, U0; solver, limiter = lim, integrator = integ, CFL = 0.3, t_final = 1e-3)
    t0 = time_ns()
    r = simulate(sys, g, U0; solver, limiter = lim, integrator = integ, CFL = 0.3, t_final = TEND)
    el = (time_ns() - t0) / 1e9
    _, p, _ = primitives(sys, r.U)
    _, pex, _ = sample_riemann_ur(ex, (g.x .- 0.5) ./ r.t)
    return l1(p, pex), el, r.steps
end

const SOLVERS = ((:rusanov, rusanov_flux), (:hll, hll_flux), (:hllc, hllc_flux))
println("Nx = 800, Sod, t = $TEND, CFL = 0.3 — error against the exact solution, and wall time\n")
@printf("  %-9s %-8s %-8s %12s %10s %8s\n", "solver", "limiter", "integr.", "L1(p)", "wall [s]", "steps")
println("  " * "-"^60)
pts = Tuple{Float64,Float64,String,Symbol}[]
for (nm, sv) in SOLVERS, lim in LIMITERS, integ in (:ssprk2, :ssprk3)
    lim === :none && integ === :ssprk3 && continue          # keep the table readable
    e, el, st = score(sv, lim, integ, 800)
    @printf("  %-9s %-8s %-8s %12.4e %10.3f %8d\n", nm, lim, integ, e, el, st)
    push!(pts, (el, e, "$nm/$lim", lim))
end

println("\n  A first-order step is a little cheaper — and it does not buy anything back. Refining")
println("  :none all the way to Nx=6400 still does not reach what :mc gets at Nx=800:")
for Nx in (800, 1600, 3200, 6400)
    e1, t1, _ = score(hllc_flux, :none, :ssprk2, Nx)
    @printf("    :none  Nx=%-5d L1 = %.4e  (%.3f s)\n", Nx, e1, t1)
end
e2, t2, _ = score(hllc_flux, :mc, :ssprk2, 800)
e6, t6, _ = score(hllc_flux, :none, :ssprk2, 6400)
@printf("    :mc    Nx=800   L1 = %.4e  (%.3f s)\n", e2, t2)
@printf("    ⇒ %.1f× more accurate than :none at Nx=6400, and %.0f× faster.\n", e6 / e2, t6 / t2)

FIG = joinpath(@__DIR__, "figures"); isdir(FIG) || mkpath(FIG)
cols = Dict(:none => :grey40, :minmod => :seagreen, :mc => :firebrick, :vanleer => :steelblue)
pl = plot(; xlabel = "wall time [s]", ylabel = "L1(p) against the exact solution",
          xscale = :log10, yscale = :log10, size = (900, 600),
          title = "accuracy against cost — Sod, Nx = 800\n" *
                  "(vertical position = limiter; horizontal spread = solver and integrator)")
for lim in LIMITERS
    sel = [(t, e) for (t, e, _, l) in pts if l === lim]
    isempty(sel) && continue
    scatter!(pl, first.(sel), last.(sel); label = String(lim), color = cols[lim], ms = 7)
end
savefig(pl, joinpath(FIG, "scheme_tradeoff.png"))
println("\nwrote examples/figures/scheme_tradeoff.png")
