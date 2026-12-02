#!/usr/bin/env julia
# 06_safeguard_in_action.jl: two streams that move apart and leave almost vacuum behind.
#
#   julia --project=examples examples/06_safeguard_in_action.jl
#
# Fluid with p = n = 1 moves to the left at -v and to the right at +v. By symmetry v* = 0 between
# the two rarefactions, and the Riemann invariant of the left one gives
#
#     p* = p₀ exp[-(Γ/√(Γ-1)) atanh v],
#
# which is positive for every v < 1. The scheme can still produce a negative pressure in a step.
# The safeguard of `simulate` then repeats the step at first order in the cells concerned.
#
# Close to vacuum the plateau is too high. At v = 0.999 the error shrinks slowly with resolution.
# At v = 0.9999 the minimum of p stays about twice p* on every grid up to Nx = 6400. Limiting in
# primitive variables (`limiter_space = :primitive`) converges there.
# Writes examples/figures/06_vacuum.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "plot_style.jl"))

const Γ = 5/3
sys  = SRHD(Γ)
grid = Grid(800)
# the default scheme: HLL, mc in characteristic variables, SSPRK2, CFL 0.4
run(v; kw...) = simulate(sys, grid, riemann_ic(sys, grid, (1.0, 1.0, -v), (1.0, 1.0, v));
                         t_final = 0.2, kw...)

@printf("%7s %12s %12s %10s %13s\n", "v", "p*", "min p", "min p/p*", "steps repeated")
curves = []
for v in (0.9, 0.99, 0.999, 0.9999)
    pstar = exp(-(Γ / sqrt(Γ - 1)) * atanh(v))
    r = run(v)
    _, p, _ = primitives(sys, r.U)
    ex = solve_riemann_ur(1.0, 1.0, -v, 1.0, 1.0, v; Γ)
    @printf("%7.4f %12.4e %12.4e %10.3f %13d\n", v, pstar, minimum(p), minimum(p) / pstar,
            r.nfallback + r.nreduce)
    push!(curves, (v, p, sample_riemann_ur(ex, (grid.x .- 0.5) ./ r.t)[2]))
end

println("\nWithout the safeguard:")
for v in (0.9, 0.95, 0.99)
    outcome = try
        _, p, _ = primitives(sys, run(v; safeguard = false).U)
        @sprintf("runs through, min p = %.3e", minimum(p))
    catch err
        err isa ConsToPrimError || rethrow()
        "stops with a ConsToPrimError, " * err.msg
    end
    @printf("  v = %.2f   %s\n", v, outcome)
end

println("\nmin p / p* at v = 0.9999 against the number of cells:")
for space in (:characteristic, :primitive)
    @printf("  %-15s", space)
    for Nx in (800, 3200)
        g = Grid(Nx)
        r = simulate(sys, g, riemann_ic(sys, g, (1.0, 1.0, -0.9999), (1.0, 1.0, 0.9999));
                     t_final = 0.2, limiter_space = space)
        @printf("   Nx = %4d: %.3f", Nx, minimum(primitives(sys, r.U)[2]) / exp(-(Γ / sqrt(Γ - 1)) * atanh(0.9999)))
    end
    println()
end

# ---- figure ---------------------------------------------------------------------------------
pl = plot(; yscale = :log10, xlabel = L"x", ylabel = L"p", legend = :bottomright, ylims = (1e-7, 3))
for ((v, p, pex), c) in zip(curves, (BLUE, PURPLE, GOLD, SKY))
    plot!(pl, grid.x, pex; color = BLACK, label = v == 0.9 ? "exact" : "")
    scatter!(pl, thin(grid.x, 4), thin(p, 4); color = c, label = "v = ±$v")
end
save_panels(joinpath(FIGDIR, "06_vacuum.png"), pl)
