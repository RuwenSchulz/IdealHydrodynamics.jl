#!/usr/bin/env julia
# 03_srhd_vs_w1.jl: special-relativistic hydrodynamics and its W → 1 truncation.
#
#   julia --project=examples examples/03_srhd_vs_w1.jl
#
# W1 drops every Lorentz factor from the conserved variables. It is a hyperbolic system of its own
# and the package solves it correctly, but it is not an approximation of SRHD. Its signals can be
# faster than light, and on the same initial data it converges to a different solution.
# Writes examples/figures/03_srhd_vs_w1.png.

using IdealHydrodynamics, StaticArrays, Printf
include(joinpath(@__DIR__, "plot_style.jl"))

const Γ = 5/3
const L, R, TEND = (1.0, 1.0, 0.0), (1.0, 0.1, 0.0), 0.35

# ---- characteristic speeds ------------------------------------------------------------------
vs = range(-0.999, 0.999; length = 801)
λsrhd = [last(wavespeeds(SRHD(Γ), SVector(1.0, 1.0, v))) for v in vs]
λw1   = [last(wavespeeds(W1(Γ),   SVector(1.0, 1.0, v))) for v in vs]
@printf("largest signal speed   SRHD %.4f   W1 %.4f = √Γ at v = 1/√Γ\n", maximum(λsrhd), maximum(λw1))

# ---- the same shock tube in both systems ----------------------------------------------------
exs = solve_riemann_ur(L..., R...; Γ)
exw = solve_riemann_w1(L..., R...; Γ)
@printf("\nexact p* = %.5f (SRHD) and %.5f (W1), shock speed %.4f and %.4f\n\n",
        exs.pstar, exw.pstar, exs.ξ[5], exw.ξ[4])

l1(a, b) = sum(abs, a .- b) / sum(abs, b)
@printf("%-6s %6s %16s %16s\n", "system", "Nx", "L1 vs own exact", "L1 vs the other")
curves = Dict()
for sys in (SRHD(Γ), W1(Γ)), Nx in (400, 1600)
    g = Grid(Nx)
    r = simulate(sys, g, riemann_ic(sys, g, L, R); solver = hllc_flux, limiter = :mc, CFL = 0.3,
                 t_final = TEND)
    _, p, _ = primitives(sys, r.U)
    ξ = (g.x .- 0.5) ./ r.t
    ps, pw = sample_riemann_ur(exs, ξ)[2], sample_riemann_w1(exw, ξ)[2]
    own, other = sys isa SRHD ? (ps, pw) : (pw, ps)
    @printf("%-6s %6d %16.2e %16.2e\n", sys isa SRHD ? "SRHD" : "W1", Nx, l1(p, own), l1(p, other))
    Nx == 400 && (curves[typeof(sys)] = (g.x, p, ps, pw))
end
println("\nEach system converges to its own exact solution, not to the other one.")

# ---- figure ---------------------------------------------------------------------------------
a = plot(vs, λsrhd; color = BLUE, label = "SRHD", xlabel = L"v", ylabel = L"\lambda_+",
         legend = :bottomright, ylims = (-0.25, 1.35))
plot!(a, vs, λw1; color = GOLD, label = "W1")
hline!(a, [1.0]; color = BLACK, ls = :dash, lw = 1.4, label = "speed of light")

x, psim, ps, pw = curves[SRHD]
_, pwsim, _, _ = curves[W1]
b = plot(x, ps; color = BLACK, label = "SRHD exact", xlabel = L"x", ylabel = L"p", legend = :topright)
plot!(b, x, pw; color = BLACK, ls = :dash, label = "W1 exact")
scatter!(b, thin(x, 3), thin(psim, 3); color = BLUE, label = "SRHD, Nx = 400")
scatter!(b, thin(x, 3), thin(pwsim, 3); color = GOLD, label = "W1, Nx = 400")
save_panels(joinpath(FIGDIR, "03_srhd_vs_w1.png"), a, b)
