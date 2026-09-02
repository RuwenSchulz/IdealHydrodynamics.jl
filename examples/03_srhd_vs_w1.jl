#!/usr/bin/env julia
# 03_srhd_vs_w1.jl — the two systems side by side, and why the distinction is not cosmetic.
#
#   julia --project=examples examples/03_srhd_vs_w1.jl
#
# `W1` is the relativistic system with every Lorentz factor set to one — the model the repository's
# `legacy/1p1DIdealHydro_non_relativistic.jl` integrates.  It is a perfectly good hyperbolic system
# and this package solves it correctly.  It is simply not an approximation to `SRHD`: it converges
# to a different answer, and it is not causal.  Writes examples/figures/srhd_vs_w1_detail.png.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_ur.jl")); using .ExactRiemannUR
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_w1.jl")); using .ExactRiemannW1

ENV["GKSwstype"] = "100"
using Plots
gr(); default(framestyle = :box, grid = true, lw = 2, dpi = 150, legend = :best,
              titlefontsize = 10, guidefontsize = 9,
              left_margin = 7Plots.mm, bottom_margin = 6Plots.mm)

const Γ = 5/3
const L = (1.0, 1.0, 0.0); const R = (1.0, 0.1, 0.0); const TEND = 0.35

println("Characteristic speeds")
@printf("  SRHD : λ_± = (v ± c_s)/(1 ± v c_s)      max|λ| = 1 by construction\n")
@printf("  W1   : λ_± = v ± c_s√(1-v²)            max|λ| = 2√(Γ-1)/√Γ = %.6f\n",
        2 * sqrt(Γ - 1) / sqrt(Γ))
println("\n  Γ        W1 max|λ|     causal?")
for γ in (4/3, 1.4, 1.5, 5/3, 2.0)
    m = 2 * sqrt(γ - 1) / sqrt(γ)
    @printf("  %.4f   %9.6f     %s\n", γ, m, m <= 1 + 1e-12 ? "yes" : "NO")
end
println("  ⇒ the truncation is causal only for Γ ≤ 4/3, exactly.\n")

exs = solve_riemann_ur(L..., R...; Γ)
exw = solve_riemann_w1(L..., R...; Γ)
@printf("Sod-type problem (1,1,0) | (1,0.1,0) at Γ = %.4f\n", Γ)
@printf("  SRHD exact : p* = %.8f   v* = %.8f   shock at ξ = %+.6f\n",
        exs.pstar, exs.vstar, exs.ξ[5])
@printf("  W1   exact : p* = %.8f   v* = %.8f   shock at ξ = %+.6f   ← faster than light\n",
        exw.pstar, exw.vstar, exw.ξ[4])
@printf("  ⇒ star pressure differs by %.1f%%\n\n", 100 * (exw.pstar - exs.pstar) / exs.pstar)

println("Each system's numerics against its OWN exact solution (HLLC + mc, SSPRK2, CFL 0.3):")
println("  system   Nx     L1(p) vs own exact     L1(p) vs the OTHER system's exact")
l1(a, b) = sum(abs.(a .- b)) / length(a) / (sum(abs.(b)) / length(b))
curves = Dict{String,Any}()
for (sys, tag) in ((SRHD(Γ), "SRHD"), (W1(Γ), "W1  "))
    for Nx in (400, 1600)
        g = Grid(Nx)
        r = simulate(sys, g, riemann_ic(sys, g, L, R); solver = hllc_flux, integrator = :ssprk2,
                     limiter = :mc, CFL = 0.3, t_final = TEND)
        _, p, _ = primitives(sys, r.U)
        ξ = (g.x .- 0.5) ./ r.t
        _, pown, _   = sys isa SRHD ? sample_riemann_ur(exs, ξ) : sample_riemann_w1(exw, ξ)
        _, pother, _ = sys isa SRHD ? sample_riemann_w1(exw, ξ) : sample_riemann_ur(exs, ξ)
        @printf("  %-7s %5d   %18.4e   %26.4e\n", tag, Nx, l1(p, pown), l1(p, pother))
        Nx == 1600 && (curves[strip(tag)] = (g.x, p, pown))
    end
end
println("\n  Both converge — each to its own system.  Neither converges to the other.")

FIG = joinpath(@__DIR__, "figures"); isdir(FIG) || mkpath(FIG)
x = curves["SRHD"][1]
pl = plot(; xlabel = "x", ylabel = "p", size = (950, 560),
          title = "Sod-type problem at t = $TEND: SRHD vs the W→1 truncation")
plot!(pl, x, curves["SRHD"][3]; label = @sprintf("SRHD exact   (p* = %.4f)", exs.pstar),
      color = :black, lw = 2.6)
plot!(pl, x, curves["W1"][3];   label = @sprintf("W1 exact     (p* = %.4f, shock at %.3f c)",
                                                 exw.pstar, exw.ξ[4]), color = :firebrick, lw = 2.6)
plot!(pl, x, curves["SRHD"][2]; label = "SRHD numerics, Nx=1600", color = :steelblue,
      ls = :dash, lw = 1.7)
plot!(pl, x, curves["W1"][2];   label = "W1 numerics, Nx=1600", color = :darkorange,
      ls = :dash, lw = 1.7)
savefig(pl, joinpath(FIG, "srhd_vs_w1_detail.png"))
println("wrote examples/figures/srhd_vs_w1_detail.png")
