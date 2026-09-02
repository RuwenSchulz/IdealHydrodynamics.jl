#!/usr/bin/env julia
# 06_safeguard_in_action.jl — what happens at the edge of the physical cone, and what the
# a-posteriori safeguard does about it.
#
#   julia --project=examples examples/06_safeguard_in_action.jl
#
# Two symmetric streams receding at ∓v evacuate the middle of the domain.  For this equation of
# state the exact answer never reaches vacuum — symmetry forces v* = 0, so the left rarefaction
# invariant closes in one line,
#
#     p* = p₀ · exp[ -(Γ/√(Γ-1)) · atanh v ]
#
# which is positive for every v < 1.  The SCHEME, though, can be driven out of the cone long before
# the physics is.  `simulate` detects that, redoes the step at first order and then at smaller dt —
# every attempt conservative — and reports how often it had to.

using IdealHydrodynamics, Printf
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_ur.jl")); using .ExactRiemannUR

const Γ = 5/3; const k = sqrt(Γ - 1)
sys = SRHD(Γ)

@printf("exact:  p* = p₀ exp[-(Γ/√(Γ-1)) atanh v],  Γ/√(Γ-1) = %.6f\n\n", Γ / k)
@printf("  %6s %13s %13s | %s\n", "v", "closed form", "exact solver", "numerics, HLLC + mc, Nx=800")
@printf("  %6s %13s %13s | %10s %10s %8s %8s\n", "", "", "", "min p", "min p/p*", "fallbk", "dt cuts")
println("  " * "-"^86)

for v in (0.90, 0.95, 0.99, 0.999)
    ex = solve_riemann_ur(1.0, 1.0, -v, 1.0, 1.0, v; Γ)
    cf = exp(-(Γ / k) * atanh(v))
    g = Grid(800)
    r = simulate(sys, g, riemann_ic(sys, g, (1.0, 1.0, -v), (1.0, 1.0, v));
                 solver = hllc_flux, integrator = :ssprk3, limiter = :mc,
                 CFL = 0.3, t_final = 0.2)
    _, p, _ = primitives(sys, r.U)
    @printf("  %6.3f %13.6e %13.6e | %10.3e %10.4f %8d %8d\n",
            v, cf, ex.pstar, minimum(p), minimum(p) / ex.pstar, r.nfallback, r.nreduce)
end

println("""
  Every run stays positive.  The fallback column is the honest cost: those steps are taken at
  first order instead of second, which is what the min p/p* column is showing as v rises. That
  trade — accuracy for admissibility, only where it is needed — is the whole point.""")

println("\nWith the safeguard switched off (`safeguard = false`), the bare scheme is exposed:")
for v in (0.90, 0.95)
    outcome = try
        g = Grid(800)
        rr = simulate(sys, g, riemann_ic(sys, g, (1.0, 1.0, -v), (1.0, 1.0, v));
                      solver = hllc_flux, integrator = :ssprk3, limiter = :mc,
                      CFL = 0.3, t_final = 0.2, safeguard = false)
        _, pp, _ = primitives(sys, rr.U)
        (all(isfinite, pp) && minimum(pp) > 0) ? @sprintf("survives, min p = %.3e", minimum(pp)) :
                                                 "leaves the physical cone"
    catch err
        "leaves the physical cone (" * first(sprint(showerror, err), 46) * "…)"
    end
    @printf("  v = ±%.3f, limiter = :mc  →  %s\n", v, outcome)
end
println("""
  Which is why it is on by default.  Use `safeguard = false` to measure the underlying scheme,
  not to run production.""")
