#!/usr/bin/env julia
# bench_simulate.jl — `simulate` end to end, the anatomy of one step, and the cost of the safeguard.
#
#   julia --project=Julia/IdealHydrodynamics.jl Julia/IdealHydrodynamics.jl/bench/bench_simulate.jl
#
# run_benchmarks.jl B7 times one configuration (HLL, :ssprk2, CFL 0.3) at one size (Nx = 1000). The
# calls the package's own scripts make are wider than that, so this times each of them at Nx = 400
# (examples 01, tests) and Nx = 3200 (bench B1), on the SRHD Sod tube to t = 0.35:
#
#   default     simulate(sys, g, U0; t_final)  →  HLL, :ssprk2, mc in characteristic variables, CFL 0.4
#   quickstart  examples/01                    →  HLLC, :ssprk2, mc/char, CFL 0.4
#   B1          examples/02, bench B1          →  HLLC, :ssprk2, mc/char, CFL 0.3
#   ssprk3      examples/04, 06                →  HLLC, :ssprk3, mc/char, CFL 0.3
#   mc/prim     limiter_space = :primitive     →  HLLC, :ssprk2, mc/prim, CFL 0.3
#   1st order   limiter = :none                →  HLLC, :ssprk2, CFL 0.3
#
# Then the anatomy of one :ssprk2 step at Nx = 3200 (what fraction is the right-hand side, the CFL
# scan, the admissibility scan, the stage updates), and the a-posteriori safeguard on example 06's
# symmetric double rarefaction, in the settings where it fires (example 06's own does not, see S3).
#
# Physics gates (exit 1 on a failure):
#   * every run conserves: Σ U dx changes by exactly t·(F(U_L) − F(U_R)), the boundary fluxes of the
#     untouched end states, to 1e-12 relative (this includes every safeguard retry);
#   * Sod: L1(p) against the exact solution falls ≥ 3× from Nx = 400 to 3200 in every configuration;
#   * mid-run, every cell is admissible and the largest signal speed is subluminal;
#   * double rarefaction: the safeguarded run stays positive, min p > 0, in every setting.

using IdealHydrodynamics, StaticArrays, Printf, LinearAlgebra
include(joinpath(@__DIR__, "timing.jl"))
include(joinpath(@__DIR__, "exact_riemann_ur.jl")); using .ExactRiemannUR

const SYS  = SRHD(5/3)
const SODL = (1.0, 1.0, 0.0)
const SODR = (0.125, 0.1, 0.0)
const TEND = 0.35

const CONFIGS = (
    ("default",    (solver = hll_flux,  integrator = :ssprk2, limiter = :mc,   limiter_space = :characteristic, CFL = 0.4)),
    ("quickstart", (solver = hllc_flux, integrator = :ssprk2, limiter = :mc,   limiter_space = :characteristic, CFL = 0.4)),
    ("B1",         (solver = hllc_flux, integrator = :ssprk2, limiter = :mc,   limiter_space = :characteristic, CFL = 0.3)),
    ("ssprk3",     (solver = hllc_flux, integrator = :ssprk3, limiter = :mc,   limiter_space = :characteristic, CFL = 0.3)),
    ("mc/prim",    (solver = hllc_flux, integrator = :ssprk2, limiter = :mc,   limiter_space = :primitive,      CFL = 0.3)),
    ("1st order",  (solver = hllc_flux, integrator = :ssprk2, limiter = :none, limiter_space = :characteristic, CFL = 0.3)),
)

l1rel(a, b) = sum(abs.(a .- b)) / max(sum(abs.(b)), 1e-300)

"""
Relative residual of the integral balance Σ U dx (real cells) = Σ U₀ dx + t (F(U_L) − F(U_R)), worst
component. Holds to round-off while no wave has reached the ghost cells, which is true for every run here.
"""
function balance_residual(sys, g, U0, U, t, L, R)
    VL = SVector(L); VR = SVector(R)
    FL = flux(sys, prim2cons(sys, VL), VL); FR = flux(sys, prim2cons(sys, VR), VR)
    worst = 0.0
    for k in 1:3
        lhs = g.dx * (sum(@view U[k, 2:g.Nx-1]) - sum(@view U0[k, 2:g.Nx-1]))
        rhs = t * (FL[k] - FR[k])
        # Σ|U₀| alone is zero for T^{0x} on a tube at rest, so the boundary transfer joins the scale.
        scale = g.dx * sum(abs, @view U0[k, 2:g.Nx-1]) + t * abs(FL[k] - FR[k])
        worst = max(worst, abs(lhs - rhs) / scale)
    end
    return worst
end

# ------------------------------------------------------------------------------------------------
function section_end_to_end()
    println("S1  simulate, SRHD Sod to t = $TEND   (load average: ", loadavg(), ")")
    @printf("  %-10s %5s %5s %5s  %10s %8s %8s %10s  %10s  %9s %9s\n", "config", "Nx", "steps", "nrhs",
            "median", "ns/c·rhs", "allocs", "memory", "1st call", "L1(p)", "balance")
    println("  ", "-"^109)
    ex = solve_riemann_ur(SODL..., SODR...; Γ = SYS.Γ)
    worst_bal = 0.0; worst_gain = Inf; gains = String[]
    for (name, kw) in CONFIGS
        err = Dict{Int,Float64}()
        for Nx in (400, 3200)
            g = Grid(Nx); U0 = riemann_ic(SYS, g, SODL, SODR)
            f = () -> simulate(SYS, g, U0; kw..., t_final = TEND)
            m = Nx == 400 ? measure(f; samples = 5, target = 0.05) : measure(f; samples = 3, inner = 1)
            r = m.value
            _, p, _ = primitives(SYS, r.U)
            _, pex, _ = sample_riemann_ur(ex, (g.x .- 0.5) ./ r.t)
            err[Nx] = l1rel(p, pex)
            bal = balance_residual(SYS, g, U0, r.U, r.t, SODL, SODR)
            worst_bal = max(worst_bal, isfinite(bal) ? bal : Inf)
            @printf("  %-10s %5d %5d %5d  %s %8.1f %8.0f %10s  %s  %9.3e %9.1e\n", name, Nx, r.steps,
                    r.nrhs, fmt_time(m.median), 1e9 * m.median / (Nx * r.nrhs), m.allocs,
                    fmt_bytes(m.bytes), fmt_time(m.first), err[Nx], bal)
        end
        gain = err[400] / err[3200]
        worst_gain = min(worst_gain, gain)
        push!(gains, @sprintf("%s %.1f×", name, gain))
    end
    println("  (ns/c·rhs = wall / (Nx · right-hand-side evaluations): the amortised cost of one cell-stage;")
    println("   1st call = the first call's wall time, compilation included; at Nx = 3200 it is compiled already)")
    @printf("\n  integral balance, worst over every run: %.2e  (threshold 1e-12)   %s\n",
            worst_bal, gate!("S1 integral balance", worst_bal < 1e-12))
    @printf("  L1(p) gain 400 → 3200: %s\n", join(gains, ", "))
    @printf("  worst gain %.2f  (threshold 3)   %s\n", worst_gain, gate!("S1 Sod convergence", worst_gain >= 3))
end

# ------------------------------------------------------------------------------------------------
function section_anatomy()
    println("\nS2  Anatomy of one :ssprk2 step, Nx = 3200, the default configuration (HLL, mc/char, CFL 0.4),")
    println("    on the Sod state at t = 0.2 (shock, contact and rarefaction all on the grid)   (load: ", loadavg(), ")")
    g = Grid(3200)
    U = simulate(SYS, g, riemann_ic(SYS, g, SODL, SODR); solver = hll_flux, t_final = 0.2).U
    ws = Workspace(g); k = similar(U); U1 = similar(U); Usave = similar(U)
    dt = cfl_dt(SYS, U, g, 0.4, 0.0, 1.0)
    smax = max_signal_speed(SYS, U)
    adm = is_admissible(SYS, U)
    parts = (
        ("hydro_rhs!, mc/char (×2 per step)", 2, () -> hydro_rhs!(k, U, SYS, g, hll_flux, ws; limiter = mc, charwise = true)),
        ("hydro_rhs!, mc/prim (for comparison)", 0, () -> hydro_rhs!(k, U, SYS, g, hll_flux, ws; limiter = mc, charwise = false)),
        ("cfl_dt → max_signal_speed (×1)", 1, () -> cfl_dt(SYS, U, g, 0.4, 0.0, 1.0)),
        ("is_admissible (×1)", 1, () -> is_admissible(SYS, U)),
        ("stage updates + apply_bc! (×1)", 1, () -> begin
            @. U1 = U + dt * k; apply_bc!(U1, :outflow)
            @. U1 = 0.5 * U + 0.5 * (U1 + dt * k); apply_bc!(U1, :outflow)
        end),
        ("copyto! Usave + fill! trouble (×1)", 1, () -> (copyto!(Usave, U); fill!(ws.trouble, false))),
    )
    total = 0.0; rows = Tuple{String,Float64,Int,Float64}[]
    for (name, per_step, f) in parts
        m = measure(f; samples = 7, target = 0.01)
        push!(rows, (name, m.median, per_step, m.allocs))
        total += per_step * m.median
    end
    # the measured step, from a short simulate started on the same state
    t_run = measure(() -> simulate(SYS, g, U; solver = hll_flux, t_final = 50dt); samples = 3, inner = 1)
    nsteps = t_run.value.steps
    for (name, t, per_step, al) in rows
        @printf("  %-38s %s   %5.1f %% of the step   allocs %.0f\n", name, fmt_time(t),
                per_step == 0 ? NaN : 100 * per_step * t / total, al)
    end
    @printf("  %-38s %s   (sum of the parts)\n", "one step, assembled", fmt_time(total))
    @printf("  %-38s %s   (simulate, %d steps, setup included)\n", "one step, measured", fmt_time(t_run.median / nsteps), nsteps)
    @printf("\n  mid-run state: admissible %s, max signal speed %.6f  (must be < 1)   %s\n", adm, smax,
            gate!("S2 admissible and subluminal", adm && smax < 1))
end

# ------------------------------------------------------------------------------------------------
# Example 06's own setting (characteristic mc, :ssprk3, CFL 0.3) never fires the safeguard, up to
# v = 0.999 (measured 2026-11-06, 0 fallbacks and 0 dt cuts). It fires at the package's default
# CFL 0.4 and with primitive-variable limiting, so those are the rows that price it.
const SAFEGUARD_RUNS = (
    ("ex06 setting", 0.99,  (limiter_space = :characteristic, CFL = 0.3)),
    ("mc/char 0.4",  0.99,  (limiter_space = :characteristic, CFL = 0.4)),
    ("mc/char 0.4",  0.999, (limiter_space = :characteristic, CFL = 0.4)),
    ("mc/prim 0.3",  0.99,  (limiter_space = :primitive,      CFL = 0.3)),
    ("mc/prim 0.3",  0.999, (limiter_space = :primitive,      CFL = 0.3)),
)

function section_safeguard()
    println("\nS3  The safeguard on example 06's symmetric double rarefaction ∓v: HLLC + mc + :ssprk3, Nx = 800,")
    println("    t = 0.2   (load: ", loadavg(), ")")
    @printf("  %-13s %6s  %5s %5s %7s %7s  %10s %9s %10s  %10s %9s %9s\n", "setting", "v", "steps", "nrhs",
            "fallbk", "dt cuts", "median", "ns/c·rhs", "retry rhs", "min p", "min p/p*", "balance")
    println("  ", "-"^116)
    Γ = SYS.Γ; ks = sqrt(Γ - 1)
    ok_pos = true; worst_bal = 0.0; fired = false
    for (label, v, kw) in SAFEGUARD_RUNS
        L = (1.0, 1.0, -v); R = (1.0, 1.0, v)
        g = Grid(800); U0 = riemann_ic(SYS, g, L, R)
        f = () -> simulate(SYS, g, U0; solver = hllc_flux, integrator = :ssprk3, limiter = :mc, kw...,
                           t_final = 0.2)
        m = measure(f; samples = 5, target = 0.05)
        r = m.value
        _, p, _ = primitives(SYS, r.U)
        pstar = exp(-(Γ / ks) * atanh(v))
        bal = balance_residual(SYS, g, U0, r.U, r.t, L, R)
        worst_bal = max(worst_bal, isfinite(bal) ? bal : Inf)
        ok_pos &= all(isfinite, p) && minimum(p) > 0
        fired |= r.nfallback + r.nreduce > 0
        @printf("  %-13s %6.3f  %5d %5d %7d %7d  %s %9.1f %9.1f%%  %10.3e %9.4f %9.1e\n", label, v, r.steps,
                r.nrhs, r.nfallback, r.nreduce, fmt_time(m.median), 1e9 * m.median / (800 * r.nrhs),
                100 * (r.nrhs - 3 * r.steps) / (3 * r.steps), minimum(p), minimum(p) / pstar, bal)
    end
    println("  (retry rhs = right-hand sides spent on retried steps, as a share of 3 per step; p* = exp[-(Γ/c_s) atanh v])")
    fired || println("  NOTE: the safeguard fired in none of these runs, so this section priced nothing.")
    @printf("\n  positivity under the safeguard, every run   %s\n", gate!("S3 positivity", ok_pos))
    @printf("  integral balance through every retry: %.2e  (threshold 1e-12)   %s\n", worst_bal,
            gate!("S3 integral balance", worst_bal < 1e-12))
end

println("bench_simulate.jl — Julia ", VERSION, ", ", Threads.nthreads(), " thread(s); simulate is single-threaded.\n")
section_end_to_end()
section_anatomy()
section_safeguard()
finish_gates()
