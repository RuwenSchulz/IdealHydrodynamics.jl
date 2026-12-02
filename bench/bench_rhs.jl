#!/usr/bin/env julia
# Times the semi-discrete right-hand side `hydro_rhs!`, where `simulate` spends its time. It is
# called once per SSP stage, twice per step with :ssprk2 and three times with :ssprk3.
#
#   julia --project=Julia/IdealHydrodynamics.jl Julia/IdealHydrodynamics.jl/bench/bench_rhs.jl
#
# run_benchmarks.jl B7 times only the Riemann solve and counts the allocations of one hydro_rhs!
# call with mc limiting in primitive variables. This script times the right-hand side per call,
# including the limiting in characteristic variables that `simulate` uses by default, which costs
# an eigen-decomposition and a 3×3 inverse per cell and stage. It runs every combination of
#
#   system     SRHD, W1
#   solver     rusanov_flux, hll_flux, hllc_flux
#   slopes     :none (first order), mc in primitive variables, mc in characteristic variables
#   size       Nreal = 400 (examples, tests), 3200 (bench B1), 12800 (reference grid of bench B2)
#
# on a smooth periodic state with gradients in every field, so the limiter acts in every cell.
#
# Two physics gates apply to every row, and the script exits 1 if one fails. On a periodic grid
# the flux differences telescope, so |Σ dU_k| ≤ 1e-12 · Σ|dU_k|. And dU converges to the exact
# -∂ₓF(U(x)) at the order of the scheme, with an L1 order between Nreal = 3200 and 12800 of at
# least 0.8 for :none and 1.7 for MUSCL. The measured orders are 1.00 and 1.94. Between 400 and
# 3200 mc/char is not yet asymptotic (1.76).

using IdealHydrodynamics, StaticArrays, Printf, LinearAlgebra
include(joinpath(@__DIR__, "timing.jl"))

const IH = IdealHydrodynamics
const SIZES   = (400, 3200, 12800)
const SYSTEMS = (SRHD(5/3), W1(5/3))
const SOLVERS = (("rusanov", rusanov_flux), ("hll", hll_flux), ("hllc", hllc_flux))
const SLOPES  = (("none", IH.noslope, false), ("mc/prim", mc, false), ("mc/char", mc, true))

# The smooth periodic state of bench B4. Every primitive has a gradient, and all states stay far
# from the light cone.
Vexact(x) = SVector(1 + 0.4sin(2π * x), 1 + 0.6sin(4π * x), 0.3cos(2π * x))
Fexact(sys, x) = (V = Vexact(x); flux(sys, prim2cons(sys, V), V))
# -∂ₓF by a central difference of the closed-form profile. Its truncation error, about 1e-9
# relative, is far below the error of the scheme at every size here.
mdFdx(sys, x; h = 1e-5) = -(Fexact(sys, x + h) - Fexact(sys, x - h)) / (2h)

function setup(sys, Nreal)
    g = periodic_grid(Nreal)
    U = Matrix{Float64}(undef, 3, g.Nx)
    for i in 1:g.Nx
        U[:, i] .= prim2cons(sys, Vexact(g.x[i]))
    end
    apply_bc!(U, :periodic)
    return g, U, similar(U), Workspace(g)
end

"Relative L1 distance of dU (real cells) from the exact -∂ₓF, summed over the three components."
function consistency_error(sys, g, dU)
    num = 0.0; den = 0.0
    for i in 2:g.Nx-1
        ex = mdFdx(sys, g.x[i])
        for k in 1:3
            num += abs(dU[k, i] - ex[k]); den += abs(ex[k])
        end
    end
    return num / den
end

function telescoping_residual(g, dU)
    worst = 0.0
    for k in 1:3
        s = sum(@view dU[k, 2:g.Nx-1]); a = sum(abs, @view dU[k, 2:g.Nx-1])
        worst = max(worst, abs(s) / a)
    end
    return worst
end

function main()
    println("bench_rhs.jl — hydro_rhs! per call, smooth periodic state   (load average: ", loadavg(), ")")
    println("Julia ", VERSION, ", ", Threads.nthreads(), " thread(s); hydro_rhs! is single-threaded.\n")
    @printf("  %-4s %-8s %-8s %6s  %11s %9s %7s %10s  %11s  %9s %9s\n", "sys", "solver", "slopes",
            "Nreal", "median/call", "ns/cell", "allocs", "bytes", "1st call", "cons.err", "telesc.")
    println("  ", "-"^112)
    rows = Dict{Tuple{String,String,String,Int},Float64}()
    errs = Dict{Tuple{String,String,String,Int},Float64}()
    worst_tele = 0.0
    for sys in SYSTEMS, (sname, solver) in SOLVERS, (lname, lim, cw) in SLOPES
        tag = sys isa SRHD ? "SRHD" : "W1"
        for Nreal in SIZES
            g, U, dU, ws = setup(sys, Nreal)
            f = () -> hydro_rhs!(dU, U, sys, g, solver, ws; bc = :periodic, limiter = lim, charwise = cw)
            m = measure(f; samples = 7, target = 0.01)
            fill!(dU, NaN); f()                       # a NaN survives in any entry not written
            e = consistency_error(sys, g, dU)
            tr = telescoping_residual(g, dU)
            worst_tele = max(worst_tele, isfinite(tr) ? tr : Inf)
            rows[(tag, sname, lname, Nreal)] = m.median
            errs[(tag, sname, lname, Nreal)] = e
            @printf("  %-4s %-8s %-8s %6d  %s %9.1f %7.0f %10s  %s  %9.2e %9.1e\n", tag, sname, lname,
                    Nreal, fmt_time(m.median), 1e9 * m.median / g.Nx, m.allocs, fmt_bytes(m.bytes),
                    Nreal == first(SIZES) ? fmt_time(m.first) : "      —   ", e, tr)
        end
    end

    println("\n  Cost of characteristic limiting (the `simulate` default) relative to primitive, Nreal = 3200:")
    for sys in SYSTEMS, (sname, _) in SOLVERS
        tag = sys isa SRHD ? "SRHD" : "W1"
        t0 = rows[(tag, sname, "none", 3200)]; tp = rows[(tag, sname, "mc/prim", 3200)]
        tc = rows[(tag, sname, "mc/char", 3200)]
        @printf("    %-4s %-8s  none %s   mc/prim %s (×%.2f)   mc/char %s (×%.2f of prim)\n", tag, sname,
                fmt_time(t0), fmt_time(tp), tp / t0, fmt_time(tc), tc / tp)
    end

    println("\n  Physics:")
    @printf("    telescoping, worst |Σ dU| / Σ|dU| over every row: %.2e  (threshold 1e-12)   %s\n",
            worst_tele, gate!("rhs telescoping", worst_tele < 1e-12))
    worst_order = Dict("none" => Inf, "mc" => Inf)
    for sys in SYSTEMS, (sname, _) in SOLVERS, (lname, _, _) in SLOPES
        tag = sys isa SRHD ? "SRHD" : "W1"
        o = log(errs[(tag, sname, lname, 3200)] / errs[(tag, sname, lname, 12800)]) / log(12800 / 3200)
        key = lname == "none" ? "none" : "mc"
        worst_order[key] = min(worst_order[key], isfinite(o) ? o : -Inf)
    end
    @printf("    consistency with -∂ₓF, worst L1 order 3200→12800, first order: %.2f  (threshold 0.8)   %s\n",
            worst_order["none"], gate!("rhs consistency, first order", worst_order["none"] >= 0.8))
    @printf("    consistency with -∂ₓF, worst L1 order 3200→12800, MUSCL mc:    %.2f  (threshold 1.7)   %s\n",
            worst_order["mc"], gate!("rhs consistency, MUSCL", worst_order["mc"] >= 1.7))
    finish_gates()
end

main()
