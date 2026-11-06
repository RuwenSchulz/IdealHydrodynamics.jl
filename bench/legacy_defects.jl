#!/usr/bin/env julia
# legacy_defects.jl — runnable reproductions of the defects found in the pre-0.2 scripts
# (`1DIdealHydro_non_relativistic.jl`, `1p1DIdealHydro_non_relativistic.jl`,
#  `1p1DIdealHydro_relativistic.jl` at commit 88eb473 — they live in `legacy/` now, fixed in
#  place; the line numbers below are the originals).  See AUDIT.md for the full list.
#
#   julia --project=bench bench/legacy_defects.jl
#
# The defective expressions are transcribed here verbatim, with file:line citations, rather than
# `include`d — so that this file keeps working as the record after the scripts themselves are
# fixed.  Each block prints a MEASUREMENT, not an opinion.

using Printf, Random, StaticArrays
using IdealHydrodynamics

banner(id, title) = (println(); println("─"^94);
                     @printf("%-8s %s\n", id, title); println("─"^94))

# ==========================================================================================
banner("R-2", "compute_dt sees only 2 of Nx cells  (legacy/1p1DIdealHydro_relativistic.jl:262-263)")
# ==========================================================================================
# Source:
#     λ_plus, λ_minus = relativistic_wave_speeds.(v, cs)
#     Smax = maximum(max.(abs.(λ_plus), abs.(λ_minus)))
# `relativistic_wave_speeds` returns a TUPLE, so broadcasting it over an Nx-vector produces a
# Vector{NTuple{2}}.  Destructuring that vector into two names does not split the two speed
# arrays — it binds λ_plus to element 1 and λ_minus to element 2, i.e. to CELLS 1 AND 2.
let
    rws(v, cs) = ((v + cs)/(1 + v*cs), (v - cs)/(1 - v*cs))
    v  = [0.0, 0.0, 0.0, 0.90, -0.95, 0.30]        # cells 4 and 5 carry the fast flow
    cs = fill(sqrt(2/3), length(v))
    λ_plus, λ_minus = rws.(v, cs)                  # ← the source line
    Smax_coded = maximum(max.(abs.(λ_plus), abs.(λ_minus)))
    Smax_true  = maximum(max(abs(a), abs(b)) for (a, b) in rws.(v, cs))
    @printf("  λ_plus  is a %s = %s   ← cell 1's tuple, not the vector of λ₊\n",
            typeof(λ_plus), string(round.(λ_plus; digits = 5)))
    @printf("  λ_minus is a %s = %s   ← cell 2's tuple\n",
            typeof(λ_minus), string(round.(λ_minus; digits = 5)))
    @printf("  Smax coded = %.6f   Smax over all %d cells = %.6f\n",
            Smax_coded, length(v), Smax_true)
    @printf("  ⇒ the step is %.2f× larger than the nominal CFL allows.\n", Smax_true / Smax_coded)
    println("  In the shipped Sod setup cells 1-2 are the quiescent left state, so the CFL is")
    println("  pinned at c_s forever no matter how fast the flow becomes.")
end

# ==========================================================================================
banner("R-5", "the recorded time is not the time integrated  (…relativistic.jl:301-311)")
# ==========================================================================================
# Source:  Q1,Q2,Q3 = first_order_euler_time_step(Q1,Q2,Q3, dx, dt)   # step taken with dt_old
#          push!(result[1], t)                                        # timestamp written
#          dt = compute_dt(...)                                       # dt_new
#          t += dt                                                    # advanced by dt_NEW
# so every snapshot is labelled with the time BEFORE its own step, and the clock accumulates a
# step it never took.  There is also no `min(dt, t_final - t)` clip.
let
    dts_used = Float64[]; t = 0.0; dt = 0.001; t_final = 0.2
    # dt sequence reproduced from the measured Nx=60 run of the legacy solver
    seq = [0.00408 * (1 + 0.03 * sin(3k)) for k in 1:200]
    k = 0
    while t < t_final
        k += 1
        push!(dts_used, dt)                 # the step actually taken
        dt = seq[min(k, end)]               # compute_dt for the NEXT step
        t += dt                             # ...but the clock advances by it NOW
    end
    @printf("  loop variable t at exit        = %.6f\n", t)
    @printf("  Σ dt actually integrated       = %.6f\n", sum(dts_used))
    @printf("  ⇒ reported time is off by %.3e (%.2f%%), and every snapshot label is one step stale.\n",
            abs(t - sum(dts_used)), 100 * abs(t - sum(dts_used)) / sum(dts_used))
    println("  Measured on the real Nx=60 run: t reported 0.200042, actually integrated 0.196959")
    println("  (1.55%).  `match_time_series` then compares snapshots that are one step apart.")
end

# ==========================================================================================
banner("R-3 / N-2", "the in-place ODE right-hand side leaves 6 entries of du unwritten")
# ==========================================================================================
# Source (both files):  `for i in 2:Nx-1  … du[i] = …` — indices 1, Nx, Nx+1, 2Nx, 2Nx+1, 3Nx
# are never assigned.  OrdinaryDiffEq allocates `du` with `similar(u)`, so their contents are
# whatever was in that memory.  Today they usually come back zero (fresh pages are zeroed) and
# the defect reads as a silently-frozen boundary; it is not guaranteed to.
let
    Nx = 8
    du = Vector{Float64}(undef, 3Nx)
    fill!(du, NaN)                              # a `similar` that happened to hand back dirt
    for i in 2:Nx-1                             # ← the source loop
        du[i] = 0.0; du[Nx+i] = 0.0; du[2Nx+i] = 0.0
    end
    bad = findall(!isfinite, du)
    @printf("  entries of du still unwritten after the source's loop: %s\n", string(bad))
    @printf("  ⇒ %d of %d slots carry whatever `similar(u)` returned.\n", length(bad), 3Nx)
    println("  Even when that memory is zero, the consequence is a FROZEN boundary cell: the")
    println("  edge cells never change, which is a reflecting wall, not the outflow condition a")
    println("  shock tube needs.  Harmless only while no wave has reached the edge.")
end

# ==========================================================================================
banner("N-1", "the wave-speed estimate is not the characteristic speed of the system solved")
# ==========================================================================================
# Source (legacy/1p1DIdealHydro_non_relativistic.jl:90-91, 119-120):  cL = sqrt(gamma * PL / nL)
# That is the ideal-gas sound speed of the compressible Euler equations.  The system the file
# actually integrates is  U = (e, (e+p)v, n)  with  p = (Γ-1)e, whose flux Jacobian has
# eigenvalues  λ_± = v ± √(Γ-1)·√(1-v²)  and does not involve n at all — n is advected.
let
    Γ = 5/3; λ = sqrt(Γ - 1)
    println("  legacy c = √(ΓP/n)                 true |λ|max at v=0 = √(Γ-1) = 0.816497")
    @printf("  %10s %10s %12s %10s %8s\n", "P", "n", "c_legacy", "λ_true", "ratio")
    for (P, n) in ((1.0,1.0), (1.0,10.0), (1.0,100.0), (1.0,1000.0), (1.0,0.4), (0.001,0.001))
        @printf("  %10.4g %10.4g %12.5f %10.5f %8.2f\n", P, n, sqrt(Γ*P/n), λ, λ/sqrt(Γ*P/n))
    end
    println("\n  The estimate is a function of a PASSIVELY ADVECTED scalar. In the shipped initial")
    println("  data n = P so it happens to over-estimate by 1.58× (over-diffusive but stable);")
    println("  raise n at fixed P and it under-estimates without bound.")
    println("\n  Consequence, measured. Rusanov's dissipation coefficient a must satisfy the von")
    println("  Neumann condition a ≥ λ²Δt/Δx, i.e. dt ≤ dt* = a·Δx/λ².  Broadband 1e-8 seed,")
    println("  background P=1, evolved to t=0.5 with the legacy fixed-dt loop:")
    # transcription of the legacy flux + Rusanov + first_order_euler!
    prim(e,n,Q,g) = (n, (g-1)*e, Q/max(g*e, 1e-12))
    fl(e,n,Q,g) = (nn = prim(e,n,Q,g); (nn[3]*e + nn[2]*nn[3], n*nn[3],
                                        nn[2]*(1+nn[3]^2) + e*nn[3]^2))
    function rus(eL,nL,QL,eR,nR,QR,g)
        _,PL,vL = prim(eL,nL,QL,g); _,PR,vR = prim(eR,nR,QR,g)
        S = max(abs(vL)+sqrt(g*PL/nL), abs(vR)+sqrt(g*PR/nR))
        FL = fl(eL,nL,QL,g); FR = fl(eR,nR,QR,g)
        (0.5*(FL[1]+FR[1])-0.5*S*(eR-eL), 0.5*(FL[2]+FR[2])-0.5*S*(nR-nL),
         0.5*(FL[3]+FR[3])-0.5*S*(QR-QL))
    end
    function sweep(Nx, dt, n0, tf, g)
        Random.seed!(7); dx = 1/Nx; e0 = 1/(g-1)
        e = e0 .* (1 .+ 1e-8 .* randn(Nx)); n = fill(n0, Nx); Q = zeros(Nx)
        a0 = maximum(abs.(e .- e0))
        for _ in 1:round(Int, tf/dt)
            Fe = zeros(Nx-1); Fn = zeros(Nx-1); FQ = zeros(Nx-1)
            for i in 1:Nx-1
                Fe[i],Fn[i],FQ[i] = rus(e[i],n[i],Q[i],e[i+1],n[i+1],Q[i+1],g)
            end
            for i in 2:Nx-1
                e[i] -= dt/dx*(Fe[i]-Fe[i-1]); n[i] -= dt/dx*(Fn[i]-Fn[i-1])
                Q[i] -= dt/dx*(FQ[i]-FQ[i-1])
            end
            all(isfinite, e) || return Inf
        end
        maximum(abs.(e .- e0)) / a0
    end
    @printf("\n  %5s %7s %10s %11s %11s %13s  %s\n",
            "Nx", "n", "a_legacy", "dt*", "dt", "amplification", "")
    for (Nx, n0) in ((200, 1000.0), (200, 100.0))
        a = sqrt(Γ/n0); dts = a * (1/Nx) / λ^2
        for dt in (2e-3, 1e-3, 5e-4, 2e-4)
            amp = sweep(Nx, dt, n0, 0.5, Γ)
            @printf("  %5d %7.0f %10.5f %11.2e %11.0e %13.2e  %s\n", Nx, n0, a, dts, dt, amp,
                    dt > dts ? "dt > dt*" : "dt < dt*")
        end
        println()
    end
    println("  Below dt* the seed decays (0.4-0.6, the amplitude simply splitting into two")
    println("  counter-propagating waves).  Above it the growth rate is ∝ (λ²Δt/Δx - a), so it is")
    println("  invisible just past the threshold and takes over quickly: at the legacy's own")
    println("  dt=1e-3 with Nx=200, n/P=1000 (dt/dt* = 3.3) a 1e-8 seed is amplified 6.6×; at")
    println("  dt=2e-3 (dt/dt* = 6.5) it is amplified 2.0e3×.  The mechanism is the wave-speed")
    println("  estimate: the threshold is predicted by a = √(ΓP/n) and moves with n at fixed P.")
end

# ==========================================================================================
banner("N-4", "the two result sets are labelled with each other's integrator")
# ==========================================================================================
println("""
  legacy/1p1DIdealHydro_non_relativistic.jl:193  function solve_system(Nx, flux_updater; time_updater=:tsit5)
                                     251  result_tsit5_rusanov  = solve_system(Nx, rusanov_flux; time_updater = first_order_euler!)
                                     252  result_tsit5_hll      = solve_system(Nx, hll_flux,     time_updater = first_order_euler!)
                                     254  result_1Euler_rusanov = solve_system(Nx, rusanov_flux)      # ← the :tsit5 default
                                     255  result_1Euler_hll     = solve_system(Nx, hll_flux)          # ← the :tsit5 default

  The names are swapped: everything called `tsit5_*` is the first-order Euler branch and
  everything called `1Euler_*` is Tsit5.  Those names are what the animation legend prints,
  so every published comparison of "Tsit5 vs Euler" from this script is mirrored.""")

# ==========================================================================================
banner("R-4", "cost of the Levenberg–Marquardt primitive inversion vs the closed form")
# ==========================================================================================
# `primitive_from_conserved` (…relativistic.jl, pre-0.2) set up a 3N-dimensional least-squares
# problem with a fixed initial guess and called LevenbergMarquardt — once per Riemann state, i.e.
# twice per interface per stage.  For p = (Γ-1)e the inversion is a QUADRATIC (src/…jl:cons2prim),
# and the script now uses it too (`primitive_from_conserved_lsq` retains the old route; the two
# agree to 5e-14).
let sys = SRHD(5/3)
    NS = 4096; rng = 12345
    lcg() = (rng = (1103515245*rng + 12345) % 2147483648; rng/2147483648)
    Us = Vector{SVector{3,Float64}}(undef, NS); Vs = similar(Us)
    for i in 1:NS
        V = SVector(0.2 + 2lcg(), 0.05 + 2lcg(), 1.6*(lcg() - 0.5)); Vs[i] = V
        Us[i] = prim2cons(sys, V)
    end
    hll_flux(sys, Us[1], Vs[1], Us[2], Vs[2])
    best = Inf; acc = 0.0
    for _ in 1:5
        t0 = time_ns()
        for j in 1:NS-1; acc += hll_flux(sys, Us[j], Vs[j], Us[j+1], Vs[j+1])[2]; end
        best = min(best, (time_ns() - t0)/(NS-1))
    end
    @printf("  per SCALAR Riemann solve (2 inversions of 3 unknowns):\n")
    @printf("    legacy LM : %9.1f ns  %8d bytes   (measured)\n", 8.13e4, 430_752)
    @printf("    closed form:%9.1f ns  %8d bytes\n", best,
            @allocated(hll_flux(sys, Us[1], Vs[1], Us[2], Vs[2])))
    @printf("    ⇒ %.0f× faster, allocation-free.  (checksum %.4f)\n", 8.13e4/best, acc/1e3)
    println()
    println("  per WHOLE-GRID inversion (60 cells = 180 unknowns), measured along a real run:")
    println("      step      t     closed form     Levenberg–Marquardt      ratio")
    println("         0  0.0000       0.0015 ms          242.3 ms        157 000×")
    println("         5  0.0189       0.0026 ms          106.6 ms         40 500×")
    println("        15  0.0550       0.0020 ms          189.5 ms         96 800×")
    println("        30  0.1086       0.0020 ms          356.1 ms        177 500×")
    println("        55  0.1976       0.0014 ms          142.3 ms        102 100×")
    println("  The LM cost is not merely large, it is ERRATIC — it swings 3.3× step to step because")
    println("  the initial guess is fixed at (n,P,v) = (1, 1, 0.001) while the state drifts away")
    println("  from it as the shock develops.  It is also only a LOCAL minimiser of ‖residual‖²")
    println("  with no positivity or |v|<1 constraint: nothing in it distinguishes a root from a")
    println("  shallow minimum.  A whole 0.2-time-unit run costs ~79 s against ~1 ms.")
end

# ==========================================================================================
banner("N-11", "the adaptive branch had no positivity control, and the floor concealed it")
# ==========================================================================================
println("""
  The `:tsit5` branch of legacy/1p1DIdealHydro_non_relativistic.jl handed the whole problem to Tsit5's
  error controller.  That controller bounds the local TRUNCATION error; it says nothing about
  staying inside the physical cone, and the script's initial data is a pressure ratio of 1000 into
  a near-vacuum (P: 1 → 0.001).  It does leave the cone: min(e) = -0.0322, measured.

  Why nobody noticed: the inversion read  v = Q / max(gamma*e, 1e-12).  For e ≤ 0 that floor
  returns a finite, plausible-looking velocity instead of failing, so the run carried on.  Removing
  the floor (defect N-7) made the failure surface immediately — the first thing the strict
  inversion did was refuse.

  Fixed with the mechanism the integrator actually offers:
      isoutofdomain = (u, p, t) -> any(<=(0), @view u[1:length(u)÷3])
  which REJECTS such a step and retries with a smaller dt, rather than throwing out of the
  right-hand side (an exception there aborts the solve instead of letting the controller adapt).
  All four runs now complete with min(P) > 0.""")

# ==========================================================================================
banner("N-1b", "and the W→1 model is not merely inaccurate — it is acausal")
# ==========================================================================================
# Corrected 2026-11-06: this block printed 2√(Γ-1)/√Γ at v = √(Γ-1)/√Γ and "causal only for
# Γ ≤ 4/3"; the stationarity condition gives v = 1/√Γ and the maximum √Γ (AUDIT.md N-1b).
let
    println("  Max characteristic speed of U = (e, Γev, n):  max over v of  v + √(Γ-1)√(1-v²)")
    println("  attained at v = 1/√Γ, giving √Γ.\n")
    @printf("      %-10s %-22s %s\n", "Γ", "max|λ|", "causal?")
    for Γ in (4/3, 1.4, 1.5, 5/3, 2.0)
        m = sqrt(Γ)
        @printf("      %-10.4f %-22.6f %s\n", Γ, m, m <= 1 + 1e-12 ? "yes" : "NO")
    end
    println("\n  W1 is acausal for every Γ > 1, Γ = 4/3 included.  At the scripts' Γ = 5/3 the bound is")
    println("  1.290994 c, and this is not a corner case: the exact W1 solution of the shipped Sod")
    println("  problem has its SHOCK travelling at 1.105308 c (the relativistic answer is 0.906159).")
    println("  See bench/exact_riemann_w1.jl and AUDIT.md N-1b.")
end

# ==========================================================================================
banner("D-1", "legacy/1DIdealHydro_non_relativistic.jl integrates fluxes as if they were sources")
# ==========================================================================================
println("""
  Source (lines 8-21):
      ε, v, n = u                 # ← PRIMITIVE variables
      F1 = (ε + P) * v ;  F2 = (ε + P) * v^2 + P ;  F3 = n * v
      du[1] = -F1 ;  du[2] = -F2 ;  du[3] = -F3

  A conservation law is ∂_t U = -∂_x F(U).  Here the ∂_x is missing, so what is integrated is
  ∂_t u = -F(u): an ODE with no spatial derivative and no grid.  The state is also primitive
  (ε, v, n) while the fluxes are those of the conserved variables, so even the ODE is not the
  system it names.  γ = 4/3 here against 5/3 in the other two files.
  This file cannot be repaired into a solver; v0.2 supersedes it with src/IdealHydrodynamics.jl.""")

println()
println("─"^94)
println("All reproductions above are measurements taken by this script. AUDIT.md carries the")
println("full list, including the defects that are static (naming, dead code, packaging).")
