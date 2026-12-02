# NOTE 2026-09-02 (docs/AUDIT.md N-1). Despite the file name this is NOT the non-relativistic
# (compressible Euler) system.  The conserved variables are U = (e, (e+p)v, n) with p = (Γ-1)e —
# the relativistic system with every Lorentz factor set to one.  Its flux Jacobian has eigenvalues
# λ_± = v ± √(Γ-1)·√(1-v²), NOT v ± √(ΓP/n), and n does not enter them at all.  Benchmarked in
# bench/run_benchmarks.jl (B1b): the scheme converges, but to a Sod star pressure of 0.4118 against
# the relativistic 0.31587 — 30% away.  Use `IdealHydrodynamics.SRHD` for physics.

using DifferentialEquations, NLsolve, Plots, LeastSquaresOptim, LsqFit,Statistics, Optim, Interpolations, LinearAlgebra, BenchmarkTools, StaticArrays, Printf


# EoS
function PEoS(e,gamma)
    return (gamma - 1) * e
end

#inverse EoS
global function eEoS(P,gamma)
    return P/(gamma-1)
end 

function define_conserved(n, P, v,gamma)
    e = eEoS(P, gamma)
    n = n
    Q = v .* (P + e) 
    return e, n, Q
end

#analytic inversion
function primitive_from_conserved(e, n, Q, gamma; strict=true)
    # FIX 2026-09-02 (docs/AUDIT.md N-7): this used to read `Q / max(gamma * e, 1e-12)`.  For e ≤ 0 —
    # which is what a scheme in trouble produces — that silently returns a plausible-looking
    # velocity of order 1e12 instead of failing, so a run that has left the physical cone keeps
    # going and merely looks noisy.  With the floor gone, `strict=true` (the marching loops) says
    # so, and `strict=false` (the ODE right-hand side) yields NaN, which is the signal an adaptive
    # integrator acts on — see N-11.
    emin = minimum(e)
    if emin <= 0
        strict && error("primitive_from_conserved: non-positive energy density, min(e) = $emin " *
                        "— the run has left the physical cone (check the CFL and wave speeds)")
        v = @. ifelse(e > 0, Q / (gamma * e), NaN)
        return n, PEoS(e, gamma), v
    end
    v = @. Q / (gamma * e)
    P = PEoS(e,gamma)
    return n, P , v
end

#numerical inversion
#function primitive_from_conserved(e, n, Q)
#    len_e = length(e)
#    P_guess = ones(len_e)
#    v_guess = zeros(len_e)
#
#    conserved1(P) = eEoS(P)
#    conserved2(P,v)  = v .* (P .+ e)
#
#    function equations(vars)
#        P = vars[1:len_e]
#        v = vars[len_e+1:2len_e]
#        return vcat(
#            e .- conserved1(P),
#            Q .- conserved2(P,v)
#        )
#    end
#
#    sol = optimize(equations, vcat(P_guess, v_guess), LevenbergMarquardt())
#
#    P = sol.minimizer[1:len_e]
#    v = sol.minimizer[len_e+1:2*len_e]
#
#    P =  length(P) == 1 ? P[1] : P
#    v =  length(v) == 1 ? v[1] : v
#
#    return n, P, v
#end

function initial_conditions(Nx,gamma)
    n = ones(Nx)
    P = ones(Nx)
    v = zeros(Nx) .+0.0001

    # Left and right states
    n[1:Nx÷2] .= 1.0
    P[1:Nx÷2] .= 1.0

    n[Nx÷2+1:end] .= 0.001
    P[Nx÷2+1:end] .= 0.001

    # Compute conserved variables
    e, n, Q = define_conserved(n, P,v,gamma)

    return e, n, Q
end

# Flux function
function flux(e,n,Q,gamma)
    n, P, v = primitive_from_conserved(e, n, Q,gamma; strict=false)
    f1 = v .* e .+ P .* v
    f2 = n .*v
    f3 = P .* (1 .+ v.^2)  .+ e .* v.^2
    return f1, f2, f3
end

function hll_flux(eL, nL, QL, eR, nR, QR,gamma)
    nL, PL, vL = primitive_from_conserved(eL, nL, QL,gamma; strict=false)
    nR, PR, vR = primitive_from_conserved(eR, nR, QR,gamma; strict=false)

    # FIX 2026-09-02 (docs/AUDIT.md N-1): this used to be the compressible-Euler sound speed
    #     cL = sqrt(gamma * PL / nL)
    # which is not a characteristic speed of the system integrated here, and which depends on the
    # PASSIVELY ADVECTED charge n.  The true eigenvalues are v ± √(Γ-1)·√(1-v²); with the old
    # estimate SL and SR stopped bracketing them (by up to 20× for n/P = 1000), which voids HLL's
    # upwinding and its positivity property.
    cL = sqrt(gamma - 1) * sqrt(max(1 - vL^2, 0.0))
    cR = sqrt(gamma - 1) * sqrt(max(1 - vR^2, 0.0))

    SL = min(vL - cL, vR - cR)  # Left wave speed
    SR = max(vL + cL, vR + cR)  # Right wave speed
    SR = max(SR, SL + 1e-10)

    # Compute fluxes
    FL_e, FL_n, FL_Q = flux(eL, nL, QL,gamma)
    FR_e, FR_n, FR_Q = flux(eR, nR, QR,gamma)

    if SL > 0
        return FL_e, FL_n, FL_Q
    elseif SR < 0
        return FR_e, FR_n, FR_Q
    else
        F_e = (SR * FL_e - SL * FR_e + SL * SR * (eR - eL)) /  max(SR - SL, 1e-10)
        F_n = (SR * FL_n - SL * FR_n + SL * SR * (nR - nL)) /  max(SR - SL, 1e-10)
        F_Q = (SR * FL_Q - SL * FR_Q + SL * SR * (QR - QL)) /  max(SR - SL, 1e-10)
        return F_e, F_n, F_Q
    end
end

function rusanov_flux(eL, nL, QL, eR, nR, QR,gamma)
    nL, PL, vL = primitive_from_conserved(eL, nL, QL,gamma; strict=false)
    nR, PR, vR = primitive_from_conserved(eR, nR, QR,gamma; strict=false)


    # FIX 2026-09-02 (docs/AUDIT.md N-1): see hll_flux above — √(γP/n) is not this system's sound
    # speed.  Rusanov's dissipation coefficient must dominate the true |λ|, otherwise the von
    # Neumann condition becomes a ≥ λ²Δt/Δx and a fixed dt silently amplifies round-off.
    cL = sqrt(gamma - 1) * sqrt(max(1 - vL^2, 0.0))
    cR = sqrt(gamma - 1) * sqrt(max(1 - vR^2, 0.0))

    # Max wave speed
    Smax = max(abs(vL) + cL, abs(vR) + cR)

    # Compute fluxes
    FL_e, FL_n, FL_Q = flux(eL, nL, QL,gamma)
    FR_e, FR_n, FR_Q = flux(eR, nR, QR,gamma)

    # Rusanov (Local Lax-Friedrichs) flux
    F_e = 0.5 * (FL_e + FR_e) - 0.5 * Smax * (eR - eL)
    F_n = 0.5 * (FL_n + FR_n) - 0.5 * Smax * (nR - nL)
    F_Q = 0.5 * (FL_Q + FR_Q) - 0.5 * Smax * (QR - QL)

    return F_e, F_n, F_Q
end

function first_order_euler!(flux_updater,e, n, Q, dx, dt, gamma)
    Nx = length(e)

    # Flux storage
    F_e = zeros(Nx-1)
    F_n = zeros(Nx-1)
    F_Q = zeros(Nx-1)
    # Compute fluxes at cell interfaces
    for i in 1:Nx-1
        F_e[i], F_n[i], F_Q[i] = flux_updater(e[i], n[i], Q[i],
                                              e[i+1], n[i+1], Q[i+1], gamma)
    end

    # Update conserved variables
    for i in 2:Nx-1
        e[i] -= dt / dx * (F_e[i] - F_e[i-1])
        n[i] -= dt / dx * (F_n[i] - F_n[i-1])
        Q[i] -= dt / dx * (F_Q[i] - F_Q[i-1])
    end

    return e, n, Q
end

function hydro_rhs!(du, u, p, t)
    Nx = length(u) ÷ 3 
    dx, gamma, flux_updater = p  

    # Flux storage
    F1 = zeros(Nx-1)
    F2 = zeros(Nx-1)
    F3 = zeros(Nx-1)

    e = @view u[1:Nx]
    n = @view u[Nx+1:2Nx]
    Q = @view u[2Nx+1:3Nx]

    de = @view du[1:Nx]
    dn = @view du[Nx+1:2Nx]
    dQ = @view du[2Nx+1:3Nx]

    @inbounds @simd for i in 1:Nx-1
        Q1_L, Q2_L, Q3_L = e[i], n[i], Q[i]
        Q1_R, Q2_R, Q3_R = e[i+1], n[i+1], Q[i+1]
        F1[i], F2[i], F3[i] = flux_updater(Q1_L, Q2_L, Q3_L, Q1_R, Q2_R, Q3_R,gamma)
    end

    @inbounds @simd for i in 2:Nx-1
        de[i] = -1 / dx * (F1[i] - F1[i-1])
        dn[i] = -1 / dx * (F2[i] - F2[i-1])
        dQ[i] = -1 / dx * (F3[i] - F3[i-1])
    end

    # FIX 2026-09-02 (docs/AUDIT.md N-2): du[1] and du[Nx] of each block were never assigned.  An
    # in-place ODE right-hand side must write every entry; `similar(u)` is not zeroed by contract.
    @inbounds for d in (de, dn, dQ)
        d[1] = d[2]; d[Nx] = d[Nx-1]
    end

    return nothing
end

function solve_system(Nx, flux_updater;time_updater =:tsit5)
    L = 1.0
    dx = L / Nx
    Tfinal = 0.2
    gamma = 5/3

    # Initialize from meaningful (n, v, P)
    e, n, Q = initial_conditions(Nx,gamma)

    if time_updater == :tsit5
        u0 = vcat(e, n, Q)  # Store all variables in a single vector
        tspan = (0.0, Tfinal)
        p = (dx, gamma, flux_updater)
        prob = ODEProblem(hydro_rhs!, u0, tspan, p)
        # FIX 2026-09-02 (docs/AUDIT.md N-10): twelve digits of TIME accuracy on a scheme whose spatial
        # error is ~1e-2 here.  bench/ B2 measures forward Euler and SSPRK3 agreeing to <1%.
        #
        # FIX 2026-09-02 (docs/AUDIT.md N-11): this branch had NO positivity control.  Tsit5's error
        # controller bounds the local TRUNCATION error, which says nothing about staying inside
        # the physical cone, and this initial data is a pressure ratio of 1000 into a near-vacuum.
        # It does drive e < 0 (measured: min(e) = -0.0322) — the old `max(gamma*e, 1e-12)` floor in
        # the inversion is what concealed it.  `isoutofdomain` is the mechanism the integrator
        # actually offers: it rejects such a step and retries with a smaller dt.
        sol = solve(prob, Tsit5(); reltol=1e-8, abstol=1e-8,
                    isoutofdomain = (u, p, t) -> any(<=(0), @view u[1:length(u)÷3]))

        u1 = []
        u2 = []
        u3 = []
        num_steps = length(sol.t)

        for i in 1:num_steps
            u = sol.u[i]
            ee = u[1:Nx]
            n = u[Nx+1:2Nx]
            Q = u[2Nx+1:3Nx]
            u1_i, u2_i, u3_i =  primitive_from_conserved(ee, n, Q,gamma)
            push!(u1, u1_i)
            push!(u2, u2_i)
            push!(u3, u3_i)
        end

        return [sol.t,u1,u2,u3]
    end

    # Time-stepping loop
    t = 0.0
    u1 = Vector{Vector{Float64}}()
    u2 = Vector{Vector{Float64}}()
    u3 = Vector{Vector{Float64}}()
    times = Float64[]
    CFL = 0.4

    # FIX 2026-09-02 (docs/AUDIT.md N-6): dt was hard-wired to 0.001 with no reference to dx, so the
    # stability of the run depended on Nx by accident.  Size the step from the true maximum
    # signal speed instead, and clip it so the run lands exactly on Tfinal.
    while t < Tfinal - 1e-14
        _, Pc, vc = primitive_from_conserved(e, n, Q, gamma)
        Smax = maximum(@. abs(vc) + sqrt(gamma - 1) * sqrt(max(1 - vc^2, 0.0)))
        dt = min(CFL * dx / Smax, Tfinal - t)
        dt > 0 || break

        e,n,Q  = time_updater(flux_updater, e, n, Q, dx, dt, gamma)
        t += dt

        u1_i,u2_i,u3_i = primitive_from_conserved(e, n, Q,gamma)
        push!(u1, copy(u1_i))
        push!(u2, copy(u2_i))
        push!(u3, copy(u3_i))
        push!(times, t)
    end
    return [times, u1, u2, u3]
end

Nx=50

# FIX 2026-09-02 (docs/AUDIT.md N-4): these four names used to be swapped — `result_tsit5_*` was
# built with `time_updater = first_order_euler!` and `result_1Euler_*` took the `:tsit5` default.
# The names are what the animation legend prints, so every Tsit5-vs-Euler comparison this script
# produced was mirrored.
result_1Euler_rusanov = solve_system(Nx, rusanov_flux; time_updater = first_order_euler!)
result_1Euler_hll     = solve_system(Nx, hll_flux;     time_updater = first_order_euler!)

result_tsit5_rusanov  = solve_system(Nx, rusanov_flux)
result_tsit5_hll      = solve_system(Nx, hll_flux)


# FIX 2026-09-02 (docs/AUDIT.md N-16): `match_time_series` and `plot_results` were defined BOTH here
# and in plotting.jl, and the two copies had already drifted apart (different `@assert` message,
# different axis handling).  Use the one file.
include("plotting.jl")


result_tsit5_hll_matched = match_time_series(result_tsit5_rusanov[1], result_tsit5_hll)
result_1Euler_rusanov_matched = match_time_series(result_tsit5_rusanov[1], result_1Euler_rusanov)
result_1Euler_hll_matched = match_time_series(result_tsit5_rusanov[1], result_1Euler_hll)

result_vector = [result_tsit5_rusanov, result_tsit5_hll_matched,
                 result_1Euler_rusanov_matched, result_1Euler_hll_matched]
string_vector = ["tsit5 rusanov", "tsit5 hll", "1st-order Euler rusanov", "1st-order Euler hll"]

# FIX 2026-09-02 (docs/AUDIT.md N-5): the two rows below referred to `result_*_relativistic`, which is
# defined in 1p1DIdealHydro_relativistic.jl and nowhere here — this script could only run if that
# one had already been run into the same session, and errored otherwise.  Included on request.
if @isdefined(result_tsit5_rusanov_relativistic) && @isdefined(result_1Euler_rusanov_relativistic)
    push!(result_vector, match_time_series(result_tsit5_rusanov[1], result_tsit5_rusanov_relativistic))
    push!(result_vector, match_time_series(result_tsit5_rusanov[1], result_1Euler_rusanov_relativistic))
    append!(string_vector, ["tsit5 rusanov relativistic", "1st-order Euler rusanov relativistic"])
end


plot_results(result_vector,string_vector;frames=40)

