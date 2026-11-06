using IdealHydrodynamics, Test, StaticArrays, LinearAlgebra, Printf

# the exact SRHD Riemann solution lives in bench/ (not a package dependency); load it for the
# one test that needs a reference profile rather than an identity
include(joinpath(@__DIR__, "..", "bench", "exact_riemann_ur.jl"))
using .ExactRiemannUR
solve_riemann_ur_for_test(L, R; Γ = 5/3) =
    (s = solve_riemann_ur(L..., R...; Γ); ξ -> sample_riemann_ur(s, ξ)[2])

const SYSTEMS = (SRHD(5/3), SRHD(4/3), W1(5/3), W1(4/3))

# ------------------------------------------------------------------------------------------
# Allocation measurement.
#
# `@allocated f(x)` on a single call does not measure `f`: it measures `f` plus whatever the
# compiler decided to box around the measurement, and that decision is not stable across Julia
# versions.  Measured here on the same source: the two testsets below, written as a bare
# `@allocated call == 0`, reported 0 B on 1.11+ and 32 B (solver) / 128 B (rhs) on 1.9 and 1.10 —
# constant-propagation folding the loop variable away on the newer compiler, nothing about this
# package.  So call the kernel n times and once, and difference: the harness's own fixed cost
# cancels and what is left is the cost of one more call.  The `Ref(n)[]` keeps `n` off the
# compiler's books, otherwise it specialises the driver per literal and unrolls the loop away.
_nsolve(s, sys, UL, VL, UR, VR, n::Int) =
    (a = zero(UL); for _ in 1:n; a += s(sys, UL, VL, UR, VR); end; a)
_nrhs(dU, U, sys, g, slv, ws, lim, n::Int) =
    (for _ in 1:n; hydro_rhs!(dU, U, sys, g, slv, ws; limiter = lim); end)

function per_call_bytes(driver, args, n::Int)
    driver(args..., 2)                                    # warm up
    a1 = @allocated driver(args..., Ref(1)[])
    an = @allocated driver(args..., Ref(n)[])
    (an - a1) / (n - 1)
end

@testset "IdealHydrodynamics" begin

# ------------------------------------------------------------------------------------------
@testset "primitive recovery is an exact inverse" begin
    for sys in SYSTEMS
        worst = 0.0
        for n in (1e-3, 0.125, 1.0, 50.0), p in (1e-6, 0.1, 1.0, 1e3),
            v in (-0.99, -0.5, -1e-8, 0.0, 1e-8, 0.5, 0.9, 0.99)
            V = SVector(n, p, v)
            U = prim2cons(sys, V)
            V2 = cons2prim(sys, U)
            worst = max(worst, maximum(abs.((V2 .- V) ./ SVector(n, p, max(abs(v), 1.0)))))
        end
        @test worst < 1e-12
        @info "round-trip" sys worst
    end
end

# ------------------------------------------------------------------------------------------
@testset "wave speeds are the flux-Jacobian eigenvalues" begin
    for sys in SYSTEMS
        worst = 0.0
        for n in (0.2, 1.0), p in (0.05, 1.0, 20.0), v in (-0.8, -0.3, 0.0, 0.3, 0.8)
            V = SVector(n, p, v)
            U = prim2cons(sys, V)
            J = zeros(3, 3)                                  # numerical dF/dU (central, complex-free)
            for j in 1:3
                h = 1e-6 * max(abs(U[j]), 1.0)
                ej = SVector(j == 1, j == 2, j == 3) .* h
                Fp = flux(sys, U .+ ej, cons2prim(sys, U .+ ej))
                Fm = flux(sys, U .- ej, cons2prim(sys, U .- ej))
                J[:, j] .= (Fp .- Fm) ./ (2h)
            end
            num = sort(real.(eigvals(J)))
            λm, λp = wavespeeds(sys, V)
            ana = sort([λm, v, λp])                          # contact eigenvalue is v
            worst = max(worst, maximum(abs.(num .- ana)))
        end
        @test worst < 1e-6
        @info "eigenvalues" sys worst
    end
end

# ------------------------------------------------------------------------------------------
@testset "Riemann solvers are consistent" begin
    for sys in SYSTEMS, solver in (rusanov_flux, hll_flux, hllc_flux)
        V = SVector(0.7, 1.3, 0.25); U = prim2cons(sys, V)
        @test maximum(abs.(solver(sys, U, V, U, V) .- flux(sys, U, V))) < 1e-12
    end
end

# ------------------------------------------------------------------------------------------
@testset "HLLC sharpens the contact; the T^{μν} sector stays exactly uniform" begin
    # Uniform p and v, jump in the advected charge n: the exact solution translates the jump
    # rigidly at speed v.  The (T^{00},T^{0x}) sector must stay uniform to round-off for every
    # solver; the charge is smeared by all of them (upwinding a discontinuity is diffusive at
    # CFL<1) but HLLC, which upwinds it at the contact speed instead of the acoustic speed,
    # must be measurably sharper.
    for sys in (SRHD(5/3), W1(5/3))
        grid = Grid(200)
        U0 = riemann_ic(sys, grid, (1.0, 1.0, 0.4), (0.2, 1.0, 0.4))
        widths = Dict{Symbol,Int}()
        for (name, solver) in ((:rusanov, rusanov_flux), (:hll, hll_flux), (:hllc, hllc_flux))
            r = simulate(sys, grid, U0; solver, integrator = :ssprk2, limiter = :none,
                         CFL = 0.4, t_final = 0.25)
            n, p, v = primitives(sys, r.U)
            # cells strictly between the two plateaux = smearing width
            widths[name] = count(x -> 0.2 + 1e-6 < x < 1.0 - 1e-6, n[3:end-2])
            @test all(isfinite, n) && all(p .> 0)
            @test maximum(abs.(v .- 0.4)) < 1e-9          # the (T00,T0x) sector stays uniform
            @test maximum(abs.(p .- 1.0)) < 1e-9
        end
        @info "contact smearing (cells), first order" sys widths
        @test widths[:hllc] < 0.75 * widths[:hll]
        @test widths[:hll] <= widths[:rusanov]

        # With MUSCL the limiter dominates the width, so the three solvers converge to the same
        # ~14 cells; HLLC keeps its edge in L1 because it still upwinds the charge at the contact.
        l1 = Dict{Symbol,Float64}()
        for (name, solver) in ((:rusanov, rusanov_flux), (:hll, hll_flux), (:hllc, hllc_flux))
            r = simulate(sys, grid, U0; solver, integrator = :ssprk2, limiter = :mc,
                         CFL = 0.4, t_final = 0.25)
            n, p, v = primitives(sys, r.U)
            nex = [x < 0.5 + 0.4r.t ? 1.0 : 0.2 for x in grid.x]
            l1[name] = sum(abs.(n .- nex)) / grid.Nx
            @test all(n .> 0) && all(p .> 0) && all(abs.(v) .< 1)
            @test maximum(abs.(v .- 0.4)) < 1e-9 && maximum(abs.(p .- 1.0)) < 1e-9
        end
        @info "contact L1(n), MUSCL :mc" sys l1
        @test l1[:hllc] < l1[:hll] < l1[:rusanov]
        @test l1[:hll] < 0.5 * widths[:hll] / grid.Nx * 2      # MUSCL is far better than 1st order
    end
end

# ------------------------------------------------------------------------------------------
@testset "MUSCL reaches second order and never leaves the physical cone" begin
    sys = SRHD(5/3)
    # smooth interior pulse with outflow edges: the waves stay away from the boundary, so the
    # measured rate is the scheme's, not the boundary treatment's
    ic(g) = begin
        U = Matrix{Float64}(undef, 3, g.Nx)
        for i in 1:g.Nx
            b = exp(-300 * (g.x[i] - 0.5)^2)
            U[:, i] .= prim2cons(sys, SVector(1.0 + 0.05b, 1.0 + 0.05b, 0.0))
        end
        U
    end
    gref = Grid(6400)
    for (lim, integ, lo, hi) in ((:none, :ssprk2, 0.85, 1.20),
                                 (:minmod, :ssprk2, 1.75, 2.25),
                                 (:mc, :ssprk3, 1.75, 2.25),
                                 (:vanleer, :ssprk3, 1.75, 2.25))
        rr = simulate(sys, gref, ic(gref); solver = hll_flux, integrator = integ,
                      limiter = lim, CFL = 0.3, t_final = 0.15)
        _, pref, _ = primitives(sys, rr.U)
        errs = Float64[]
        for Nx in (200, 800)
            g = Grid(Nx)
            r = simulate(sys, g, ic(g); solver = hll_flux, integrator = integ,
                         limiter = lim, CFL = 0.3, t_final = 0.15)
            _, p, _ = primitives(sys, r.U)
            st = gref.Nx ÷ Nx
            pr = [sum(@view pref[(i-1)*st+1 : i*st]) / st for i in 1:Nx]
            push!(errs, sum(abs.(p .- pr)) / Nx)
        end
        rate = log(errs[1] / errs[2]) / log(4)
        @info "smooth order" lim integ rate
        @test lo < rate < hi
    end

    # the reconstruction guard: hard problems must stay physical under every limiter
    for lim in LIMITERS, (L, R, tend) in (((1.0, 1e6, 0.0), (1.0, 1.0, 0.0), 0.02),
                                          ((1.0, 1.0, 0.999), (1.0, 1.0, -0.999), 0.15),
                                          ((1.0, 1.0, 0.0), (1e-6, 1e-10, 0.0), 0.20))
        g = Grid(400)
        r = simulate(SRHD(5/3), g, riemann_ic(SRHD(5/3), g, L, R); solver = hllc_flux,
                     integrator = :ssprk3, limiter = lim, CFL = 0.3, t_final = tend)
        n, p, v = primitives(SRHD(5/3), r.U)
        @test all(isfinite, p) && all(p .> 0) && all(n .> 0) && all(abs.(v) .< 1)
    end

    @test_throws ArgumentError limiter_function(:notalimiter)
end

# ------------------------------------------------------------------------------------------
@testset "cell_admissible agrees with cons2prim exactly" begin
    # This is the regression for a real defect: `is_admissible` used to omit the `x > 0` test that
    # `cons2prim` performs, so `simulate` accepted states `cons2prim` then refused, the
    # a-posteriori fallback never fired, and a strong double rarefaction ran away to T^{00} ~ -1e22.
    for sys in SYSTEMS
        rng = 987654321
        lcg() = (rng = (1103515245 * rng + 12345) % 2147483648; rng / 2147483648)
        mismatches = 0
        for _ in 1:20_000
            # deliberately sample well outside the physical cone
            U = SVector(4 * (lcg() - 0.4), 6 * (lcg() - 0.5), 3 * (lcg() - 0.3))
            strict_ok = try
                V = cons2prim(sys, U)
                all(isfinite, V) && V[1] > 0
            catch err
                err isa ConsToPrimError ? false : rethrow()
            end
            strict_ok == cell_admissible(sys, U) || (mismatches += 1)
        end
        @test mismatches == 0
    end
end

# ------------------------------------------------------------------------------------------
@testset "a-posteriori fallback keeps strong rarefactions admissible" begin
    # Symmetric receding rarefactions.  The exact star pressure is closed form,
    #   p* = p₀ exp[-(Γ/√(Γ-1)) atanh v],  positive for every v < 1 (this EoS never makes vacuum).
    sys = SRHD(5/3); Γ = 5/3; k = sqrt(Γ - 1)
    for v in (0.9, 0.95, 0.99), lim in (:none, :minmod, :mc), sv in (hll_flux, hllc_flux)
        g = Grid(400)
        r = simulate(sys, g, riemann_ic(sys, g, (1.0, 1.0, -v), (1.0, 1.0, v));
                     solver = sv, integrator = :ssprk3, limiter = lim, CFL = 0.3, t_final = 0.2)
        n, p, vv = primitives(sys, r.U)
        @test all(isfinite, p) && minimum(p) > 0 && minimum(n) > 0 && maximum(abs.(vv)) < 1
        pstar = exp(-(Γ / k) * atanh(v))
        # The plateau must be resolved, not sailed past. This used to be a ONE-SIDED bound
        # (min p < 1.05 p*), written when every scheme undershot it; characteristic
        # reconstruction moved v=0.99/:mc from 35% below p* to 6% above, which tripped it.
        @test minimum(p) < pstar * 1.15
    end
    # ...and the projection is what closed that gap: at v=0.99 it lands far nearer the exact
    # plateau than limiting the primitive variables does.
    let v = 0.99, g = Grid(400), pstar = exp(-(Γ / k) * atanh(v))
        err = Dict{Symbol,Float64}()
        for sp in (:primitive, :characteristic)
            r = simulate(sys, g, riemann_ic(sys, g, (1.0, 1.0, -v), (1.0, 1.0, v));
                         solver = hllc_flux, integrator = :ssprk3, limiter = :mc,
                         limiter_space = sp, CFL = 0.3, t_final = 0.2)
            _, p, _ = primitives(sys, r.U)
            err[sp] = abs(minimum(p) / pstar - 1)
        end
        @info "double-rarefaction plateau, |min p/p* - 1|" err
        @test err[:characteristic] < 0.5 * err[:primitive]
    end
    # and the fallback must not fire on an ordinary run
    g = Grid(400)
    r = simulate(sys, g, riemann_ic(sys, g, (1.0,1.0,0.0), (0.125,0.1,0.0));
                 solver = hllc_flux, integrator = :ssprk2, limiter = :mc, CFL = 0.3, t_final = 0.35)
    @test r.nfallback == 0 && r.nreduce == 0
end

# ------------------------------------------------------------------------------------------
@testset "acoustic damping follows the scheme's von Neumann factor" begin
    sys = SRHD(5/3); Γ = 5/3; cs = sqrt(Γ - 1); A = 1e-6; CFL = 0.4; kmode = 4
    for Nx in (128, 256)
        g = Grid(Nx)
        U0 = Matrix{Float64}(undef, 3, Nx)
        w = Γ / (Γ - 1)
        for i in 1:Nx
            sgn = sin(2π * kmode * g.x[i])
            U0[:, i] .= prim2cons(sys, SVector(1.0, 1.0 + A*sgn, A*sgn/(w*cs)))
        end
        apply_bc!(U0, :periodic)
        r = simulate(sys, g, U0; solver = rusanov_flux, integrator = :euler, limiter = :none,
                     CFL = CFL, t_final = 0.5, bc = :periodic)
        _, p, _ = primitives(sys, r.U)
        amp = (maximum(p[2:end-1]) - minimum(p[2:end-1])) / 2 / A
        θ = 2π * kmode / Nx
        pred = abs(1 - im*CFL*sin(θ) - CFL*(1 - cos(θ)))^r.steps
        @test abs(amp / pred - 1) < 0.02
    end
end

# ------------------------------------------------------------------------------------------
@testset "the characteristic structure is the flux Jacobian's" begin
    # prim_jacobian and eigenvectors are derived by hand in src/; these check the algebra rather
    # than trusting it. A is compared against a finite-difference Jacobian assembled from
    # cons2prim / flux / prim2cons, and R must diagonalise it with the ANALYTIC wave speeds.
    for sys in SYSTEMS
        worstA = 0.0; worstD = 0.0
        for n in (0.3, 1.0), p in (0.2, 1.0, 30.0), v in (-0.8, -0.3, 0.0, 0.45, 0.9)
            V = SVector(n, p, v); U = prim2cons(sys, V)
            JU = zeros(3, 3); dUdV = zeros(3, 3)
            for j in 1:3
                h = 1e-6 * max(abs(U[j]), 1.0); e = SVector(j==1, j==2, j==3) .* h
                JU[:, j] .= (flux(sys, U .+ e, cons2prim(sys, U .+ e)) .-
                             flux(sys, U .- e, cons2prim(sys, U .- e))) ./ (2h)
                hv = 1e-6 * max(abs(V[j]), 1.0); ev = SVector(j==1, j==2, j==3) .* hv
                dUdV[:, j] .= (prim2cons(sys, V .+ ev) .- prim2cons(sys, V .- ev)) ./ (2hv)
            end
            A = prim_jacobian(sys, V)
            Anum = inv(dUdV) * JU * dUdV
            worstA = max(worstA, maximum(abs.(Array(A) .- Anum)) / max(maximum(abs.(Anum)), 1.0))
            R, L = eigenvectors(sys, V)
            λm, λp = wavespeeds(sys, V)
            worstD = max(worstD, maximum(abs.(Array(L * A * R) .- diagm([v, λm, λp]))))
            @test maximum(abs.(Array(L * R) - I)) < 1e-10
        end
        @info "characteristic structure" sys worstA worstD
        @test worstA < 1e-5        # finite-difference accuracy
        @test worstD < 1e-10
    end
end

# ------------------------------------------------------------------------------------------
@testset "characteristic reconstruction removes the strong-shock overshoot" begin
    # Limiting the primitive variables lets a jump in one characteristic field leak into another.
    # On an ultrarelativistic two-shock collision that shows up as a real TVD violation; projecting
    # onto the characteristic fields first removes it, and improves the L1 error at the same time.
    sys = SRHD(5/3); L = (1.0, 1.0, 0.99); R = (1.0, 1.0, -0.99)
    ex = solve_riemann_ur_for_test(L, R)
    over = Dict{Symbol,Float64}(); tv = Dict{Symbol,Float64}()
    for sp in (:primitive, :characteristic)
        g = Grid(800)
        r = simulate(sys, g, riemann_ic(sys, g, L, R); solver = hllc_flux, integrator = :ssprk3,
                     limiter = :mc, limiter_space = sp, CFL = 0.3, t_final = 0.20)
        _, p, _ = primitives(sys, r.U)
        pex = ex((g.x .- 0.5) ./ r.t)
        over[sp] = max(maximum(p) - maximum(pex), 0.0) / (maximum(pex) - minimum(pex))
        tv[sp] = sum(abs.(diff(p))) / sum(abs.(diff(pex)))
    end
    @info "strong-shock overshoot" over tv
    @test over[:primitive] > 1e-2                     # the defect is real
    @test over[:characteristic] < 0.05 * over[:primitive]
    @test tv[:characteristic] < 1.02                  # essentially TVD again
end

# ------------------------------------------------------------------------------------------
@testset "the right-hand side allocates nothing per cell" begin
    # The workspace exists so that a step costs no temporaries: what the right-hand side allocates
    # must therefore not depend on how many cells it sweeps.  Measured: 0 B/call from Julia 1.11
    # on, and a grid-independent 96 B/call on 1.9 and 1.10, which is the keyword tuple at the call
    # boundary — five words, once per call, not once per cell.
    sys = SRHD(5/3)
    for lim in (IdealHydrodynamics.noslope, IdealHydrodynamics.mc)
        b = Float64[]
        for Nx in (128, 4096)
            g = Grid(Nx)
            U = riemann_ic(sys, g, (1.0, 1.0, 0.0), (0.125, 0.1, 0.0))
            dU = similar(U); ws = Workspace(g)
            push!(b, per_call_bytes(_nrhs, (dU, U, sys, g, hllc_flux, ws, lim), 33))
        end
        @info "rhs bytes per call" limiter=lim Nx128=b[1] Nx4096=b[2]
        @test b[1] == b[2]                        # 32× the cells, not one byte more
        @test b[2] <= 128                         # and O(1) at that: the call boundary, no more
    end
end

# ------------------------------------------------------------------------------------------
@testset "conservation to round-off (periodic)" begin
    for sys in SYSTEMS, solver in (rusanov_flux, hll_flux, hllc_flux), lim in (:none, :mc)
        grid = Grid(128)
        U0 = Matrix{Float64}(undef, 3, grid.Nx)
        for i in 1:grid.Nx
            x = grid.x[i]
            U0[:, i] .= prim2cons(sys, SVector(1 + 0.3sin(2π*x), 1 + 0.5sin(4π*x), 0.2cos(2π*x)))
        end
        apply_bc!(U0, :periodic)
        r = simulate(sys, grid, U0; solver, integrator = :ssprk3, limiter = lim, CFL = 0.3,
                     t_final = 0.3, bc = :periodic)
        for k in 1:3
            # cells 1 and Nx are the periodic ghosts; sum over the real cells
            m0 = sum(@view U0[k, 2:grid.Nx-1]); m1 = sum(@view r.U[k, 2:grid.Nx-1])
            @test abs(m1 - m0) / max(abs(m0), 1e-12) < 1e-11
        end
    end
end

# ------------------------------------------------------------------------------------------
@testset "hot path does not allocate" begin
    sys = SRHD(5/3)
    UL = prim2cons(sys, SVector(1.0, 1.0, 0.0));  VL = cons2prim(sys, UL)
    UR = prim2cons(sys, SVector(0.125, 0.1, 0.0)); VR = cons2prim(sys, UR)
    for solver in (rusanov_flux, hll_flux, hllc_flux)
        # exactly zero, on every version tested (1.9 through 1.12)
        @test per_call_bytes(_nsolve, (solver, sys, UL, VL, UR, VR), 257) == 0
    end
end

# ------------------------------------------------------------------------------------------
@testset "unphysical conserved states are reported, not smoothed" begin
    sys = SRHD(5/3)
    @test_throws ConsToPrimError cons2prim(sys, SVector(1.0, 5.0, 1.0))      # |S| ≫ T00
    @test_throws ConsToPrimError cons2prim(sys, SVector(-1.0, 0.0, 1.0))     # negative energy
    @test_throws ConsToPrimError cons2prim(W1(5/3), SVector(-1.0, 0.0, 1.0))
    # ... and the check can be switched off inside a limiter
    @test all(isfinite, cons2prim(sys, SVector(1.0, 5.0, 1.0); check = false))
end

# ------------------------------------------------------------------------------------------
# hydro_rhs! as an operator, the CFL machinery, the limiters, periodic_grid, simulate's contract
include("known_answers.jl")

end
