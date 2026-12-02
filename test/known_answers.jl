# Known-answer tests, included from runtests.jl, for the public functions that the rest of the
# suite reaches only through `simulate`. They test `hydro_rhs!` as an operator (uniform states,
# the discrete Gauss theorem for both boundary rules, parity, linear data, and the truncation
# order, 1 for piecewise constant and 2 for every MUSCL limiter), `max_signal_speed` and `cfl_dt`
# against closed forms, the limiters against their Sweby functions φ(r), `periodic_grid` by
# geometry and by the convergence rate it protects, and the snapshot and step-count contract of
# `simulate`.
#
# Every block has a negative control, the same check fed a state or an implementation known to be
# wrong, which must fail. Every block also counts the checks it ran, so a loop that ran zero times
# fails.

include(joinpath(@__DIR__, "..", "bench", "exact_riemann_w1.jl"))   # self-contained, no deps
using .ExactRiemannW1: max_signal_speed_w1

const KA_SYS = (SRHD(5/3), SRHD(4/3), W1(5/3), W1(4/3))
const KA_SOLVERS = (rusanov_flux, hll_flux, hllc_flux)
const KA_MUSCL = ((:minmod, minmod), (:mc, mc), (:vanleer, vanleer))
const KA_ALL_LIM = ((:none, IdealHydrodynamics.noslope), KA_MUSCL...)

# Seeded uniform deviates in [0,1) from the 31-bit LCG that runtests.jl also uses. The state is a
# Ref, so the generator does not depend on soft-scope rebinding.
const KA_RNG = Ref(20261106)
ka_rand() = (KA_RNG[] = (1103515245 * KA_RNG[] + 12345) % 2147483648; KA_RNG[] / 2147483648)

ka_state(sys, Vof, g) = (U = Matrix{Float64}(undef, 3, g.Nx);
    for i in 1:g.Nx; U[:, i] .= prim2cons(sys, Vof(g.x[i])); end; U)

ka_rhs(sys, U, g, solver, lim, cw, bc) =
    (dU = fill(NaN, size(U)); hydro_rhs!(dU, U, sys, g, solver, Workspace(g); bc, limiter = lim,
                                         charwise = cw); dU)

# A random admissible state, drawn cell by cell. It is rough on purpose, so the limiter branches
# and the positivity guard are exercised as well as the smooth path.
ka_random_state(sys, Nx) = (U = Matrix{Float64}(undef, 3, Nx);
    for i in 1:Nx
        U[:, i] .= prim2cons(sys, SVector(0.5 + ka_rand(), 0.3 + 2.7ka_rand(), 1.2ka_rand() - 0.6))
    end; U)

ka_fscale(sys, U) = maximum(maximum(abs.(flux(sys, SVector(U[1,i], U[2,i], U[3,i]),
    cons2prim(sys, SVector(U[1,i], U[2,i], U[3,i]))))) for i in 1:size(U, 2))

ka_col(U, i) = SVector(U[1, i], U[2, i], U[3, i])

ka_parity(U) = (P = similar(U); Nx = size(U, 2);
    for i in 1:Nx; P[1, i] = U[1, Nx+1-i]; P[2, i] = -U[2, Nx+1-i]; P[3, i] = U[3, Nx+1-i]; end; P)

@testset "known answers" begin

# ==========================================================================================
@testset "hydro_rhs!: a uniform state is stationary, exactly" begin
    # Consistency F*(U,U) = F(U) makes every face flux bitwise equal, so the flux difference is
    # exactly zero. A limiter given (0,0) must return 0. Van Leer's 2ab/(a+b) would give 0/0
    # without its a·b ≤ 0 branch. dU starts as NaN, so every entry of dU must be written.
    n = Ref(0)
    for sys in KA_SYS, solver in KA_SOLVERS, (_, lim) in KA_ALL_LIM, cw in (false, true),
        bc in (:outflow, :periodic, :fixed)
        g = Grid(24)
        U = ka_state(sys, x -> SVector(0.7, 1.9, -0.35), g)
        dU = ka_rhs(sys, U, g, solver, lim, cw, bc)
        @test all(==(0.0), dU)
        n[] += 1
    end
    @test n[] == length(KA_SYS) * 3 * 4 * 2 * 3
end

# ==========================================================================================
@testset "hydro_rhs!: discrete Gauss theorem (periodic: zero; outflow: the boundary flux)" begin
    # Σ_real dU_i Δx = F_{3/2} - F_{Nx-1/2}. With periodic ghosts the two faces see the same data,
    # because the ghosts carry their partners' values and slopes, so the sum vanishes. With
    # outflow the ghost copies its neighbour, the limiter sees a zero one-sided difference and
    # returns a zero slope, and the outermost faces carry the exact fluxes F(U_2) and F(U_{Nx-1}).
    # This holds for every limiter and in both reconstruction spaces.
    # The sum has Nx terms of size |F|/Δx, each face flux with O(10) roundings, so its error is
    # ≲ 10·Nx·eps·|F|/Δx. The tolerance 100·Nx·eps·|F| (the sum times Δx) leaves a factor 10.
    n = Ref(0); worst = Ref(0.0)
    for sys in KA_SYS, solver in KA_SOLVERS, (_, lim) in KA_ALL_LIM, cw in (false, true)
        g = Grid(64)
        for bc in (:periodic, :outflow)
            U = ka_random_state(sys, g.Nx); apply_bc!(U, bc)
            dU = ka_rhs(sys, U, g, solver, lim, cw, bc)
            tol = 100 * g.Nx * eps() * ka_fscale(sys, U)
            tot = SVector(ntuple(k -> sum(@view dU[k, 2:g.Nx-1]) * g.dx, 3))
            if bc === :periodic
                expect = zero(tot)
            else
                u2 = ka_col(U, 2); uN = ka_col(U, g.Nx - 1)
                expect = flux(sys, u2, cons2prim(sys, u2)) .- flux(sys, uN, cons2prim(sys, uN))
                # On this state the outflow answer is O(1), so a check that expected the
                # periodic zero here would fail.
                @test maximum(abs.(expect)) > 1e6 * tol
            end
            worst[] = max(worst[], maximum(abs.(tot .- expect)) / tol)
            @test maximum(abs.(tot .- expect)) < tol
            n[] += 1
        end
    end
    @info "discrete Gauss theorem: worst |Σ dU Δx - boundary flux| / tol" worst[]
    @test n[] == length(KA_SYS) * 3 * 4 * 2 * 2
end

# ==========================================================================================
@testset "hydro_rhs!: parity covariance" begin
    # x → -x maps U = (U₁, U₂, U₃) to (U₁, -U₂, U₃), since T^{0x} is odd, and reverses the cell
    # order. Every solver here is built from parity-covariant wave speeds, and every limiter is
    # odd, symmetric and homogeneous of degree one, so the operator commutes with the reflection,
    # dU[P U] = P dU[U]. The two sides differ only in the order of floating-point operations. Each
    # dU entry is a difference of two O(|F|) fluxes over Δx, each with O(10²) roundings once the
    # characteristic projection is included, so the tolerance is 10³·eps·|F|/Δx.
    n = Ref(0); worst = Ref(0.0)
    for sys in KA_SYS, solver in KA_SOLVERS, (_, lim) in KA_ALL_LIM, cw in (false, true),
        bc in (:outflow, :periodic)
        g = Grid(48)
        U = ka_random_state(sys, g.Nx); apply_bc!(U, bc)
        dU  = ka_rhs(sys, U, g, solver, lim, cw, bc)
        dUP = ka_rhs(sys, ka_parity(U), g, solver, lim, cw, bc)
        tol = 1e3 * eps() * ka_fscale(sys, U) / g.dx
        d = maximum(abs.(dUP .- ka_parity(dU)))
        worst[] = max(worst[], d / tol)
        @test d < tol
        n[] += 1
    end
    @info "parity: worst |dU[PU] - P dU[U]| / tol" worst[]
    @test n[] == length(KA_SYS) * 3 * 4 * 2 * 2
    # Negative control. Reflecting U without flipping the sign of T^{0x} is no symmetry.
    let sys = SRHD(5/3), g = Grid(48)
        U = ka_random_state(sys, g.Nx); apply_bc!(U, :outflow)
        R = U[:, end:-1:1]
        @test maximum(abs.(ka_rhs(sys, R, g, hllc_flux, mc, true, :outflow) .-
                           ka_rhs(sys, U, g, hllc_flux, mc, true, :outflow)[:, end:-1:1] .*
                           [1, -1, 1])) > 1.0
    end
end

# ==========================================================================================
@testset "hydro_rhs!: MUSCL is exact on linear primitive data" begin
    # For linear V(x) every limiter returns the exact slope, since lim(a,a) = a. This holds in
    # primitive and in characteristic space, where L·ΔV is the same on both sides of the cell.
    # Both edge states at a face are then V(x_{i±1/2}), and consistency gives the exact flux,
    #     dU_i = -[F(V(x_i + Δx/2)) - F(V(x_i - Δx/2))]/Δx,
    # on interior cells to round-off. The tolerance is that of the parity test, 10³·eps·|F|/Δx.
    # The control is the piecewise-constant scheme, which misses this by O(Δx·|U''|) plus its
    # dissipation.
    Vlin(x) = SVector(0.8 + 0.4x, 1.3 + 0.6x, -0.2 + 0.35x)
    n = Ref(0); worst = Ref(0.0)
    for sys in KA_SYS, solver in KA_SOLVERS
        g = Grid(50)
        U = ka_state(sys, Vlin, g)
        Fx(x) = flux(sys, prim2cons(sys, Vlin(x)), Vlin(x))
        exact = [-(Fx(g.x[i] + g.dx/2) - Fx(g.x[i] - g.dx/2)) / g.dx for i in 3:g.Nx-2]
        tol = 1e3 * eps() * ka_fscale(sys, U) / g.dx
        for (_, lim) in KA_MUSCL, cw in (false, true)
            dU = ka_rhs(sys, U, g, solver, lim, cw, :outflow)
            d = maximum(maximum(abs.(dU[:, i] .- exact[i-2])) for i in 3:g.Nx-2)
            worst[] = max(worst[], d / tol)
            @test d < tol
            n[] += 1
        end
        dU0 = ka_rhs(sys, U, g, solver, IdealHydrodynamics.noslope, false, :outflow)
        @test maximum(maximum(abs.(dU0[:, i] .- exact[i-2])) for i in 3:g.Nx-2) > 1e6 * tol
    end
    @info "linear data: worst |dU - exact face-flux difference| / tol" worst[]
    @test n[] == length(KA_SYS) * 3 * 3 * 2
end

# ==========================================================================================
@testset "hydro_rhs!: truncation order 1 (piecewise constant) and 2 (MUSCL)" begin
    # dU_i is compared with the exact -∂ₓF(U(x)) at the cell centre, in the max norm over
    # x ∈ [0.2, 0.8], on Nx = 200, 400, 800. In the profile n, p and v increase and are convex,
    # and no characteristic variable has an extremum on [0,1] (checked below). At such an
    # extremum a TVD limiter clips the slope to zero and the max-norm order drops to one, which
    # is the control. For this profile the observed order differs from the asymptotic one by
    # O(Δx·|U'''|/|U''|) ≲ 1 % at Nx = 200, so a band of ±0.05 decides between 1 and 2 without
    # fitting the constant.
    Vs(x)  = SVector(1.0 + 0.5x + 0.2x^2, exp(0.4x), 0.2 + 0.05x + 0.03x^2)
    dVs(x) = SVector(0.5 + 0.4x, 0.4exp(0.4x), 0.05 + 0.06x)
    Vx(x)  = SVector(1.0 + 0.3x + 0.2x^2, exp(0.7x), 0.1 + 0.25x + 0.15x^2)   # control profile
    # -∂ₓF by a fourth-order central difference of the analytic composite with h = 1e-3. The
    # truncation error h⁴|F⁽⁵⁾| and the round-off eps|F|/h are both about 1e-12, far below the
    # 1e-7 measured at Nx = 800.
    dFdx(sys, V, x; h = 1e-3) = (F(y) = flux(sys, prim2cons(sys, V(y)), V(y));
        (-F(x + 2h) + 8F(x + h) - 8F(x - h) + F(x - 2h)) / (12h))
    function trunc_orders(sys, V, solver, lim, cw)
        es = map((200, 400, 800)) do Nx
            g = Grid(Nx); U = ka_state(sys, V, g)
            dU = ka_rhs(sys, U, g, solver, lim, cw, :outflow)
            maximum(maximum(abs.(dU[:, i] .+ dFdx(sys, V, g.x[i])))
                    for i in 1:Nx if 0.2 <= g.x[i] <= 0.8)
        end
        (log2(es[1] / es[2]), log2(es[2] / es[3]))
    end
    in_band(r, p) = all(o -> abs(o - p) < 0.05, r)

    # The main profile has no characteristic extremum on [0,1], for every system.
    for sys in KA_SYS
        w = [eigenvectors(sys, Vs(x))[2] * dVs(x) for x in range(0, 1, length = 1001)]
        @test all(k -> all(>(0), getindex.(w, k)) || all(<(0), getindex.(w, k)), 1:3)
    end

    n = Ref(0); lo = Ref(Inf); hi = Ref(-Inf)
    for sys in KA_SYS, solver in KA_SOLVERS, (name, lim) in KA_ALL_LIM, cw in (false, true)
        name === :none && cw && continue           # no slopes, nothing to project
        r = trunc_orders(sys, Vs, solver, lim, cw)
        p = name === :none ? 1 : 2
        name === :none || (lo[] = min(lo[], r...); hi[] = max(hi[], r...))
        @test in_band(r, p)
        n[] += 1
    end
    @info "MUSCL truncation order, all systems/solvers/limiters/spaces" min = lo[] max = hi[]
    @test n[] == length(KA_SYS) * 3 * (1 + 3 * 2)

    # Control. For SRHD(5/3) the second profile has characteristic extrema at x ≈ 0.27 and 0.52,
    # inside the window. Limiting in characteristic space clips there and the band check fails.
    rx = trunc_orders(SRHD(5/3), Vx, hllc_flux, mc, true)
    @info "control, characteristic extremum in the window" rx
    @test !in_band(rx, 2)
    # Limiting the primitives instead, which are monotone and convex, stays second order.
    @test in_band(trunc_orders(SRHD(5/3), Vx, hllc_flux, mc, false), 2)
end

# ==========================================================================================
@testset "max_signal_speed and cfl_dt against closed forms" begin
    # For SRHD |λ|max = (|v| + c_s)/(1 + |v| c_s), the relativistic velocity addition, always < 1.
    # For W1 |λ|max = |v| + c_s √(1-v²). By Cauchy–Schwarz its maximum over |v| < 1 is
    # √(1 + c_s²) = √Γ, reached at v = 1/√Γ.
    n = Ref(0)
    for sys in KA_SYS
        cs = sqrt(sys.Γ - 1)
        @test sound_speed(sys) == cs
        for v in (-0.97, -0.5, -0.1, 0.0, 0.2, 0.6, 0.95)
            sys isa W1 && abs(v) > 0.9 && continue
            U = reshape(collect(prim2cons(sys, SVector(1.0, 2.0, v))), 3, 1)
            ana = sys isa SRHD ? (abs(v) + cs) / (1 + abs(v) * cs) : abs(v) + cs * sqrt(1 - v^2)
            @test isapprox(max_signal_speed(sys, U), ana; rtol = 1e-12)   # v survives the round trip to 1e-12
            n[] += 1
        end
    end
    @test n[] == 2 * 7 + 2 * 5

    # Every cell must be read. Defect R-2 of docs/AUDIT.md took the speed from cells 1 and 2 only.
    reads_all(f, sys) = all(j -> begin
            V = [SVector(1.0, 1.0, j == k ? 0.9 : 0.0) for k in 1:60]
            U = reduce(hcat, [collect(prim2cons(sys, Vk)) for Vk in V])
            isapprox(f(sys, U), (0.9 + sound_speed(sys)) / (1 + 0.9sound_speed(sys)); rtol = 1e-12)
        end, (1, 2, 3, 31, 59, 60))
    two_cell(sys, U) = max_signal_speed(sys, U[:, 1:2])                 # the R-2 defect, rebuilt
    @test reads_all(max_signal_speed, SRHD(5/3))
    @test !reads_all(two_cell, SRHD(5/3))                               # the check catches it

    # an inadmissible cell raises ConsToPrimError
    let sys = SRHD(5/3), U = reduce(hcat, [collect(prim2cons(sys, SVector(1.0, 1.0, 0.0))) for _ in 1:8])
        U[:, 5] .= (1.0, 5.0, 1.0)                                       # |T^{0x}| ≫ T^{00}
        @test_throws ConsToPrimError max_signal_speed(sys, U)
    end

    # SRHD stays causal over the whole cone. W1 does not, and its maximum speed is √Γ.
    for Γ in (4/3, 5/3)
        vs = range(-0.9999, 0.9999, length = 20_001)
        Us = reduce(hcat, [collect(prim2cons(SRHD(Γ), SVector(1.0, 1.0, v))) for v in vs])
        @test max_signal_speed(SRHD(Γ), Us) < 1
        Uw = reduce(hcat, [collect(prim2cons(W1(Γ), SVector(1.0, 1.0, v))) for v in vs])
        smax = max_signal_speed(W1(Γ), Uw)
        # scan error ≤ |f''(v*)| Δv²/8 = Γ^{3/2}/(Γ-1) · (1e-4)²/8 < 1e-8
        @test sqrt(Γ) - 1e-8 < smax <= sqrt(Γ) + 1e-12
        Ustar = reshape(collect(prim2cons(W1(Γ), SVector(1.0, 1.0, 1 / sqrt(Γ)))), 3, 1)
        @test isapprox(max_signal_speed(W1(Γ), Ustar), sqrt(Γ); rtol = 1e-14)
        @test smax > 1                     # acausal for every Γ > 1, Γ = 4/3 included
        # The closed form in bench/exact_riemann_w1.jl and the value printed by `show` must also be
        # √Γ. The value 2√(Γ-1)/√Γ, at v = √(Γ-1)/√Γ, solves the wrong stationarity condition and
        # agrees with √Γ only at Γ = 2. The fan inversion in exact_riemann_w1.jl is real only for
        # ξ² ≤ Γ, which also gives √Γ.
        @test isapprox(max_signal_speed_w1(Γ), sqrt(Γ); rtol = 1e-12)
        shown = parse(Float64, match(r"max\|λ\| = ([0-9.]+)", repr(MIME"text/plain"(), W1(Γ)))[1])
        @test isapprox(shown, sqrt(Γ); rtol = 1e-4)
    end

    # cfl_dt = min(CFL Δx / s, t_final - t), the CFL step or exactly the remaining time
    let sys = SRHD(5/3), g = Grid(100)
        U = riemann_ic(sys, g, (1.0, 1.0, 0.0), (1.0, 1.0, 0.0))        # at rest, so s = c_s
        @test cfl_dt(sys, U, g, 0.4, 0.0, Inf) ≈ 0.4 * g.dx / sqrt(2/3) rtol = 1e-14
        @test cfl_dt(sys, U, g, 0.4, 0.3, 0.3 + 1e-5) == (0.3 + 1e-5) - 0.3
    end
end

# ==========================================================================================
@testset "limiters are their Sweby flux-limiter functions" begin
    # With r = a/b, the backward over the forward difference, a slope limiter is lim(a,b) = φ(r)·b.
    # The three φ follow Sweby (1984) and LeVeque, FVM for Hyperbolic Problems, §6.12.
    φmm(r) = max(0.0, min(1.0, r))                          # minmod
    φmc(r) = max(0.0, min(2r, (1 + r) / 2, 2.0))            # monotonized central
    φvl(r) = (r + abs(r)) / (1 + abs(r))                    # van Leer
    # The TVD region is φ = 0 for r ≤ 0 and 0 ≤ φ ≤ min(2r, 2) for r > 0. The second-order region
    # lies between minmod and superbee. Consistency requires φ(1) = 1.
    φsb(r) = max(0.0, min(2r, 1.0), min(r, 2.0))
    rs = vcat(collect(range(-3.0, 8.0, length = 1101)), [1/3, 3.0, 1e-6, 1e6, -1e6])
    tvd(φ) = all(r -> r <= 0 ? φ(r) == 0 : 0 <= φ(r) <= min(2r, 2.0) + 1e-15, rs)
    second_order(φ) = all(r -> r <= 0 || φmm(r) - 1e-15 <= φ(r) <= φsb(r) + 1e-15, rs)

    pairs = [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (-1.0, 1.0), (1.0, -1.0),
             (2.0, 1.0), (1.0, 2.0), (3.0, 1.0), (1.0, 3.0), (1/3, 1.0), (5.0, -0.2),
             (-0.7, -0.35), (1e-9, 2e-9), (-4.0, -1.0)]
    for _ in 1:400
        push!(pairs, (8 * (ka_rand() - 0.5), 8 * (ka_rand() - 0.5)))
    end
    n = Ref(0)
    for (lim, φ) in ((minmod, φmm), (mc, φmc), (vanleer, φvl)), (a, b) in pairs
        expect = b == 0 ? 0.0 : φ(a / b) * b
        # ≤ 4 roundings per side, each ≤ ½ ulp of a quantity ≤ 2 max(|a|,|b|)
        @test isapprox(lim(a, b), expect; atol = 8eps(max(abs(a), abs(b))))
        @test lim(a, b) == lim(b, a)                           # symmetric, φ(r)/r = φ(1/r)
        @test lim(-a, -b) == -lim(a, b)                        # odd
        @test lim(0.25a, 0.25b) == 0.25 * lim(a, b)            # degree-one homogeneous (×2⁻² exact)
        n[] += 1
    end
    @test n[] == 3 * length(pairs)
    for φ in (φmm, φmc, φvl)
        @test tvd(φ) && second_order(φ) && φ(1.0) == 1.0
    end
    # the three-argument minmod is zero unless all agree in sign, else the smallest magnitude
    @test minmod(1.0, 2.0, 3.0) == 1.0 && minmod(-3.0, -2.0, -1.5) == -1.5
    @test minmod(1.0, -2.0, 3.0) == 0.0 && minmod(1.0, 2.0, 0.0) == 0.0
    # negative controls, an unlimited central slope and Lax-Wendroff's φ ≡ 1, are not TVD
    @test !tvd(r -> (1 + r) / 2)
    @test !tvd(r -> 1.0)
    @test !second_order(r -> max(0.0, min(3r, 3.0)))          # over-compressive, outside superbee
    @test_throws ArgumentError limiter_function(:superbee)
    @test all(s -> limiter_function(s) isa Function, LIMITERS)
end

# ==========================================================================================
@testset "periodic_grid: real cells tile the period, and that buys the scheme its order" begin
    for (N, L) in ((10, 1.0), (64, 2.5), (513, 0.3))
        g = periodic_grid(N; L)
        @test g.Nx == N + 2
        @test g.dx ≈ L / N rtol = 1e-15
        @test g.x[2] ≈ g.dx / 2 rtol = 1e-14                                  # first real centre
        @test g.x[N+1] ≈ L - g.dx / 2 rtol = 1e-14                            # last real centre
        @test g.x[N+1] - g.x[1] ≈ L rtol = 1e-13      # ghost 1 sits one period below cell Nx-1
        @test g.x[N+2] - g.x[2] ≈ L rtol = 1e-13      # ghost Nx sits one period above cell 2
        # Negative control. Grid(N+2) with a periodic wrap has period (Nx-2)·Δx = L·N/(N+2).
        gg = Grid(N + 2; L)
        @test abs((gg.x[N+2] - gg.x[2]) - L) > 0.5 * L / (N + 2)
    end

    # apply_bc! rules, on a matrix with distinct entries
    let U = reshape(collect(1.0:30.0), 3, 10)
        @test apply_bc!(copy(U), :periodic)[:, [1, 10]] == U[:, [9, 2]]
        @test apply_bc!(copy(U), :outflow)[:, [1, 10]] == U[:, [2, 9]]
        @test apply_bc!(copy(U), :fixed) == U
        @test_throws ArgumentError apply_bc!(copy(U), :reflecting)
    end

    # With uniform p and v the charge is advected rigidly, n(x,t) = n₀(x - v t). On periodic_grid
    # the sampled n₀ is exactly periodic, so the error converges at the order of the scheme, 2 for
    # MUSCL :mc with SSPRK3. Here it is slightly above 2, before the asymptotic regime, while the
    # clipped extrema shrink. On Grid(N+2) the wrap closes over a jump of O(1/N) and the rate
    # falls to 1. Velocity 0.37 and t = 0.3 put the exact profile off the grid nodes.
    function adv_l1(g)
        sys = SRHD(5/3); v = 0.37
        U0 = ka_state(sys, x -> SVector(1 + 0.5sin(2π * x), 1.0, v), g); apply_bc!(U0, :periodic)
        r = simulate(sys, g, U0; solver = hllc_flux, integrator = :ssprk3, limiter = :mc,
                     CFL = 0.4, t_final = 0.3, bc = :periodic)
        nn, _, _ = primitives(sys, r.U)
        sum(abs(nn[i] - (1 + 0.5sin(2π * (g.x[i] - v * r.t)))) for i in 2:g.Nx-1) / (g.Nx - 2)
    end
    rate(gf) = (e = [adv_l1(gf(N)) for N in (64, 128, 256)]; (log2(e[1]/e[2]), log2(e[2]/e[3])))
    rp = rate(periodic_grid); rg = rate(N -> Grid(N + 2))
    @info "periodic contact advection, L1 order" periodic_grid = rp Grid_Nplus2 = rg
    # the bands decide between orders 1 and 2 without fitting the constant
    @test all(o -> 1.8 < o < 2.3, rp)
    @test all(o -> o < 1.2, rg)
end

# ==========================================================================================
@testset "simulate: snapshots, step counts, inputs" begin
    sys = SRHD(5/3); g = Grid(100)
    U0 = riemann_ic(sys, g, (1.0, 1.0, 0.0), (0.125, 0.1, 0.0))
    U0copy = copy(U0)
    kw = (solver = hllc_flux, integrator = :ssprk2, limiter = :mc, CFL = 0.4)
    r = simulate(sys, g, U0; kw..., t_final = 0.3, snapshot_times = [0.2, 0.05, 0.1, 0.5])
    @test U0 == U0copy                                          # the input is not mutated
    @test abs(r.t - 0.3) <= 4eps(0.3)
    @test length(r.snapshots) == 3                              # 0.5 > t_final is not recorded
    snaps = [0.05, 0.1, 0.2]
    for (k, s) in enumerate(snaps)                              # sorted, and hit exactly
        ts, Us = r.snapshots[k]
        @test abs(ts - s) <= 4eps(s)
        # The step sequence depends only on the state and on the clips. A run that stops at s,
        # with the same earlier snapshots, takes the same steps, so its final state equals the
        # snapshot bit for bit.
        @test simulate(sys, g, U0; kw..., t_final = s, snapshot_times = snaps[1:k-1]).U == Us
    end
    # Control. An earlier snapshot shortens one step and shifts every later one. Without it the
    # truncated run is a different, equally valid discretisation with different bits.
    @test simulate(sys, g, U0; kw..., t_final = 0.2).U != r.snapshots[3][2]

    # nrhs = stages × steps whenever no step had to be redone
    for (integ, lim, stages) in ((:euler, :none, 1), (:ssprk2, :mc, 2), (:ssprk3, :mc, 3))
        q = simulate(sys, g, U0; solver = hllc_flux, integrator = integ, limiter = lim,
                     CFL = 0.4, t_final = 0.2)
        @test q.nfallback == 0 && q.nreduce == 0
        @test q.nrhs == stages * q.steps
    end

    q = @test_logs (:warn, r"maxsteps") simulate(sys, g, U0; kw..., t_final = 0.3, maxsteps = 5)
    @test q.steps == 5 && q.t < 0.3

    # Snapshot times of 0, duplicates and near-duplicates must not give dt ≤ 0 or end the run
    # early. A time of 0 records the initial state, duplicates are taken once, and the steps are
    # those of the clean request bit for bit.
    q = simulate(sys, g, U0; kw..., t_final = 0.3, snapshot_times = [0.0, 0.1, 0.1, 0.2, 0.0])
    @test abs(q.t - 0.3) <= 4eps(0.3)
    @test length(q.snapshots) == 3 && q.snapshots[1] == (0.0, U0)
    clean = simulate(sys, g, U0; kw..., t_final = 0.3, snapshot_times = [0.1, 0.2])
    @test q.snapshots[2:3] == clean.snapshots && q.U == clean.U && q.steps == clean.steps
    q = simulate(sys, g, U0; kw..., t_final = 0.3, snapshot_times = [0.1, nextfloat(0.1)])
    @test abs(q.t - 0.3) <= 4eps(0.3) && length(q.snapshots) == 2
    @test_throws ArgumentError simulate(sys, g, U0; kw..., snapshot_times = [0.1, -0.05])
    @test_throws ArgumentError simulate(sys, g, U0; kw..., snapshot_times = [NaN])
    @test_throws ArgumentError simulate(sys, g, U0; kw..., CFL = 0.0)

    @test_throws ArgumentError simulate(sys, g, U0; integrator = :rk4)
    @test_throws ArgumentError simulate(sys, g, U0; limiter_space = :conserved)
    @test_throws ArgumentError simulate(sys, g, U0; limiter = :superbee)
    @test_throws ArgumentError SRHD(1.0)
    @test_throws ArgumentError W1(0.9)
end

end # known answers
