# exact_riemann_ur.jl — EXACT solution of the 1D Riemann problem for the system that
# IdealHydrodynamics.jl actually integrates: a relativistic perfect fluid whose stress tensor
# carries NO rest-mass term,
#
#     T^{μν} = (e+p) u^μ u^ν + p η^{μν},     p = (Γ-1) e,     ∂_μ (n u^μ) = 0,
#
# with e the TOTAL energy density and n a charge that does not appear in T^{μν} (it is advected).
# Because p = (Γ-1)e is a complete EoS in a single variable, the sound speed is a CONSTANT
#
#     c_s² = (∂p/∂e)_s = Γ - 1  ≡ k²,
#
# which makes the whole Riemann fan closed-form: no isentrope root-find, no Taub adiabat.
#
# NOTE this is a DIFFERENT system from Julia/Projects/FiVoBenchmark/exact_riemann.jl, which carries
# the rest mass (e = ρ + p/(Γ-1), h = 1 + Γ/(Γ-1) p/ρ). The two agree in the limit p/ρ → ∞; that
# limit is used as an independent cross-check of this file (see `_selftest`).
#
# Conventions follow Martí & Müller, Living Rev. Relativity 6 (2003) 7, §4:
#   * left wave  (λ_- family): the invariant J_+ = atanh v + (k/Γ) ln e is constant across it,
#   * right wave (λ_+ family): the invariant J_- = atanh v - (k/Γ) ln e is constant across it,
#   * shocks use the EoS-agnostic relative-velocity relation
#         V² = (p_b - p_a)(e_b - e_a) / [(e_a + p_b)(e_b + p_a)]
#     composed relativistically with the pre-shock velocity.
module ExactRiemannUR

export solve_riemann_ur, sample_riemann_ur, RiemannURSolution

const ATANH_CAP = 1 - 1e-14

@inline e_of_p(p, Γ) = p / (Γ - 1)
@inline p_of_e(e, Γ) = (Γ - 1) * e
@inline cs_of(Γ) = sqrt(Γ - 1)
@inline _atanh(v) = atanh(clamp(v, -ATANH_CAP, ATANH_CAP))

# Relative velocity across a shock connecting pressure p_a to p (EoS-agnostic Taub form).
@inline function shock_relative_velocity(p, pa, Γ)
    e, ea = e_of_p(p, Γ), e_of_p(pa, Γ)
    num = (p - pa) * (e - ea)
    den = (ea + p) * (e + pa)
    return sqrt(max(num / den, 0.0))
end

"""
    v_behind_ur(p, pa, va, Γ, side) -> v

Velocity in the star region reached from the unperturbed state `(pa, va)` through the wave that
raises/lowers the pressure to `p`.  `side = +1` for the LEFT wave, `side = -1` for the RIGHT wave.
Monotone in `p` (decreasing for the left wave, increasing for the right wave), continuous and C¹ at
`p = pa`, so the pressure root below is unique and bisection is safe.
"""
function v_behind_ur(p, pa, va, Γ, side)
    k = cs_of(Γ)
    if p <= pa                                    # rarefaction: exact Riemann invariant
        # left  wave: atanh v* = atanh va + (k/Γ) ln(pa/p)   (fluid accelerates towards +x)
        # right wave: atanh v* = atanh va - (k/Γ) ln(pa/p)
        return tanh(_atanh(va) + side * (k / Γ) * log(pa / p))
    else                                          # shock: relativistic velocity composition
        V = shock_relative_velocity(p, pa, Γ)
        return (va - side * V) / (1 - side * va * V)
    end
end

struct RiemannURSolution
    pL::Float64; nL::Float64; vL::Float64
    pR::Float64; nR::Float64; vR::Float64
    Γ::Float64
    pstar::Float64
    vstar::Float64
    nstarL::Float64          # charge density just left of the contact
    nstarR::Float64          # charge density just right of the contact
    left_is_shock::Bool
    right_is_shock::Bool
    ξ::NTuple{5,Float64}     # self-similar speeds: (Lhead, Ltail, contact, Rtail, Rhead)
end

"""
    solve_riemann_ur(nL,pL,vL, nR,pR,vR; Γ=5/3) -> RiemannURSolution

Exact star-region state.  Bisection on the pressure; `v_behind_ur` is strictly monotone so the
bracket `[p_lo, p_hi]` always contains exactly one root.
"""
function solve_riemann_ur(nL, pL, vL, nR, pR, vR; Γ = 5/3, tol = 1e-14, maxit = 300)
    f(p) = v_behind_ur(p, pL, vL, Γ, +1) - v_behind_ur(p, pR, vR, Γ, -1)
    plo = 1e-14 * min(pL, pR)
    phi = 10 * max(pL, pR)
    while f(phi) > 0                      # f decreasing: push the upper bracket until f < 0
        phi *= 10
        phi > 1e300 && error("solve_riemann_ur: failed to bracket the pressure root")
    end
    pstar = 0.5 * (plo + phi)
    for _ in 1:maxit
        pstar = 0.5 * (plo + phi)
        fm = f(pstar)
        (abs(fm) < tol || (phi - plo) < tol * pstar) && break
        fm > 0 ? (plo = pstar) : (phi = pstar)
    end
    vstar = 0.5 * (v_behind_ur(pstar, pL, vL, Γ, +1) + v_behind_ur(pstar, pR, vR, Γ, -1))

    k = cs_of(Γ)
    lshock = pstar > pL
    rshock = pstar > pR

    # ---- charge density on both sides of the contact ------------------------------------------
    # smooth (rarefaction): n follows the entropy, s ∝ e^{1/Γ}  ⇒  n = n_a (e/e_a)^{1/Γ}
    # shock: baryon flux continuity in the shock frame, n W (v - V_s) continuous
    nsL = if lshock
        Vs = shock_speed(pL, vL, pstar, vstar, Γ)
        nL * (W(vL) * (vL - Vs)) / (W(vstar) * (vstar - Vs))
    else
        nL * (pstar / pL)^(1 / Γ)
    end
    nsR = if rshock
        Vs = shock_speed(pR, vR, pstar, vstar, Γ)
        nR * (W(vR) * (vR - Vs)) / (W(vstar) * (vstar - Vs))
    else
        nR * (pstar / pR)^(1 / Γ)
    end

    # ---- self-similar wave speeds --------------------------------------------------------------
    ξLhead = lshock ? shock_speed(pL, vL, pstar, vstar, Γ) : (vL - k) / (1 - vL * k)
    ξLtail = lshock ? ξLhead                                : (vstar - k) / (1 - vstar * k)
    ξRhead = rshock ? shock_speed(pR, vR, pstar, vstar, Γ) : (vR + k) / (1 + vR * k)
    ξRtail = rshock ? ξRhead                                : (vstar + k) / (1 + vstar * k)

    return RiemannURSolution(pL, nL, vL, pR, nR, vR, Γ, pstar, vstar, nsL, nsR,
                             lshock, rshock, (ξLhead, ξLtail, vstar, ξRtail, ξRhead))
end

@inline W(v) = 1 / sqrt(1 - v^2)

# T^{00} and T^{0x} for this system (no rest-mass term)
@inline T00_ur(p, v, Γ) = -p + (p + e_of_p(p, Γ)) * W(v)^2
@inline T0x_ur(p, v, Γ) =       (p + e_of_p(p, Γ)) * W(v)^2 * v
@inline Txx_ur(p, v, Γ) =  p + (p + e_of_p(p, Γ)) * W(v)^2 * v^2

"""
    shock_speed(pa, va, pb, vb, Γ)

Shock velocity from the Rankine–Hugoniot condition V_s [T^{00}] = [T^{0x}].  The companion
condition V_s [T^{x0}] = [T^{xx}] is *not* used here; `rh_residual` checks it, and it vanishing to
round-off is the proof that the star state is right.
"""
@inline function shock_speed(pa, va, pb, vb, Γ)
    d00 = T00_ur(pb, vb, Γ) - T00_ur(pa, va, Γ)
    d0x = T0x_ur(pb, vb, Γ) - T0x_ur(pa, va, Γ)
    return d0x / d00
end

"""Residual of the *second* Rankine–Hugoniot condition — an independent check on the star state."""
function rh_residual(pa, va, pb, vb, Γ)
    Vs = shock_speed(pa, va, pb, vb, Γ)
    lhs = Vs * (T0x_ur(pb, vb, Γ) - T0x_ur(pa, va, Γ))
    rhs =        Txx_ur(pb, vb, Γ) - Txx_ur(pa, va, Γ)
    return abs(lhs - rhs) / max(abs(rhs), 1e-300)
end

"""
    sample_riemann_ur(sol, ξs) -> (n, p, v)

Sample the self-similar solution at ξ = (x - x₀)/t.  Inside a rarefaction the constant sound speed
makes the fan velocity exact in closed form: ξ = (v ∓ k)/(1 ∓ v k)  ⇒  v = (ξ ± k)/(1 ± ξ k).
"""
function sample_riemann_ur(sol::RiemannURSolution, ξs::AbstractVector)
    Γ = sol.Γ; k = cs_of(Γ)
    ξLh, ξLt, ξc, ξRt, ξRh = sol.ξ
    n = similar(ξs, Float64); p = similar(ξs, Float64); v = similar(ξs, Float64)
    @inbounds for (i, ξ) in enumerate(ξs)
        if ξ <= ξLh
            n[i], p[i], v[i] = sol.nL, sol.pL, sol.vL
        elseif ξ <= ξLt                       # inside the left rarefaction fan
            vv = (ξ + k) / (1 + ξ * k)
            ee = e_of_p(sol.pL, Γ) * exp((Γ / k) * (_atanh(sol.vL) - _atanh(vv)))
            n[i] = sol.nL * (ee / e_of_p(sol.pL, Γ))^(1 / Γ)
            p[i] = p_of_e(ee, Γ); v[i] = vv
        elseif ξ <= ξc
            n[i], p[i], v[i] = sol.nstarL, sol.pstar, sol.vstar
        elseif ξ <= ξRt
            n[i], p[i], v[i] = sol.nstarR, sol.pstar, sol.vstar
        elseif ξ <= ξRh                       # inside the right rarefaction fan
            vv = (ξ - k) / (1 - ξ * k)
            ee = e_of_p(sol.pR, Γ) * exp((Γ / k) * (_atanh(vv) - _atanh(sol.vR)))
            n[i] = sol.nR * (ee / e_of_p(sol.pR, Γ))^(1 / Γ)
            p[i] = p_of_e(ee, Γ); v[i] = vv
        else
            n[i], p[i], v[i] = sol.nR, sol.pR, sol.vR
        end
    end
    return n, p, v
end

end # module
