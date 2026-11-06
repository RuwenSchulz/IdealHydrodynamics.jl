# exact_riemann_w1.jl — EXACT Riemann solution for the W→1 truncation, i.e. the system that
# `1p1DIdealHydro_non_relativistic.jl` integrates:
#
#     ∂_t e + ∂_x[Γ e v]                  = 0
#     ∂_t (Γ e v) + ∂_x[(Γ-1)e + Γ e v²]  = 0        p = (Γ-1) e,   w ≡ e + p = Γ e
#     ∂_t n + ∂_x[n v]                    = 0
#
# — the relativistic system with every Lorentz factor set to one.  This file exists so that the
# claim "the W1 solver converges, but to a star state 30% away from the relativistic one" can be
# checked against W1's OWN exact answer rather than only against a fine grid.
#
# Characteristics.  The flux Jacobian has trace 2v and determinant Γv² - (Γ-1), so
#
#     λ_± = v ± k √(1-v²),        k ≡ √(Γ-1),        λ_0 = v.
#
# Note what that costs: max over v of λ_+ is √Γ = √(1+k²), attained at v = 1/√Γ.  That is > 1 for
# every Γ > 1 — 1.1547 at Γ = 4/3, 1.2910 at the scripts' Γ = 5/3.  Dropping the Lorentz factors
# does not merely approximate the relativistic system, it breaks its causality.
# (Corrected 2026-11-06: this said 2k/√Γ at v = k/√Γ, i.e. "causal for Γ ≤ 4/3", which is false.)
#
# Rarefactions.  Along the integral curve of the λ_∓ field, dv/de = (λ_∓ - Γv)/(Γe).  With
# θ ≡ asin v, φ ≡ atan(1/k) and φ' ≡ atan(k) these integrate in closed form to
#
#     λ_- field:   e = e_a · [sin(θ_a+φ)/sin(θ+φ)] · exp(-(θ-θ_a)/k)
#     λ_+ field:   e = e_a · [cos(θ_a+φ')/cos(θ+φ')] · exp(+(θ-θ_a)/k)
#
# equivalently the invariants  Ψ_∓ = ln e ± θ/k + ln sin(θ+φ) resp. ln e - θ/k + ln cos(θ+φ').
# `check_invariants` re-derives these by integrating the ODE numerically and comparing.
#
# Shocks.  The two Rankine-Hugoniot conditions close on a QUADRATIC in the shock speed S:
#
#     S²[(Γ-1)e_b + e_a] - 2Γ e_a v_a S + [Γ² e_a v_a² - Γ(Γ-1) e_b] = 0,
#     v_b = [S(e_b - e_a) + Γ e_a v_a] / (Γ e_b).
#
# Inside a fan the wave speed depends on v alone, so it inverts without a root-find:
# ξ = v ∓ k√(1-v²)  ⇒  v = [ξ ± √((Γ-1)(Γ - ξ²))]/Γ.
module ExactRiemannW1

export solve_riemann_w1, sample_riemann_w1, RiemannW1Solution, max_signal_speed_w1,
       check_invariants, lax_margin

@inline k_of(Γ) = sqrt(Γ - 1)
@inline e_of_p(p, Γ) = p / (Γ - 1)
@inline p_of_e(e, Γ) = (Γ - 1) * e

"""Largest characteristic speed the W1 system admits, `√Γ`, at `v = 1/√Γ`. Exceeds 1 for every Γ > 1."""
@inline max_signal_speed_w1(Γ) = sqrt(Γ)

# --- rarefaction curves -----------------------------------------------------------------------
# side = +1 : left wave  (λ_- field);  side = -1 : right wave (λ_+ field)
@inline function raref_e(θ, θa, ea, Γ, side)
    k = k_of(Γ)
    if side == +1
        φ = atan(1 / k)
        return ea * (sin(θa + φ) / sin(θ + φ)) * exp(-(θ - θa) / k)
    else
        φp = atan(k)
        return ea * (cos(θa + φp) / cos(θ + φp)) * exp((θ - θa) / k)
    end
end

# θ range on which the curve is regular (the denominators above must keep their sign)
@inline function θ_bounds(θa, Γ, side)
    k = k_of(Γ)
    if side == +1
        φ = atan(1 / k)
        return (-φ + 1e-12, π/2 - 1e-12)          # sin(θ+φ) > 0
    else
        φp = atan(k)
        return (-π/2 + 1e-12, π/2 - φp - 1e-12)   # cos(θ+φ') > 0
    end
end

"""Velocity behind the wave that takes state `(ea, va)` to pressure `p`. `side=+1` left, `-1` right."""
function v_behind_w1(p, ea, va, Γ, side)
    pa = p_of_e(ea, Γ)
    e = e_of_p(p, Γ)
    θa = asin(clamp(va, -1 + 1e-15, 1 - 1e-15))
    if p <= pa                                    # rarefaction: invert e(θ), monotone in θ
        lo, hi = θ_bounds(θa, Γ, side)
        f(θ) = raref_e(θ, θa, ea, Γ, side) - e
        # e decreases as θ moves away from θa in the wave's direction; bracket on that side
        a, b = side == +1 ? (θa, hi) : (lo, θa)
        fa, fb = f(a), f(b)
        fa * fb > 0 && return side == +1 ? sin(hi) : sin(lo)   # vacuum: fan cannot reach p
        for _ in 1:200
            m = 0.5 * (a + b); fm = f(m)
            (abs(fm) < 1e-15 * max(e, 1.0) || b - a < 1e-15) && (a = b = m; break)
            sign(fm) == sign(fa) ? (a = m; fa = fm) : (b = m)
        end
        return sin(0.5 * (a + b))
    else                                          # shock: the RH quadratic
        S = shock_speed_w1(ea, va, e, Γ, side)
        return (S * (e - ea) + Γ * ea * va) / (Γ * e)
    end
end

"""Shock speed from `S²[(Γ-1)e_b + e_a] - 2Γe_a v_a S + [Γ²e_a v_a² - Γ(Γ-1)e_b] = 0`."""
function shock_speed_w1(ea, va, eb, Γ, side)
    A = (Γ - 1) * eb + ea
    B = -2 * Γ * ea * va
    C = Γ^2 * ea * va^2 - Γ * (Γ - 1) * eb
    disc = max(B * B - 4 * A * C, 0.0)
    r1 = (-B + sqrt(disc)) / (2A)
    r2 = (-B - sqrt(disc)) / (2A)
    # a left-going shock outruns the fluid to the left, a right-going one to the right
    return side == +1 ? min(r1, r2) : max(r1, r2)
end

@inline λminus(v, Γ) = v - k_of(Γ) * sqrt(max(1 - v^2, 0.0))
@inline λplus(v, Γ)  = v + k_of(Γ) * sqrt(max(1 - v^2, 0.0))

"""
    lax_margin(va, vb, S, Γ, side) -> Float64

How comfortably a shock satisfies the Lax entropy condition — positive means admissible, and the
value is the smallest of the three margins in units of the sound speed.

For the LEFT (λ₋, 1-family) wave the shock separates the unshocked state spatially left from the
star state right, so characteristics of that family must run INTO it from both sides,
`λ₋(a) > S > λ₋(b)`, while the contact behind it must run ahead of it, `S < v_b`. The right
(λ₊, 3-family) wave mirrors that. Rankine–Hugoniot alone does not pick the admissible branch —
the reversed jump satisfies it just as well — so this is an independent condition on the root the
solver chose, not a restatement of how it was found.
"""
function lax_margin(va, vb, S, Γ, side)
    k = k_of(Γ)
    if side == +1
        return min(λminus(va, Γ) - S, S - λminus(vb, Γ), vb - S) / k
    else
        return min(λplus(vb, Γ) - S, S - λplus(va, Γ), S - vb) / k
    end
end

"""Residual of BOTH Rankine-Hugoniot conditions — an independent check on a shock."""
function rh_residual_w1(ea, va, eb, vb, S, Γ)
    r1 = S * (eb - ea) - Γ * (eb * vb - ea * va)
    r2 = S * Γ * (eb * vb - ea * va) -
         ((Γ - 1) * (eb - ea) + Γ * (eb * vb^2 - ea * va^2))
    sc = max(abs(Γ * eb * vb), abs(Γ * ea * va), abs(eb - ea), 1e-30)
    return max(abs(r1), abs(r2)) / sc
end

struct RiemannW1Solution
    nL::Float64; pL::Float64; vL::Float64
    nR::Float64; pR::Float64; vR::Float64
    Γ::Float64
    pstar::Float64; vstar::Float64
    nstarL::Float64; nstarR::Float64
    left_is_shock::Bool; right_is_shock::Bool
    ξ::NTuple{4,Float64}          # (Lhead, Ltail, Rtail, Rhead); contact sits at vstar
end

function solve_riemann_w1(nL, pL, vL, nR, pR, vR; Γ = 5/3, tol = 1e-14, maxit = 300)
    eL, eR = e_of_p(pL, Γ), e_of_p(pR, Γ)
    f(p) = v_behind_w1(p, eL, vL, Γ, +1) - v_behind_w1(p, eR, vR, Γ, -1)
    plo = 1e-13 * min(pL, pR); phi = 10 * max(pL, pR)
    while f(phi) > 0
        phi *= 10
        phi > 1e300 && error("solve_riemann_w1: failed to bracket the pressure root")
    end
    pstar = 0.5 * (plo + phi)
    for _ in 1:maxit
        pstar = 0.5 * (plo + phi); fm = f(pstar)
        (abs(fm) < tol || (phi - plo) < tol * pstar) && break
        fm > 0 ? (plo = pstar) : (phi = pstar)
    end
    vstar = 0.5 * (v_behind_w1(pstar, eL, vL, Γ, +1) + v_behind_w1(pstar, eR, vR, Γ, -1))
    es = e_of_p(pstar, Γ); k = k_of(Γ)
    lshock = pstar > pL; rshock = pstar > pR

    nsL = if lshock
        S = shock_speed_w1(eL, vL, es, Γ, +1); nL * (S - vL) / (S - vstar)
    else                                            # dn/n = -dv/(k√(1-v²)) in the λ_- fan
        nL * exp(-(asin(vstar) - asin(vL)) / k)
    end
    nsR = if rshock
        S = shock_speed_w1(eR, vR, es, Γ, -1); nR * (S - vR) / (S - vstar)
    else
        nR * exp((asin(vstar) - asin(vR)) / k)
    end

    λm(v) = v - k * sqrt(max(1 - v^2, 0.0))
    λp(v) = v + k * sqrt(max(1 - v^2, 0.0))
    ξLh = lshock ? shock_speed_w1(eL, vL, es, Γ, +1) : λm(vL)
    ξLt = lshock ? ξLh : λm(vstar)
    ξRh = rshock ? shock_speed_w1(eR, vR, es, Γ, -1) : λp(vR)
    ξRt = rshock ? ξRh : λp(vstar)

    return RiemannW1Solution(nL, pL, vL, nR, pR, vR, Γ, pstar, vstar, nsL, nsR,
                             lshock, rshock, (ξLh, ξLt, ξRt, ξRh))
end

function sample_riemann_w1(sol::RiemannW1Solution, ξs::AbstractVector)
    Γ = sol.Γ; k = k_of(Γ)
    ξLh, ξLt, ξRt, ξRh = sol.ξ
    n = similar(ξs, Float64); p = similar(ξs, Float64); v = similar(ξs, Float64)
    eL = e_of_p(sol.pL, Γ); eR = e_of_p(sol.pR, Γ)
    @inbounds for (i, ξ) in enumerate(ξs)
        if ξ <= ξLh
            n[i], p[i], v[i] = sol.nL, sol.pL, sol.vL
        elseif ξ <= ξLt                                   # λ_- fan
            vv = (ξ + sqrt(max((Γ - 1) * (Γ - ξ^2), 0.0))) / Γ
            ee = raref_e(asin(clamp(vv, -1, 1)), asin(clamp(sol.vL, -1, 1)), eL, Γ, +1)
            n[i] = sol.nL * exp(-(asin(vv) - asin(sol.vL)) / k)
            p[i] = p_of_e(ee, Γ); v[i] = vv
        elseif ξ <= sol.vstar
            n[i], p[i], v[i] = sol.nstarL, sol.pstar, sol.vstar
        elseif ξ <= ξRt
            n[i], p[i], v[i] = sol.nstarR, sol.pstar, sol.vstar
        elseif ξ <= ξRh                                   # λ_+ fan
            vv = (ξ - sqrt(max((Γ - 1) * (Γ - ξ^2), 0.0))) / Γ
            ee = raref_e(asin(clamp(vv, -1, 1)), asin(clamp(sol.vR, -1, 1)), eR, Γ, -1)
            n[i] = sol.nR * exp((asin(vv) - asin(sol.vR)) / k)
            p[i] = p_of_e(ee, Γ); v[i] = vv
        else
            n[i], p[i], v[i] = sol.nR, sol.pR, sol.vR
        end
    end
    return n, p, v
end

"""
    check_invariants(Γ; …) -> (raref_err, shock_err, lax_margin)

Independent re-derivation. The rarefaction closed forms are compared against RK4 integration of
`d(ln e)/dv = Γ/(λ_∓ - Γv)`; the shock quadratic is compared against the residual of BOTH
Rankine-Hugoniot conditions (only one combination of which was used to derive it), and the
smallest Lax entropy margin over the same shocks — Rankine-Hugoniot does not by itself exclude the
inadmissible branch, so that margin is an independent statement about the root the solver picks.
"""
function check_invariants(Γ = 5/3; nsteps = 200_000)
    worst_r = 0.0
    for side in (+1, -1), (ea, va, vb) in ((1.5, 0.0, 0.4), (1.5, 0.0, -0.4),
                                           (0.3, 0.25, 0.6), (2.0, -0.3, -0.6))
        θa, θb = asin(va), asin(vb)
        side == +1 && vb < va && continue
        side == -1 && vb > va && continue
        # RK4 in v on  d(ln e)/dv = Γ / (λ_∓ - Γ v)
        λ(v) = side == +1 ? v - k_of(Γ) * sqrt(1 - v^2) : v + k_of(Γ) * sqrt(1 - v^2)
        g(v) = Γ / (λ(v) - Γ * v)
        h = (vb - va) / nsteps; lne = log(ea); v = va
        for _ in 1:nsteps
            k1 = g(v); k2 = g(v + h/2); k3 = k2; k4 = g(v + h)
            lne += h * (k1 + 2k2 + 2k3 + k4) / 6; v += h
        end
        closed = raref_e(θb, θa, ea, Γ, side)
        worst_r = max(worst_r, abs(exp(lne) - closed) / closed)
    end
    worst_s = 0.0; worst_lax = Inf
    for side in (+1, -1), (ea, va, eb) in ((1.5, 0.0, 5.0), (1.5, 0.0, 30.0),
                                           (0.3, 0.2, 1.0), (2.0, -0.4, 9.0))
        S = shock_speed_w1(ea, va, eb, Γ, side)
        vb = (S * (eb - ea) + Γ * ea * va) / (Γ * eb)
        worst_s = max(worst_s, rh_residual_w1(ea, va, eb, vb, S, Γ))
        worst_lax = min(worst_lax, lax_margin(va, vb, S, Γ, side))
    end
    return worst_r, worst_s, worst_lax
end

end # module
