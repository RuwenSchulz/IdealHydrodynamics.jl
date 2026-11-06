"""
    IdealHydrodynamics

1-D finite-volume ideal hydrodynamics for a perfect fluid with the single-parameter equation of
state `p = (Γ-1) e`, where `e` is the TOTAL energy density and the charge `n` does not enter
`T^{μν}` (it is passively advected by `∂_μ(n u^μ) = 0`).

Two systems are provided, selected by a `FluidSystem` value:

  * [`SRHD`](@ref) — the full special-relativistic system, conserved variables
    `U = (T^{00}, T^{0x}, J^0) = ((e+p)W² - p, (e+p)W²v, nW)`;
  * [`W1`](@ref) — the same system with every Lorentz factor set to one, `U = (e, (e+p)v, n)`.
    This is the model the repository's `1p1DIdealHydro_non_relativistic.jl` integrates. It is NOT
    the non-relativistic (compressible Euler) limit: see `AUDIT.md`, defect N-1.

Both carry a constant sound speed `c_s² = (∂p/∂e)_s = Γ - 1`, which is what makes the exact Riemann
solution in `bench/exact_riemann_ur.jl` closed-form.

Primitive variables are ordered `(n, p, v)` for both systems, conserved variables `(U₁, U₂, U₃)`.
"""
module IdealHydrodynamics

using StaticArrays, LinearAlgebra, Printf

# --- systems and their thermodynamics ------------------------------------------------------
export FluidSystem, SRHD, W1, sound_speed
# --- state conversion, fluxes, characteristics ---------------------------------------------
export cons2prim, prim2cons, primitives, flux, wavespeeds, max_signal_speed
export prim_jacobian, eigenvectors
# --- approximate Riemann solvers -----------------------------------------------------------
export rusanov_flux, hll_flux, hllc_flux
# --- reconstruction ------------------------------------------------------------------------
export LIMITERS, limiter_function, minmod, mc, vanleer
# --- grids, initial data, boundaries -------------------------------------------------------
export Grid, periodic_grid, riemann_ic, apply_bc!
# --- running a simulation ------------------------------------------------------------------
export simulate, hydro_rhs!, Workspace, cfl_dt, INTEGRATORS
# --- admissibility -------------------------------------------------------------------------
export ConsToPrimError, is_admissible, cell_admissible

# ---------------------------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------------------------

"""
    FluidSystem

Abstract supertype of the systems this package integrates: [`SRHD`](@ref) and [`W1`](@ref). Both
close on `p = (Γ-1) e` and share a flux and a set of Riemann solvers; they differ only in the
conserved variables and hence in `cons2prim`, `prim2cons` and `wavespeeds`.
"""
abstract type FluidSystem end

"""Full special-relativistic system: `U = (T^{00}, T^{0x}, J^0)`."""
struct SRHD <: FluidSystem
    Γ::Float64
    SRHD(Γ = 5/3) = (Γ > 1 || throw(ArgumentError("Γ must exceed 1, got $Γ")); new(Γ))
end

"""`W → 1` truncation of [`SRHD`](@ref): `U = (e, (e+p)v, n)`. Hyperbolic only while `|v| < 1`."""
struct W1 <: FluidSystem
    Γ::Float64
    W1(Γ = 5/3) = (Γ > 1 || throw(ArgumentError("Γ must exceed 1, got $Γ")); new(Γ))
end

"""Sound speed. For `p = (Γ-1)e` this is a constant, `c_s = √(Γ-1)`, for both systems."""
@inline sound_speed(sys::FluidSystem) = sqrt(sys.Γ - 1)

"""
    ConsToPrimError(msg, U)

Raised by [`cons2prim`](@ref) when the conserved state `U` lies outside the physical cone —
a negative discriminant, a non-positive pressure, or `|v| ≥ 1`. Reported rather than clamped so
that a defective state is visible instead of plausible; pass `check = false` for the total
(clamping) branch, which [`hydro_rhs!`](@ref) uses on trial stage states.
"""
struct ConsToPrimError <: Exception
    msg::String
    U::SVector{3,Float64}
end
Base.showerror(io::IO, err::ConsToPrimError) =
    print(io, "ConsToPrimError: ", err.msg, " at U = ", Tuple(err.U))

# ---------------------------------------------------------------------------------------------
# Primitive <-> conserved
# ---------------------------------------------------------------------------------------------

"""
    cons2prim(sys, U; check=true) -> SVector{3}  # (n, p, v)

Closed-form primitive recovery.

For [`SRHD`](@ref) write `x ≡ T^{00} + p`. From `T^{0x} = (T^{00}+p) v` and `(e+p)W² = x` one gets
the quadratic

    x² - Γ T^{00} x + (Γ-1) (T^{0x})² = 0,

whose physical (larger) root gives `p = x - T^{00}`, `v = T^{0x}/x`, `n = J^0 √(1-v²)`. No
iteration, no initial guess, no tolerance. A negative discriminant means the conserved state is
outside the physical cone and is reported rather than smoothed over.
"""
@inline function cons2prim(sys::SRHD, U::SVector{3,Float64}; check::Bool = true)
    Γ = sys.Γ
    D, S, N = U[1], U[2], U[3]
    disc = Γ * Γ * D * D - 4 * (Γ - 1) * S * S
    if disc < 0
        check && throw(ConsToPrimError("negative discriminant: |T^{0x}|/T^{00} exceeds Γ/(2√(Γ-1))", U))
        disc = 0.0
    end
    x = 0.5 * (Γ * D + sqrt(disc))
    if check && !(x > 0)
        throw(ConsToPrimError("non-positive T^{00}+p", U))
    end
    p = x - D
    v = S / x
    if check
        p > 0      || throw(ConsToPrimError("non-positive pressure p = $p", U))
        abs(v) < 1 || throw(ConsToPrimError("superluminal velocity v = $v", U))
    else
        v = clamp(v, -1 + 1e-13, 1 - 1e-13)     # `check=false` is total by contract
    end
    W = 1 / sqrt(1 - v * v)
    return SVector(N / W, p, v)
end

@inline function cons2prim(sys::W1, U::SVector{3,Float64}; check::Bool = true)
    Γ = sys.Γ
    e, Q, n = U[1], U[2], U[3]
    if check && !(e > 0)
        throw(ConsToPrimError("non-positive energy density e = $e", U))
    end
    v = Q / (Γ * e)
    if check && !(abs(v) < 1)
        throw(ConsToPrimError("velocity outside the hyperbolic range, v = $v", U))
    end
    return SVector(n, (Γ - 1) * e, v)
end

"""    prim2cons(sys, V) -> SVector{3}   with `V = (n, p, v)`."""
@inline function prim2cons(sys::SRHD, V::SVector{3,Float64})
    Γ = sys.Γ
    n, p, v = V[1], V[2], V[3]
    w = Γ * p / (Γ - 1)                 # enthalpy density e + p = Γe
    W2 = 1 / (1 - v * v)
    W = sqrt(W2)
    return SVector(w * W2 - p, w * W2 * v, n * W)
end

@inline function prim2cons(sys::W1, V::SVector{3,Float64})
    Γ = sys.Γ
    n, p, v = V[1], V[2], V[3]
    e = p / (Γ - 1)
    return SVector(e, Γ * e * v, n)
end

# ---------------------------------------------------------------------------------------------
# Fluxes and characteristics
# ---------------------------------------------------------------------------------------------

"""
    flux(sys, U, V) -> SVector{3}

Physical flux. In terms of `(U₂, U₃, p, v)` the two systems share one expression,
`F = (U₂, U₂ v + p, U₃ v)`: for [`SRHD`](@ref) that is `(T^{x0}, T^{xx}, J^x)`, for [`W1`](@ref)
`((e+p)v, p + (e+p)v², n v)`.
"""
@inline function flux(::FluidSystem, U::SVector{3,Float64}, V::SVector{3,Float64})
    p, v = V[2], V[3]
    return SVector(U[2], U[2] * v + p, U[3] * v)
end

"""
    wavespeeds(sys, V) -> (λ₋, λ₊)

Eigenvalues of the flux Jacobian.

  * [`SRHD`](@ref): the relativistic velocity composition `λ_± = (v ± c_s)/(1 ± v c_s)`.
  * [`W1`](@ref): `λ_± = v ± c_s √(1-v²)`. Dropping the Lorentz factors from the fluxes does NOT
    give back `v ± c_s`; the `√(1-v²)` survives. `test/runtests.jl` checks both against a numerical
    eigendecomposition of the Jacobian.
"""
@inline function wavespeeds(sys::SRHD, V::SVector{3,Float64})
    v = V[3]; cs = sound_speed(sys)
    return ((v - cs) / (1 - v * cs), (v + cs) / (1 + v * cs))
end

@inline function wavespeeds(sys::W1, V::SVector{3,Float64})
    v = V[3]; cs = sound_speed(sys) * sqrt(max(1 - v * v, 0.0))
    return (v - cs, v + cs)
end

# ---------------------------------------------------------------------------------------------
# Characteristic structure (for characteristic-variable reconstruction)
# ---------------------------------------------------------------------------------------------

"""
    prim_jacobian(sys, V) -> SMatrix{3,3}

The quasi-linear matrix `A` in `∂_t V + A ∂_x V = 0` for the PRIMITIVE variables `V = (n, p, v)`.

For [`SRHD`](@ref) this comes from the covariant energy and Euler equations projected on `u^μ`,
`∂_t p + v ∂_x p + Γ p W²(v ∂_t v + ∂_x v) = 0` and `w W²(∂_t v + v ∂_x v) + v ∂_t p + ∂_x p = 0`,
solved for the time derivatives; the charge rides on top through `∂_t n + v ∂_x n + n W²(v ∂_t v +
∂_x v) = 0`. `test/runtests.jl` checks the result against a finite-difference Jacobian built from
`cons2prim ∘ flux ∘ prim2cons`, so the algebra is verified rather than asserted.
"""
@inline function prim_jacobian(sys::SRHD, V::SVector{3,Float64})
    Γ = sys.Γ; n, p, v = V[1], V[2], V[3]
    cs2 = Γ - 1
    w  = Γ * p / (Γ - 1)              # enthalpy density e + p
    W2 = 1 / (1 - v * v)
    D  = 1 - cs2 * v * v
    a11 = v * (1 - cs2) / D                       # = a22
    a12 = w * cs2 / D
    a21 = 1 / (W2 * W2 * w * D)
    # n row: eliminate ∂_t v with the (p,v) block
    an_p = -n * W2 * v * a21
    an_v =  n * W2 * (1 - v * a11)
    return @SMatrix [ v     an_p   an_v ;
                      0.0   a11    a12  ;
                      0.0   a21    a11  ]
end

@inline function prim_jacobian(sys::W1, V::SVector{3,Float64})
    Γ = sys.Γ; n, p, v = V[1], V[2], V[3]
    return @SMatrix [ v     0.0                            n            ;
                      0.0   Γ * v                          Γ * p        ;
                      0.0   (Γ-1)*(1 - Γ*v*v)/(Γ*p)        v * (2 - Γ)  ]
end

"""
    eigenvectors(sys, V) -> (R, L)

Right and left eigenvector matrices of [`prim_jacobian`](@ref), columns of `R` ordered
`(λ₀, λ₋, λ₊)` — the contact first, then the two acoustic fields. `L = R⁻¹`, so `L*A*R` is the
diagonal of the wave speeds.

The contact eigenvector is `(1,0,0)` for both systems: the charge does not enter `T^{μν}`, so a
jump in `n` alone is a pure contact. The acoustic ones follow from the 2×2 `(p,v)` block, with the
`n` component fixed by the first row.
"""
@inline function eigenvectors(sys::FluidSystem, V::SVector{3,Float64})
    A = prim_jacobian(sys, V)
    v = V[3]
    λm, λp = wavespeeds(sys, V)
    a11, a12 = A[2,2], A[2,3]
    an_p, an_v = A[1,2], A[1,3]
    function acoustic(λ)
        rp = a12                                  # (p, v) block eigenvector
        rv = λ - a11
        rn = (an_p * rp + an_v * rv) / (λ - v)    # first row: (v-λ)rn + an_p rp + an_v rv = 0
        return SVector(rn, rp, rv)
    end
    rm = acoustic(λm); rp_ = acoustic(λp)
    R = @SMatrix [ 1.0  rm[1]  rp_[1] ;
                   0.0  rm[2]  rp_[2] ;
                   0.0  rm[3]  rp_[3] ]
    return R, inv(R)
end

# ---------------------------------------------------------------------------------------------
# Approximate Riemann solvers
# ---------------------------------------------------------------------------------------------

"""Rusanov / local Lax–Friedrichs flux."""
@inline function rusanov_flux(sys::FluidSystem, UL, VL, UR, VR)
    λmL, λpL = wavespeeds(sys, VL)
    λmR, λpR = wavespeeds(sys, VR)
    a = max(abs(λmL), abs(λpL), abs(λmR), abs(λpR))
    FL = flux(sys, UL, VL); FR = flux(sys, UR, VR)
    return 0.5 .* (FL .+ FR) .- (0.5 * a) .* (UR .- UL)
end

"""HLL flux with Davis wave-speed estimates."""
@inline function hll_flux(sys::FluidSystem, UL, VL, UR, VR)
    λmL, λpL = wavespeeds(sys, VL)
    λmR, λpR = wavespeeds(sys, VR)
    SL = min(λmL, λmR)
    SR = max(λpL, λpR)
    SL >= 0 && return flux(sys, UL, VL)
    SR <= 0 && return flux(sys, UR, VR)
    FL = flux(sys, UL, VL); FR = flux(sys, UR, VR)
    return (SR .* FL .- SL .* FR .+ (SL * SR) .* (UR .- UL)) ./ (SR - SL)
end

"""
    hllc_flux(sys, UL, VL, UR, VR)

HLLC after Mignone & Bodo, MNRAS 364 (2005) 126. The contact speed `λ*` is the admissible root of

    F₁^{hll} λ*² - (U₁^{hll} + F₂^{hll}) λ* + U₂^{hll} = 0,

using `U₂ = (U₁ + p) λ*` in the star region; `p* = -F₁^{hll} λ* + F₂^{hll}`. Resolves the contact
(and hence the advected charge `n`) exactly — unlike Rusanov and HLL, which smear it.
"""
@inline function hllc_flux(sys::FluidSystem, UL, VL, UR, VR)
    λmL, λpL = wavespeeds(sys, VL)
    λmR, λpR = wavespeeds(sys, VR)
    SL = min(λmL, λmR)
    SR = max(λpL, λpR)
    SL >= 0 && return flux(sys, UL, VL)
    SR <= 0 && return flux(sys, UR, VR)
    FL = flux(sys, UL, VL); FR = flux(sys, UR, VR)
    Uhll = (SR .* UR .- SL .* UL .+ FL .- FR) ./ (SR - SL)
    Fhll = (SR .* FL .- SL .* FR .+ (SL * SR) .* (UR .- UL)) ./ (SR - SL)
    a, b, c = Fhll[1], -(Uhll[1] + Fhll[2]), Uhll[2]
    λs = if abs(a) < 1e-14
        -c / b                                  # degenerate: the quadratic collapses to linear
    else
        q = -0.5 * (b + sign(b) * sqrt(max(b * b - 4 * a * c, 0.0)))
        r1, r2 = q / a, c / q
        abs(r1) <= abs(r2) ? r1 : r2            # the admissible (subluminal) root
    end
    ps = -Fhll[1] * λs + Fhll[2]
    # Rankine-Hugoniot across the outer wave, component 1:  S(U₁* - U₁) = U₂* - U₂  with
    # U₂* = (U₁* + p*) λ*   ⇒   U₁* = (S U₁ - U₂ + p* λ*) / (S - λ*).  Dropping the p*λ* term
    # breaks consistency (the solver then fails to reproduce F(U) for UL == UR).
    if λs >= 0
        Us1 = (SL * UL[1] - UL[2] + ps * λs) / (SL - λs)
        Us2 = (Us1 + ps) * λs
        Us3 = UL[3] * (SL - VL[3]) / (SL - λs)
        return FL .+ SL .* (SVector(Us1, Us2, Us3) .- UL)
    else
        Us1 = (SR * UR[1] - UR[2] + ps * λs) / (SR - λs)
        Us2 = (Us1 + ps) * λs
        Us3 = UR[3] * (SR - VR[3]) / (SR - λs)
        return FR .+ SR .* (SVector(Us1, Us2, Us3) .- UR)
    end
end

# ---------------------------------------------------------------------------------------------
# Grid, initial data, boundary conditions
# ---------------------------------------------------------------------------------------------

"""
    Grid(Nx; L = 1.0, x0 = 0.0, dx = L/Nx)

Uniform cell-centred grid of `Nx` cells. Columns `1` and `Nx` of a state array are ghost cells
filled by [`apply_bc!`](@ref), so `Nx-2` cells are real. For periodic runs use
[`periodic_grid`](@ref) instead, which sizes `dx` so the real cells tile the period.
"""
struct Grid
    Nx::Int
    L::Float64
    dx::Float64
    x::Vector{Float64}
    Grid(Nx; L = 1.0, x0 = 0.0, dx = L / Nx) =
        new(Nx, L, dx, [x0 + (i - 0.5) * dx for i in 1:Nx])
end

"""
    periodic_grid(Nreal; L = 1.0)

Grid for a run with `bc = :periodic`, carrying `Nreal` real cells that tile `[0, L)` plus one ghost
cell at each end (so `Nx = Nreal + 2`, and cells `2:Nx-1` are the real ones).

Needed because `Grid(Nx)` divides `L` by the TOTAL cell count. Under a periodic wrap cells 1 and
`Nx` are copies of `Nx-1` and `2`, so the physical period is `(Nx-2)·Δx = L(Nx-2)/Nx` — which
DEPENDS ON Nx. A convergence study built on `Grid(Nx)` with periodic boundaries therefore solves a
slightly different problem at every resolution: at Nx=100 the period is 0.98 L, at Nx=800 it is
0.9975 L. Small, but it is an O(1/Nx) inconsistency sitting underneath a measurement of an O(1/Nx)
error. Use this constructor for periodic problems.
"""
periodic_grid(Nreal::Integer; L = 1.0) =
    Grid(Nreal + 2; L = L, x0 = -L / Nreal, dx = L / Nreal)

"""Riemann initial data on `grid`, discontinuity at `xd`; states given as `(n, p, v)`."""
function riemann_ic(sys::FluidSystem, grid::Grid, left::NTuple{3,Float64},
                    right::NTuple{3,Float64}; xd = 0.5)
    U = Matrix{Float64}(undef, 3, grid.Nx)
    @inbounds for i in 1:grid.Nx
        V = SVector{3,Float64}(grid.x[i] < xd ? left : right)
        U[:, i] .= prim2cons(sys, V)
    end
    return U
end

"""
    apply_bc!(U, bc)

Fill the two ghost cells (columns `1` and `Nx`) in place.

  * `:outflow` — zero gradient, the right choice for a shock tube;
  * `:periodic` — wrap, so column 1 copies `Nx-1` and column `Nx` copies `2`. Pair it with
    [`periodic_grid`](@ref), whose real cells tile the period exactly;
  * `:fixed` — leave them alone, which freezes the edge values (what the pre-0.2 scripts did
    implicitly).
"""
@inline function apply_bc!(U::AbstractMatrix, bc::Symbol)
    Nx = size(U, 2)
    if bc === :outflow
        @inbounds for k in 1:3
            U[k, 1] = U[k, 2]
            U[k, Nx] = U[k, Nx-1]
        end
    elseif bc === :periodic
        @inbounds for k in 1:3
            U[k, 1] = U[k, Nx-1]
            U[k, Nx] = U[k, 2]
        end
    elseif bc === :fixed
        # leave the edge cells alone (what the legacy scripts do implicitly)
    else
        throw(ArgumentError("unknown boundary condition $bc"))
    end
    return U
end

_c(x) = repr(x; context = :compact => true)          # 1.66667 rather than 1.6666666666666667

Base.show(io::IO, s::SRHD) = print(io, "SRHD(Γ = ", _c(s.Γ), ")")
Base.show(io::IO, s::W1)   = print(io, "W1(Γ = ", _c(s.Γ), ")")
Base.show(io::IO, g::Grid) =
    print(io, "Grid(", g.Nx, " cells, ", g.Nx - 2, " real, dx = ", _c(g.dx),
          ", x ∈ [", _c(first(g.x)), ", ", _c(last(g.x)), "])")
Base.show(io::IO, ::MIME"text/plain", s::SRHD) = print(io,
    "SRHD(Γ = ", _c(s.Γ), ")  —  U = (T⁰⁰, T⁰ˣ, J⁰),  c_s = ", _c(sound_speed(s)))
# max over v of v + c_s√(1-v²) is √Γ, at v = 1/√Γ: above 1 for every Γ > 1 (AUDIT N-1b, corrected)
Base.show(io::IO, ::MIME"text/plain", s::W1) = print(io,
    "W1(Γ = ", _c(s.Γ), ")  —  U = (e, (e+p)v, n), the W→1 truncation,  c_s = ",
    _c(sound_speed(s)), ",  max|λ| = ", _c(sqrt(s.Γ)))

# ---------------------------------------------------------------------------------------------
# Slope limiters (MUSCL reconstruction)
# ---------------------------------------------------------------------------------------------

"""
    minmod(a, b)   /   minmod(a, b, c)

The classical minmod limiter: zero if the arguments disagree in sign, otherwise the one of
smallest magnitude. The most diffusive of the three, and the most robust.
"""
@inline function minmod(a, b)
    a * b <= 0 && return 0.0
    return abs(a) < abs(b) ? a : b
end
@inline minmod(a, b, c) =
    (a * b <= 0 || b * c <= 0) ? 0.0 : sign(a) * min(abs(a), abs(b), abs(c))

"""Monotonized-central limiter (Van Leer 1977). The least diffusive of the three, still TVD."""
@inline mc(a, b) = minmod(2a, 2b, 0.5 * (a + b))

"""Van Leer's harmonic limiter — smooth, so it does not clip smooth extrema as hard as minmod."""
@inline vanleer(a, b) = (a * b <= 0) ? 0.0 : 2a * b / (a + b)

"""No reconstruction: piecewise-constant data, the first-order scheme."""
@inline noslope(a, b) = 0.0

"""Slope limiters accepted by [`simulate`](@ref) and [`limiter_function`](@ref)."""
const LIMITERS = (:none, :minmod, :mc, :vanleer)

"""
Largest fraction of a cell's own value that MUSCL reconstruction may move to an edge. A cell whose
limited slope would take `n` or `p` outside `[(1-FLOOR_FRAC)·V, (1+FLOOR_FRAC)·V]` has its slope
dropped to zero. `0.5` is the classical choice; see the guard in [`hydro_rhs!`](@ref).
"""
const FLOOR_FRAC = 0.5

"""Map a limiter name onto its function. `:none` reproduces the first-order scheme exactly."""
@inline function limiter_function(name::Symbol)
    name === :none    && return noslope
    name === :minmod  && return minmod
    name === :mc      && return mc
    name === :vanleer && return vanleer
    throw(ArgumentError("unknown limiter $name; expected one of $LIMITERS"))
end

# ---------------------------------------------------------------------------------------------
# Right-hand side
# ---------------------------------------------------------------------------------------------

"""Column `i` of a `3×Nx` state array as an `SVector` — internal, and allocation-free."""
@inline col(U, i) = SVector(U[1, i], U[2, i], U[3, i])

"""
    Workspace(Nx)

Scratch for [`hydro_rhs!`](@ref): cell primitives and limited slopes. Allocating these once and
reusing them keeps the right-hand side allocation-free.
"""
struct Workspace
    V::Matrix{Float64}      # primitives (n, p, v) per cell
    S::Matrix{Float64}      # limited slopes per cell
    trouble::Vector{Bool}   # cells whose slope is forced to zero this step (see `simulate`)
end
Workspace(Nx::Integer) =
    Workspace(Matrix{Float64}(undef, 3, Nx), zeros(3, Nx), falses(Nx))
Workspace(grid::Grid) = Workspace(grid.Nx)

"""
    hydro_rhs!(dU, U, sys, grid, solver, ws; bc=:outflow, limiter=:none)

Semi-discrete right-hand side `dU = -(F_{i+1/2} - F_{i-1/2})/Δx`.

With `limiter = :none` the data is piecewise constant and the scheme is first-order in space.
Any other limiter switches on MUSCL reconstruction: primitive variables are given a limited slope,
`V^L_{i+1/2} = V_i + S_i/2` and `V^R_{i+1/2} = V_{i+1} - S_{i+1}/2`, which is second-order in
smooth regions when paired with `:ssprk2` or `:ssprk3`. A cell whose reconstructed edge states
would leave the physical cone (`n ≤ 0`, `p ≤ 0` or `|v| ≥ 1`) has its slope dropped to zero, so
reconstruction can never manufacture an unphysical state; the flux stays single-valued at every
face, so the scheme is conservative either way.

EVERY entry of `dU` is written, including the edge cells (they get the boundary-condition rule) —
an in-place ODE right-hand side that leaves entries untouched hands the integrator whatever was in
that memory.
"""
function hydro_rhs!(dU::AbstractMatrix, U::AbstractMatrix, sys::FluidSystem, grid::Grid,
                    solver::F, ws::Workspace; bc::Symbol = :outflow,
                    limiter::L = noslope, charwise::Bool = false) where {F,L}
    Nx = grid.Nx
    invdx = 1 / grid.dx
    V, S = ws.V, ws.S

    # `check = false` on purpose: an SSP stage may legitimately be handed a state outside the
    # physical cone, and throwing here would abort the solve instead of letting `simulate` reject
    # the step and redo it more diffusively. The total (clamping) branch keeps the fluxes finite;
    # the state is then thrown away by the admissibility test, so the clamped values never survive.
    @inbounds for i in 1:Nx
        V[:, i] .= cons2prim(sys, col(U, i); check = false)
    end

    # ---- limited slopes on the primitive variables -------------------------------------------
    if L === typeof(noslope)
        fill!(S, 0.0)
    else
        @inbounds for i in 2:Nx-1
            if ws.trouble[i]                       # flagged by the a-posteriori pass in `simulate`
                S[1, i] = 0.0; S[2, i] = 0.0; S[3, i] = 0.0
                continue
            end
            if charwise
                # Project the neighbouring differences onto the characteristic fields, limit
                # there, and project back. Limiting the primitive variables directly lets a jump
                # in one field leak into another; at a strong shock that shows up as an overshoot.
                Vi = col(V, i)
                Rm, Lm = eigenvectors(sys, Vi)
                da = Lm * (Vi - col(V, i-1))
                db = Lm * (col(V, i+1) - Vi)
                sw = Rm * SVector(limiter(da[1], db[1]), limiter(da[2], db[2]),
                                  limiter(da[3], db[3]))
                S[1, i] = sw[1]; S[2, i] = sw[2]; S[3, i] = sw[3]
            else
                for k in 1:3
                    S[k, i] = limiter(V[k, i] - V[k, i-1], V[k, i+1] - V[k, i])
                end
            end
            # Positivity / causality guard. Requiring only that the reconstructed edge states be
            # POSITIVE is not enough: a slope may then take p to within round-off of zero, and the
            # time update pushes it through. Measured — with a bare `p > 0` test the `:mc` limiter
            # fails on a symmetric double rarefaction from v = ±0.92 upward (T^{00} goes negative)
            # while `:minmod` survives to ±0.999. Keeping a fraction FLOOR_FRAC of the cell value
            # fixes it without touching smooth regions, where the slope is far from that bound.
            lo = 1 - FLOOR_FRAC; hi = 1 + FLOOR_FRAC
            nL, pL, vL = V[1,i] - 0.5S[1,i], V[2,i] - 0.5S[2,i], V[3,i] - 0.5S[3,i]
            nR, pR, vR = V[1,i] + 0.5S[1,i], V[2,i] + 0.5S[2,i], V[3,i] + 0.5S[3,i]
            okpos = (lo * V[1,i] <= nL <= hi * V[1,i]) && (lo * V[1,i] <= nR <= hi * V[1,i]) &&
                    (lo * V[2,i] <= pL <= hi * V[2,i]) && (lo * V[2,i] <= pR <= hi * V[2,i])
            if !(okpos && abs(vL) < 1 && abs(vR) < 1)
                S[1, i] = 0.0; S[2, i] = 0.0; S[3, i] = 0.0
            end
        end
        # The edge cells are ghosts. Leaving their slopes at zero makes the two OUTERMOST faces
        # first-order, and a single first-order face next to second-order ones does not cancel in
        # the flux difference: it injects an O(1) error into dU there, which caps the global L1
        # rate at 1 however good the limiter is (measured: order 1.05 instead of 2.0). Under a
        # periodic wrap the ghosts carry their partners' slopes; under outflow the zero-gradient
        # ghost genuinely has zero slope.
        @inbounds for k in 1:3
            if bc === :periodic
                S[k, 1] = S[k, Nx-1]; S[k, Nx] = S[k, 2]
            else
                S[k, 1] = 0.0; S[k, Nx] = 0.0
            end
        end
    end

    # ---- fluxes ------------------------------------------------------------------------------
    @inline face(i) = begin
        VL = col(V, i)   .+ 0.5 .* col(S, i)
        VR = col(V, i+1) .- 0.5 .* col(S, i+1)
        solver(sys, prim2cons(sys, VL), VL, prim2cons(sys, VR), VR)
    end

    Fm = face(1)
    @inbounds for i in 2:Nx-1
        Fp = face(i)
        for k in 1:3
            dU[k, i] = -invdx * (Fp[k] - Fm[k])
        end
        Fm = Fp
    end
    @inbounds for k in 1:3                        # edge cells: zero-gradient / periodic copy
        if bc === :periodic
            dU[k, 1] = dU[k, Nx-1]; dU[k, Nx] = dU[k, 2]
        elseif bc === :outflow
            dU[k, 1] = dU[k, 2];    dU[k, Nx] = dU[k, Nx-1]
        else
            dU[k, 1] = 0.0;         dU[k, Nx] = 0.0
        end
    end
    return dU
end

"""Convenience method that allocates its own workspace — for one-off calls, not for a time loop."""
hydro_rhs!(dU, U, sys::FluidSystem, grid::Grid, solver; bc::Symbol = :outflow,
           limiter::Symbol = :none, charwise::Bool = false) =
    hydro_rhs!(dU, U, sys, grid, solver, Workspace(grid); bc,
               limiter = limiter_function(limiter), charwise)

"""
    is_admissible(sys, U) -> Bool

Whether every cell of `U` lies inside the physical cone: `n > 0`, `p > 0`, `|v| < 1` and, for
[`SRHD`](@ref), a non-negative discriminant. Used by [`simulate`](@ref) to detect a step that has
to be redone more diffusively.
"""
function is_admissible(sys::FluidSystem, U::AbstractMatrix)
    @inbounds for i in 1:size(U, 2)
        cell_admissible(sys, col(U, i)) || return false
    end
    return true
end

"""
    cell_admissible(sys, U) -> Bool

Whether the single conserved state `U` is inside the physical cone. MUST mirror the
`check = true` branch of [`cons2prim`](@ref) exactly, and `test/runtests.jl` checks that it does
on 20 000 states sampled deliberately outside the cone.
"""
cell_admissible

# These MUST mirror the `check = true` branch of `cons2prim` exactly. They used to be laxer — the
# `x > 0` test was missing — so `simulate` accepted states that `cons2prim` then refused, and a
# run could diverge to T^{00} ~ -1e22 with the fallback never firing.
@inline function cell_admissible(sys::SRHD, U::SVector{3,Float64})
    all(isfinite, U) || return false
    Γ = sys.Γ
    disc = Γ * Γ * U[1]^2 - 4 * (Γ - 1) * U[2]^2
    disc >= 0 || return false
    x = 0.5 * (Γ * U[1] + sqrt(disc))
    x > 0 || return false
    p = x - U[1]
    p > 0 || return false
    v = U[2] / x
    abs(v) < 1 || return false
    return U[3] * sqrt(1 - v * v) > 0
end

@inline function cell_admissible(sys::W1, U::SVector{3,Float64})
    all(isfinite, U) || return false
    U[1] > 0 || return false
    abs(U[2] / (sys.Γ * U[1])) < 1 || return false
    return U[3] > 0
end

"""Largest signal speed anywhere on the grid — over ALL cells, not the first two."""
function max_signal_speed(sys::FluidSystem, U::AbstractMatrix)
    s = 0.0
    @inbounds for i in 1:size(U, 2)
        V = cons2prim(sys, col(U, i))
        λm, λp = wavespeeds(sys, V)
        s = max(s, abs(λm), abs(λp))
    end
    return s
end

"""CFL-limited step, clipped so the run lands exactly on `t_final`."""
@inline function cfl_dt(sys::FluidSystem, U::AbstractMatrix, grid::Grid, CFL::Real, t, t_final)
    s = max_signal_speed(sys, U)
    return min(CFL * grid.dx / s, t_final - t)
end

# ---------------------------------------------------------------------------------------------
# Time integration
# ---------------------------------------------------------------------------------------------

"""Time integrators accepted by [`simulate`](@ref). MUSCL requires one of the two SSP schemes."""
const INTEGRATORS = (:euler, :ssprk2, :ssprk3)

"""
    simulate(sys, grid, U0; solver, integrator, limiter, limiter_space, CFL, t_final, bc,
             snapshot_times, maxsteps, safeguard)

Advance `U0` to `t_final` under an SSP integrator with a CFL-limited step. Returns a named tuple
`(t, U, steps, nrhs, snapshots, nfallback, nreduce)`; `snapshots` holds `(t, U)` at the requested
times, sorted, each landed on exactly. A requested `0` is the initial state, duplicates are taken
once, times past `t_final` are not reached, and a negative time is an `ArgumentError`. `nfallback`
counts step retries with troubled cells dropped to first order and `nreduce` the retries at halved
`dt`. `limiter_space` is `:characteristic` (default) or `:primitive`. A run that hits `maxsteps`
returns early with a warning, `t < t_final`.

`safeguard = false` turns off the a-posteriori admissibility retry, exposing the bare scheme —
useful for measuring where the underlying method actually fails (bench B6), not for production.

`limiter` defaults to `:mc`, which with the default `:ssprk2` gives a second-order scheme. Pass
`limiter = :none` for the plain first-order scheme; `(:none, :euler)` reproduces the original
scripts exactly. The measured stability boundaries (bench B6) are CFL 1.00 for `:none` + `:euler`
— the theoretical value — and 1.05–1.20 for the MUSCL combinations, but accuracy degrades towards
the limit as the reconstruction guard drops cells back to first order, hence the default 0.4.
"""
function simulate(sys::FluidSystem, grid::Grid, U0::AbstractMatrix;
                  solver = hll_flux, integrator::Symbol = :ssprk2, limiter::Symbol = :mc,
                  limiter_space::Symbol = :characteristic,
                  CFL::Real = 0.4, t_final::Real = 0.2, bc::Symbol = :outflow,
                  snapshot_times::Vector{Float64} = Float64[], maxsteps::Int = 2_000_000,
                  safeguard::Bool = true)
    integrator in INTEGRATORS || throw(ArgumentError("integrator must be one of $INTEGRATORS"))
    CFL > 0 || throw(ArgumentError("CFL must be > 0, got $CFL"))
    # Unfiltered, a time of 0, a negative time or a duplicate made dt ≤ 0, and the loop returned
    # early with t < t_final and no error (patrol 2026-11-06, F12).
    all(>=(0), snapshot_times) ||
        throw(ArgumentError("snapshot_times must be ≥ 0, got $(sort(snapshot_times))"))
    lim = limiter_function(limiter)
    limiter_space in (:primitive, :characteristic) ||
        throw(ArgumentError("limiter_space must be :primitive or :characteristic"))
    charw = limiter !== :none && limiter_space === :characteristic
    if limiter !== :none && integrator === :euler
        @warn("MUSCL reconstruction with forward Euler is not TVD and does not converge — the " *
              "error GROWS with resolution (bench B2). Use :ssprk2 or :ssprk3.",
              limiter, integrator, maxlog = 1)
    end
    ws = Workspace(grid)
    U  = copy(U0)
    U1 = similar(U); U2 = similar(U)
    k  = similar(U)
    t = 0.0; steps = 0; nrhs = 0
    snaps = Tuple{Float64,Matrix{Float64}}[]
    any(iszero, snapshot_times) && push!(snaps, (0.0, copy(U)))
    snapq = sort(unique(filter(>(0), snapshot_times)))
    si = 1
    nfallback = 0; nreduce = 0
    Usave = similar(U)
    Nx_ws = grid.Nx
    while t < t_final - 1e-14 && steps < maxsteps
        dt = cfl_dt(sys, U, grid, CFL, t, t_final)
        if si <= length(snapq) && t + dt > snapq[si]      # land exactly on a requested snapshot
            dt = snapq[si] - t
            if dt <= 0                     # already there: a time within an ulp of the previous one
                push!(snaps, (t, copy(U))); si += 1
                continue
            end
        end
        dt > 0 || error("simulate: step dt = $dt at t = $t; max signal speed " *
                        "$(max_signal_speed(sys, U))")
        # ---- a-posteriori admissibility -------------------------------------------------------
        # A reconstruction whose EDGE states are admissible can still produce an inadmissible
        # UPDATE: positivity is a stricter condition on dt than linear stability. Measured — on a
        # symmetric double rarefaction the `:mc` limiter drives T^{00} negative from v = ±0.92
        # upward while `:minmod` survives to ±0.999, identically for all three Riemann solvers, so
        # it is the reconstruction and not the flux. Retry the WHOLE step (which keeps every
        # attempt conservative): first-order first, then progressively smaller dt.
        copyto!(Usave, U)
        fill!(ws.trouble, false)
        lim_try = lim; attempt = 0
        while true
        if integrator === :euler
            hydro_rhs!(k, U, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U = U + dt * k
        elseif integrator === :ssprk2
            hydro_rhs!(k, U, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U1 = U + dt * k
            apply_bc!(U1, bc)
            hydro_rhs!(k, U1, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U = 0.5 * U + 0.5 * (U1 + dt * k)
        else # :ssprk3
            hydro_rhs!(k, U, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U1 = U + dt * k
            apply_bc!(U1, bc)
            hydro_rhs!(k, U1, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U2 = 0.75 * U + 0.25 * (U1 + dt * k)
            apply_bc!(U2, bc)
            hydro_rhs!(k, U2, sys, grid, solver, ws; bc, limiter = lim_try, charwise = charw); nrhs += 1
            @. U = (1/3) * U + (2/3) * (U2 + dt * k)
        end
        apply_bc!(U, bc)
        (!safeguard || is_admissible(sys, U)) && break
        # Localise the damage: flag only the cells that actually went bad, plus their immediate
        # neighbours (cell i's update reads the faces i∓1/2, which read the slopes of i∓1), and
        # retry. The rest of the grid keeps its second-order slopes, which is the whole point —
        # a step-global drop to first order costs accuracy everywhere for one bad cell. If
        # flagging stops growing the mask and the step is still inadmissible, shrink dt.
        grew = false
        @inbounds for i in 1:Nx_ws
            cell_admissible(sys, col(U, i)) && continue
            for j in max(i-1, 1):min(i+1, Nx_ws)
                ws.trouble[j] || (ws.trouble[j] = true; grew = true)
            end
        end
        copyto!(U, Usave); attempt += 1
        if grew
            nfallback += 1                             # first order, but only where it is needed
        else
            dt *= 0.5; nreduce += 1
            attempt > 60 && throw(ConsToPrimError(
                "step could not be made admissible even at first order with dt reduced by 2^40",
                col(U, 1)))
        end
        end
        t += dt; steps += 1
        if si <= length(snapq) && t >= snapq[si] - 1e-13
            push!(snaps, (t, copy(U))); si += 1
        end
    end
    t < t_final - 1e-14 && @warn("simulate stopped at maxsteps before t_final", maxsteps, t, t_final)
    return (t = t, U = U, steps = steps, nrhs = nrhs, snapshots = snaps,
            nfallback = nfallback, nreduce = nreduce)
end

"""Primitive fields `(n, p, v)` as three vectors, for plotting and error norms."""
function primitives(sys::FluidSystem, U::AbstractMatrix)
    Nx = size(U, 2)
    n = Vector{Float64}(undef, Nx); p = similar(n); v = similar(n)
    @inbounds for i in 1:Nx
        V = cons2prim(sys, col(U, i))
        n[i], p[i], v[i] = V[1], V[2], V[3]
    end
    return n, p, v
end


end # module
