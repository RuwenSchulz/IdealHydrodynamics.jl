"""
    IdealHydrodynamics

Finite-volume solver for a one-dimensional relativistic perfect fluid with the equation of state
`p = (Γ-1) e`. Here `e` is the total energy density. The charge density `n` does not enter `T^{μν}`
and is carried along by `∂_μ(n u^μ) = 0`.

Two systems share the code.

  * [`SRHD`](@ref) is special-relativistic hydrodynamics with the conserved variables
    `U = (T^{00}, T^{0x}, J^0) = ((e+p)W² - p, (e+p)W²v, nW)`.
  * [`W1`](@ref) is the same system with every Lorentz factor set to one, `U = (e, (e+p)v, n)`.
    It is not the non-relativistic limit, and its signals can be faster than light.

The sound speed `c_s = √(Γ-1)` is constant. Primitive variables are ordered `(n, p, v)`.
"""
module IdealHydrodynamics

using StaticArrays

export FluidSystem, SRHD, W1, sound_speed
export cons2prim, prim2cons, primitives, flux, wavespeeds, max_signal_speed
export prim_jacobian, eigenvectors
export rusanov_flux, hll_flux, hllc_flux
export LIMITERS, limiter_function, minmod, mc, vanleer
export Grid, periodic_grid, riemann_ic, apply_bc!
export simulate, hydro_rhs!, Workspace, cfl_dt, INTEGRATORS
export ConsToPrimError, is_admissible, cell_admissible

# =============================================================================================
# Systems
# =============================================================================================

"""
    FluidSystem

Supertype of [`SRHD`](@ref) and [`W1`](@ref). Both close on `p = (Γ-1) e` and share the flux and
the Riemann solvers. They differ in the conserved variables, so in `cons2prim`, `prim2cons` and
`wavespeeds`.
"""
abstract type FluidSystem end

"""
    SRHD(Γ = 5/3)

Special-relativistic hydrodynamics, `U = (T^{00}, T^{0x}, J^0)`.
"""
struct SRHD <: FluidSystem
    Γ::Float64
    cs::Float64
    function SRHD(Γ::Real = 5/3)
        Γ > 1 || throw(ArgumentError("Γ must exceed 1, got $Γ"))
        return new(Float64(Γ), sqrt(Float64(Γ) - 1))
    end
end

"""
    W1(Γ = 5/3)

[`SRHD`](@ref) with every Lorentz factor set to one, `U = (e, (e+p)v, n)`. Hyperbolic while
`|v| < 1`. Its largest characteristic speed is `√Γ`, which exceeds the speed of light.
"""
struct W1 <: FluidSystem
    Γ::Float64
    cs::Float64
    function W1(Γ::Real = 5/3)
        Γ > 1 || throw(ArgumentError("Γ must exceed 1, got $Γ"))
        return new(Float64(Γ), sqrt(Float64(Γ) - 1))
    end
end

"""    sound_speed(sys) -> c_s = √(Γ-1)"""
@inline sound_speed(sys::FluidSystem) = sys.cs

"""
    ConsToPrimError(msg, U)

Thrown by [`cons2prim`](@ref) when the conserved state `U` has no physical primitive state. The
state is reported, not clamped.
"""
struct ConsToPrimError <: Exception
    msg::String
    U::SVector{3,Float64}
end
Base.showerror(io::IO, err::ConsToPrimError) =
    print(io, "ConsToPrimError: ", err.msg, " at U = ", Tuple(err.U))

# =============================================================================================
# Primitive and conserved variables
# =============================================================================================

# Status codes of `_recover`. Zero means the state is physical.
const _OK, _DISC, _XNEG, _PNEG, _VSUP, _ENEG = 0, 1, 2, 3, 4, 5

# Primitive recovery with checks. Returns the status and `(n, p, v)`. `cons2prim`,
# `cell_admissible` and the signal-speed scan all call this, so they agree by construction.
@inline function _recover(sys::SRHD, U::SVector{3,Float64})
    Γ = sys.Γ
    D, S, N = U[1], U[2], U[3]
    disc = Γ * Γ * D * D - 4 * (Γ - 1) * S * S
    disc < 0 && return _DISC, U
    x = 0.5 * (Γ * D + sqrt(disc))
    x > 0 || return _XNEG, U
    p = x - D
    v = S / x
    p > 0 || return _PNEG, U
    abs(v) < 1 || return _VSUP, U
    W = 1 / sqrt(1 - v * v)
    return _OK, SVector(N / W, p, v)
end

@inline function _recover(sys::W1, U::SVector{3,Float64})
    Γ = sys.Γ
    e, Q, n = U[1], U[2], U[3]
    e > 0 || return _ENEG, U
    v = Q / (Γ * e)
    abs(v) < 1 || return _VSUP, U
    return _OK, SVector(n, (Γ - 1) * e, v)
end

@noinline function _throw_recover(code, U)
    msg = code == _DISC ? "negative discriminant, |T^{0x}|/T^{00} exceeds Γ/(2√(Γ-1))" :
          code == _XNEG ? "non-positive T^{00}+p" :
          code == _PNEG ? "non-positive pressure" :
          code == _VSUP ? "velocity |v| ≥ 1" :
                          "non-positive energy density"
    throw(ConsToPrimError(msg, U))
end

"""
    cons2prim(sys, U; check = true) -> SVector(n, p, v)

Primitive variables from conserved ones, in closed form.

For [`SRHD`](@ref) let `x = T^{00} + p`. Then `T^{0x} = x v` and `(e+p)W² = x` give

    x² - Γ T^{00} x + (Γ-1) (T^{0x})² = 0.

The larger root gives `p = x - T^{00}`, `v = T^{0x}/x` and `n = J^0 √(1-v²)`.

With `check = true` an unphysical state throws a [`ConsToPrimError`](@ref). With `check = false`
the function never throws. It then clamps the discriminant at zero and `|v|` below one, and the
result is only meant to keep a trial state finite.
"""
@inline function cons2prim(sys::FluidSystem, U::SVector{3,Float64}; check::Bool = true)
    check || return _cons2prim_total(sys, U)
    code, V = _recover(sys, U)
    code == _OK || _throw_recover(code, U)
    return V
end

@inline function _cons2prim_total(sys::SRHD, U::SVector{3,Float64})
    Γ = sys.Γ
    D, S, N = U[1], U[2], U[3]
    disc = Γ * Γ * D * D - 4 * (Γ - 1) * S * S
    disc < 0 && (disc = 0.0)
    x = 0.5 * (Γ * D + sqrt(disc))
    p = x - D
    v = clamp(S / x, -1 + 1e-13, 1 - 1e-13)
    W = 1 / sqrt(1 - v * v)
    return SVector(N / W, p, v)
end

@inline function _cons2prim_total(sys::W1, U::SVector{3,Float64})
    Γ = sys.Γ
    e, Q, n = U[1], U[2], U[3]
    return SVector(n, (Γ - 1) * e, Q / (Γ * e))
end

"""    prim2cons(sys, V) -> U,   with V = (n, p, v)"""
@inline function prim2cons(sys::SRHD, V::SVector{3,Float64})
    Γ = sys.Γ
    n, p, v = V[1], V[2], V[3]
    w = Γ * p / (Γ - 1)                  # enthalpy density e + p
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

# =============================================================================================
# Flux and characteristic structure
# =============================================================================================

"""
    flux(sys, U, V) -> F

Physical flux `F = (U₂, U₂ v + p, U₃ v)`. For [`SRHD`](@ref) this is `(T^{x0}, T^{xx}, J^x)`,
for [`W1`](@ref) it is `((e+p)v, p + (e+p)v², n v)`.
"""
@inline function flux(::FluidSystem, U::SVector{3,Float64}, V::SVector{3,Float64})
    p, v = V[2], V[3]
    return SVector(U[2], U[2] * v + p, U[3] * v)
end

"""
    wavespeeds(sys, V) -> (λ₋, λ₊)

Acoustic eigenvalues of the flux Jacobian. The third eigenvalue is `v`. For [`SRHD`](@ref)
`λ± = (v ± c_s)/(1 ± v c_s)`, for [`W1`](@ref) `λ± = v ± c_s √(1-v²)`.
"""
@inline function wavespeeds(sys::SRHD, V::SVector{3,Float64})
    v = V[3]; cs = sys.cs
    return ((v - cs) / (1 - v * cs), (v + cs) / (1 + v * cs))
end

@inline function wavespeeds(sys::W1, V::SVector{3,Float64})
    v = V[3]; cs = sys.cs * sqrt(max(1 - v * v, 0.0))
    return (v - cs, v + cs)
end

"""
    prim_jacobian(sys, V) -> A

The matrix `A` of `∂_t V + A ∂_x V = 0` for the primitive variables `V = (n, p, v)`.

For [`SRHD`](@ref) it follows from the energy and momentum equations projected on `u^μ`,

    ∂_t p + v ∂_x p + Γ p W² (v ∂_t v + ∂_x v) = 0,
    w W² (∂_t v + v ∂_x v) + v ∂_t p + ∂_x p = 0,

with `w = e + p`, and from `∂_t n + v ∂_x n + n W² (v ∂_t v + ∂_x v) = 0`.
"""
@inline function prim_jacobian(sys::SRHD, V::SVector{3,Float64})
    Γ = sys.Γ; n, p, v = V[1], V[2], V[3]
    cs2 = Γ - 1
    w  = Γ * p / (Γ - 1)
    W2 = 1 / (1 - v * v)
    D  = 1 - cs2 * v * v
    a11 = v * (1 - cs2) / D              # also the (v, v) entry
    a12 = w * cs2 / D
    a21 = 1 / (W2 * W2 * w * D)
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

Right eigenvectors of [`prim_jacobian`](@ref) as the columns of `R`, ordered `(λ₀, λ₋, λ₊)`, and
`L = R⁻¹`. The contact eigenvector is `(1, 0, 0)` because the charge does not enter `T^{μν}`.
"""
@inline function eigenvectors(sys::FluidSystem, V::SVector{3,Float64})
    A = prim_jacobian(sys, V)
    v = V[3]
    λm, λp = wavespeeds(sys, V)
    a11, a12 = A[2,2], A[2,3]
    an_p, an_v = A[1,2], A[1,3]
    # acoustic eigenvector: (p, v) part from the 2×2 block, n part from the first row
    acoustic(λ) = (rv = λ - a11; SVector((an_p * a12 + an_v * rv) / (λ - v), a12, rv))
    m = acoustic(λm); q = acoustic(λp)
    R = @SMatrix [ 1.0  m[1]  q[1] ;
                   0.0  m[2]  q[2] ;
                   0.0  m[3]  q[3] ]
    # R⁻¹ by cofactors. The first column of R is (1, 0, 0), which removes most terms.
    d  = m[2] * q[3] - m[3] * q[2]
    id = 1 / d
    L = @SMatrix [ 1.0  (m[3] * q[1] - m[1] * q[3]) / d   (m[1] * q[2] - m[2] * q[1]) / d ;
                   0.0  q[3] * id                         -(q[2] * id)                     ;
                   0.0  -(id * m[3])                      id * m[2]                        ]
    return R, L
end

# =============================================================================================
# Riemann solvers
# =============================================================================================

"""    rusanov_flux(sys, UL, VL, UR, VR)

Rusanov (local Lax–Friedrichs) flux."""
@inline function rusanov_flux(sys::FluidSystem, UL, VL, UR, VR)
    λmL, λpL = wavespeeds(sys, VL)
    λmR, λpR = wavespeeds(sys, VR)
    a = max(abs(λmL), abs(λpL), abs(λmR), abs(λpR))
    FL = flux(sys, UL, VL); FR = flux(sys, UR, VR)
    return 0.5 .* (FL .+ FR) .- (0.5 * a) .* (UR .- UL)
end

"""    hll_flux(sys, UL, VL, UR, VR)

HLL flux with the wave-speed estimates of Davis."""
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

HLLC flux of Mignone and Bodo, MNRAS 364 (2005) 126. With the HLL state `U` and flux `F`, the
contact speed `λ*` is the root of

    F₁ λ*² - (U₁ + F₂) λ* + U₂ = 0

with `|λ*| < 1`, and `p* = F₂ - F₁ λ*`. HLLC resolves the contact, so it keeps the charge `n`
sharp where HLL and Rusanov smear it.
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
        -c / b                                     # the quadratic is linear
    else
        q = -0.5 * (b + sign(b) * sqrt(max(b * b - 4 * a * c, 0.0)))
        r1, r2 = q / a, c / q
        abs(r1) <= abs(r2) ? r1 : r2               # the root with |λ*| < 1
    end
    ps = -Fhll[1] * λs + Fhll[2]
    # Star state from the jump conditions across the outer wave, with U₂* = (U₁* + p*) λ*.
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

# =============================================================================================
# Grid, initial data, boundary conditions
# =============================================================================================

"""
    Grid(Nx; L = 1.0, x0 = 0.0, dx = L/Nx)

Uniform grid of `Nx` cells with centres `x`. Columns `1` and `Nx` of a state array are ghost cells
that [`apply_bc!`](@ref) fills, so `Nx-2` cells are evolved. For periodic runs use
[`periodic_grid`](@ref).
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

Grid for `bc = :periodic` whose `Nreal` evolved cells tile `[0, L)`, plus one ghost cell at each end.

`Grid(Nx)` divides `L` by all `Nx` cells, ghosts included, so its periodic length is
`L (Nx-2)/Nx` and changes with resolution. Use this constructor for convergence studies.
"""
periodic_grid(Nreal::Integer; L = 1.0) =
    Grid(Nreal + 2; L = L, x0 = -L / Nreal, dx = L / Nreal)

"""
    riemann_ic(sys, grid, left, right; xd = 0.5)

Riemann initial data with the jump at `xd`. `left` and `right` are `(n, p, v)`.
"""
function riemann_ic(sys::FluidSystem, grid::Grid, left::NTuple{3,Real}, right::NTuple{3,Real};
                    xd = 0.5)
    UL = prim2cons(sys, SVector{3,Float64}(left))
    UR = prim2cons(sys, SVector{3,Float64}(right))
    U = Matrix{Float64}(undef, 3, grid.Nx)
    @inbounds for i in 1:grid.Nx
        U[:, i] .= grid.x[i] < xd ? UL : UR
    end
    return U
end

"""
    apply_bc!(U, bc)

Fill the ghost cells, columns `1` and `Nx`, in place.

  * `:outflow` copies the neighbouring cell (zero gradient).
  * `:periodic` copies column `Nx-1` into column 1 and column 2 into column `Nx`. Use it with
    [`periodic_grid`](@ref).
  * `:fixed` leaves the ghost cells as they are.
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
    elseif bc !== :fixed
        throw(ArgumentError("unknown boundary condition $bc"))
    end
    return U
end

_c(x) = repr(x; context = :compact => true)

Base.show(io::IO, s::SRHD) = print(io, "SRHD(Γ = ", _c(s.Γ), ")")
Base.show(io::IO, s::W1)   = print(io, "W1(Γ = ", _c(s.Γ), ")")
Base.show(io::IO, g::Grid) =
    print(io, "Grid(", g.Nx, " cells, ", g.Nx - 2, " real, dx = ", _c(g.dx),
          ", x ∈ [", _c(first(g.x)), ", ", _c(last(g.x)), "])")
Base.show(io::IO, ::MIME"text/plain", s::SRHD) = print(io,
    "SRHD(Γ = ", _c(s.Γ), ")  —  U = (T⁰⁰, T⁰ˣ, J⁰),  c_s = ", _c(sound_speed(s)))
# The largest W1 speed, v + c_s√(1-v²) at v = 1/√Γ, is √Γ.
Base.show(io::IO, ::MIME"text/plain", s::W1) = print(io,
    "W1(Γ = ", _c(s.Γ), ")  —  U = (e, (e+p)v, n), the W→1 truncation,  c_s = ",
    _c(sound_speed(s)), ",  max|λ| = ", _c(sqrt(s.Γ)))

# =============================================================================================
# Slope limiters
# =============================================================================================

"""
    minmod(a, b)
    minmod(a, b, c)

Zero if the arguments differ in sign, otherwise the one of smallest magnitude. The most
diffusive of the three limiters.
"""
@inline function minmod(a, b)
    a * b <= 0 && return 0.0
    return abs(a) < abs(b) ? a : b
end
@inline minmod(a, b, c) =
    (a * b <= 0 || b * c <= 0) ? 0.0 : sign(a) * min(abs(a), abs(b), abs(c))

"""    mc(a, b)

Monotonized central limiter of van Leer (1977). The least diffusive of the three."""
@inline mc(a, b) = minmod(2a, 2b, 0.5 * (a + b))

"""    vanleer(a, b)

Harmonic limiter of van Leer, `2ab/(a+b)`. Smooth, so it clips smooth extrema less than minmod."""
@inline vanleer(a, b) = (a * b <= 0) ? 0.0 : 2a * b / (a + b)

"No reconstruction. Gives the first-order scheme."
@inline noslope(a, b) = 0.0

"""Slope limiters accepted by [`simulate`](@ref) and [`limiter_function`](@ref)."""
const LIMITERS = (:none, :minmod, :mc, :vanleer)

"""
A reconstructed edge value of `n` or `p` must lie within `(1 ± FLOOR_FRAC)` times the cell value,
otherwise the slope of that cell is set to zero.
"""
const FLOOR_FRAC = 0.5

"""    limiter_function(name) -> function

The limiter for `name ∈ LIMITERS`. `:none` gives the first-order scheme."""
@inline function limiter_function(name::Symbol)
    name === :none    && return noslope
    name === :minmod  && return minmod
    name === :mc      && return mc
    name === :vanleer && return vanleer
    throw(ArgumentError("unknown limiter $name; expected one of $LIMITERS"))
end

# =============================================================================================
# Right-hand side
# =============================================================================================

@inline col(U, i) = SVector(U[1, i], U[2, i], U[3, i])

"""
    Workspace(Nx)
    Workspace(grid)

Scratch arrays for [`hydro_rhs!`](@ref). They hold the primitive variables and the limited slopes
of every cell, and the cells whose slope is forced to zero. With a workspace the right-hand side does not
allocate.
"""
struct Workspace
    V::Matrix{Float64}
    S::Matrix{Float64}
    trouble::Vector{Bool}
end
Workspace(Nx::Integer) = Workspace(Matrix{Float64}(undef, 3, Nx), zeros(3, Nx), fill(false, Nx))
Workspace(grid::Grid) = Workspace(grid.Nx)

# The three passes of .

function _primitives!(V, U, sys)
    @inbounds for i in 1:size(U, 2)
        V[:, i] .= cons2prim(sys, col(U, i); check = false)
    end
end

# M * x for 3×3, with plain products. StaticArrays uses muladd, which the compiler may or may not
# fuse depending on the context, and the last bit of the slopes would then depend on inlining.
@inline _mv(M, x) = SVector(M[1,1] * x[1] + M[1,2] * x[2] + M[1,3] * x[3],
                            M[2,1] * x[1] + M[2,2] * x[2] + M[2,3] * x[3],
                            M[3,1] * x[1] + M[3,2] * x[2] + M[3,3] * x[3])

function _slopes!(S, V, trouble, sys, limiter::Lim, charwise) where Lim
    lo = 1 - FLOOR_FRAC; hi = 1 + FLOOR_FRAC
    @inbounds for i in 2:size(V, 2)-1
        if trouble[i]
            S[1, i] = 0.0; S[2, i] = 0.0; S[3, i] = 0.0
            continue
        end
        if charwise
            # limit the characteristic fields, so that a jump in one does not leak into another
            Vi = col(V, i)
            R, Linv = eigenvectors(sys, Vi)
            da = _mv(Linv, Vi - col(V, i-1))
            db = _mv(Linv, col(V, i+1) - Vi)
            s = _mv(R, SVector(limiter(da[1], db[1]), limiter(da[2], db[2]), limiter(da[3], db[3])))
            S[1, i] = s[1]; S[2, i] = s[2]; S[3, i] = s[3]
        else
            for k in 1:3
                S[k, i] = limiter(V[k, i] - V[k, i-1], V[k, i+1] - V[k, i])
            end
        end
        # Keep both edge values of n and p within (1 ± FLOOR_FRAC) of the cell value and |v| < 1.
        # Positive edge values alone are not enough, the update can still push p below zero.
        nL, pL, vL = V[1,i] - 0.5S[1,i], V[2,i] - 0.5S[2,i], V[3,i] - 0.5S[3,i]
        nR, pR, vR = V[1,i] + 0.5S[1,i], V[2,i] + 0.5S[2,i], V[3,i] + 0.5S[3,i]
        ok = (lo * V[1,i] <= nL <= hi * V[1,i]) && (lo * V[1,i] <= nR <= hi * V[1,i]) &&
             (lo * V[2,i] <= pL <= hi * V[2,i]) && (lo * V[2,i] <= pR <= hi * V[2,i])
        if !(ok && abs(vL) < 1 && abs(vR) < 1)
            S[1, i] = 0.0; S[2, i] = 0.0; S[3, i] = 0.0
        end
    end
end

@inline function _face(V, S, sys, solver::F, i) where F
    VL = col(V, i)   .+ 0.5 .* col(S, i)
    VR = col(V, i+1) .- 0.5 .* col(S, i+1)
    return solver(sys, prim2cons(sys, VL), VL, prim2cons(sys, VR), VR)
end

# Each face flux is computed once.
function _flux_differences!(dU, V, S, sys, solver::F, invdx) where F
    Fm = _face(V, S, sys, solver, 1)
    @inbounds for i in 2:size(V, 2)-1
        Fp = _face(V, S, sys, solver, i)
        for k in 1:3
            dU[k, i] = -invdx * (Fp[k] - Fm[k])
        end
        Fm = Fp
    end
end

"""
    hydro_rhs!(dU, U, sys, grid, solver, ws; bc = :outflow, limiter = noslope, charwise = false)
    hydro_rhs!(dU, U, sys, grid, solver; bc = :outflow, limiter = :none, charwise = false)

Semi-discrete right-hand side, `dU_i = -(F_{i+1/2} - F_{i-1/2})/Δx`.

The first method takes a [`Workspace`](@ref) and a limiter function and allocates nothing. The
second takes a limiter name and allocates its own workspace.

With `noslope` (`:none`) the scheme is first order in space. Any other limiter reconstructs the
primitive variables linearly in each cell, `V_{i±1/2} = V_i ± S_i/2`, which is second order in
smooth regions. With `charwise = true` the slopes are limited in characteristic variables. A
slope that would take an edge value out of the physical range is set to zero.

Every entry of `dU` is written. The ghost cells get the rule of the boundary condition.
"""
function hydro_rhs!(dU::AbstractMatrix, U::AbstractMatrix, sys::FluidSystem, grid::Grid,
                    solver::F, ws::Workspace; bc::Symbol = :outflow,
                    limiter::L = noslope, charwise::Bool = false) where {F,L}
    Nx = grid.Nx
    invdx = 1 / grid.dx
    V, S = ws.V, ws.S

    # `check = false`: an intermediate stage may be unphysical. `simulate` then rejects the step.
    _primitives!(V, U, sys)

    if L === typeof(noslope)
        fill!(S, 0.0)
    else
        _slopes!(S, V, ws.trouble, sys, limiter, charwise)
        # Periodic ghosts take the slopes of their partner cells, otherwise the outermost faces
        # would be first order. An outflow ghost has zero slope.
        @inbounds for k in 1:3
            if bc === :periodic
                S[k, 1] = S[k, Nx-1]; S[k, Nx] = S[k, 2]
            else
                S[k, 1] = 0.0; S[k, Nx] = 0.0
            end
        end
    end

    _flux_differences!(dU, V, S, sys, solver, invdx)

    @inbounds for k in 1:3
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

hydro_rhs!(dU, U, sys::FluidSystem, grid::Grid, solver; bc::Symbol = :outflow,
           limiter::Symbol = :none, charwise::Bool = false) =
    hydro_rhs!(dU, U, sys, grid, solver, Workspace(grid); bc,
               limiter = limiter_function(limiter), charwise)

# =============================================================================================
# Admissibility and time step
# =============================================================================================

"""
    cell_admissible(sys, U) -> Bool

Whether the conserved state `U` is physical, i.e. [`cons2prim`](@ref) accepts it, the result is
finite and `n > 0`.
"""
@inline function cell_admissible(sys::FluidSystem, U::SVector{3,Float64})
    code, V = _recover(sys, U)
    return code == _OK && all(isfinite, V) && V[1] > 0
end

"""
    is_admissible(sys, U) -> Bool

Whether every cell of `U` passes [`cell_admissible`](@ref).
"""
function is_admissible(sys::FluidSystem, U::AbstractMatrix)
    @inbounds for i in 1:size(U, 2)
        cell_admissible(sys, col(U, i)) || return false
    end
    return true
end

"""
    max_signal_speed(sys, U)

Largest `|λ±|` over all cells. Throws a [`ConsToPrimError`](@ref) if a cell is unphysical.
"""
function max_signal_speed(sys::FluidSystem, U::AbstractMatrix)
    s = 0.0
    @inbounds for i in 1:size(U, 2)
        λm, λp = wavespeeds(sys, cons2prim(sys, col(U, i)))
        s = max(s, abs(λm), abs(λp))
    end
    return s
end

# `is_admissible` and `max_signal_speed` in one pass. NaN if a cell is not admissible.
function _admissible_speed(sys::FluidSystem, U::AbstractMatrix)
    s = 0.0
    @inbounds for i in 1:size(U, 2)
        code, V = _recover(sys, col(U, i))
        (code == _OK && all(isfinite, V) && V[1] > 0) || return NaN
        λm, λp = wavespeeds(sys, V)
        s = max(s, abs(λm), abs(λp))
    end
    return s
end

"""
    cfl_dt(sys, U, grid, CFL, t, t_final)

`CFL Δx / max|λ|`, cut so that the step does not pass `t_final`.
"""
@inline cfl_dt(sys::FluidSystem, U::AbstractMatrix, grid::Grid, CFL::Real, t, t_final) =
    min(CFL * grid.dx / max_signal_speed(sys, U), t_final - t)

# =============================================================================================
# Time integration
# =============================================================================================

"""Time integrators accepted by [`simulate`](@ref). These are forward Euler and the SSP Runge–Kutta
schemes of order two and three."""
const INTEGRATORS = (:euler, :ssprk2, :ssprk3)

"""
    simulate(sys, grid, U0; solver = hll_flux, integrator = :ssprk2, limiter = :mc,
             limiter_space = :characteristic, CFL = 0.4, t_final = 0.2, bc = :outflow,
             snapshot_times = Float64[], maxsteps = 2_000_000, safeguard = true)

Evolve `U0` to `t_final` with the time step `CFL Δx / max|λ|`.

Returns a named tuple `(t, U, steps, nrhs, snapshots, nfallback, nreduce)`.

  * `snapshots` holds `(t, U)` at the requested times, each reached exactly. A time `0` gives the
    initial state, and times past `t_final` are not reached.
  * `nrhs` counts the calls of [`hydro_rhs!`](@ref).
  * `nfallback` and `nreduce` count the repeated steps of the safeguard.

`limiter = :none` gives the first-order scheme. A limiter needs `:ssprk2` or `:ssprk3`, with
forward Euler it is unstable. `limiter_space` is `:characteristic` or `:primitive`. The second is
about 1.5 times faster but overshoots at strong shocks.

**Safeguard.** After each step every cell is checked with [`cell_admissible`](@ref). If one fails,
the step is repeated from the old state with zero slopes in the failed cells and their
neighbours. If the step still fails without new cells to mark, it is repeated with half the time
step. Every attempt is conservative. `safeguard = false` turns this off.

A run that reaches `maxsteps` warns and returns with `t < t_final`.
"""
function simulate(sys::FluidSystem, grid::Grid, U0::AbstractMatrix;
                  solver = hll_flux, integrator::Symbol = :ssprk2, limiter::Symbol = :mc,
                  limiter_space::Symbol = :characteristic,
                  CFL::Real = 0.4, t_final::Real = 0.2, bc::Symbol = :outflow,
                  snapshot_times::AbstractVector{<:Real} = Float64[], maxsteps::Int = 2_000_000,
                  safeguard::Bool = true)
    integrator in INTEGRATORS || throw(ArgumentError("integrator must be one of $INTEGRATORS"))
    CFL > 0 || throw(ArgumentError("CFL must be > 0, got $CFL"))
    all(>=(0), snapshot_times) ||
        throw(ArgumentError("snapshot_times must be ≥ 0, got $(sort(snapshot_times))"))
    limiter_space in (:primitive, :characteristic) ||
        throw(ArgumentError("limiter_space must be :primitive or :characteristic"))
    lim = limiter_function(limiter)
    charwise = limiter !== :none && limiter_space === :characteristic
    if limiter !== :none && integrator === :euler
        @warn("A limiter with forward Euler is not stable, the error grows with resolution. " *
              "Use :ssprk2 or :ssprk3.", limiter, integrator, maxlog = 1)
    end
    return _simulate(sys, grid, U0, solver, lim, integrator, charwise, Float64(CFL),
                     Float64(t_final), bc, Float64.(snapshot_times), maxsteps, safeguard)
end

# Takes the limiter as a function, so the time loop is compiled for it.
function _simulate(sys, grid, U0, solver::F, lim::L, integrator, charwise, CFL, t_final, bc,
                   snapshot_times, maxsteps, safeguard) where {F,L}
    Nx = grid.Nx
    ws = Workspace(grid)
    U  = copy(U0)
    U1 = similar(U); U2 = similar(U); k = similar(U); Usave = similar(U)
    rhs!(dst, src) = hydro_rhs!(dst, src, sys, grid, solver, ws; bc, limiter = lim, charwise)

    t = 0.0; steps = 0; nrhs = 0; nfallback = 0; nreduce = 0
    snaps = Tuple{Float64,Matrix{Float64}}[]
    any(iszero, snapshot_times) && push!(snaps, (0.0, copy(U)))
    snapq = sort(unique(filter(>(0), snapshot_times)))
    si = 1
    smax = NaN                               # signal speed of the current U, NaN if not known

    while t < t_final - 1e-14 && steps < maxsteps
        isnan(smax) && (smax = max_signal_speed(sys, U))
        dt = min(CFL * grid.dx / smax, t_final - t)
        if si <= length(snapq) && t + dt > snapq[si]          # stop exactly at a snapshot
            dt = snapq[si] - t
            if dt <= 0
                push!(snaps, (t, copy(U))); si += 1
                continue
            end
        end
        dt > 0 || error("simulate: step dt = $dt at t = $t, max signal speed $smax")

        copyto!(Usave, U)
        fill!(ws.trouble, false)
        attempt = 0
        while true
            if integrator === :euler
                rhs!(k, U); nrhs += 1
                @. U = U + dt * k
            elseif integrator === :ssprk2
                rhs!(k, U); nrhs += 1
                @. U1 = U + dt * k
                apply_bc!(U1, bc)
                rhs!(k, U1); nrhs += 1
                @. U = 0.5 * U + 0.5 * (U1 + dt * k)
            else
                rhs!(k, U); nrhs += 1
                @. U1 = U + dt * k
                apply_bc!(U1, bc)
                rhs!(k, U1); nrhs += 1
                @. U2 = 0.75 * U + 0.25 * (U1 + dt * k)
                apply_bc!(U2, bc)
                rhs!(k, U2); nrhs += 1
                @. U = (1/3) * U + (2/3) * (U2 + dt * k)
            end
            apply_bc!(U, bc)
            if !safeguard
                smax = NaN
                break
            end
            smax = _admissible_speed(sys, U)
            isnan(smax) || break
            # Mark the failed cells and their neighbours. A cell's update reads the faces
            # i ∓ 1/2, which read the slopes of i ∓ 1.
            grew = false; ibad = 0
            @inbounds for i in 1:Nx
                cell_admissible(sys, col(U, i)) && continue
                ibad == 0 && (ibad = i)
                for j in max(i-1, 1):min(i+1, Nx)
                    ws.trouble[j] || (ws.trouble[j] = true; grew = true)
                end
            end
            Ubad = col(U, max(ibad, 1))
            copyto!(U, Usave); attempt += 1
            if grew
                nfallback += 1
            else
                dt *= 0.5; nreduce += 1
                attempt > 60 && throw(ConsToPrimError(
                    "step not admissible after $attempt attempts, the last at first order " *
                    "with dt = $dt; first failed cell $ibad", Ubad))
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

"""
    primitives(sys, U) -> (n, p, v)

The primitive variables of every cell as three vectors.
"""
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
