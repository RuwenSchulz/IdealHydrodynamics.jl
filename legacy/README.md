# legacy/ — the original scripts

These four files are the repository as it stood at commit `88eb473`, before `src/` existed. They
are kept, and they are kept **runnable**, because they are the record of how the package started
and because [`../docs/AUDIT.md`](../docs/AUDIT.md) cites them line by line.

They are not frozen: every defect the audit found has been fixed here in place, each one marked
`FIX 2026-09-02` at the site with the measurement that justified it. What is preserved is their
structure and their style, not their bugs.

| file | what it is |
|---|---|
| `1p1DIdealHydro_relativistic.jl` | the good one. Correct special-relativistic physics — at Nx=60 it lands on the exact star state to `max\|v\| = 0.511508` against `0.511358`. What was wrong with it was the machinery around that: the CFL, the clock, the boundary, and a Levenberg–Marquardt primitive inversion where a quadratic would do. |
| `1p1DIdealHydro_non_relativistic.jl` | **not** the non-relativistic limit. It integrates the relativistic system with the Lorentz factors set to one — a different, and acausal, PDE. Solved correctly it gives a Sod star pressure of 0.41185 against the relativistic 0.31587, with its shock at 1.105 c. `IdealHydrodynamics.W1` is that system, named honestly. |
| `1DIdealHydro_non_relativistic.jl` | **SUPERSEDED.** Not a hydrodynamics solver: `du = -F(u)` drops the `∂_x` of `∂_t U = -∂_x F(U)`, there is no grid, and the state is primitive while the fluxes are those of the conserved variables. Kept as the record of the first attempt. |
| `plotting.jl` | the animation helper the two 1+1D scripts share. |

## Running them

They need `DifferentialEquations`, `NLsolve`, `LeastSquaresOptim`, `LsqFit`, `Optim`,
`Interpolations`, `BenchmarkTools`, `StaticArrays` and `Plots` — none of which the package itself
depends on. Set up a scratch environment for them:

```julia
using Pkg; Pkg.activate(mktempdir())
Pkg.add(["DifferentialEquations","NLsolve","LeastSquaresOptim","LsqFit","Optim",
         "Interpolations","BenchmarkTools","StaticArrays","Plots"])
```

then `include` whichever one you want. Each writes `animation.gif` into the working directory.

## What to use instead

`src/IdealHydrodynamics.jl`. It is tested, second-order, and about 10⁵× faster on the primitive
inversion — and with `limiter = :none, integrator = :euler` it reproduces the relativistic script
here **digit-for-digit**, so nothing about the old answers is lost by moving.

`../bench/legacy_defects.jl` re-runs the defect reproductions; it transcribes the defective
expressions rather than including these files, so it keeps working as the record after the fixes.

## `../assets/sod_shock.png`

The preview image the original README linked to, left where it is so that external links to
`.../raw/main/assets/sod_shock.png` keep resolving. The figures the current code produces live in
[`../bench/figures/`](../bench/figures) and [`../examples/figures/`](../examples/figures).
