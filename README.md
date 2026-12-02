# IdealHydrodynamics.jl

Relativistic hydrodynamics in one dimension, with finite volumes and exact solutions to compare with.

[![CI](https://github.com/RuwenSchulz/IdealHydrodynamics.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/RuwenSchulz/IdealHydrodynamics.jl/actions/workflows/CI.yml)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Julia](https://img.shields.io/badge/Julia-1.10+-9558B2)](https://julialang.org)

<p align="center">
  <img src="docs/figures/blast_waves.gif" alt="Two blast waves run into each other" width="100%">
</p>

Two blast waves run into each other. On the left the density in space and time, on the right the
pressure $`p`$, the density $`n`$ and the Lorentz factor $`W`$ at the current time.

## What it solves

A perfect fluid with the equation of state $`p = (\Gamma-1)\,e`$, where $`e`$ is the total energy
density, and a charge $`n`$ that moves with the fluid,

```math
\partial_t \begin{pmatrix} T^{00} \\ T^{0x} \\ J^0 \end{pmatrix}
+ \partial_x \begin{pmatrix} T^{0x} \\ T^{xx} \\ J^x \end{pmatrix} = 0, \qquad
T^{\mu\nu} = (e+p)\,u^\mu u^\nu + p\,\eta^{\mu\nu}, \qquad J^\mu = n\,u^\mu .
```

The sound speed $`c_s = \sqrt{\Gamma-1}`$ is a constant. The primitive variables then follow from a
quadratic equation, and every Riemann problem has a closed-form solution to test against.

<p align="center">
  <img src="docs/figures/step.svg" alt="One time step of the finite-volume scheme" width="92%">
</p>

| choice | options |
|---|---|
| Riemann solver | `rusanov_flux`, `hll_flux` (default), `hllc_flux` |
| slope limiter | `:none` (first order), `:minmod`, `:mc` (default), `:vanleer` |
| limited variables | `:characteristic` (default), `:primitive` |
| time integrator | `:euler`, `:ssprk2` (default), `:ssprk3` |
| boundary | `:outflow` (default), `:periodic`, `:fixed` |

[The method page](docs/method.md) has the equations of each step.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/RuwenSchulz/IdealHydrodynamics.jl")
```

Julia 1.10 or newer. The only dependency is StaticArrays.

## Quick start

```julia
using IdealHydrodynamics

sys  = SRHD(5/3)                                     # p = (Γ-1)e
grid = Grid(400)                                     # 400 cells on [0, 1]
U0   = riemann_ic(sys, grid, (1.0, 1.0, 0.0),        # (n, p, v) left of x = 0.5
                             (0.125, 0.1, 0.0))      # (n, p, v) right of it

r = simulate(sys, grid, U0; solver = hllc_flux, limiter = :mc, t_final = 0.35)

n, p, v = primitives(sys, r.U)
```

`r.U` holds the conserved variables of every cell, `r.t` the time reached and `r.snapshots` the
states at the times passed as `snapshot_times`. Against the exact solution
([example 01](examples/01_quickstart.jl)):

<p align="center">
  <img src="examples/figures/01_sod.png" alt="The shock tube of Sod against its exact solution" width="100%">
</p>

For your own time integrator, `hydro_rhs!` with a `Workspace` gives $`dU/dt`$ without allocating.

## Examples

| example | content |
|---|---|
| [01 quick start](examples/01_quickstart.jl) | the shock tube of Sod |
| [02 gallery](examples/02_shock_tube_gallery.jl) | five Riemann problems, from Sod to a collision at $`W = 22`$ |
| [03 SRHD and W1](examples/03_srhd_vs_w1.jl) | the relativistic system and its $`W \to 1`$ truncation |
| [04 own initial data](examples/04_custom_initial_data.jl) | a pressure pulse, snapshots, and the right-hand side in your own loop |
| [05 choosing a scheme](examples/05_choosing_a_scheme.jl) | error and cost of every solver, limiter and integrator |
| [06 near vacuum](examples/06_safeguard_in_action.jl) | two streams that move apart, and the safeguard |

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'   # once
julia --project=examples examples/02_shock_tube_gallery.jl
```

The figures are [on the examples page](examples/README.md).

## Checks

Every Riemann problem here has an exact solution, so most tests and benchmarks measure the error
itself rather than the distance to a finer grid. Here is the error of $`p`$ in the shock tube of Sod
([example 05](examples/05_choosing_a_scheme.jl)).

<p align="center">
  <img src="examples/figures/05_schemes.png" alt="Error against the number of cells and against wall time" width="100%">
</p>

```sh
julia --project=. -e 'using Pkg; Pkg.test()'      # the test suite, about a minute
julia run_all.jl                                  # tests and the two benchmark batteries
```

[The validation page](docs/validation.md) lists what is checked and the current results.

## Two systems

`SRHD` is special-relativistic hydrodynamics. `W1` is the same system with every Lorentz factor set
to one, which is what the original script of this repository solved. It is not the
non-relativistic limit. Its signals reach $`\sqrt\Gamma`$ times the speed of light, and on the shock
tube above it converges to a star pressure 30 % higher. Use `SRHD` for physics.

## Documentation

| page | content |
|---|---|
| [Method](docs/method.md) | equations, the time step, the Riemann solvers and the safeguard |
| [Validation](docs/validation.md) | tests, benchmarks and timings |
| [Notes](docs/NOTES.md) | known limits |
| [API](docs/API.md) | every exported name, generated from the docstrings |
| [Changelog](CHANGELOG.md) | changes, including those that move results |
| [Audit](docs/AUDIT.md) | the review of the original scripts in September 2026, which are in [`legacy/`](legacy/) |

© 2026 Ruwen Schulz, [Apache License 2.0](LICENSE).
