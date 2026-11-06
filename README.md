<div align="center">

# IdealHydrodynamics.jl

**1-D finite-volume relativistic hydrodynamics — with an exact Riemann solver for every
problem it claims to solve.**

[![CI](https://github.com/RuwenSchulz/IdealHydrodynamics.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/RuwenSchulz/IdealHydrodynamics.jl/actions/workflows/CI.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Julia](https://img.shields.io/badge/julia-1.9%2B-9558B2.svg)
![exact + semi-analytic benchmarks](https://img.shields.io/badge/benchmarks-exact%20%2B%20semi--analytic-success.svg)

</div>

![the five canonical relativistic Riemann problems](examples/figures/gallery.png)

<div align="center">
<sub>Five canonical 1-D relativistic Riemann problems at Nx = 800 — Sod, a 10³ blast, a two-shock
collision, a double rarefaction, and an ultrarelativistic collision at W = 22 — each on top of its
<b>exact</b> solution. Produced by
<a href="examples/02_shock_tube_gallery.jl"><code>examples/02_shock_tube_gallery.jl</code></a>.</sub>
</div>

---

A perfect fluid with the equation of state `p = (Γ-1) e`, where `e` is the **total** energy density
and the charge `n` is advected by `∂_μ(n u^μ) = 0` without entering `T^{μν}`. Because that equation
of state is complete in one variable, the sound speed `c_s = √(Γ-1)` is a constant — which makes
both the primitive inversion and the whole Riemann fan closed-form, and is what lets every number
below be checked against an analytic answer rather than against a finer grid.

## Two systems

| | conserved variables | characteristic speeds |
|---|---|---|
| **`SRHD`** | `(T⁰⁰, T⁰ˣ, J⁰) = ((e+p)W² - p, (e+p)W²v, nW)` | `λ_± = (v ± c_s)/(1 ± v c_s)` |
| **`W1`** | `(e, (e+p)v, n)` — the `W → 1` truncation | `λ_± = v ± c_s√(1-v²)` |

> [!WARNING]
> **`W1` is not the non-relativistic limit, and it is not causal.** It is the relativistic system
> with the Lorentz factors dropped. The truncation is **O(v²)**, its maximum characteristic speed is
> `√Γ`, at `v = 1/√Γ` — above `1` for every `Γ > 1`, **1.1547 at `Γ = 4/3`** and **1.2910 at
> `Γ = 5/3`** (corrected 2026-11-06, see AUDIT.md N-1b) — and on the Sod problem it
> converges cleanly to its own exact star pressure of **0.41185** against the relativistic
> **0.31587**, with its shock travelling at **1.105 c**. It is kept because it is what
> [`legacy/1p1DIdealHydro_non_relativistic.jl`](legacy/) integrates. **Use `SRHD` for physics.**

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/RuwenSchulz/IdealHydrodynamics.jl")
```

## Quick start

```julia
using IdealHydrodynamics

sys  = SRHD(5/3)
grid = Grid(400)                                     # 400 cells on x ∈ [0,1]
U0   = riemann_ic(sys, grid, (1.0, 1.0, 0.0),        # (n, p, v) on the left
                             (0.125, 0.1, 0.0))      # (n, p, v) on the right

r = simulate(sys, grid, U0;
             solver     = hllc_flux,   # rusanov_flux | hll_flux | hllc_flux
             integrator = :ssprk2,     # :euler | :ssprk2 | :ssprk3
             limiter    = :mc,         # :none (1st order) | :minmod | :mc | :vanleer
             limiter_space = :characteristic,   # or :primitive — 1.8× faster, but oscillates
                                                # at ultrarelativistic strong shocks
             CFL        = 0.4,
             t_final    = 0.35)

n, p, v = primitives(sys, r.U)
```

That is [`examples/01_quickstart.jl`](examples/01_quickstart.jl), and this is what it prints:

```
SRHD(Γ = 1.66667) on Grid(400 cells, 398 real, dx = 0.0025, x ∈ [0.00125, 0.99875])
  reached t = 0.350000 in 328 steps (656 right-hand-side evaluations)
  the safeguard intervened 0 times and cut dt 0 times
  star region: p = 0.315865, v = 0.511368     (exact: 0.315872, 0.511358)
  positivity: min p = 1.0000e-01, min n = 1.2500e-01, max|v| = 0.511766
  ∫J⁰dx drift: 0.00e+00 (relative)
```

## Features

- **Rusanov, HLL and HLLC** (Mignone & Bodo 2005) Riemann solvers — allocation-free, ~205 ns/solve
- **MUSCL reconstruction** (`minmod`, `mc`, `vanleer`) — measured order **2.0** on smooth data,
  limited in **characteristic variables** by default, which cuts the strong-shock overshoot by 152×
- **Forward Euler, SSPRK2, SSPRK3**; CFL-limited stepping clipped to land exactly on `t_final`
- **Closed-form primitive recovery** — the inversion is the quadratic
  `x² - ΓT⁰⁰x + (Γ-1)(T⁰ˣ)² = 0`, and states outside the physical cone are *reported*, not smoothed
- **An a-posteriori safeguard** — a step whose update would leave the physical cone is redone with
  first-order slopes **in the troubled cells only**, then at smaller `dt`; every attempt
  conservative, and it tells you how often it fired
- **Outflow / periodic / fixed boundaries**, and a right-hand side that writes every entry of `dU`
- **An exact Riemann solver for each system**, each checked against conditions it was not built from

## Examples

Six short programs in [`examples/`](examples/README.md), in the order they are worth reading.
Each prints its own numbers.

| | shows | writes |
|---|---|---|
| [`01_quickstart.jl`](examples/01_quickstart.jl) | the whole API in 20 lines | — |
| [`02_shock_tube_gallery.jl`](examples/02_shock_tube_gallery.jl) | five canonical Riemann problems vs their exact solutions | `gallery.png` |
| [`03_srhd_vs_w1.jl`](examples/03_srhd_vs_w1.jl) | the two systems, and why the distinction is not cosmetic | `srhd_vs_w1_detail.png` |
| [`04_custom_initial_data.jl`](examples/04_custom_initial_data.jl) | your own data, snapshots, and the low-level right-hand side | `pulse_evolution.png` |
| [`05_choosing_a_scheme.jl`](examples/05_choosing_a_scheme.jl) | accuracy against cost, measured | `scheme_tradeoff.png` |
| [`06_safeguard_in_action.jl`](examples/06_safeguard_in_action.jl) | the edge of the physical cone | — |

<details>
<summary><b>02 — the gallery, and what it measures</b></summary>

```
$ julia --project=examples examples/02_shock_tube_gallery.jl

problem                                       exact p*    exact v*       L1(p)    waves f.back
------------------------------------------------------------------------------------------------
Sod  —  rarefaction | contact | shock          0.31587   +0.511358   1.997e-03    R|C|S      0
blast  —  pressure ratio 10³                    31.123   +0.935391   1.692e-03    R|C|S      0
collision  —  v = ±0.9, two shocks              19.712   +0.000000   6.442e-03    S|C|S      0
double rarefaction  —  v = ∓0.9               0.049531   +0.000000   2.718e-03    R|C|R      0
ultrarelativistic  —  v = ±0.999, W=22          2082.2   +0.000000   1.046e-02    S|C|S      0

wrote examples/figures/gallery.png
```
</details>

<details>
<summary><b>03 — SRHD against the W→1 truncation</b></summary>

```
$ julia --project=examples examples/03_srhd_vs_w1.jl

Characteristic speeds
  SRHD : λ_± = (v ± c_s)/(1 ± v c_s)      max|λ| = 1 by construction
  W1   : λ_± = v ± c_s√(1-v²)            max|λ| = √Γ = 1.290994  (at v = 1/√Γ)

  Γ        W1 max|λ|     causal?
  1.3333    1.154701     NO
  1.4000    1.183216     NO
  1.5000    1.224745     NO
  1.6667    1.290994     NO
  2.0000    1.414214     NO
  ⇒ the truncation is acausal for every Γ > 1, Γ = 4/3 included.

Sod-type problem (1,1,0) | (1,0.1,0) at Γ = 1.6667
  SRHD exact : p* = 0.31587200   v* = 0.51135833   shock at ξ = +0.906159
  W1   exact : p* = 0.41184586   v* = 0.50215717   shock at ξ = +1.105308   ← faster than light
  ⇒ star pressure differs by 30.4%

Each system's numerics against its OWN exact solution (HLLC + mc, SSPRK2, CFL 0.3):
  system   Nx     L1(p) vs own exact     L1(p) vs the OTHER system's exact
  SRHD      400           3.9953e-03                   1.8654e-01
  SRHD     1600           1.0701e-03                   1.8694e-01
  W1        400           2.1358e-03                   2.3023e-01
  W1       1600           5.2862e-04                   2.3043e-01

  Both converge — each to its own system.  Neither converges to the other.
```

![SRHD against the W1 truncation](examples/figures/srhd_vs_w1_detail.png)
</details>

<details>
<summary><b>06 — the edge of the physical cone</b></summary>

For two streams receding at ∓v, symmetry forces `v* = 0` and the left rarefaction invariant closes
in one line: `p* = p₀ exp[-(Γ/√(Γ-1))·atanh v]`, positive for every `v < 1`. This equation of state
never produces vacuum — but the *scheme* can be driven out of the cone long before the physics is.

```
$ julia --project=examples examples/06_safeguard_in_action.jl

exact:  p* = p₀ exp[-(Γ/√(Γ-1)) atanh v],  Γ/√(Γ-1) = 2.041241

       v   closed form  exact solver | numerics, HLLC + mc, Nx=800
                                     |      min p   min p/p*   fallbk  dt cuts
  --------------------------------------------------------------------------------------
   0.900  4.953105e-02  4.953105e-02 |  5.003e-02     1.0100        0        0
   0.950  2.377533e-02  2.377533e-02 |  1.954e-02     0.8217       11        0
   0.990  4.505499e-03  4.505499e-03 |  3.190e-03     0.7081       91        0
   0.999  4.276831e-04  4.276831e-04 |  1.103e-04     0.2578      169        0

With the safeguard switched off (`safeguard = false`), the bare scheme is exposed:
  v = ±0.900, limiter = :mc  →  survives, min p = 5.003e-02
  v = ±0.950, limiter = :mc  →  leaves the physical cone (ConsToPrimError: …)
```
</details>

### One result worth knowing before you start

From [`05_choosing_a_scheme.jl`](examples/05_choosing_a_scheme.jl) — refining the first-order scheme
does not buy back what a limiter gives you:

```
    :none  Nx=800   L1 = 2.2102e-02  (0.065 s)
    :none  Nx=1600  L1 = 1.3969e-02  (0.243 s)
    :none  Nx=3200  L1 = 8.4997e-03  (0.994 s)
    :none  Nx=6400  L1 = 5.0446e-03  (3.922 s)
    :mc    Nx=800   L1 = 2.0245e-03  (0.077 s)
    ⇒ 2.5× more accurate than :none at Nx=6400, and 46× faster.
```

The errors are deterministic; the wall times are one machine under whatever load it had, and the
speed-up lands somewhere around 50× run to run. The point survives either way.

![accuracy against cost](examples/figures/scheme_tradeoff.png)

## Verification

The full test suite and two benchmark batteries of ten gates each, all run in CI. Every `[PASS]` is a
measurement against a threshold stated on the line that prints it — see [`AUDIT.md`](AUDIT.md) for
all of them. The counts here are what CI runs; the badge above is the live status.

**Against the exact Riemann solutions** (`bench/run_benchmarks.jl`):

| | |
|---|---|
| Sod vs exact, Nx = 3200 | L1(p) **8.50e-3** first order → **5.00e-4** with MUSCL |
| convergence order, smooth data | **0.99** first order, **1.97–2.01** with any limiter |
| robustness, 96 runs | all positive, subluminal and finite through p-ratios to **1e6**, near-vacuum `p = 1e-10`, collisions at **v = ±0.999** |
| conservation of `∫U dx` | **2.98e-14** |
| CFL boundary, bare scheme | Euler + Rusanov fails at exactly **1.00 / 1.05** — the theoretical value |
| cost | **205 ns** and **0 bytes** per Riemann solve; **24–34 ns** per cell-update in situ (one machine) |

**Against semi-analytic references** (`bench/semianalytic.jl`) — the scheme's own von Neumann
factor, symmetry identities, closed-form asymptotics, the method of characteristics, and an
independently written solver in different variables:

| | |
|---|---|
| acoustic damping vs `\|g\|^N` | matches to **≤1.35%** over 16 cases |
| **Lorentz covariance** | exact solver covariant to **1.5e-12**; W1 fails the same identity by **5% at β = 0.05** |
| captured shock speed | **0.906412** against the exact **0.906159** |
| strong-shock limit | `p*/(p₀W²) → Γ²/(Γ-1) = 4.1666667` |
| contact smearing exponents | **0.499** and **0.700** against the classical 1/2 and 2/3 |
| **method of characteristics** | order **0.986 / 2.002** — against the PDE, not a finer grid |
| strong-shock overshoot (v=±0.99) | **3.94e-2 → 2.59e-4** with characteristic limiting, TV excess 17% → 0.2% |
| Lax entropy margin, W1 shocks | **+0.036** at worst — admissible, and independent of Rankine–Hugoniot |
| independent `(D, m, E)` solver | gap closes **linearly in ρ/p**: 1.941, 1.970, 1.985 |

<div align="center">
<img src="bench/figures/sa_overview.png" width="88%">
<img src="bench/figures/sa_simplewave.png" width="88%">
</div>

## Running everything

```sh
julia run_all.jl               # tests + both batteries + the defect reproductions
julia run_all.jl --figures     # ...and all six examples, and every figure
```

```
IdealHydrodynamics.jl — running 10 stage(s) with figures

[1/10] package tests                            ok      42.8 s
[2/10] exact-Riemann battery (10 gates)         ok      82.0 s
[3/10] semi-analytic battery (10 gates)         ok     143.3 s
[4/10] legacy defect reproductions              ok       3.9 s
[5/10] example 01_quickstart.jl                 ok       4.7 s
...
all 10 stages passed
```

`run_all.jl` instantiates `bench/` and `examples/` itself, so a fresh clone needs no setup step.

## API

Full reference in [`docs/API.md`](docs/API.md) — generated from the docstrings, so it cannot drift.
`?name` in the REPL gives the same text. At a glance:

| | |
|---|---|
| **systems** | `SRHD`, `W1`, `sound_speed` |
| **state** | `cons2prim`, `prim2cons`, `primitives`, `flux`, `wavespeeds`, `max_signal_speed` |
| **Riemann solvers** | `rusanov_flux`, `hll_flux`, `hllc_flux` |
| **reconstruction** | `LIMITERS`, `limiter_function`, `minmod`, `mc`, `vanleer` |
| **grids and data** | `Grid`, `periodic_grid`, `riemann_ic`, `apply_bc!` |
| **running** | `simulate`, `hydro_rhs!`, `Workspace`, `cfl_dt`, `INTEGRATORS` |
| **admissibility** | `ConsToPrimError`, `is_admissible`, `cell_admissible` |

## Repository layout

```
src/IdealHydrodynamics.jl        the solver
test/runtests.jl                 the regression suite
run_all.jl                       every check in one command  (--figures to also draw)

examples/                        six readable programs — start here
bench/                           20 pass/fail gates, run by CI
  exact_riemann_ur.jl              exact Riemann solution for SRHD
  exact_riemann_w1.jl              exact Riemann solution for the W→1 truncation
  run_benchmarks.jl                gates against those exact solutions
  semianalytic.jl                  gates against semi-analytic references
  legacy_defects.jl                runnable record of the defects fixed in 0.2

legacy/                          the original scripts, fixed in place and still runnable
docs/API.md                      generated API reference   (docs/make_api.jl regenerates it)
AUDIT.md                         the 2026-09-02 debugging and benchmarking pass
CHANGELOG.md                     what changed in 0.2, and what it measured
```

## Further reading

- [`docs/API.md`](docs/API.md) — every exported name, generated from the docstrings
- [`examples/README.md`](examples/README.md) — the six programs, in detail
- [`AUDIT.md`](AUDIT.md) — what was wrong with the original scripts, what was checked, what the
  benchmarks measure, and what is still undone
- [`CHANGELOG.md`](CHANGELOG.md) — the short version
- [`legacy/README.md`](legacy/README.md) — the pre-0.2 scripts and how to run them

## License

[Apache 2.0](LICENSE).
