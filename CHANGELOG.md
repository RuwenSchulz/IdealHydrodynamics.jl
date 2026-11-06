# Changelog

## Unreleased

* **W1's maximum characteristic speed is `√Γ`, at `v = 1/√Γ`, not `2√(Γ-1)/√Γ`** (2026-11-06
  patrol, F3). The old `v = √(Γ-1)/√Γ` solved the wrong stationarity condition; the two agree only
  at `Γ = 2`. W1 is acausal for every `Γ > 1`, 1.1547 c at `Γ = 4/3` and 1.2910 c at `Γ = 5/3`, so
  "causal for `Γ ≤ 4/3`" was false. Corrected in the W1 `show` method, `max_signal_speed_w1`, B8,
  `legacy_defects.jl`, example 03 and the README, with dated corrections in AUDIT.md N-1b and B8.
  B8 did algebra on the same closed form and could not fail; it now scans `v`. The solver's
  `wavespeeds` was always right, so no time step changes.
* **`simulate` no longer stops early in silence** (F12). A snapshot time of 0, a duplicate or a
  near-duplicate made `dt ≤ 0`, and `dt <= 0 && break` returned with `t < t_final`. Now 0 is the
  initial state, duplicates are taken once, a negative or NaN time and `CFL ≤ 0` are an
  `ArgumentError`, a non-positive CFL step is an error, and hitting `maxsteps` warns. Runs with
  positive, distinct snapshot times are bit-identical.

* **The two allocation tests were measuring the compiler, not the code**, and went red on Julia 1.9
  and 1.10 while passing on 1.11+. A bare `@allocated call == 0` cannot separate the call's own
  allocations from the boxing inserted around the measurement: written that way the same source
  reported 0 B on 1.11+ and 32 B (Riemann solver) / 128 B (right-hand side) on 1.9 and 1.10 —
  constant propagation folding the loop variable away on the newer compiler, nothing about this
  package. Both testsets now call the kernel n times and once and difference, which cancels the
  harness's own fixed cost. Measured on 1.9, 1.10 and 1.12: the Riemann solvers allocate **exactly
  zero** bytes per call on every version, and the right-hand side allocates **the same number of
  bytes on a 128-cell grid as on a 4096-cell one** (0 B/call from 1.11 on, 96 B/call on 1.9 and
  1.10 — the keyword tuple at the call boundary, once per call, not once per cell), which is the
  property the workspace actually buys.

## 0.2.1 — 2026-09-03

Closes the three items 0.2.0 left undone, each measured first.

* **Characteristic-variable reconstruction** (`limiter_space = :characteristic`, now the default).
  Measured the oscillation before building the fix: on ultrarelativistic two-shock collisions `mc`
  overshoots by 3.94e-2 of the jump with a 17% total-variation excess. Projecting onto the
  characteristic fields cuts that to 2.59e-4 (**152×**), restores TV/TV_exact to 1.002, and
  improves L1 by 16–23% at the same time. Costs 1.8× in wall time. New `prim_jacobian` and
  `eigenvectors`, verified against a finite-difference Jacobian (2.0e-8) with `L·A·R` diagonal to
  1.3e-15.
* **The a-posteriori safeguard is cell-local**, flagging only the troubled cells and their
  neighbours instead of dropping the whole grid to first order. The v=±0.999 double-rarefaction
  plateau goes from 0.26×p* to 0.62×p*.
* **`lax_margin`** in the W1 exact solver — the Lax entropy condition, which Rankine–Hugoniot does
  not imply. All shocks tested are admissible, smallest margin +0.036 c_s.

## 0.2.0 — 2026-09-02

A debugging, benchmarking and packaging pass. See [`AUDIT.md`](AUDIT.md) for the measurements
behind every line here.

### The repository is now a package

* `Project.toml`, `src/`, `test/` — before this, `Pkg.add(url=…)` as advertised in the README could
  not work: there was no project file, no UUID and no `src/`.
* A regression suite, two benchmark batteries of 10 gates each, six examples, CI.
* The three original scripts moved to `legacy/`, fixed in place, each fix marked at the site.

### Added

* `SRHD` and `W1` as named systems — the second being the `W → 1` truncation the old
  "non-relativistic" script integrates, now called what it is.
* Closed-form primitive recovery: for `p = (Γ-1)e` the inversion is the quadratic
  `x² - ΓT⁰⁰x + (Γ-1)(T⁰ˣ)² = 0`. **396× faster per Riemann solve than the Levenberg–Marquardt
  route it replaces, and allocation-free**; per whole-grid inversion, 4×10⁴–1.8×10⁵×.
* HLLC (Mignone & Bodo 2005) alongside Rusanov and HLL.
* MUSCL reconstruction with `minmod`, `mc` and `vanleer` limiters — measured order **1.97–2.01**,
  and 17× lower L1 on Sod at Nx = 3200.
* SSPRK2 and SSPRK3; CFL-limited stepping clipped to land exactly on `t_final`.
* An a-posteriori admissibility safeguard: a step that would leave the physical cone is redone at
  first order and then at smaller `dt`, every attempt conservative. It reports `nfallback` and
  `nreduce`, and `safeguard = false` exposes the bare scheme.
* `periodic_grid`, whose real cells tile the period exactly — `Grid(Nx)` under a periodic wrap has
  period `L(Nx-2)/Nx`, which depends on `Nx`.
* Two exact Riemann solvers, one per system, each checked against conditions it was not built from.
* `bench/semianalytic.jl`: ten semi-analytic gates — the scheme's own von Neumann factor, Lorentz
  covariance, self-similarity, captured wave speeds, a strong-shock asymptotic, a vacuum law,
  contact-smearing exponents, the method of characteristics, and an independently written solver in
  different variables.

### Fixed

Twenty-odd defects in the original scripts; the ones that changed numbers:

* the CFL was sized from **2 cells out of Nx** (a tuple-returning function broadcast, then
  destructured), so in the Sod setup it stayed pinned at `c_s` for the whole run;
* the reported time ran **1.55% ahead** of the time actually integrated, and every snapshot label
  was one step stale;
* six entries of the in-place ODE right-hand side were **never written**;
* the wave-speed estimate was `√(ΓP/n)` — the compressible-Euler sound speed, not a characteristic
  speed of the system being solved, and a function of a passively advected charge;
* the four result sets were **labelled with each other's integrator**, so every published
  Tsit5-vs-Euler comparison from that script was mirrored;
* `1p1DIdealHydro_non_relativistic.jl` referenced names defined only in its sibling and **could not
  run standalone**;
* the adaptive branch had **no positivity control** and drove `e < 0`; a silent floor in the
  inversion concealed it.

`1DIdealHydro_non_relativistic.jl` is marked SUPERSEDED: it has no spatial derivative and is not a
hydrodynamics solver.

### Documentation

* A README that shows the runs: real captured output from the examples, the gallery figure, the
  verification tables, and badges.
* [`docs/API.md`](docs/API.md) — every exported name, **generated** from the docstrings by
  `docs/make_api.jl`, with Documenter `@ref` cross-references rewritten as GitHub anchors. CI
  regenerates it and fails on any diff, so it cannot drift from the code.
* [`examples/README.md`](examples/README.md), [`legacy/README.md`](legacy/README.md) and this file.
* All 30 exported names carry docstrings (seven did not); `Base.show` for the systems and grids.

### Compatibility

The first-order path reproduces the patched legacy solver **digit-for-digit** — same configuration,
same 56 steps, same L1 errors to five significant figures. `limiter = :none, integrator = :euler`
is that scheme.

## 0.1.0

Initial scripts: `1DIdealHydro_non_relativistic.jl`, `1p1DIdealHydro_non_relativistic.jl`,
`1p1DIdealHydro_relativistic.jl`, `plotting.jl`.
