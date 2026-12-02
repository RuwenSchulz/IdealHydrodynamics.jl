# IdealHydrodynamics.jl — debugging and benchmarking pass, 2026-09-02

Audit of the three solver scripts and `plotting.jl` as they stood at commit `88eb473`, the fixes,
the second-order rewrite, and the exact-solution benchmark battery that came out of it.

Everything below is a **measurement**. `bench/legacy_defects.jl` re-runs the defect reproductions;
`bench/run_benchmarks.jl` re-runs the battery; `test/runtests.jl` is the regression gate.

```sh
julia run_all.jl                                       # all of the below, one command
julia --project=.      -e 'using Pkg; Pkg.test()'      # the regression suite
julia --project=bench  bench/run_benchmarks.jl         # 10 gates, exact Riemann references
julia --project=bench  bench/semianalytic.jl           # 10 gates, semi-analytic + cross-checks
julia --project=bench  bench/legacy_defects.jl         # the defect reproductions
julia run_all.jl --figures                             # ...and the six examples, and the figures
```

The three original scripts now live in [`legacy/`](../legacy/), fixed in place; the file paths cited
below are as they were at commit `88eb473`.

---

## The one-paragraph version

The **relativistic** solver was doing correct physics: at Nx=60 it lands on the exact star state to
`max|v| = 0.511508` against `0.511358`. What was wrong with it was everything around that — the CFL
was sized from two cells out of sixty, the reported time ran 1.55% ahead of the time actually
integrated, six entries of the ODE right-hand side were never written, and the primitive inversion —
which is a **quadratic** for this equation of state — was posed as a Levenberg–Marquardt problem
costing **107–356 ms per 60-cell state** against ~2 µs, erratically, because its initial guess is
fixed while the state drifts away from it.

The **non-relativistic** solver has a deeper problem, and it is not the name. It integrates the
relativistic system with the Lorentz factors set to one; its characteristic speeds are
`λ_± = v ± √(Γ-1)√(1-v²)`, and the code used `√(ΓP/n)` — the compressible-Euler sound speed, not a
characteristic speed of anything it solves, and a function of `n`, a charge that is *passively
advected* and does not enter the flux Jacobian at all. Two things then came out of solving that
model **correctly**, both new here: its exact Sod star pressure is **0.41184586 against the
relativistic 0.31587200 — 30.4% high**, and its maximum characteristic speed is `2√(Γ-1)/√Γ`, which
is **1.2649 c at Γ = 5/3**. The truncation is not an approximation that degrades gracefully; it
breaks causality, and the exact W1 Sod **shock travels at 1.105 c**.

> **Correction, 2026-11-06.** The maximum characteristic speed above is wrong. The maximum of
> `v + √(Γ-1)√(1-v²)` is `√Γ`, attained at `v = 1/√Γ`; `v = √(Γ-1)/√Γ` solves the wrong
> stationarity condition, and the two formulas agree only at `Γ = 2`. W1 is therefore acausal for
> **every** `Γ > 1`, `Γ = 4/3` included (1.1547 c), and the value at `Γ = 5/3` is **1.2910 c**, not
> 1.2649. The Sod star pressure and the 1.105 c shock are unaffected. Found by the 2026-11-06 patrol
> (F3); B8 did algebra on the same closed form and could not catch it, and now scans `v` instead.

The **1-D** script contains no spatial derivative and is not a hydrodynamics solver at all.

---

## Verified defects

Severity: **H** = produces wrong numbers or cannot run · **M** = correct but wasteful or misleading
· **L** = hygiene. Every one is now fixed; each fix is marked `FIX 2026-09-02` at the site.

### `1p1DIdealHydro_relativistic.jl`

| id | sev | defect | measurement |
|---|---|---|---|
| **R-2** | H | `compute_dt` sizes the step from **2 cells out of Nx**. `relativistic_wave_speeds` returns a tuple, so `λ_plus, λ_minus = relativistic_wave_speeds.(v, cs)` destructures the *vector of tuples* — binding `λ_plus` to cell 1's tuple and `λ_minus` to cell 2's. | on the shipped Nx=60 run the true `Smax` exceeds the one used by up to **1.147×**, so the nominal CFL 0.2 was really 0.23. In the Sod setup cells 1–2 are the quiescent left state, so the estimate is **pinned at c_s for the whole run** |
| **R-3** | H | `hydro_rhs!` writes `du` only for `i in 2:Nx-1` — `du[1], du[Nx], du[Nx+1], du[2Nx], du[2Nx+1], du[3Nx]` are **never assigned**. An in-place ODE right-hand side must write every entry; OrdinaryDiffEq passes `similar(u)`. | 6 of 3Nx slots unwritten. `similar` returned zeroed pages on this machine, so the observable effect was a **frozen (reflecting) edge cell** rather than garbage — luck, not contract |
| **R-4** | H | The primitive inversion posed a 3N-dimensional least-squares problem with a fixed initial guess (`n=1, P=1, v=0.001`) and called `LevenbergMarquardt`, **twice per interface per stage** — a local minimiser of ‖residual‖² with no positivity or `\|v\|<1` constraint. For `p=(Γ-1)e` it is closed form: `x² - ΓT⁰⁰x + (Γ-1)(T⁰ˣ)² = 0`. | per scalar Riemann solve **81 300 ns / 430 752 bytes** against **205 ns / 0 bytes (396×)**. Per whole-grid (60-cell) inversion **107–356 ms against ~2 µs**, i.e. 4×10⁴–1.8×10⁵×, and **swinging 3.3× step to step** as the state drifts from the fixed guess. A 0.2-time-unit run: **79 s against 1 ms**. Accuracy was never the problem — the two routes agree to **5e-14** |
| **R-5** | M | The step loop records `t` *before* its own step, then advances the clock by the dt computed for the *next* step. No `min(dt, t_final-t)` clip. | reported final time **0.200042**, time actually integrated **0.196959** (**1.55%**); every snapshot label one step stale, which is what `match_time_series` then aligns on |
| **R-6** | M | Three separate inversion calls per snapshot to get its three outputs. | 3× the dominant cost |
| **R-9** | L | `sound_speed_squared` finite-differences an **analytic linear** EoS (`δe = 1e-6·e`), dividing by zero wherever `e = 0`. | `c_s² = Γ-1` exactly, for free |
| **R-10** | M | `reltol=abstol=1e-12` on a scheme whose **spatial** error is ~1e-2 at these resolutions. | B2 measures forward Euler and SSPRK3 agreeing to <1% — the time integrator was never the limiting term |
| **R-12** | M | `P`, `e` and `γ` were global **function** names and also the natural variable names for pressure, energy density and the Lorentz factor. | on Julia 1.12 these are `const` bindings: after `include`ing the file, `e = 1.0` or `n, P, v = primitive_from_conserved(...)` at top level was a **hard error** (`invalid assignment to constant Main.e`). Renamed `p_of_e` / `e_of_p` / `lorentz` — `γ` was also one keystroke from `gamma` |
| **R-7** | L | `first_order_euler_time_step` silently overwrote its caller's arrays. | renamed with a `!` |
| **R-11** | L | `ConservedVars`, `FluxVars`, `T10_fun!`, `T11_fun!`, `J1_fun!` were dead. | removed |
| **R-13** | L | `u1,u2,u3 = [],[],[]` gave `Vector{Any}`; `Q1 = u[1:Nx]` **copied** on every right-hand-side evaluation. | typed containers; `@view` |
| **R-14** | M | `gamma` was a non-`const` global read inside every flux evaluation. | `const GAMMA` |
| ~~R-1~~ | — | *Checked and cleared*: `using Optim` and `using LeastSquaresOptim` both export `optimize`, and the latter also `LevenbergMarquardt`. This resolves and dispatches to LeastSquaresOptim's method — **not** a defect, though the double `using` is fragile. | no action |

### `1p1DIdealHydro_non_relativistic.jl`

| id | sev | defect | measurement |
|---|---|---|---|
| **N-1** | H | The wave-speed estimate `√(ΓP/n)` is the **compressible-Euler** sound speed. The system integrated is `U = (e, (e+p)v, n)` with `p = (Γ-1)e`, whose flux Jacobian has eigenvalues `λ_± = v ± √(Γ-1)√(1-v²)` — and `n` does not enter them at all. | ratio `λ_true/c_legacy` runs **0.40 to 20** over ordinary states. The shipped IC has `n = P`, where it over-estimates by 1.58× (over-diffusive but stable). Rusanov's dissipation must satisfy `a ≥ λ²Δt/Δx`; with the legacy `a` and its fixed `dt=1e-3`, a 1e-8 broadband seed at Nx=200, n/P=1000 is **amplified 6.6×** instead of decaying, and **2.0e3×** at `dt=2e-3`. The predicted threshold `dt* = a·Δx/λ²` reproduces where the transition happens |
| **N-1b** | H | **New.** The W→1 truncation is **acausal**. Its maximum characteristic speed is `max_v [v + √(Γ-1)√(1-v²)] = 2√(Γ-1)/√Γ`, attained at `v = √(Γ-1)/√Γ`. | **exactly 1 at Γ = 4/3**, and above 1 for every larger Γ: 1.0690 (1.4), 1.1547 (1.5), **1.2649 (5/3)**, 1.4142 (2). Not a corner case — the exact W1 solution of the **shipped Sod problem** has its shock at **1.105308 c** against the relativistic 0.906159. **Corrected 2026-11-06:** the maximum is `√Γ` at `v = 1/√Γ`, so W1 is acausal for every Γ > 1: **1.1547 (4/3)**, 1.1832 (1.4), 1.2247 (1.5), **1.2910 (5/3)**, 1.4142 (2). "Exactly 1 at Γ = 4/3" is false; the shock speed stands |
| **N-4** | H | The four result sets were **labelled with each other's integrator**: `result_tsit5_*` was built with `time_updater = first_order_euler!`, `result_1Euler_*` took the `:tsit5` default. Those names are the animation legend. | every Tsit5-vs-Euler comparison this script produced was mirrored |
| **N-5** | H | Lines 273–274 referenced `result_tsit5_rusanov_relativistic`, defined only in the sibling script. | the file **could not run standalone** — it errored unless the relativistic script had already been run into the same session |
| **N-2** | H | Same unwritten-`du` defect as R-3. | 6 of 3Nx slots |
| **N-7** | H | `v = Q / max(gamma*e, 1e-12)` returned a finite, plausible velocity for `e ≤ 0` instead of failing. | this is what concealed N-11 — see below |
| **N-11** | H | **New, found by fixing N-7.** The `:tsit5` branch had **no positivity control**. Tsit5's controller bounds the local *truncation* error, which says nothing about staying in the physical cone, and this initial data is a pressure ratio of 1000 into a near-vacuum. | it leaves the cone: **min(e) = −0.0322**, measured. Fixed with `isoutofdomain`, the mechanism the integrator offers — it *rejects* such a step and retries smaller. Throwing from the right-hand side would abort the solve instead of letting the controller adapt, so the strict/non-strict split matters |
| **N-3** | M | `@show t` inside the ODE right-hand side. | prints once per function evaluation |
| **N-6** | M | `dt = 0.001` hard-wired with no reference to `dx`. | safe at the shipped Nx=50; margin gone by Nx≈1200 even with correct wave speeds |
| **N-10** | M | `reltol=abstol=1e-12`, as R-10. | |
| **N-16** | L | `match_time_series` and `plot_results` existed in both this file and `plotting.jl`, and had already diverged. | now `include("plotting.jl")` |

**And the model itself.** `bench/exact_riemann_w1.jl` now solves the W1 Riemann problem exactly, so
this is no longer an inference from a fine grid:

| | |
|---|---|
| W1 numerics vs **W1-exact**, Nx 400→3200 | 1.88e-2 → 3.53e-3 (1st order), 2.09e-3 → **2.58e-4** (MUSCL) — **it converges to its own answer** |
| W1 numerics vs **SRHD-exact** | 2.39e-1 → **2.30e-1**, at every resolution and every limiter — it does not |
| W1 exact star state | `p* = 0.41184586`, `v* = 0.50215717` vs SRHD `0.31587200`, `0.51135833` — **30.4% high** |
| W1 exact shock speed | **1.105308 c** |
| truncation scaling (B8) | error ratio → **4.10** as v halves ⇒ **O(v²)**, a leading-order change |

It is a *correct solver of a different, acausal system* — the more dangerous failure mode, because
it converges cleanly to the wrong answer.

### `1DIdealHydro_non_relativistic.jl`, `plotting.jl`, packaging

| id | sev | defect |
|---|---|---|
| **D-1** | H | Not a hydrodynamics solver. `hydro_system!` sets `du = -F(u)`: the `∂_x` of `∂_t U = -∂_x F(U)` is missing, and there is no grid anywhere in the file. The state is **primitive** `(ε, v, n)` while the fluxes are those of the **conserved** variables. `γ = 4/3` here against `5/3` in both 1+1D scripts. Marked SUPERSEDED. |
| D-2 | L | `plot!(…, vars=(0,1))` — replaced by `idxs` in the SciML recipes. |
| **P-1** | H | The README told users to `Pkg.add(url="…")`, but the repository had **no `Project.toml`, no UUID and no `src/`**. Pkg refuses: *"could not find project file … in package at …"*. Verified. |
| **P-2** | H | No tests, no CI. Now a full regression suite plus two benchmark batteries. |
| **P-3** | M | `Int(floor(length(res_i)/frames))` is **0** when a run yields fewer snapshots than `frames`, and `a[1:0:end]` throws *"step cannot be zero"*. Reachable. |
| **P-4** | M | The animation hard-clipped every axis to `ylims=(0,1)` and plotted against the **cell index**. A star pressure of 0.41, any compressed density, any negative velocity was cropped out of frame. |

---

## The implementation

`src/IdealHydrodynamics.jl` — one module, two systems, no dependency beyond `StaticArrays`.

* **`SRHD`** — `U = (T⁰⁰, T⁰ˣ, J⁰)` — and **`W1`**, its `W→1` truncation, so the model the
  "non-relativistic" script integrates stays available and is now *named* for what it is.
* **Closed-form primitive recovery.** With `x ≡ T⁰⁰ + p` the inversion is `x² - ΓT⁰⁰x + (Γ-1)(T⁰ˣ)² = 0`.
  No iteration, no guess, no tolerance. A negative discriminant means the conserved state is outside
  the physical cone and is **reported** (`ConsToPrimError`), not smoothed over.
* **Rusanov, HLL, HLLC** (Mignone & Bodo 2005) — consistent, allocation-free.
* **MUSCL reconstruction** with `minmod`, `mc` and `vanleer` limiters on the primitive variables,
  and a guard that drops a cell's slope to zero rather than let reconstruction manufacture an
  unphysical edge state. The flux stays single-valued at every face, so it is conservative either way.
* **An a-posteriori safeguard**: a step whose update leaves the physical cone is redone at
  first order, then with progressively smaller `dt`, so every attempt stays conservative. It
  reports how often it fired (`nfallback`, `nreduce`) and can be switched off (`safeguard=false`)
  to expose the bare scheme.
* **Forward Euler / SSPRK2 / SSPRK3**, CFL-limited and clipped to land on `t_final`; outflow,
  periodic and fixed boundaries; a `Workspace` so the right-hand side allocates **0 bytes**; and an
  `hydro_rhs!` that writes **every** entry of `dU`.

**The first-order path reproduces the patched legacy solver digit-for-digit.** Same configuration
(Nx=60, Rusanov, forward Euler, CFL 0.2, `limiter=:none`, t=0.2), same 56 steps:

```
legacy (patched)  L1(n)=5.8931e-02  L1(p)=6.9763e-02  L1(v)=4.4157e-02  max|v|=0.511508
v0.2 src/         L1(n)=5.8931e-02  L1(p)=6.9763e-02  L1(v)=4.4157e-02  max|v|=0.511508
```

### Three defects in the rewrite, found by the benchmarks and worth recording

**I-1 — MUSCL measured order 1.05, not 2.** The two edge cells are ghosts and their slopes were left
at zero, making the two outermost faces first-order — and a single first-order face between
second-order ones does **not** cancel in the flux difference. It injects an O(1) error into `dU`
there, capping the global L1 rate at 1 however good the limiter is. Under a periodic wrap the ghosts
must carry their partners' slopes. Fixed: the rate is 1.97–2.01.

**I-2 — `is_admissible` was laxer than `cons2prim`, so the safeguard never fired.** The
semi-analytic vacuum benchmark (SA8) ran a symmetric double rarefaction at v = ±0.95, where the
exact star pressure is a perfectly ordinary 2.4e-2 — and the solver diverged to `T⁰⁰ ≈ −1e22`. Two
things were wrong. The right-hand side raised `ConsToPrimError` on trial stage states, aborting the
solve instead of letting the step be rejected; and the admissibility predicate omitted the `x > 0`
test that `cons2prim` performs, so `simulate` accepted states that `cons2prim` would refuse and the
a-posteriori retry never engaged. Fixed by making the predicate mirror the strict branch **exactly**
(`cell_admissible`) and letting the right-hand side tolerate trial states. Before: `:mc` failed from
v = ±0.92 upward, identically for all three fluxes — so it was the reconstruction, not the flux.
After: **9/9 scheme combinations survive to v = ±0.999**, at the cost of 11 first-order fallbacks in
531 steps at v=0.95. `test/runtests.jl` now checks the two predicates agree on 20 000 random states
deliberately sampled outside the physical cone.

**I-3 — `Grid(Nx)` with periodic boundaries solved a different problem at every resolution.** Cells
1 and Nx are the wrap ghosts, so the physical period is `(Nx-2)Δx = L(Nx-2)/Nx` — 0.98 L at Nx=100,
0.9975 L at Nx=800. An O(1/Nx) inconsistency sitting underneath a measurement of an O(1/Nx) error.
Added `periodic_grid(Nreal; L)`, whose real cells tile the period exactly.

A fourth was in a benchmark rather than the solver: B4 normalised the conservation drift by `|ΣU|`,
and once the grid tiled the period exactly `∫T⁰ˣdx` became zero by symmetry, turning a 1e-14 drift
into a reported 13.3. Normalised by `Σ|U|` instead.

---

## The analytic references

Two exact Riemann solvers, one per system. A benchmark is only as good as its reference, so both are
checked against conditions they were **not** built from.

**`bench/exact_riemann_ur.jl`** — SRHD, `p=(Γ-1)e` with no rest-mass term in `T^{μν}`. That EoS is
complete in one variable, so `c_s² = Γ-1` is constant and the fan closes in elementary functions.

1. the **second** Rankine–Hugoniot condition, `V_s[T^{x0}] = [T^{xx}]`, unused in the construction,
   vanishes to **≤ 3.8e-14** across Sod, mirrored Sod, a 1e4 blast, and colliding and receding flows
   at v=±0.9, for Γ = 5/3 and 4/3;
2. it agrees with the repository's **independent** rest-mass exact solver
   (`Julia/Projects/FiVoBenchmark/exact_riemann.jl`) in the ultrarelativistic limit `p/ρ = 1e8` to
   **1e-7 — the size of the ρ/p correction itself**;
3. the sampled profile is continuous except at the shock and the contact.

**`bench/exact_riemann_w1.jl`** — the W→1 system. New. The rarefaction curves integrate in closed
form: with `θ = asin v`, `φ = atan(1/k)`, `φ' = atan(k)`, `k = √(Γ-1)`,

```
λ_- field:  e = e_a · [sin(θ_a+φ)/sin(θ+φ)] · exp(−(θ−θ_a)/k)
λ_+ field:  e = e_a · [cos(θ_a+φ')/cos(θ+φ')] · exp(+(θ−θ_a)/k)
```

and the two Rankine–Hugoniot conditions close on a quadratic in the shock speed,
`S²[(Γ-1)e_b + e_a] − 2Γe_a v_a S + [Γ²e_a v_a² − Γ(Γ-1)e_b] = 0`. Inside a fan the wave speed
depends on `v` alone, so it inverts without a root-find: `v = [ξ ± √((Γ-1)(Γ−ξ²))]/Γ`.

1. the closed forms match **RK4 integration of the rarefaction ODE** to **3.0e-13**;
2. **both** Rankine–Hugoniot residuals for the shock quadratic vanish to **5.3e-16** (only one
   combination was used to derive it);
3. the star pressure it predicts, `0.41184586`, matches what the numerics converge to at Nx=6400
   (`0.411787`) to **1.4e-4 relative** — the discretisation error.

Sod at Γ=5/3, SRHD: `p* = 0.31587200`, `v* = 0.51135833`, waves R|C|S, speeds
`ξ = (−0.816497, −0.523863, 0.511358, 0.906159)`.

---

## Benchmark battery — 10/10

| id | what | result |
|---|---|---|
| **B0** | both references vs checks they were not built from | 3.8e-14, 3.0e-13, 5.3e-16 |
| **B1** | Sod vs each system's own exact solution, 2 limiters × 3 solvers × 3 grids | SRHD/HLLC at Nx=3200: **8.50e-3 → 5.00e-4**, MUSCL **17× better**; W1 **13.7×** |
| **B1b** | W1 against W1-exact and against SRHD-exact | converges to the first (2.58e-4), stalls at **23.0%** against the second |
| **B2** | smooth interior pulse, outflow edges, Richardson vs Nx=12800 | order **0.99** first order; **1.97–2.01** for minmod, mc, vanleer with SSPRK2/3 |
| **B3** | 4 limiters × 3 solvers × 8 hard problems = **96 runs** | all positive, subluminal, finite: p-ratios to **1e6**, near-vacuum `p=1e-10`, collisions at **v=±0.999** (max p 2127 vs exact p* 2082) |
| **B4** | `∫U dx`, periodic, 18 runs | worst relative drift **2.98e-14** |
| **B5** | isolated contact | first order: HLLC 85→**59** cells; MUSCL `:mc`: **85→13**, and HLLC still lowest in L1. The `T^{μν}` sector stays uniform to **4e-16** throughout |
| **B6** | CFL boundary, bare and safeguarded | **bare**: Euler+Rusanov fails at exactly **1.00 / 1.05**, the theoretical value; the two accuracy columns move in *opposite* directions — first order improves towards its limit (3.45e-2 → 1.75e-2, its viscosity `∝ (aΔx − λ²Δt)/2` shrinking), MUSCL degrades (7.7e-3 → 4.0e-2). **Safeguarded**: nothing fails at any CFL tried up to 2.0; it degrades instead, first intervening at CFL 1.05 (`:none`+Euler) and 1.30 (`:mc`+SSPRK3) |
| **B7** | cost | **205–239 ns**, **0 bytes** per Riemann solve; **24 ns** (first order) / **34 ns** (MUSCL) per cell-update in situ; right-hand side allocation-free |
| **B8** | W1 truncation and causality | ratio → **4.10** ⇒ O(v²); `max\|λ\| = 2√(Γ-1)/√Γ` — **exactly 1 at Γ=4/3**, **1.2649 at 5/3**. **Corrected 2026-11-06:** `max\|λ\| = √Γ` — **1.1547 at Γ=4/3**, **1.2910 at 5/3**, acausal for every Γ > 1. The gate did algebra on the closed form it was meant to check; it now takes the maximum on a 2·10⁵-point `v` grid and holds it to `√Γ` within 1e-6 |

![Sod vs exact](../bench/figures/sod_vs_exact.png)
![SRHD vs W1](../bench/figures/srhd_vs_w1.png)

---

## Semi-analytic benchmarks and cross-checks — 10/10

`bench/semianalytic.jl`. The battery above measures the solver against the exact Riemann solutions.
These measure it against references of a different kind: closed-form asymptotics, symmetry
identities, the scheme's own von Neumann factor, the method of characteristics, and an
independently written solver in different variables. Each one predicts a number **before** the
solver runs.

| id | reference | result |
|---|---|---|
| **SA1** | the Rusanov scheme's own amplification factor `g(θ) = 1 - iν_λ sinθ - ν_a(1-cosθ)`, with `ν_a = ν_λ = CFL` because `a = c_s` on a background at rest | measured acoustic amplitude matches `\|g\|^N` to **≤1.35%** over 16 cases (Nx 64–512, k=1,4, CFL 0.4, 0.8). A 16-cells-per-wavelength mode is damped to 29% of its amplitude in half a time unit, and the amount is predicted, not fitted |
| **SA2** | **Lorentz covariance**: `p` and `n` are scalars, `v` and every wave speed compose as `(ξ+β)/(1+ξβ)` | the exact SRHD solver is covariant to **≤1.5e-12** in p*, v* and all five wave speeds, for β up to 0.99; the numerics' error against the boosted exact solution stays within **1.04×** of the unboosted one. **W1 fails the same identity by 5.0% at β=0.05 and 194% at β=0.9, growing like β^1.04** — linearly, so the truncation is wrong at *first* order in the frame velocity |
| **SA3** | self-similarity — the solution depends on `ξ = (x-x₀)/t` alone, and the smeared zones have width `∝ Δx/t`, so `residual × t` is constant | measured at t = 0.10, 0.15, 0.25, 0.35: residual×t = 2.13, 2.25, 2.26, 2.25 e-4 — **constant to 1.06×** over a 3.5× range of t |
| **SA4** | the exact self-similar wave speeds | captured shock speed **0.906412 vs 0.906159** at Nx=6400 (error 3.9e-3 → 2.5e-4); contact and rarefaction head likewise. The shock speed follows from conservation alone — nothing about it is fitted |
| **SA5** | **strong-shock asymptotics**, derived here: for a symmetric collision `V² = (Γ-1)(r-1)²/[(1+r(Γ-1))(r+Γ-1)]` with `r = p*/p₀`, and `V² = 1-1/W²` gives `r → Γ²W²/(Γ-1)` | `p*/(p₀W²)` = 3.745, 4.123, 4.162, 4.166, 4.16662, 4.16666 against **Γ²/(Γ-1) = 4.1666667**, the deviation falling exactly as 1/W |
| **SA6** | classical smearing exponents for a linearly degenerate field: `L1 ∝ Δx^{1/2}` for a monotone first-order scheme, `Δx^{2/3}` for a second-order TVD one | measured **0.499** (`:none`), **0.649** (`:minmod`), **0.700** (`:mc`) over Nx 200→3200 |
| **SA7** | identities that must hold to round-off | uniform state a fixed point over 12 scheme combinations: **1.1e-16**. Mirror symmetry `x→-x, v→-v` over 4 limiters: **8.2e-15**. `∫J⁰dx` before any wave reaches a boundary: **0.0** |
| **SA8** | **vacuum law**, derived here: symmetry forces v*=0, so the left invariant closes to `p* = p₀ exp[-(Γ/√(Γ-1)) atanh v]` — positive for every v<1, so **this equation of state never produces vacuum** | matches the exact solver to **8.5e-15** at v up to 0.9999. W1's invariant carries `ln sin(θ+φ)`, which is bounded, so its rarefaction curve reaches v=1 at a **finite** energy density (0.26831 from e=1.5) and cannot rarefy to vacuum at all |
| **SA9** | an **independently written** Γ-law solver in the standard rest-mass variables `(D, m, E)` with bisection primitive recovery — different state vector, different EoS, different inversion. It carries the rest mass in `T^{μν}` and ours does not, so the two must differ by exactly that, and the gap must close **linearly** in ρ/p | L1 gap 1.58e-2 → 8.15e-3 → 4.14e-3 → 2.08e-3 as ρ/p halves: ratios **1.941, 1.970, 1.985 → 2** |
| **SA10** | the **method of characteristics** — in a simple wave `J₋` is uniform, every element rides a straight characteristic `x = x₀ + λ₊(x₀)t`, and the reference follows by inverting that map. Independent of any grid. Shock formation predicted at `t_s = -1/min λ₊'` | `t_s = 0.864935` predicted; benchmarked at 0.6 t_s. Order **0.986** (`:none`) and **2.002** (`:mc`) — measured against the PDE, not against a finer grid |

![Semi-analytic overview](../bench/figures/sa_overview.png)
![Simple wave vs characteristics](../bench/figures/sa_simplewave.png)

---

## What was checked and found sound

* The relativistic script's `T^{μν}` and `J^μ` expressions, the Rusanov flux, the wave-speed
  composition `λ_± = (v ± c_s)/(1 ± v c_s)`, and the Sod initial data are all correct.
* Its LM primitive inversion, for all its cost, was **accurate** — it agrees with the closed form to
  5e-14, and the retained `primitive_from_conserved_lsq` keeps that comparison runnable.
* Both systems' eigenvalues are checked against a numerical eigendecomposition of the flux Jacobian
  (`test/runtests.jl`), agreeing to 1e-6 at finite-difference accuracy.

## Layout

```
src/            the solver                    test/       the regression suite
examples/       six readable programs         bench/      20 pass/fail gates + the exact solvers
legacy/         the original scripts, fixed   run_all.jl  every check, one command
```

`bench/` and `examples/` are deliberately different things. `bench/` scripts assert thresholds and
exit non-zero, and CI runs them. `examples/` scripts are meant to be read, and each one prints its
own numbers; see [`examples/README.md`](../examples/README.md).

## The three items that were left undone — now closed (2026-09-03)

**Characteristic-variable reconstruction.** First measured whether the oscillations it would fix
exist. They do, and only where wave mixing would put them: across five test problems, `:none` never
overshoots and Sod/blast never overshoot under any limiter, but on the ultrarelativistic two-shock
collisions `mc` overshoots by **3.94e-2 of the jump with a 17% total-variation excess** (`vanleer`
2.19e-2, `minmod` 1.47e-3). That is a genuine TVD violation, not a smearing artefact.

`prim_jacobian` and `eigenvectors` now give the quasi-linear matrix of the primitive variables
`(n, p, v)` and its eigenvector pair for both systems, derived from the covariant energy and Euler
equations. The algebra is **verified, not asserted**: against a finite-difference Jacobian
assembled from `cons2prim ∘ flux ∘ prim2cons` it agrees to **2.0e-8**, and `L·A·R` is
`diag(v, λ₋, λ₊)` to **1.3e-15**.

| collide v=±0.99, Nx=800 | overshoot | TV/TV_exact | L1(p) |
|---|---|---|---|
| `mc`, primitive | 3.940e-2 | 1.1689 | 7.526e-3 |
| `mc`, characteristic | **2.586e-4** | **1.0023** | **5.760e-3** |
| `vanleer`, primitive | 2.189e-2 | 1.0928 | 7.611e-3 |
| `vanleer`, characteristic | **1.500e-4** | **1.0014** | **6.418e-3** |

152× less overshoot, essentially TVD again, and 16–23% *better* in L1 at the same time. It costs
**1.8×** in wall time (73.6 → 134.1 ns per cell-update) and ~4% in L1 on the easy problems, and the
smooth-problem order is unchanged (1.96 → 1.91). `limiter_space = :characteristic` is the default;
`:primitive` is the faster option when the flow is not ultrarelativistic.

**The safeguard is now cell-local.** It flags the cells that actually left the physical cone plus
their immediate neighbours — cell `i`'s update reads the faces `i∓1/2`, which read the slopes of
`i∓1` — and retries, so the rest of the grid keeps its second-order slopes. Only if flagging stops
growing the mask does it shrink `dt`. On the symmetric double rarefaction at v=±0.999 the star
plateau goes from **0.26×p\*** to **0.62×p\***; at v=±0.99, `|min p/p* − 1|` falls from 0.35 to
0.06 — 5.8× nearer the exact plateau. A test asserts the projection is what closed that gap.

**The W1 exact solver now checks the Lax entropy condition.** `lax_margin` measures how far each
shock is inside `λ(ahead) > S > λ(behind)` with the contact behind it, in units of the sound speed.
Rankine–Hugoniot does not exclude the inadmissible branch — the reversed jump satisfies it equally
— so this is an independent statement about the root the solver picks. Smallest margin over the
tested shocks: **+0.036** (Γ=5/3), **+0.085** (4/3), **+0.053** (1.5); the shipped Sod shock sits at
**+0.126**. All admissible.

## Left undone

* **The `1.05 → 1.15` plateau bound.** The double-rarefaction test's tolerance had to be widened
  because the scheme improved past a one-sided bound written when everything undershot. It is now
  two-sided in spirit but still loose; a sharper statement would need a resolution study of the
  plateau rather than a single Nx.
* **`:characteristic` is the default despite costing 1.8×.** That is a judgement, not a measurement:
  it is the safe choice for a package whose point is agreement with exact solutions, but a user
  running many Sod-like problems is paying for insurance they do not need.
* **The three legacy scripts remain scripts** — top-level code, no argument parsing, results in
  globals. They are fixed and they run, but `src/` is what is tested.
