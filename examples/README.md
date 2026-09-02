# Examples

Six runnable programs, in the order they are worth reading. Each is self-contained and prints its
own numbers; the ones that draw write into `examples/figures/`.

On a fresh clone, point the examples environment at the package once:

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
```

then

```sh
julia --project=examples examples/01_quickstart.jl        # …and so on
julia run_all.jl --figures                                # or run all six at once
```

(`run_all.jl` does that instantiation for you if it has not been done.)

| | what it shows | writes |
|---|---|---|
| [`01_quickstart.jl`](01_quickstart.jl) | the whole API in 20 lines: set up a system, a grid and Riemann data, run, read off primitives, check conservation | — |
| [`02_shock_tube_gallery.jl`](02_shock_tube_gallery.jl) | the five canonical 1-D relativistic Riemann problems — Sod, a 10³ blast, a two-shock collision, a double rarefaction, and an ultrarelativistic collision at W = 22 — each overlaid on its **exact** solution | `figures/gallery.png` |
| [`03_srhd_vs_w1.jl`](03_srhd_vs_w1.jl) | the two systems side by side. Both converge; each to its own exact solution; the two answers are 30% apart, and `W1`'s shock is superluminal | `figures/srhd_vs_w1_detail.png` |
| [`04_custom_initial_data.jl`](04_custom_initial_data.jl) | your own initial data, `snapshot_times`, and driving `hydro_rhs!` directly with a `Workspace` (allocation-free, so it drops into any integrator) | `figures/pulse_evolution.png` |
| [`05_choosing_a_scheme.jl`](05_choosing_a_scheme.jl) | every solver × limiter × integrator scored against the exact solution and timed, so the defaults are a choice rather than a habit | `figures/scheme_tradeoff.png` |
| [`06_safeguard_in_action.jl`](06_safeguard_in_action.jl) | the edge of the physical cone: a closed-form vacuum law, what the a-posteriori safeguard costs, and what happens with `safeguard = false` | — |

## What `02` prints, and draws

```
problem                                       exact p*    exact v*       L1(p)    waves f.back
------------------------------------------------------------------------------------------------
Sod  —  rarefaction | contact | shock          0.31587   +0.511358   1.997e-03    R|C|S      0
blast  —  pressure ratio 10³                    31.123   +0.935391   1.692e-03    R|C|S      0
collision  —  v = ±0.9, two shocks              19.712   +0.000000   6.442e-03    S|C|S      0
double rarefaction  —  v = ∓0.9               0.049531   +0.000000   2.718e-03    R|C|R      0
ultrarelativistic  —  v = ±0.999, W=22          2082.2   +0.000000   1.046e-02    S|C|S      0
```

`waves` is the exact wave configuration — `R` rarefaction, `C` contact, `S` shock — and `f.back`
counts the steps the admissibility safeguard had to redo. Zero everywhere here: none of these five
is hard enough to need it. `06` is.

![the five canonical relativistic Riemann problems](figures/gallery.png)

## And `04`

A Gaussian pressure pulse splitting into two sound waves, each of half the amplitude, travelling at
±c_s = ±0.8165:

![a pulse splitting into two sound waves](figures/pulse_evolution.png)

## A few results worth knowing before you start

* `limiter = :mc` at Nx = 800 is **2.5× more accurate than `limiter = :none` at Nx = 6400**, and
  roughly **50× faster** (`05`; the error is deterministic, the speed-up swings with machine load).
  First order is almost never the economical choice.
* The safeguard is free when nothing is wrong — `nfallback == 0` on every ordinary run — and it is
  what keeps a v = ±0.999 double rarefaction alive (`06`).
* `W1` is not a small correction to `SRHD`. If you want physics, use `SRHD` (`03`).

The `bench/` directory is a different thing: those scripts are pass/fail gates with thresholds,
meant for CI. These are meant to be read.
