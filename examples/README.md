# Examples

Six short programs. Each prints its results and draws one figure into `examples/figures/`.

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'   # once
julia --project=examples examples/01_quickstart.jl
```

The examples need `Plots` and `LaTeXStrings`. [`plot_style.jl`](plot_style.jl) holds the common
style and loads the exact Riemann solvers from `bench/`. Exact solutions are black lines and
numerical results are coloured.

| example | content |
|---|---|
| [01 quick start](01_quickstart.jl) | the shock tube of Sod, against its exact solution |
| [02 gallery](02_shock_tube_gallery.jl) | five Riemann problems, from Sod to a collision at $`W = 22`$ |
| [03 SRHD and W1](03_srhd_vs_w1.jl) | the relativistic system and its $`W \to 1`$ truncation |
| [04 own initial data](04_custom_initial_data.jl) | a pressure pulse, snapshots, and `hydro_rhs!` in your own loop |
| [05 choosing a scheme](05_choosing_a_scheme.jl) | error and cost of every solver, limiter and integrator |
| [06 near vacuum](06_safeguard_in_action.jl) | two streams that move apart, and the safeguard |

## 01 quick start

The shock tube of Sod with HLLC, the mc limiter and SSPRK2 on 400 cells.

<p align="center"><img src="figures/01_sod.png" alt="Sod shock tube" width="100%"></p>

## 02 gallery

Five Riemann problems on 800 cells. A rarefaction, a contact and a shock (Sod), a blast wave with a
pressure ratio of 1000, two collisions that make two shocks, and two rarefactions that leave a
region of low pressure. The contact is visible only in the density $`n`$.

<p align="center"><img src="figures/02_gallery.png" alt="Five Riemann problems" width="100%"></p>

## 03 SRHD and W1

Left, the fastest characteristic speed. In `W1` it reaches $`\sqrt\Gamma \approx 1.29`$ at
$`\Gamma = 5/3`$. Right, the same initial data in both systems. Each converges to its own exact
solution, and the two star pressures differ by 30 %.

<p align="center"><img src="figures/03_srhd_vs_w1.png" alt="SRHD and W1" width="100%"></p>

## 04 own initial data

A Gaussian pulse of pressure, $`p = 1 + 4\,e^{-(x-0.5)^2/0.05^2}`$, splits into two waves. They run
faster than sound in the fluid at rest (white dashed lines) and steepen at the front. The example
also drives `hydro_rhs!` with its own SSPRK2 loop and gets the same bits as `simulate`.

<p align="center"><img src="figures/04_pulse.png" alt="A pressure pulse" width="100%"></p>

## 05 choosing a scheme

The error of $`p`$ in the shock tube of Sod against the number of cells and against the wall time.
Every limiter beats the first-order scheme by far, at the same cost. The printed tables also
compare the three Riemann solvers and the two integrators.

<p align="center"><img src="figures/05_schemes.png" alt="Error against cells and against time" width="100%"></p>

## 06 near vacuum

Two streams that move apart at $`\pm v`$. The exact pressure between them is
$`p_0 \exp[-(\Gamma/\sqrt{\Gamma-1}) \operatorname{atanh} v]`$. Without the safeguard the default scheme
stops at $`v = 0.95`$ with a negative pressure. With it every run goes through. The plateau is too
high close to vacuum, see [the notes](../docs/NOTES.md).

<p align="center"><img src="figures/06_vacuum.png" alt="Two rarefactions" width="70%"></p>
