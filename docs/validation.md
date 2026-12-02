# Validation

The numbers on this page were printed by the scripts named in each section, on 2 December 2026 with
Julia 1.12.6. Each table row is a gate that fails when its number leaves a stated range.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'       # the tests, about a minute
julia --project=bench bench/run_benchmarks.jl      # against exact Riemann solutions
julia --project=bench bench/semianalytic.jl        # against other references
julia run_all.jl                                   # all of them, and the defects of the old scripts
```

## Tests

`test/runtests.jl` and `test/known_answers.jl`, 6375 checks.

| what | result |
|---|---|
| `cons2prim` inverts `prim2cons` | worst relative error $`2.9 \times 10^{-14}`$ |
| `wavespeeds` are the eigenvalues of the flux Jacobian | finite-difference Jacobian |
| `eigenvectors` diagonalise `prim_jacobian` | $`L A R`$ diagonal to $`1.3 \times 10^{-15}`$ |
| `cell_admissible` agrees with `cons2prim` | 20 000 states outside the physical range |
| every Riemann solver is consistent, $`F(U, U) = F(U)`$ | round-off |
| HLLC keeps the contact sharper than HLL and Rusanov | at first order and with mc |
| order on a smooth pulse | 0.99 at first order, 1.79 to 1.94 with a limiter |
| overshoot at a collision with $`v = \pm 0.99`$ | $`3.9 \times 10^{-2}`$ of the jump in primitive variables, $`2.6 \times 10^{-4}`$ in characteristic ones |
| conservation on a periodic grid, every system and solver, first order and mc | $`10^{-11}`$ relative |
| `hydro_rhs!` keeps a uniform state, obeys the discrete Gauss theorem and parity, and is exact on linear data | round-off |
| `hydro_rhs!` with a `Workspace` | 0 bytes per call |
| `simulate` reaches every snapshot time exactly | |

## Exact Riemann solutions

`bench/run_benchmarks.jl`, 10 of 10 gates pass.

| gate | result |
|---|---|
| B0 the exact solutions satisfy conditions they were not built from | $`3.0 \times 10^{-13}`$ and below |
| B1 Sod, HLLC, Nx = 3200 | $`L_1(p)`$ $`8.5 \times 10^{-3}`$ at first order, $`5.3 \times 10^{-4}`$ with mc |
| B1b W1 converges to its own exact solution | $`p^* = 0.41185`$ against 0.31587 for SRHD, shock at $`1.105\,c`$ |
| B2 order on a smooth pulse, Nx = 400 to 800 | 0.99 at first order, 1.83 to 2.00 with a limiter |
| B3 96 runs, pressure ratios up to $`10^6`$, collisions at $`v = \pm 0.999`$, $`p = 10^{-10}`$ | all stay physical |
| B4 conservation of $`\int U\,dx`$ | $`3.0 \times 10^{-14}`$ relative |
| B5 contact at first order | 59 smeared cells with HLLC, 85 with HLL, 91 with Rusanov |
| B6 forward Euler with Rusanov, no safeguard | stable at CFL 1.00, unstable at 1.05 |
| B7 cost at Nx = 1000 | 25 ns per cell and stage at first order, 43 ns with mc |
| B8 W1 against SRHD at small velocity | difference falls as $`v^2`$, largest W1 speed $`\sqrt\Gamma`$ |

<p align="center">
  <img src="../examples/figures/02_gallery.png" alt="Five Riemann problems against their exact solutions" width="100%">
</p>

## Other references

`bench/semianalytic.jl`, 10 of 10 gates pass.

| gate | result |
|---|---|
| SA1 damping of a sound wave against the von Neumann factor of the scheme | within 1.35 % |
| SA2 Lorentz covariance of the exact solver | $`1.4 \times 10^{-13}`$. W1's $`p^*`$ moves by 10 % under a boost with $`\beta = 0.1`$ |
| SA3 the solution depends on $`(x - x_0)/t`$ only | |
| SA4 captured shock speed at Nx = 6400 | $`2.3 \times 10^{-4}`$ from the exact one |
| SA5 symmetric collision, $`p^*/(p_0 W^2) \to \Gamma^2/(\Gamma-1)`$ | within $`10^{-5}`$ at $`W^2 = 5 \times 10^5`$ |
| SA6 smearing of a contact, $`L_1 \propto \Delta x^{1/2}`$ and $`\Delta x^{2/3}`$ | exponents 0.499 at first order, 0.649 with minmod, 0.700 with mc |
| SA7 identities of the scheme | round-off |
| SA8 the closed form $`p^* = p_0\, e^{-(\Gamma/c_s)\operatorname{atanh} v}`$ against the exact solver | $`8.5 \times 10^{-15}`$ |
| SA9 a first-order solver in the variables $`(D, m, E)`$ with rest mass | the difference halves with $`\rho/p`$ |
| SA10 a simple wave against the method of characteristics | order 0.99 at first order, 2.00 with mc |

## Speed

B7 above gives the cost of the default scheme (HLL, mc in characteristic variables, SSPRK2), 43 ns per
cell and stage on one core, and 25 ns at first order. Limiting in primitive variables saves about
30 %. [Example 05](../examples/05_choosing_a_scheme.jl) prints the wall times of all combinations on
the machine it runs on.
