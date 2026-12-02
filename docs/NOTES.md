# Notes

Known limits of the solver and of its checks.

## The equation of state has no rest mass

The pressure is $`p = (\Gamma-1)\,e`$ with the total energy density $`e`$. Most relativistic
hydrodynamics codes use $`p = (\Gamma-1)(e - \rho)`$ with a rest-mass density $`\rho`$. The two
agree only for $`p \gg \rho`$. Here the charge $`n`$ does not enter $`T^{\mu\nu}`$, so the sound
speed is constant and every Riemann problem has a closed form.

## Near vacuum the plateau is too high

Two streams that move apart at $`\pm v`$ leave a plateau with
$`p^* = p_0\, e^{-(\Gamma/c_s)\operatorname{atanh} v}`$. With the default scheme the numerical minimum
of $`p`$ is too high there, and the error shrinks slowly or not at all
([example 06](../examples/06_safeguard_in_action.jl)).

| $`v`$ | limited variables | min $`p`/p^*`$, Nx = 800 | Nx = 3200 |
|---|---|---|---|
| 0.9999 | characteristic | 1.99 | 2.09 |
| 0.9999 | primitive | 1.18 | 0.97 |

At $`v = 0.999`$ the default scheme gives 1.57 at Nx = 800. For flows this close to vacuum, limit in
primitive variables.

## Characteristic limiting is not always better

Limiting in characteristic variables removes the overshoot at strong shocks and is the default. It
costs about 40 % more time per step than limiting in primitive variables. On the shock tube of Sod
its error is slightly larger, $`L_1(p) = 2.17 \times 10^{-3}`$ against $`2.09 \times 10^{-3}`$ at
Nx = 800 ([example 05](../examples/05_choosing_a_scheme.jl)).

## Forward Euler with a limiter is unstable

With `limiter ≠ :none` and `integrator = :euler` the error grows with resolution. `simulate` warns
once. Use `:ssprk2` or `:ssprk3`.

## W1 is acausal

`W1` drops the Lorentz factors from the conserved variables. Its largest characteristic speed is
$`\sqrt\Gamma > 1`$, and it is not Lorentz covariant. A boost with $`\beta = 0.1`$ moves its star
pressure by 10 % ([validation](validation.md), SA2). It is kept only to reproduce the original
script.

## Three benchmark descriptions were wrong

The comments of `bench/` described three checks that the code does not make. The comments now say
what the code does. The checks themselves are unchanged.

- B0 in `bench/run_benchmarks.jl` does not compare with an exact solver that has rest mass. The loop
  that was meant for it checks only $`p^* > 0`$, and its result does not enter the gate.
- `bench/exact_riemann_ur.jl` has no self-test against such a solver. The comparison in the limit
  $`p/\rho \to \infty`$, made with a solver outside this package, is recorded in
  [the audit](AUDIT.md) and not run.
- SA2b in `bench/semianalytic.jl` takes the error over the whole grid, not only where the waves are.
