# Method

## Equations

A perfect fluid with energy density $`e`$, pressure $`p`$ and velocity $`v`$, and a conserved charge
with density $`n`$ in its rest frame. With $`W = 1/\sqrt{1-v^2}`$ and $`u^\mu = W(1, v)`$,

```math
T^{\mu\nu} = (e+p)\,u^\mu u^\nu + p\,\eta^{\mu\nu}, \qquad J^\mu = n\,u^\mu, \qquad
\partial_\mu T^{\mu\nu} = 0, \qquad \partial_\mu J^\mu = 0 .
```

The equation of state is $`p = (\Gamma - 1)\,e`$, where $`e`$ is the total energy density. The
charge does not enter $`T^{\mu\nu}`$ and is carried along with the flow. In one dimension the system
is

```math
\partial_t \begin{pmatrix} T^{00} \\ T^{0x} \\ J^0 \end{pmatrix}
+ \partial_x \begin{pmatrix} T^{0x} \\ T^{xx} \\ J^x \end{pmatrix} = 0, \qquad
\begin{aligned}
T^{00} &= (e+p)W^2 - p, \\ T^{0x} &= (e+p)W^2 v, \\ J^0 &= nW .
\end{aligned}
```

The sound speed $`c_s^2 = (\partial p/\partial e)_s = \Gamma - 1`$ is a constant. This makes the
primitive variables and the whole Riemann problem closed-form, so every test has an exact answer.

## Primitive variables

`cons2prim` needs no iteration. With $`x = T^{00} + p = (e+p)W^2`$ one has $`T^{0x} = x v`$ and
$`e + p = x(1-v^2)`$. Together with $`p = (\Gamma-1)e`$ this gives

```math
x^2 - \Gamma T^{00} x + (\Gamma - 1) (T^{0x})^2 = 0 ,
```

whose larger root gives $`p = x - T^{00}`$, $`v = T^{0x}/x`$ and $`n = J^0/W`$. A state without a
physical solution (negative discriminant, $`p \le 0`$ or $`|v| \ge 1`$) throws a
`ConsToPrimError`. `cell_admissible` uses the same code, and also asks for $`n > 0`$.

## Characteristic speeds

The flux Jacobian has the eigenvalues $`v`$ (the contact) and

```math
\lambda_\pm = \frac{v \pm c_s}{1 \pm v c_s} .
```

`prim_jacobian` is the matrix $`A`$ of $`\partial_t V + A\,\partial_x V = 0`$ for $`V = (n, p, v)`$,
and `eigenvectors` returns its right eigenvectors $`R`$ and $`L = R^{-1}`$. The test suite compares
$`A`$ with a finite-difference Jacobian and checks that $`L A R`$ is diagonal.

## One time step

<p align="center">
  <img src="figures/step.svg" alt="One time step" width="92%">
</p>

The grid has $`N_x`$ cells of width $`\Delta x`$. The first and the last are ghost cells, which the
boundary condition fills (`:outflow`, `:periodic` or `:fixed`).

1. **Primitive variables** of every cell, from the closed form above.

2. **Slopes.** With `limiter = :none` the cell values are constant, and the scheme is first order in
   space. Otherwise each cell gets a limited slope $`S_i`$ and the edge values
   $`V_{i\pm1/2} = V_i \pm S_i/2`$. The limiters act on the differences to both neighbours,

   ```math
   \mathrm{minmod}(a,b), \qquad \mathrm{mc}(a,b) = \mathrm{minmod}\bigl(2a, 2b, \tfrac{a+b}{2}\bigr), \qquad
   \mathrm{vanleer}(a,b) = \frac{2ab}{a+b} \ \text{ for } ab > 0 .
   ```

   With `limiter_space = :characteristic` (the default) the differences are first projected on the
   characteristic fields, $`L (V_i - V_{i-1})`$ and $`L (V_{i+1} - V_i)`$, limited there and projected
   back with $`R`$. A jump in one field then cannot leak into the others, which removes the
   overshoot at strong shocks. If an edge value of $`n`$ or $`p`$ leaves $`[0.5, 1.5]`$ times the cell
   value, or $`|v| \ge 1`$ at an edge, the slope of that cell is set to zero.

3. **Flux at each face** from the two edge values $`V_L`$ and $`V_R`$.

   | solver | wave speeds used | contact |
   |---|---|---|
   | `rusanov_flux` | $`\max \lvert\lambda_\pm\rvert`$ of both states | smeared |
   | `hll_flux` | $`S_L = \min(\lambda_-^L, \lambda_-^R)`$, $`S_R = \max(\lambda_+^L, \lambda_+^R)`$ | smeared |
   | `hllc_flux` | as HLL, plus the contact speed of Mignone and Bodo (2005) | resolved |

4. **Update.** $`dU_i/dt = -(F_{i+1/2} - F_{i-1/2})/\Delta x`$ is `hydro_rhs!`. The time integrators are
   forward Euler and the strong-stability-preserving Runge–Kutta schemes of order two and three,

   ```math
   \text{SSPRK2:}\quad U^{(1)} = U + \Delta t\,\mathcal{L}(U), \qquad
   U \leftarrow \tfrac12 U + \tfrac12\bigl(U^{(1)} + \Delta t\,\mathcal{L}(U^{(1)})\bigr) .
   ```

   The time step is $`\Delta t = \mathrm{CFL}\,\Delta x / \max_i \lvert\lambda_\pm\rvert`$, cut to land on
   `t_final` and on every requested snapshot time. A limiter needs SSPRK2 or SSPRK3. With forward
   Euler the error grows with resolution.

5. **Safeguard.** After the step every cell is checked. If one is not physical, the step is repeated
   from the old state with zero slope in that cell and its two neighbours. If no new cell can be
   marked and the step still fails, it is repeated with half the time step. Every attempt is
   conservative. `simulate` returns how often this happened (`nfallback`, `nreduce`).
   `safeguard = false` turns it off.

## The W → 1 truncation

`W1` is the same system with every Lorentz factor set to one,

```math
\partial_t e + \partial_x (\Gamma e v) = 0, \qquad
\partial_t (\Gamma e v) + \partial_x\bigl((\Gamma-1)e + \Gamma e v^2\bigr) = 0, \qquad
\partial_t n + \partial_x (n v) = 0 .
```

It is not the non-relativistic limit. Its characteristic speeds are $`v \pm c_s\sqrt{1-v^2}`$, whose
largest value is $`\sqrt{\Gamma}`$ at $`v = 1/\sqrt\Gamma`$. That exceeds the speed of light for
every $`\Gamma > 1`$. The package keeps `W1` because the original script of this repository solved
it ([`legacy/`](../legacy/)). [Example 03](../examples/03_srhd_vs_w1.jl) compares the two systems.

## Exact solutions

`bench/exact_riemann_ur.jl` solves the Riemann problem of `SRHD` and `bench/exact_riemann_w1.jl` that
of `W1`. For `SRHD` the rarefactions follow from the Riemann invariants
$`\operatorname{atanh} v \pm (c_s/\Gamma) \ln e`$ in closed form, and the shocks from the jump
conditions. Only the star pressure is found by root finding. The examples, the tests and the
benchmarks use both files as references.
