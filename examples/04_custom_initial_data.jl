#!/usr/bin/env julia
# 04_custom_initial_data.jl — building your own initial data, taking snapshots, and driving the
# semi-discrete right-hand side yourself.
#
#   julia --project=examples examples/04_custom_initial_data.jl
#
# Writes examples/figures/pulse_evolution.png.

using IdealHydrodynamics, StaticArrays, Printf

ENV["GKSwstype"] = "100"
using Plots
gr(); default(framestyle = :box, grid = true, lw = 2, dpi = 150,
              left_margin = 7Plots.mm, bottom_margin = 6Plots.mm)

sys = SRHD(5/3)

# ---- 1. arbitrary initial data: fill a 3×Nx array with prim2cons of your own (n, p, v) ---------
function gaussian_pulse(sys, grid; amp = 0.4, width = 0.05, x0 = 0.5)
    U = Matrix{Float64}(undef, 3, grid.Nx)
    for i in 1:grid.Nx
        b = amp * exp(-((grid.x[i] - x0) / width)^2)
        U[:, i] .= prim2cons(sys, SVector(1.0 + b, 1.0 + b, 0.0))   # (n, p, v)
    end
    return U
end

grid = Grid(800)
U0 = gaussian_pulse(sys, grid)

# ---- 2. snapshots: ask `simulate` to land exactly on the times you want -----------------------
times = [0.05, 0.10, 0.20, 0.30]
r = simulate(sys, grid, U0; solver = hllc_flux, integrator = :ssprk3, limiter = :mc,
             CFL = 0.4, t_final = last(times), snapshot_times = copy(times))
@printf("%d snapshots at t = %s (requested %s)\n",
        length(r.snapshots), string(round.([t for (t, _) in r.snapshots]; digits = 6)),
        string(times))

pl = plot(; xlabel = "x", ylabel = "p", title = "a pressure pulse splitting into two sound waves",
          size = (950, 520))
plot!(pl, grid.x, primitives(sys, U0)[2]; label = "t = 0", color = :black, lw = 2.4)
for (i, (t, U)) in enumerate(r.snapshots)
    plot!(pl, grid.x, primitives(sys, U)[2]; label = @sprintf("t = %.2f", t), lw = 1.7)
end
FIG = joinpath(@__DIR__, "figures"); isdir(FIG) || mkpath(FIG)
savefig(pl, joinpath(FIG, "pulse_evolution.png"))

# ---- 3. the lower-level API: call the right-hand side yourself -------------------------------
# `hydro_rhs!` is the semi-discrete operator dU/dt.  Hand it a `Workspace` and it allocates
# nothing, so you can drop it into any integrator — including OrdinaryDiffEq.
ws = Workspace(grid)
dU = similar(U0)
hydro_rhs!(dU, U0, sys, grid, hllc_flux, ws; bc = :outflow,
           limiter = limiter_function(:mc))
alloc = @allocated hydro_rhs!(dU, U0, sys, grid, hllc_flux, ws; bc = :outflow,
                              limiter = limiter_function(:mc))
@printf("\nhydro_rhs! on %d cells: max|dU/dt| = %.4f, %d bytes allocated\n",
        grid.Nx, maximum(abs, dU), alloc)

# A hand-rolled forward Euler step, to show there is nothing hidden in `simulate`:
dt = cfl_dt(sys, U0, grid, 0.4, 0.0, Inf)
U1 = U0 .+ dt .* dU
apply_bc!(U1, :outflow)
@printf("one hand-rolled Euler step, dt = %.6e: admissible = %s\n", dt, is_admissible(sys, U1))
println("wrote examples/figures/pulse_evolution.png")
