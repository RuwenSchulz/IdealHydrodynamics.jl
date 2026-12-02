#!/usr/bin/env julia
# 04_custom_initial_data.jl: your own initial data, snapshots, and the right-hand side on its own.
#
#   julia --project=examples examples/04_custom_initial_data.jl
#
# A Gaussian pulse of pressure splits into two waves. They run faster than sound in the fluid at
# rest and steepen at the front.
# Writes examples/figures/04_pulse.png.

using IdealHydrodynamics, StaticArrays, Printf
include(joinpath(@__DIR__, "plot_style.jl"))

const sys  = SRHD(5/3)
const grid = Grid(800)

# ---- 1. initial data: prim2cons of your own (n, p, v) in every cell -----------------------------
function pulse(sys, grid; amp = 4.0, width = 0.05)
    U = Matrix{Float64}(undef, 3, grid.Nx)
    for i in 1:grid.Nx
        b = amp * exp(-((grid.x[i] - 0.5) / width)^2)
        U[:, i] .= prim2cons(sys, SVector(1.0 + b, 1.0 + b, 0.0))
    end
    return U
end
U0 = pulse(sys, grid)

# ---- 2. snapshots: simulate stops exactly at each requested time --------------------------------
times = collect(range(0, 0.45; length = 91))
r = simulate(sys, grid, U0; solver = hllc_flux, integrator = :ssprk3, limiter = :mc, CFL = 0.4,
             t_final = last(times), snapshot_times = times)
@printf("%d snapshots, the last at t = %.2f, after %d steps\n", length(r.snapshots), r.t, r.steps)

# ---- 3. the right-hand side on its own ----------------------------------------------------------
# hydro_rhs! is dU/dt of the semi-discrete scheme. With a Workspace it allocates nothing, so it can
# be used in any time integrator. Here it drives the same SSPRK2 steps that simulate takes.
const ws  = Workspace(grid)
const lim = limiter_function(:mc)
rhs!(dU, U) = hydro_rhs!(dU, U, sys, grid, hll_flux, ws; limiter = lim, charwise = true)

function ssprk2!(U, t_final)
    k = similar(U); U1 = similar(U); t = 0.0
    while t < t_final - 1e-14
        dt = cfl_dt(sys, U, grid, 0.4, t, t_final)
        rhs!(k, U);  @. U1 = U + dt * k;                  apply_bc!(U1, :outflow)
        rhs!(k, U1); @. U = 0.5 * U + 0.5 * (U1 + dt * k); apply_bc!(U, :outflow)
        t += dt
    end
    return U
end

Uown = ssprk2!(copy(U0), 0.2)
Usim = simulate(sys, grid, U0; t_final = 0.2).U        # the defaults: HLL, mc, characteristic, SSPRK2
println("own loop and simulate agree to the last bit: ", Uown == Usim)
allocated(f, args...) = (f(args...); @allocated f(args...))
println("bytes allocated by one call of hydro_rhs!: ", allocated(rhs!, similar(U0), U0))

# ---- figure ---------------------------------------------------------------------------------
ts = first.(r.snapshots)
P  = reduce(hcat, (primitives(sys, U)[2] for (_, U) in r.snapshots))     # p[x, t]
cs = sound_speed(sys)
a = heatmap(grid.x, ts, P'; color = :viridis, xlabel = L"x", ylabel = L"t",
            colorbar_title = L"p", colorbar_titlefontsize = 15, xlims = (0, 1), ylims = (0, last(ts)))
for s in (-1, 1)
    plot!(a, 0.5 .+ s .* cs .* ts, ts; color = :white, ls = :dash, lw = 1.4,
          label = s < 0 ? L"x = 0.5 \pm c_s t" : "")
end
plot!(a; legend = :top, background_color_legend = :white)

b = plot(; xlabel = L"x", ylabel = L"p", legend = :topright)
for (t, c) in zip((0.0, 0.1, 0.2, 0.3, 0.45), (BLACK, BLUE, SKY, PURPLE, GOLD))
    j = findfirst(≈(t), ts)
    plot!(b, grid.x, P[:, j]; color = c, label = @sprintf("t = %.2f", t))
end
save_panels(joinpath(FIGDIR, "04_pulse.png"), a, b)
