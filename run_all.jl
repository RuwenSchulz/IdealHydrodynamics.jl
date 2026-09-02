#!/usr/bin/env julia
# run_all.jl — everything this repository can check, in one command.
#
#   julia run_all.jl            # tests + both benchmark batteries + defect reproductions
#   julia run_all.jl --figures  # ...and regenerate every figure, and run the examples
#
# Exits non-zero if any stage fails, so it doubles as the local pre-commit check.

const ROOT = @__DIR__
const FIGURES = "--figures" in ARGS
const JULIA = Base.julia_cmd()
using Printf

struct Stage; name::String; cmd::Cmd; end

# `bench/` and `examples/` both depend on the package by path, so on a fresh clone they have no
# Manifest and cannot resolve it. Do that here rather than making the reader do it.
function ensure_env(dir)
    isfile(joinpath(dir, "Manifest.toml")) && return true
    println("  instantiating ", basename(dir), "/ (first run) …")
    return success(pipeline(`$JULIA --project=$dir -e
        "using Pkg; Pkg.develop(path=raw\"$ROOT\"); Pkg.instantiate()"`;
        stdout = devnull, stderr = devnull))
end
for d in ("bench", "examples")
    ensure_env(joinpath(ROOT, d)) ||
        (println("could not instantiate ", d, "/ — is there a network connection?"); exit(1))
end

stages = Stage[
    Stage("package tests (199)",
          `$JULIA --project=$ROOT -e "using Pkg; Pkg.test()"`),
    Stage("exact-Riemann battery (10 gates)",
          `$JULIA --project=$(joinpath(ROOT,"bench")) $(joinpath(ROOT,"bench","run_benchmarks.jl"))`),
    Stage("semi-analytic battery (10 gates)",
          `$JULIA --project=$(joinpath(ROOT,"bench")) $(joinpath(ROOT,"bench","semianalytic.jl"))`),
    Stage("legacy defect reproductions",
          `$JULIA --project=$(joinpath(ROOT,"bench")) $(joinpath(ROOT,"bench","legacy_defects.jl"))`),
]

if FIGURES
    for ex in sort(filter(f -> endswith(f, ".jl"), readdir(joinpath(ROOT, "examples"))))
        push!(stages, Stage("example $ex",
              `$JULIA --project=$(joinpath(ROOT,"examples")) $(joinpath(ROOT,"examples",ex))`))
    end
end

println("IdealHydrodynamics.jl — running ", length(stages), " stage(s)",
        FIGURES ? " with figures" : "", "\n")

failed = String[]
for (i, s) in enumerate(stages)
    print("[", i, "/", length(stages), "] ", rpad(s.name, 40))
    flush(stdout)
    t0 = time()
    env = FIGURES ? addenv(s.cmd, "IH_FIGURES" => "1", "GKSwstype" => "100") : s.cmd
    ok = success(pipeline(env; stdout = devnull, stderr = devnull))
    @printf(" %s  %6.1f s\n", ok ? "ok  " : "FAIL", time() - t0)
    ok || push!(failed, s.name)
end

println()
if isempty(failed)
    println("all ", length(stages), " stages passed")
    exit(0)
else
    println(length(failed), " stage(s) FAILED:")
    for f in failed; println("  - ", f); end
    println("\nre-run the failing stage on its own to see its output")
    exit(1)
end
