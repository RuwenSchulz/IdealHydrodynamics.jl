# The timer shared by bench/bench_*.jl. It is included, never run on its own, and its name does
# not match the `bench*` pattern, so run_suite.jl does not discover it.
#
# The suite runs these scripts in the package environment, which has no BenchmarkTools, so this
# repeats `@timed` and takes the median. The first call is timed separately because it includes
# the compilation.

using Printf

"The 1-, 5- and 15-minute load averages, as `uptime` prints them. Every timing table is stamped with it."
loadavg() = try
    join(split(read("/proc/loadavg", String))[1:3], " ")
catch
    "n/a"
end

_median(x) = (s = sort(x); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)

"""
    measure(f; samples = 7, inner = nothing, target = 0.01) -> NamedTuple

Call `f()` once (the first call, compile included), then `samples` times `inner` calls each, and
return the median PER CALL of time [s], bytes and allocation count, plus the first call's wall time
and the share of it that was compilation (`NaN` where `@timed` does not report it). `inner = nothing`
picks it so one sample lasts about `target` seconds.
"""
function measure(@nospecialize(f); samples::Int = 7, inner::Union{Int,Nothing} = nothing, target = 0.01)
    # A dynamic call, so `f` is compiled inside this timed region. If `measure` were specialised on
    # typeof(f), compiling it would compile `f` first, and the first call would show no compilation.
    t1 = @timed f()
    return _measure_warm(f, t1, samples, inner, target)   # also dynamic, specialised only here
end

function _measure_warm(f::F, t1, samples, inner, target) where {F}
    comp = hasproperty(t1, :compile_time) ? t1.compile_time : NaN
    if inner === nothing
        tw = @elapsed f()
        inner = max(1, round(Int, target / max(tw, 1e-9)))
    end
    ts = Float64[]; bs = Float64[]; as = Float64[]
    for _ in 1:samples
        s = @timed for _ in 1:inner
            f()
        end
        push!(ts, s.time / inner)
        push!(bs, s.bytes / inner)
        push!(as, Base.gc_alloc_count(s.gcstats) / inner)
    end
    return (median = _median(ts), min = minimum(ts), bytes = _median(bs), allocs = _median(as),
            first = t1.time, compile = comp, value = t1.value, inner = inner)
end

fmt_time(s) = s < 1e-6 ? @sprintf("%7.1f ns", 1e9s) : s < 1e-3 ? @sprintf("%7.2f µs", 1e6s) :
              s < 1 ? @sprintf("%7.2f ms", 1e3s) : @sprintf("%7.3f s ", s)
fmt_bytes(b) = b < 1024 ? @sprintf("%6.0f B  ", b) : b < 1024^2 ? @sprintf("%6.1f KiB", b / 1024) :
               @sprintf("%6.1f MiB", b / 1024^2)

const GATES = Pair{String,Bool}[]
"Record a physics gate and return its [PASS]/[FAIL] tag."
gate!(name, ok) = (push!(GATES, name => ok); ok ? "[PASS]" : "[FAIL]")

"Print the gate summary and exit 1 if any gate failed (so run_suite.jl reports the script as failed)."
function finish_gates()
    println()
    nfail = count(!last, GATES)
    for (n, ok) in GATES
        ok || println("  FAILED: ", n)
    end
    @printf("  %d/%d physics gates pass   (load average at exit: %s)\n",
            length(GATES) - nfail, length(GATES), loadavg())
    nfail == 0 || exit(1)
    return nothing
end
