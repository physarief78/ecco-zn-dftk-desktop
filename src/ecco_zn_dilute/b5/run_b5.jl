# Run a single B5 SCF job in an isolated Julia process with optional `key=value` overrides.
#   julia --startup-file=no --threads=<n> --project=env_i9 b5/run_b5.jl <job_id> [k=v ...]

using Dates
using DFTK
using Printf

include(joinpath(@__DIR__, "affinity.jl"))
include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))
include(joinpath(@__DIR__, "cells_b5.jl"))

"""Parse a CLI override string as `Bool`, `Int`, `Float64`, or `String`."""
function parse_value(s)
    s in ("true", "false") && return s == "true"
    val_int = tryparse(Int, s)
    isnothing(val_int) || return val_int
    val_flt = tryparse(Float64, s)
    isnothing(val_flt) || return val_flt
    s
end

function main(args)
    isempty(args) && error("usage: run_b5.jl <job id> [key=value ...]")
    n_threads = parse(Int, get(ENV, "ECCO_THREADS", string(Threads.nthreads())))
    n_fft = parse(Int, get(ENV, "ECCO_FFT_THREADS", "1"))
    pin_process!(get(ENV, "ECCO_AFFINITY", ""))
    DFTK.setup_threading(; n_DFTK=n_threads, n_blas=n_threads, n_fft)

    config = b5_find(args[1])
    for arg in args[2:end]
        key, value = split(arg, '='; limit=2)
        config[String(key)] = parse_value(String(value))
        println("OVERRIDE ", key, "=", config[String(key)])
    end

    println("B5_BEGIN ", now(), " id=", config["id"], " threads=", n_threads,
            " fft_threads=", n_fft, " julia_threads=", Threads.nthreads(),
            " affinity=", get(ENV, "ECCO_AFFINITY", "none"),
            " host=", gethostname(), " cpu=", Sys.cpu_info()[1].model,
            " logical_cpus=", Sys.CPU_THREADS,
            " total_GiB=", round(Sys.total_memory() / 2^30; digits=1),
            " free_GiB=", round(Sys.free_memory() / 2^30; digits=1))
    flush(stdout)

    t0 = time()
    println("\n==== JOB ", config["id"], " ", now(), " ====")
    flush(stdout)
    try
        ECCOB2R.solve(config)
        println("JOB_DONE id=", config["id"], " status=passed elapsed_s=",
                round(time() - t0))
    catch err
        println("JOB_DONE id=", config["id"], " status=failed elapsed_s=",
                round(time() - t0))
        showerror(stdout, err, catch_backtrace())
        println()
        flush(stdout)
        println("B5_STOPPED_ON_FAILURE ", now())
        exit(1)
    end
    println("B5_END ", now(), " maxrss_GiB=", round(Sys.maxrss() / 2^30; digits=2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
