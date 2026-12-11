# B2-R SCF runner (one process, jobs in argument order, stop on first failure).
#   julia --startup-file=no --threads=6 --project=env b2r/run_b2r.jl <job_ids...>

using Dates
using DFTK

const NTHREADS = parse(Int, get(ENV, "B2R_THREADS", "6"))
DFTK.setup_threading(; n_DFTK=NTHREADS, n_blas=NTHREADS, n_fft=1)

include(joinpath(@__DIR__, "common_b2r.jl"))

const WARM_DIR = "data/b2r/"
meshtag(kgrid) = "k" * join(kgrid, 'x')

"""Twin (warm-started from host) and Zn cell (warm-started from twin) at equal settings."""
function pair(cell, kgrid, temperature; prefix="", extra...)
    t_tag = lpad(round(Int, 1000temperature), 3, '0')
    twin_id = "$(prefix)$(cell)_twin_$(meshtag(kgrid))_t$(t_tag)"
    zn_id = replace(twin_id, "_twin_" => "_zn_")
    base = Dict{String,Any}("cell" => cell, "kgrid" => kgrid,
                            "temperature" => temperature, "save_psi" => true)
    for (key, value) in extra
        base[String(key)] = value
    end
    [
        merge(base, Dict("id" => twin_id, "zn" => false, "warm" => "host")),
        merge(base, Dict("id" => zn_id, "zn" => true,
                         "warm" => WARM_DIR * "scfres_" * twin_id * ".jld2")),
    ]
end

const TEST_OPTS = (; prefix="test_", tol=1e-6, hubbard_tol=1e-6,
                   verify_hubbard_change=1e-4)

const JOBS = vcat(
    pair("c28", [1, 1, 1], 0.003; TEST_OPTS...),
    map(j -> j["zn"] ? j :
             merge(j, Dict("warm" => WARM_DIR * "scfres_test_c28_twin_k1x1x1_t003.jld2")),
        pair("c28", [1, 1, 1], 0.01; TEST_OPTS...)),
    pair("c28", [3, 3, 2], 0.003),
    pair("c28", [2, 2, 2], 0.003),
    pair("c56", [1, 1, 2], 0.003;
         dropped="replaced by the c28 4x4x1 and 3x3x1 k-mesh checks"),
    pair("c28", [3, 3, 2], 0.005; verify_tol=5e-8),
    pair("c28", [4, 4, 1], 0.003),
    pair("c28", [3, 3, 1], 0.003),
    [Dict{String,Any}(
        "id" => "regress_c28_twin_k3x3x1_t003", "cell" => "c28", "zn" => false,
        "kgrid" => [3, 3, 1], "temperature" => 0.003, "save_psi" => false,
        "warm" => WARM_DIR * "scfres_c28_twin_k3x3x1_t003.jld2", "print_rss" => true,
    )],
)

function main(args)
    selected = [only(filter(j -> j["id"] == id, JOBS)) for id in args]
    dropped = filter(j -> haskey(j, "dropped"), selected)
    if !isempty(dropped)
        foreach(j -> println("JOB_DROPPED id=", j["id"], " ", j["dropped"]), dropped)
        exit(1)
    end
    println("B2R_BEGIN ", now(), " threads=", NTHREADS,
            " jobs=", join(getindex.(selected, "id"), ","))
    flush(stdout)
    for config in selected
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
            println("B2R_STOPPED_ON_FAILURE ", now())
            exit(1)
        end
        flush(stdout)
        GC.gc()
    end
    println("B2R_END ", now())
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
