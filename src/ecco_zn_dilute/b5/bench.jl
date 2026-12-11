# Phase 0.5/0.6 threading and heap-hint benchmark on the B4 `c56` twin (timing only).
#   julia --startup-file=no --threads=<n> --project=env_i9 b5/bench.jl <label> [iters]

using Dates
using DFTK
using Printf

include(joinpath(@__DIR__, "affinity.jl"))
include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))

const B = ECCOB2R

function main(args)
    n_threads = parse(Int, get(ENV, "ECCO_THREADS", string(Threads.nthreads())))
    n_fft = parse(Int, get(ENV, "ECCO_FFT_THREADS", "1"))
    mask = get(ENV, "ECCO_AFFINITY", "")
    heap_hint = get(ENV, "ECCO_HEAP_HINT", "")
    pin_process!(mask)
    DFTK.setup_threading(; n_DFTK=n_threads, n_blas=n_threads, n_fft)

    src_path = joinpath(B.PROJECT, "data", "b4", "scfres_c56_twin_k2x2x2s_t003.jld2")
    out_dir = joinpath(B.PROJECT, "results", "b5")
    mkpath(out_dir)

    label = isempty(args) ? "manual" : args[1]
    iterations = length(args) ≥ 2 ? parse(Int, args[2]) : 2
    println("BENCH_BEGIN ", now(), " label=", label, " threads=", n_threads,
            " fft_threads=", n_fft, " affinity=", isempty(mask) ? "none" : mask,
            " heap_hint=", isempty(heap_hint) ? "none" : heap_hint,
            " cpu=", Sys.cpu_info()[1].model, " logical_cpus=", Sys.CPU_THREADS)
    flush(stdout)

    cell = B.build_cell("c56"; zn=false)
    model = B.cell_model(cell)
    kgrid = MonkhorstPack([2, 2, 2]; kshift=[1 // 2, 1 // 2, 0])
    basis = PlaneWaveBasis(model; Ecut=B.R.ECUT, kgrid, fft_size=B.twin_fft_size("c56"))
    warm = B.cell_warm_start(basis, cell, src_path)
    GC.gc()

    steps = Float64[]
    mark = Ref(time())
    function callback(info)
        if info.stage == :iterate
            push!(steps, time() - mark[])
            @printf("BENCH_STEP %d %.1f s maxrss %.2f GiB\n",
                    length(steps), last(steps), Sys.maxrss() / 2^30)
            flush(stdout)
            mark[] = time()
        end
        info
    end

    solver = B.B1.CoupledHubbardSolver(; tolerance=1e-9, history=10)
    diagtolalg = AdaptiveDiagtol(; diagtol_first=1e-5, diagtol_max=1e-4,
                                 ratio_ρdiff=5e-4, diagtol_min=1e-10)
    t0 = time()
    mark[] = t0
    self_consistent_field(basis; tol=1e-12, maxiter=iterations, seed=1234, damping=0.3,
                          solver, callback, diagtolalg,
                          nbandsalg=AdaptiveBands(model; occupation_threshold=1e-12),
                          warm...)
    total_s = time() - t0
    rss_gib = Sys.maxrss() / 2^30

    csv_path = joinpath(out_dir, "bench_i9.csv")
    if !isfile(csv_path)
        write(csv_path, "date,label,threads,fft_threads,affinity,heap_hint," *
                        "julia_threads,step1_s,step2_s,total_s,maxrss_GiB," *
                        "cpu,logical_cpus,host\n")
    end
    step2 = length(steps) ≥ 2 ? round(steps[2]; digits=1) : ""
    open(csv_path, "a") do io
        println(io, join([
            now(), label, n_threads, n_fft, isempty(mask) ? "none" : mask,
            isempty(heap_hint) ? "none" : heap_hint, Threads.nthreads(),
            round(steps[1]; digits=1), step2, round(total_s; digits=1),
            round(rss_gib; digits=2), replace(Sys.cpu_info()[1].model, ',' => ' '),
            Sys.CPU_THREADS, gethostname(),
        ], ','))
    end
    @printf("BENCH_RESULT label=%s step1=%.1f s step2=%s s total=%.1f s maxrss=%.2f GiB\n",
            label, steps[1], length(steps) ≥ 2 ? @sprintf("%.1f", steps[2]) : "-",
            total_s, rss_gib)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
