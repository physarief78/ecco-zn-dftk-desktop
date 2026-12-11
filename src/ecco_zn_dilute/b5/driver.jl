# B5 driver (PLAN_v4): executes phases 0, K, B5a, and B5b one Julia process per SCF,
# with logs in `logs/b5/` and results in `results/b5/`.
#
#   julia --startup-file=no --project=env_i9 b5/driver.jl <command> [arguments]
#
# Commands:
#   list                 job ids, predicted memory peak, acceptance state
#   phase0               code checks and regression on this machine
#   bench                thread/affinity/heap benchmark; writes results/b5/machine.toml
#   kset                 re-run Phase K (one-band model only); results/b5/ksets.toml
#   run <chain|ids...>   chains b5a, b5a-big, b5a-small, b5b, or individual job ids
#   probe [cell]         B5b 3-step memory/wall probe and go/no-go gate
#   analyse <zn_ids...>  generate analysis cards for finished Zn cells
#   table                finite-size table of all cards (Phase M1)
#   gates                gate tables of PLAN_v4 (results/b5/gates_b5.csv)
#   status               state and latest residuals of every job
#   pack [--with-data]   tarball of results/b5 and logs/b5 (and optionally data/b5)
#
# Options: --threads N, --affinity MASK, --fft N, --heap 12G override machine.toml.

using Dates
using Printf
using TOML

include(joinpath(@__DIR__, "affinity.jl"))

const PROJECT = normpath(joinpath(@__DIR__, ".."))
const ROOT = normpath(joinpath(PROJECT, "..", ".."))
const ENVDIR = dirname(Base.active_project())
const RES = joinpath(PROJECT, "results", "b5")
const LOGS = joinpath(PROJECT, "logs", "b5")
const JOBLOGS = joinpath(LOGS, "jobs")
const DRIVERLOG = joinpath(LOGS, "driver.log")
const REF = joinpath(@__DIR__, "reference")

# Owner's rule (logs/b5/DEVIATIONS_i9.md): allow a job to start below the PLAN_v4 free-RAM
# margin whenever its predicted peak leaves at least 5 GiB of total physical RAM.
const KEEP_TOTAL_GiB = 5.0

# ------------------------------------------------------------------ small helpers

function say(msg...)
    line = string(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), "  ", msg...)
    println(line)
    flush(stdout)
    mkpath(LOGS)
    open(io -> println(io, line), DRIVERLOG, "a")
end

"""Parse `--key value` options from `args`; return `(options, positional_args)`."""
function options(args)
    opts = Dict{String,String}()
    pos = String[]
    i = 1
    while i <= length(args)
        arg = args[i]
        if startswith(arg, "--")
            key = arg[3:end]
            if key in ("with-data",)
                opts[key] = "true"
                i += 1
            else
                i < length(args) || error("option $arg needs a value")
                opts[key] = args[i + 1]
                i += 2
            end
        else
            push!(pos, arg)
            i += 1
        end
    end
    opts, pos
end

"""Load thread/affinity/heap settings from `machine.toml`, overridden by CLI `opts`."""
function machine(opts=Dict{String,String}())
    path = joinpath(RES, "machine.toml")
    m = if isfile(path)
        TOML.parsefile(path)
    else
        Dict{String,Any}(
            "threads" => max(1, Sys.CPU_THREADS ÷ 2),
            "fft_threads" => 1,
            "affinity" => "",
            "heap_size_hint" => "",
            "source" => "default (no benchmark yet)",
        )
    end
    haskey(opts, "threads") && (m["threads"] = parse(Int, opts["threads"]))
    if haskey(opts, "affinity")
        m["affinity"] = opts["affinity"] == "none" ? "" : opts["affinity"]
    end
    haskey(opts, "fft") && (m["fft_threads"] = parse(Int, opts["fft"]))
    if haskey(opts, "heap")
        m["heap_size_hint"] = opts["heap"] == "none" ? "" : opts["heap"]
    end
    m
end

function julia_cmd(m, script, args...)
    flags = String[
        "--startup-file=no",
        "--threads=$(m["threads"])",
        "--project=$ENVDIR",
    ]
    isempty(m["heap_size_hint"]) || push!(flags, "--heap-size-hint=$(m["heap_size_hint"])")
    cmd = `$(Base.julia_cmd()) $flags $(joinpath(PROJECT, script)) $args`
    load_path = "@" * (Sys.iswindows() ? ";" : ":") * "@stdlib"
    addenv(cmd,
           "ECCO_THREADS" => string(m["threads"]),
           "ECCO_FFT_THREADS" => string(m["fft_threads"]),
           "ECCO_AFFINITY" => m["affinity"],
           "ECCO_HEAP_HINT" => m["heap_size_hint"],
           "JULIA_LOAD_PATH" => load_path)
end

"""Format `cmd` with only driver-set environment variables (redacting unrelated secrets)."""
function cmdline(cmd::Cmd)
    env = isnothing(cmd.env) ? String[] :
          filter(e -> startswith(e, "ECCO_") || startswith(e, "JULIA_LOAD_PATH="), cmd.env)
    suffix = isempty(env) ? "" : "  [" * join(env, ", ") * "]"
    string(Cmd(cmd.exec)) * suffix
end

function runlogged(cmd, log)
    mkpath(dirname(log))
    open(log, "a") do io
        println(io, "\n#### ", now(), "  ", cmdline(cmd))
        flush(io)
        success(run(pipeline(ignorestatus(cmd); stdout=io, stderr=io)))
    end
end

function lastrun(log)
    isfile(log) || return String[]
    lines = readlines(log)
    start_idx = something(findlast(l -> startswith(l, "#### "), lines), 0) + 1
    lines[start_idx:end]
end

function predicted_peak(id)
    path = joinpath(RES, "sizing.csv")
    isfile(path) || return nothing
    lines = readlines(path)
    hdr = split(lines[1], ',')
    i_id = findfirst(==("id"), hdr)
    i_peak = findfirst(==("peak_GB"), hdr)
    for line in lines[2:end]
        fields = split(line, ',')
        fields[i_id] == id && return parse(Float64, fields[i_peak])
    end
    nothing
end

function memory_ok(id)
    need = predicted_peak(id)
    if isnothing(need)
        say("MEMORY no prediction for $id (run `sizing` first); starting anyway")
        return true
    end
    total = Sys.total_memory() / 2^30
    if total - need >= KEEP_TOTAL_GiB
        free = Sys.free_memory() / 2^30
        if free < need + 4
            say(@sprintf("MEMORY %s needs %.1f + 4 GB, %.1f GB free: starting anyway \
                         (owner's rule: %.1f of %.1f GB stay for Windows)",
                         id, need, free, total - need, total))
        end
        return true
    end
    for attempt = 1:31
        free = Sys.free_memory() / 2^30
        free >= need + 4 && return true
        if attempt == 1
            say(@sprintf("MEMORY %s needs %.1f + 4 GB, %.1f GB free: waiting up to 30 min",
                         id, need, free))
        end
        attempt == 31 && break
        sleep(60)
    end
    say(@sprintf("MEMORY %s: still not enough free RAM (%.1f GB); stopped",
                 id, Sys.free_memory() / 2^30))
    false
end

# ------------------------------------------------------------------ job registry (no DFTK)

const CELLS = let mod = Module(:CellsB5)
    Base.include(mod, joinpath(@__DIR__, "cells_b5.jl"))
    mod
end

jobs() = CELLS.b5_jobs()
jobids() = [job["id"] for job in jobs()]
findjob(id) = CELLS.b5_find(id)

function accepted(id)
    isfile(joinpath(PROJECT, "data", "b5", "scfres_$id.jld2")) &&
        isfile(joinpath(RES, "$id.csv"))
end

function carded(id)
    path = joinpath(RES, "card_$id.toml")
    required = (path, joinpath(RES, "local_$id.csv"), joinpath(RES, "dmap_$id.csv"))
    all(isfile, required) || return false
    card = TOML.tryparsefile(path)
    card isa Dict && get(card, "id", "") == id &&
        haskey(card, "Zn_sites") && haskey(card, "classes")
end

function steps_of(names)
    chains = CELLS.b5_chains()
    out = Any[]
    for name in names
        if haskey(chains, name)
            for (cell, kname, t, U, ecut) in chains[name]
                twin = CELLS.b5_id(cell, "twin", kname, t; U, ecut)
                zn = CELLS.b5_id(cell, "zn1", kname, t; U, ecut)
                push!(out, (twin, zn))
            end
        elseif name in jobids()
            push!(out, name)
        else
            valid = join(sort(collect(keys(chains))), ", ")
            error("unknown chain or job id: $name (chains: $valid)")
        end
    end
    out
end

function run_job(id, m; extra=String[])
    if accepted(id)
        say("SKIP $id (accepted)")
        return true
    end
    memory_ok(id) || return false
    aff_label = isempty(m["affinity"]) ? "none" : m["affinity"]
    say("START $id threads=$(m["threads"]) affinity=$aff_label ",
        "predicted peak $(something(predicted_peak(id), "?")) GB")
    log_path = joinpath(JOBLOGS, "$id.log")
    ok = runlogged(julia_cmd(m, "b5/run_b5.jl", id, extra...), log_path) && accepted(id)
    say(ok ? "DONE $id" : "FAILED $id (see logs/b5/jobs/$id.log)")
    ok
end

function analyse(ids, m)
    complete = true
    for id in ids
        carded(id) && continue
        say("ANALYSIS $id")
        log_path = joinpath(LOGS, "analysis.log")
        ok = runlogged(julia_cmd(m, "b5/analysis_b5.jl", id), log_path) && carded(id)
        say(ok ? "ANALYSIS_DONE $id" : "ANALYSIS_FAILED $id (see logs/b5/analysis.log)")
        complete &= ok
    end
    complete
end

function run_steps(names, opts)
    stay_awake!()
    m = machine(opts)
    say("RUN ", join(names, " "), "  setting: ", m)
    failed = String[]
    for step in steps_of(names)
        if step isa Tuple
            twin, zn = step
            if !run_job(twin, m)
                push!(failed, twin)
                say("SKIP $zn (its twin failed)")
                continue
            end
            if run_job(zn, m)
                analyse([zn], m) || push!(failed, "analysis $zn")
            else
                push!(failed, zn)
            end
        else
            ok = run_job(step, m)
            ok || push!(failed, step)
            if ok && findjob(step)["zn"]
                analyse([step], m) || push!(failed, "analysis $step")
            end
        end
    end
    say("RUN_END failed: ", isempty(failed) ? "none" : join(failed, ", "))
    isempty(failed)
end

# ------------------------------------------------------------------ Phase 0 verification

function compare_files(new_path, old_path)
    isfile(new_path) && isfile(old_path) || return false
    readlines(new_path) == readlines(old_path)
end

function regression_check(id)
    path = joinpath(RES, "$id.csv")
    isfile(path) || return Dict{String,Any}("pass" => false, "note" => "no result row")
    lines = readlines(path)
    hdr = split(lines[1], ',')
    row = split(lines[2], ',')
    val(key) = row[findfirst(==(key), hdr)]
    ref = Dict(
        "E" => -1350.6229027275506,
        "EF" => 0.2564829783455543,
        "Mabs" => 2.0973135658536433,
    )
    dE = abs(parse(Float64, val("E_total_Ha")) - ref["E"])
    dEF = abs(parse(Float64, val("EF_Ha")) - ref["EF"])
    dM = abs(parse(Float64, val("M_absolute_cell")) - ref["Mabs"])
    pass = dE < 1e-6 && dEF < 1e-5 && dM < 1e-4 &&
           val("nk_spin_resolved") == "8" && val("nsym") == "8" &&
           val("fft") == "90x90x80"
    Dict{String,Any}(
        "pass" => pass, "dE_Ha" => dE, "dEF_Ha" => dEF, "dMabs_muB" => dM,
        "nk" => val("nk_spin_resolved"), "nsym" => val("nsym"), "fft" => val("fft"),
        "iterations" => val("iterations"), "elapsed_s" => val("elapsed_s"),
        "maxrss_GiB" => val("maxrss_GiB"),
    )
end

function phase0(opts)
    stay_awake!()
    m = machine(opts)
    log = joinpath(LOGS, "phase0.log")
    say("PHASE0 begin; setting ", m, "; logical processors ", Sys.CPU_THREADS,
        ", RAM ", round(Sys.total_memory() / 2^30; digits=1), " GB, CPU ",
        Sys.cpu_info()[1].model)
    say("PROCESSORS ", describe_cpus())
    results = Dict{String,Any}(
        "date" => string(now()),
        "host" => gethostname(),
        "cpu" => Sys.cpu_info()[1].model,
        "logical_cpus" => Sys.CPU_THREADS,
        "ram_GB" => Sys.total_memory() / 2^30,
    )

    vfile = joinpath(RES, "phase0_versions.txt")
    ok = runlogged(julia_cmd(m, "b5/versions.jl", vfile), log)
    isfile(vfile) && say("VERSIONS\n", read(vfile, String))
    results["versions"] = ok

    for (script, out_rel, ref_name) in (
        ("b2r/sizing.jl", "results/b2r/sizing.csv", "b2r_sizing.csv"),
        ("b4/sizing_b4.jl", "results/b4/sizing.csv", "b4_sizing.csv"),
    )
        runlogged(julia_cmd(m, script), log)
        same = compare_files(joinpath(PROJECT, out_rel), joinpath(REF, ref_name))
        results["sizing_" * ref_name] = same
        say("CHECK $script reproduces $ref_name: ", same ? "pass" : "FAIL")
    end

    runlogged(julia_cmd(m, "b4/test_series_analysis.jl"), log)
    pass_analysis = any(l -> occursin("SERIES_ANALYSIS_TEST_PASS", l), readlines(log))
    results["series_analysis_test"] = pass_analysis
    say("CHECK b4/test_series_analysis.jl: ", pass_analysis ? "pass" : "FAIL")

    for cell in ("c28", "c56")
        ok_k = runlogged(julia_cmd(m, "b5/test_explicit_k.jl", cell), log)
        results["explicit_k_" * cell] = ok_k
        say("CHECK b5/test_explicit_k.jl $cell: ", ok_k ? "pass" : "FAIL")
    end

    ok_sizing = runlogged(julia_cmd(m, "b5/sizing_b5.jl"), log)
    results["sizing_b5"] = ok_sizing
    say("CHECK b5/sizing_b5.jl: ", ok_sizing ? "written" : "FAIL")

    reg_id = "regress_i9_c28_twin_k3x3x1_t003"
    run_job(reg_id, m)
    reg = regression_check(reg_id)
    results["regression"] = reg
    say("CHECK regression: ", reg["pass"] ? "pass" : "FAIL", " ", reg)

    open(io -> TOML.print(io, results), joinpath(RES, "phase0.toml"), "w")
    meta_keys = ("date", "host", "cpu", "logical_cpus", "ram_GB")
    all_ok = all(v -> v === true || (v isa Dict && get(v, "pass", false) === true),
                 [v for (k, v) in results if !(k in meta_keys)])
    say("PHASE0 end: ", all_ok ? "all checks pass" :
        "SOME CHECKS FAILED (see results/b5/phase0.toml, logs/b5/phase0.log)")
    all_ok
end

# ------------------------------------------------------------------ benchmark (0.5, 0.6)

function bench_rows()
    path = joinpath(RES, "bench_i9.csv")
    isfile(path) || error("no benchmark rows in $path (see logs/b5/bench.log)")
    lines = readlines(path)
    hdr = split(lines[1], ',')
    map(lines[2:end]) do line
        fields = split(line, ',')
        col(k) = fields[findfirst(==(k), hdr)]
        Dict{String,Any}(
            "label" => col("label"),
            "threads" => parse(Int, col("threads")),
            "fft_threads" => parse(Int, col("fft_threads")),
            "affinity" => col("affinity"),
            "heap_hint" => col("heap_hint"),
            "step1_s" => parse(Float64, col("step1_s")),
            "step2_s" => col("step2_s"),
            "total_s" => parse(Float64, col("total_s")),
            "maxrss" => parse(Float64, col("maxrss_GiB")),
        )
    end
end

function bench(opts)
    stay_awake!()
    log = joinpath(LOGS, "bench.log")
    n_cpu = Sys.CPU_THREADS
    base = Dict{String,Any}("fft_threads" => 1, "heap_size_hint" => "", "affinity" => "")
    hy = hybrid_masks()
    single, p_mask, e_mask, n_e = bench_settings(n_cpu, hy)
    say("BENCH processors: ", describe_cpus())
    if isnothing(hy) && n_cpu >= 32
        say("BENCH no P/E layout from Windows: assuming i9-13900K (P 0-15, E 16-31)")
    elseif isnothing(hy)
        say("BENCH this machine has $n_cpu logical processors and no E-cores")
    end

    for (label, n_thr, mask) in single
        say("BENCH $label threads=$n_thr affinity=", isempty(mask) ? "none" : mask)
        cfg = merge(base, Dict("threads" => n_thr, "affinity" => mask))
        runlogged(julia_cmd(cfg, "b5/bench.jl", label), log)
    end

    rows = bench_rows()
    single_labels = first.(single)
    best = argmin(r -> r["total_s"],
                  filter(r -> r["fft_threads"] == 1 && r["heap_hint"] == "none" &&
                              r["label"] in single_labels, rows))
    first_best = best["label"]
    say("BENCH best single setting so far: ", first_best, " (", best["total_s"], " s)")

    best_aff = best["affinity"] == "none" ? "" : best["affinity"]
    bm = merge(base, Dict("threads" => best["threads"], "affinity" => best_aff))
    runlogged(julia_cmd(merge(bm, Dict("fft_threads" => bm["threads"])),
                        "b5/bench.jl", "best_fft$(bm["threads"])"), log)

    if !isnothing(e_mask) && !isempty(bm["affinity"])
        aff_bits = parse(UInt64, replace(lowercase(bm["affinity"]), "0x" => ""); base=16)
        if aff_bits & ~p_mask == 0
            say("BENCH two jobs at once: P-cores ($(bm["affinity"])) and " *
                "E-cores ($(hexmask(e_mask)), $n_e threads)")
            e_cfg = merge(base, Dict("threads" => n_e, "affinity" => hexmask(e_mask)))
            t1 = @async runlogged(julia_cmd(bm, "b5/bench.jl", "pair_P"), log)
            t2 = @async runlogged(julia_cmd(e_cfg, "b5/bench.jl", "pair_E"),
                                  joinpath(LOGS, "bench_E.log"))
            fetch(t1)
            fetch(t2)
        end
    end

    runlogged(julia_cmd(merge(bm, Dict("heap_size_hint" => "12G")),
                        "b5/bench.jl", "best_heap12G"), log)

    rows = bench_rows()
    single_rows = filter(r -> !startswith(r["label"], "pair_") && r["heap_hint"] == "none",
                         rows)
    best = argmin(r -> r["total_s"], single_rows)
    near = filter(r -> r["total_s"] <= 1.05 * best["total_s"], single_rows)
    choice = argmin(r -> (r["threads"], r["total_s"]), near)
    heap = last(filter(r -> r["label"] == "best_heap12G", rows))
    plain = last(filter(r -> r["label"] == best["label"], rows))
    use_heap = heap["maxrss"] < 0.95 * plain["maxrss"] &&
               heap["total_s"] <= 1.05 * plain["total_s"]

    m = Dict{String,Any}(
        "threads" => choice["threads"],
        "fft_threads" => choice["fft_threads"],
        "affinity" => choice["affinity"] == "none" ? "" : choice["affinity"],
        "heap_size_hint" => use_heap ? "12G" : "",
        "source" => "bench_i9.csv $(now()): fastest $(best["label"]) " *
                    "$(best["total_s"]) s; chosen $(choice["label"]) " *
                    "$(choice["total_s"]) s; heap hint 12G: maxrss " *
                    "$(heap["maxrss"]) vs $(plain["maxrss"]) GiB",
        "c56_step2_s" => choice["step2_s"],
        "processors" => describe_cpus(),
    )
    if !isnothing(e_mask)
        m["e_core_mask"] = hexmask(e_mask)
        m["e_core_threads"] = n_e
    end
    pP = filter(r -> r["label"] == "pair_P", rows)
    pE = filter(r -> r["label"] == "pair_E", rows)
    if !isempty(pP) && !isempty(pE)
        solo = last(filter(r -> r["label"] == first_best, rows))
        m["pair_P_total_s"] = last(pP)["total_s"]
        m["pair_E_total_s"] = last(pE)["total_s"]
        m["pair_P_alone_total_s"] = solo["total_s"]
        m["second_job_on_E_cores"] = last(pP)["total_s"] <= 1.15 * solo["total_s"]
    end
    open(io -> TOML.print(io, m), joinpath(RES, "machine.toml"), "w")
    say("BENCH chosen setting written to results/b5/machine.toml: ", m)
    for r in rows
        say(@sprintf("  %-18s threads %2d fft %2d affinity %-10s heap %-4s \
                     step1 %7.1f s step2 %7s s total %7.1f s maxrss %5.1f GiB",
                     r["label"], r["threads"], r["fft_threads"], r["affinity"],
                     r["heap_hint"], r["step1_s"], r["step2_s"], r["total_s"], r["maxrss"]))
    end
end

# ------------------------------------------------------------------ B5b probe

function probe(cell, opts)
    stay_awake!()
    m = machine(opts)
    id = CELLS.b5_id(cell, "twin", "kA")
    if accepted(id)
        say("PROBE $id already accepted")
        return true
    end
    memory_ok(id) || return false
    say("PROBE $id: 3 SCF steps (checkpoint kept for the production run)")
    log = joinpath(JOBLOGS, "$id.log")
    runlogged(julia_cmd(m, "b5/run_b5.jl", id, "maxiter=3"), log)
    text = lastrun(log)
    rss = [parse(Float64, split(l)[2]) for l in text if startswith(l, "RSS_GiB")]
    wall = [parse(Float64, split(l)[2]) for l in text if startswith(l, "STEP_WALL_S")]
    if isempty(rss)
        say("PROBE no SCF step finished; see $log")
        return false
    end
    peak = maximum(rss)
    step = length(wall) ≥ 2 ? maximum(wall[2:end]) : maximum(wall)
    go = peak <= 52 && step <= 1800
    say(@sprintf("PROBE %s: peak RSS %.1f GiB (limit 52), slowest later step %.0f s \
                 (limit 1800): %s", id, peak, step, go ? "GO" : "NO-GO"))
    open(joinpath(RES, "probe_$cell.toml"), "w") do io
        TOML.print(io, Dict("id" => id, "peak_GiB" => peak, "steps_s" => wall,
                            "go" => go, "date" => string(now())))
    end
    go
end

# ------------------------------------------------------------------ status and pack

function status()
    println(@sprintf("%-40s %-9s %8s  %s", "job", "state", "peak GB", "last line"))
    for job in jobs()
        id = job["id"]
        log = joinpath(JOBLOGS, "$id.log")
        lines = lastrun(log)
        state = if accepted(id)
            job["zn"] ? (carded(id) ? "done+card" : "done") : "done"
        elseif isfile(log)
            any(l -> occursin("status=failed", l), lines) ? "failed" : "started"
        else
            "-"
        end
        last_line = ""
        if isfile(log) && state in ("started", "failed")
            res = filter(l -> startswith(l, "JOINT_RES"), lines)
            rss = filter(l -> startswith(l, "RSS_GiB"), lines)
            wall = filter(l -> startswith(l, "STEP_WALL_S"), lines)
            parts = [isempty(res) ? "" : last(res),
                     isempty(rss) ? "" : last(rss),
                     isempty(wall) ? "" : last(wall)]
            last_line = join(parts, "  ")
        end
        peak = predicted_peak(id)
        println(@sprintf("%-40s %-9s %8s  %s",
                         id, state, isnothing(peak) ? "?" : string(peak), last_line))
    end
    println(@sprintf("free RAM %.1f of %.1f GB",
                     Sys.free_memory() / 2^30, Sys.total_memory() / 2^30))
end

function pack(opts)
    stamp = Dates.format(now(), "yyyymmdd_HHMM")
    suffix = haskey(opts, "with-data") ? "_with_data" : ""
    out = joinpath(ROOT, "ecco_b5_results_$(stamp)$(suffix).tar.gz")
    items = [relpath(RES, ROOT), relpath(LOGS, ROOT)]
    if haskey(opts, "with-data")
        push!(items, relpath(joinpath(PROJECT, "data", "b5"), ROOT))
    end
    tar = Sys.iswindows() ?
        joinpath(get(ENV, "SystemRoot", "C:\\Windows"), "System32", "tar.exe") : "tar"
    cmd = `$tar -czf $out "--exclude=checkpoint_*" "--exclude=unverified_*" -C $ROOT $items`
    say("PACK ", cmdline(cmd))
    run(cmd)
    say(@sprintf("PACK written %s (%.1f MB). Extract it in the folder that holds 02_dftk.",
                 out, filesize(out) / 2^20))
end

# ------------------------------------------------------------------ CLI entry point

function main(args)
    if isempty(args)
        src = read(@__FILE__, String)
        println(src[1:first(findfirst("using Dates", src)) - 1])
        return
    end
    mkpath(RES)
    mkpath(JOBLOGS)
    cmd, rest = args[1], args[2:end]
    opts, pos = options(rest)

    if cmd == "list"
        for job in jobs()
            peak = predicted_peak(job["id"])
            println(@sprintf("%-40s peak %5s GB  %s", job["id"],
                             isnothing(peak) ? "?" : string(peak),
                             accepted(job["id"]) ? "accepted" : ""))
        end
        for (name, chain) in sort(collect(CELLS.b5_chains()); by=first)
            labels = [CELLS.b5_id(c, "twin", kn, t; U, ecut) * " + zn1"
                      for (c, kn, t, U, ecut) in chain]
            println("chain ", name, ": ", join(labels, ", "))
        end
    elseif cmd == "phase0"
        phase0(opts) || exit(1)
    elseif cmd == "bench"
        bench(opts)
    elseif cmd == "kset"
        log_path = joinpath(LOGS, "kset_design_rerun.log")
        runlogged(julia_cmd(machine(opts), "b5/kset_design.jl"), log_path) || exit(1)
        say("KSET written results/b5/ksets.toml; compare with b5/cells_b5.jl (B5_KSETS)")
    elseif cmd == "run"
        isempty(pos) &&
            error("run needs a chain (b5a, b5a-big, b5a-small, b5b) or job ids")
        run_steps(pos, opts) || exit(1)
    elseif cmd == "probe"
        probe(isempty(pos) ? "c112" : pos[1], opts) || exit(1)
    elseif cmd == "analyse"
        analyse(pos, machine(opts)) || exit(1)
    elseif cmd == "table"
        cmd_tbl = julia_cmd(machine(opts), "b5/analysis_b5.jl", "table")
        runlogged(cmd_tbl, joinpath(LOGS, "analysis.log")) || exit(1)
        say("TABLE results/b5/finite_size.csv")
    elseif cmd == "gates"
        log_path = joinpath(LOGS, "gates.log")
        ok = runlogged(julia_cmd(machine(opts), "b5/gates_b5.jl"), log_path)
        println(join(lastrun(log_path), '\n'))
        ok || exit(1)
    elseif cmd == "status"
        status()
    elseif cmd == "pack"
        pack(opts)
    else
        error("unknown command $cmd")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
