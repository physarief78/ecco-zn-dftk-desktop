# Review companion. Explicit model-based band factors for comparability with Table 1.
# Memory test for option (c) of M2_MODEL_VALIDATION.md (owner's choice, 2026-11-29:
# "c126 after memory test"). It runs the first SCF step of the c112 set A twin with the
# settings of the production AFM run of 2026-11-23 (b5b_afm.jl: AFM seed,
# diagtol_first 1e-10, AFM projection, machine.toml threads and affinity, 42G heap hint).
# It adds `gc_kblocks=true` (b2r/common_b2r.jl): a full garbage collection after every
# spin block.
#
# That production step peaked at 49.66 GiB working set and 65.67 GiB commit with 0.1 GiB
# of RAM free; the solver trial of 2026-11-20 peaked at 54.35 GiB. The test job runs under
# its own id and stops after one SCF step (maxiter=1, so it ends as "did not converge").
# No production file is touched, and its checkpoint is deleted at the end.
#
#   run_b5_memtest.cmd [-DryRun]
#   julia +1.13.3 --startup-file=no --project=<ecco_zn_dilute>/env_i9 b5_memtest.jl [--dry]
#
# Verdict: the c126 block unit u = 16 N_b N_PW is (126/112)^2 = 1.266 times that of c112,
# and the measured peak model P = u(9n + 30) scales with u. So the c126 first-step peaks
# are predicted as 1.266 times the measured c112 peaks.
# GO for the c126 probe needs two things:
#   - a predicted working set of at most 52 GiB (the PLAN_v4 B5b probe limit), i.e. a c112
#     peak of at most 41.1 GiB;
#   - a predicted commit within the commit headroom measured at the start, less 5 GiB.
# A working set measured while free RAM fell below 1 GiB may have been trimmed by Windows.
# It is then only a lower bound, and the verdict says so.

using Dates
using Printf
using SHA
using TOML

const DRY = ARGS == ["--dry"]
isempty(ARGS) || DRY || throw(ArgumentError("usage: b5_memtest.jl [--dry]"))

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const SOURCE_ID = CELLS.b5_id("c112", "twin", "kA")
const TEST_ID = "memtest_c112_twin_kA_gc"
const SEED = "data/b5/seed_c112_twin_kA_t003_afm.jld2"
const SEED_SHA256 = "c073139a0170fa888de5eae9f8e84ac5694dcafaf4d2efd9523b484bffd0d64f"
# b5b_afm.jl AFM_OPTS and the set A twin's warm start, then the test's own settings.
const OPTS = [
    "temperature_factor_converge=1.05", "temperature_factor_compute=1.20", 
    "afm_translation=true", "tol=1e-8", "hubbard_tol=1e-9", "verify_maxiter=1",
    "verify_release=true", "verify_tol=1e-7", "release_limit=1e-7",
    "verify_hubbard_change=1e-7", "warm=$SEED", "diagtol_first=1e-10",
    "id=$TEST_ID", "maxiter=1", "gc_kblocks=true",
]
const U_RATIO = (126 / 112)^2
const PROBE_LIMIT_GiB = 52.0
const COMMIT_RESERVE_GiB = 5.0
const BASELINE = "production AFM step 1, 2026-11-23: 49.66 GiB working set, 65.67 GiB " *
                 "commit, 0.1 GiB free; solver trial 2026-11-20 (42G hint): 54.35 GiB"
const AFM_PEAK_RSS_GiB = 54.35272216796875   # as b5b_afm.jl
const AFM_PEAK_COMMIT_GiB = 66               # as b5b_afm.jl
const OUT = joinpath(RES, "memtest_c112_gc.toml")
const LOG = joinpath(JOBLOGS, "$TEST_ID.log")
const PS = Sys.iswindows() ?
    joinpath(ENV["SystemRoot"], "System32", "WindowsPowerShell", "v1.0",
             "powershell.exe") : ""

note(msg...) = DRY ? println(msg...) : say(msg...)
ps(query) = readchomp(`$PS -NoProfile -NonInteractive -Command $query`)

function check_seed()
    path = joinpath(PROJECT, SEED)
    isfile(path) || error("missing seed $SEED")
    digest = open(io -> bytes2hex(sha256(io)), path)
    digest == SEED_SHA256 || error("seed $SEED has SHA-256 $digest, expected $SEED_SHA256")
    note("SEED $SEED SHA-256 ok")
end

"""Windows commit headroom and limit in GiB."""
function commit_headroom()
    query = raw"$ErrorActionPreference='Stop'; " *
            raw"$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; " *
            raw"$m.CommitLimit; $m.CommittedBytes"
    limit, used = parse.(Int64, split(ps(query)))
    (limit - used) / 2^30, limit / 2^30
end

"""The memory gates of b5b_afm.jl for the AFM twin, measured on the production peaks."""
function memory_ok()
    total = Sys.total_memory() / 2^30
    note(@sprintf("MEMORY production peak %.2f GiB leaves %.2f of %.2f GiB physical \
                  (required %.1f)", AFM_PEAK_RSS_GiB, total - AFM_PEAK_RSS_GiB, total,
                  KEEP_TOTAL_GiB))
    total - AFM_PEAK_RSS_GiB >= KEEP_TOTAL_GiB || return false
    headroom, limit = commit_headroom()
    note(@sprintf("MEMORY Windows commit headroom %.2f GiB (limit %.2f); the test needs %d",
                  headroom, limit, AFM_PEAK_COMMIT_GiB))
    headroom >= AFM_PEAK_COMMIT_GiB
end

"""Peak working set and peak commit (GiB) of process `pid`, or `nothing` if it is gone."""
function peaks(pid)
    query = "\$p = Get-Process -Id $pid -ErrorAction Stop; " *
            "\$p.PeakWorkingSet64; \$p.PeakPagedMemorySize64"
    v = try
        parse.(Int64, split(ps(query)))
    catch
        return nothing
    end
    length(v) == 2 ? v ./ 2^30 : nothing
end

"""Run the test job, polling its peak working set, peak commit and free RAM every 5 s."""
function run_test(m)
    cmd = julia_cmd(m, "b5/run_b5.jl", SOURCE_ID, OPTS...)
    mkpath(dirname(LOG))
    peak_ws, peak_commit, min_free = 0.0, 0.0, Inf
    t0 = time()
    proc = open(LOG, "a") do io
        println(io, "\n#### ", now(), "  ", cmdline(cmd))
        flush(io)
        p = run(pipeline(ignorestatus(cmd); stdout=io, stderr=io); wait=false)
        say("MEMTEST START $TEST_ID pid=$(getpid(p)), log $LOG")
        while process_running(p)
            v = peaks(getpid(p))
            if !isnothing(v)
                peak_ws, peak_commit = max(peak_ws, v[1]), max(peak_commit, v[2])
            end
            min_free = min(min_free, Sys.free_memory() / 2^30)
            sleep(5)
        end
        wait(p)
        p
    end
    (; exitcode=proc.exitcode, peak_ws, peak_commit, min_free, elapsed=time() - t0)
end

"""Numbers of the test's last run in its log: RSS lines, step times and k-block lines."""
function log_numbers()
    text = lastrun(LOG)
    num(l, key) = parse(Float64, match(Regex("$key=([-0-9.eE+]+)"), l)[1])
    rss = [parse(Float64, split(l)[2]) for l in text if startswith(l, "RSS_GiB")]
    kb = [l for l in text if startswith(l, "KBLOCK_")]
    kb_rss = [num(l, "maxrss_GiB") for l in kb]
    (; rss, kb, kb_rss, step=[parse(Float64, split(l)[2]) for l in text
                              if startswith(l, "STEP_WALL_S")],
     stopped=any(l -> occursin("did not converge", l), text),
     guard=any(l -> occursin("below the floor", l), text),
     oom=any(l -> occursin("OutOfMemoryError", l), text))
end

function main()
    m = merge(machine(), Dict("heap_size_hint" => "42G"))
    check_seed()
    ready = memory_ok()
    if DRY
        println(cmdline(julia_cmd(m, "b5/run_b5.jl", SOURCE_ID, OPTS...)))
        println("WOULD WRITE ", OUT,
                " and delete data/b5/checkpoint_$TEST_ID.jld2 at the end")
        return ready ? 0 : 2
    end
    ready || (say("MEMTEST DEFER: memory gates not met"); return 2)
    stay_awake!()
    headroom_start, commit_limit = commit_headroom()
    say("MEMTEST $SOURCE_ID first SCF step as $TEST_ID with gc_kblocks=true; ", BASELINE)
    r = run_test(m)
    n = log_numbers()

    ws = maximum(vcat(r.peak_ws, n.rss, n.kb_rss))
    trimmed = r.min_free < 1.0
    has_commit = r.peak_commit > 0.0
    pred_ws = U_RATIO * ws
    pred_commit = U_RATIO * r.peak_commit
    ok_ws = pred_ws <= PROBE_LIMIT_GiB
    ok_commit = has_commit && pred_commit <= headroom_start - COMMIT_RESERVE_GiB
    finished = n.stopped || n.guard
    go = finished && !n.oom && ok_ws && ok_commit && !trimmed
    verdict = !finished || n.oom ? "INCOMPLETE (no full first step; see the log)" :
              go ? "GO" :
              !has_commit ? "UNDECIDED (peak commit was not measured)" :
              trimmed && ok_ws && ok_commit ?
              "UNDECIDED (working set may have been trimmed: free RAM fell below 1 GiB)" :
              "NO-GO"

    for path in (joinpath(PROJECT, "data", "b5", "checkpoint_$TEST_ID.jld2"),
                 joinpath(PROJECT, "data", "b5", "unverified_$TEST_ID.jld2"))
        isfile(path) && (rm(path); say("MEMTEST removed ", path))
    end
    result = Dict(
        "id" => TEST_ID, "source_id" => SOURCE_ID, "date" => string(now()),
        "options" => OPTS, "heap_size_hint" => m["heap_size_hint"],
        "threads" => m["threads"], "affinity" => m["affinity"],
        "exit_code" => r.exitcode, "elapsed_s" => round(r.elapsed),
        "first_step_completed" => finished, "out_of_memory" => n.oom,
        "peak_working_set_GiB" => ws, "peak_commit_GiB" => r.peak_commit,
        "min_free_GiB" => r.min_free, "working_set_maybe_trimmed" => trimmed,
        "commit_headroom_at_start_GiB" => headroom_start,
        "commit_limit_GiB" => commit_limit,
        "kblock_lines" => n.kb, "step_wall_s" => n.step, "baseline" => BASELINE,
        "u_ratio_c126" => U_RATIO, "c126_predicted_working_set_GiB" => pred_ws,
        "c126_predicted_commit_GiB" => pred_commit, "probe_limit_GiB" => PROBE_LIMIT_GiB,
        "verdict" => verdict)
    open(OUT * ".new", "w") do io
        TOML.print(io, result)
    end
    Base.Filesystem.rename(OUT * ".new", OUT)
    say(@sprintf("MEMTEST END exit %d after %.0f s: peak working set %.2f GiB, commit %.2f \
                 GiB, min free %.1f GiB -> c126 predicted %.1f / %.1f GiB: %s",
                 r.exitcode, r.elapsed, ws, r.peak_commit, r.min_free, pred_ws, pred_commit,
                 verdict))
    go ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
