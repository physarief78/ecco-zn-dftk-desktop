# Review companion. Explicit model-based band factors for comparability with Table 1.
# c126 (5.6 % Zn: 18 Cu, 3 x 3 host cells) for option (c) of M2_MODEL_VALIDATION.md. Owner's
# choices of 2026-11-29: "c126 after memory test", and run it with the 11-28 rewrite of DFTK
# hubbard.jl and b2r tile_density ("run c126 with it").
#
# Same settings as the c112 AFM run (b5b_afm.jl): the twin with the AFM-projected joint solver
# and the strict release checks, the Zn cell with the owner-approved 1e-6 limits
# (DEVIATIONS_i9.md, 2026-11-20), its joint tolerances tightened to 1e-7 on 2026-12-07.
# Added for c126: gc_kblocks=true (a full garbage collection after every spin block,
# measured by b5_memtest.jl) and the 42G heap hint on both jobs. The twin starts from the
# host density (warm=host, tile_density). The Zn cell started from its twin until
# 2026-12-02; since 2026-12-06 it starts from the SHA-256-checked FSM seed (ZN_SEED).
# Only k-set A exists for c126 (b5/cells_b5.jl). Phase K found no c126 set that passes gate K
# (worst split error 0.079 e); the gates table reports that.
#
#   run_b5_c126.cmd -Probe|-Run [-DryRun] [-AcceptNoGo]
#   julia +1.13.3 --startup-file=no --project=<ecco_zn_dilute>/env_i9 b5_c126.jl probe|run [--dry]
#
# probe: the twin's first 3 SCF steps; the checkpoint is kept for the run. GO if all 3 steps
#        finished, the peak working set is at most 52 GiB and the slowest later step at most
#        1800 s (the driver's probe rule), the peak commit fits the commit headroom measured at
#        the start less 5 GiB, and free RAM stayed at or above 1 GiB (otherwise Windows may have
#        trimmed the working set, and the verdict is UNDECIDED). It needs GO from the memory
#        test (results/b5/memtest_c112_gc.toml) and writes results/b5/probe_c126.toml.
# run:   the twin (continuing from the probe checkpoint), then the Zn cell and its analysis.
#        It needs GO from the probe and, for the Zn cell, the seed with its logged SHA-256.
#        run_b5_c126.ps1 then runs gates, table and pack.
# ECCO_C126_ACCEPT_NOGO=1 (run_b5_c126.cmd -AcceptNoGo) starts even if that verdict is not GO.

using Dates
using Printf
using SHA
using TOML

const MODE = isempty(ARGS) ? "" : ARGS[1]
const DRY = length(ARGS) == 2 && ARGS[2] == "--dry"
MODE in ("probe", "run") && (length(ARGS) == 1 || DRY) ||
    throw(ArgumentError("usage: b5_c126.jl probe|run [--dry]"))

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const TWIN = CELLS.b5_id("c126", "twin", "kA")
const ZN = CELLS.b5_id("c126", "zn1", "kA")
const AFM_OPTS = [   # as b5b_afm.jl
    "afm_translation=true", "tol=1e-8", "hubbard_tol=1e-9", "verify_maxiter=1",
    "verify_release=true", "verify_tol=1e-7", "release_limit=1e-7",
    "verify_hubbard_change=1e-7",
]
# 2026-12-06 (owner): the Zn cell starts from the unconstrained state of the FSM release
# (b5/converge_fsm.jl, logs/b5_trials/converge_c126_fsm3.log; DEVIATIONS_i9.md, 2026-12-04)
# with that release's settings: LdosMixing with GMRES reltol 1e-6 (at most 40 vectors), which
# removed the 3-6e-4 plateau of the 12-01 runs, Anderson depth 20 from the first step and
# damping 0.30. They replace the 12-01 damping=0.20 and anderson_threshold=0.02. The seed holds
# no orbitals, so diagtol_first=1e-10 (as b5_reseed.jl) converges the first diagonalization:
# the first residual is then that of the seed (6e-7), not eigensolver noise to be mixed away.
# 2026-12-07 (owner): joint tol and hubbard_tol 1e-7 (were 1e-6), at most 30 steps. The
# 12-06 run converged the joint SCF to 8.9e-7, but the ordinary check failed: it starts
# from the joint output, its first residual was 19 times the last joint one (1.7e-5 >
# verify_tol 5e-6), and its later steps diverged, since plain DFTK does not damp the
# Hubbard occupations. Below 1e-7 the first check step should give about 2e-6 and pass, as
# for c112; the check limits stay those of c112. The run continues from the 12-06
# checkpoint (the input of joint step 6; DFTK then takes the first diagtol from its
# residual, about 5e-10). The 12-06 joint result is in data/b5_backup_c126_verify_20261207.
const ZN_SEED = "data/b5/seed_c126_zn1_kA_t003_fsm.jld2"
const ZN_SEED_SHA256 = "eb0befff78920edc89921a8b96d4f14d3929d9e0c4a40c2ea4c65c3cdb107d62"
const ZN_OPTS = [    # c112 Zn check limits (b5b_afm.jl, b5_reseed.jl), release settings
    "tol=1e-7", "hubbard_tol=1e-7", "verify_tol=5e-6", "verify_hubbard_change=1e-4",
    "warm=$ZN_SEED", "diagtol_first=1e-10", "damping=0.30", "history=20",
    "mixing_reltol=1e-6", "mixing_maxiter=40", "maxiter=30",
]
const GC_OPTS = [
    "temperature_factor_converge=1.05", "temperature_factor_compute=1.20", "gc_kblocks=true"]
const HEAP = "42G"
const TWIN_MAXITER = 60
const PROBE_STEPS = 3
const PROBE_LIMIT_GiB = 52.0        # driver.jl probe (PLAN_v4 B5b)
const PROBE_STEP_LIMIT_S = 1800.0   # driver.jl probe (PLAN_v4 B5b)
const COMMIT_RESERVE_GiB = 5.0
const MEMTEST = joinpath(RES, "memtest_c112_gc.toml")
const PROBE = joinpath(RES, "probe_c126.toml")
const ACCEPT_NOGO = get(ENV, "ECCO_C126_ACCEPT_NOGO", "") == "1"
const PS = Sys.iswindows() ?
    joinpath(ENV["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe") : ""

note(msg...) = DRY ? println(msg...) : say(msg...)
ps(query) = readchomp(`$PS -NoProfile -NonInteractive -Command $query`)
twin_opts() = vcat(AFM_OPTS, GC_OPTS, ["maxiter=$TWIN_MAXITER"])
zn_opts() = vcat(ZN_OPTS, GC_OPTS)
probe_opts() = vcat(AFM_OPTS, GC_OPTS, ["maxiter=$PROBE_STEPS"])

"""Windows commit headroom and limit in GiB."""
function commit_headroom()
    query = raw"$ErrorActionPreference='Stop'; " *
            raw"$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; " *
            raw"$m.CommitLimit; $m.CommittedBytes"
    limit, used = parse.(Int64, split(ps(query)))
    (limit - used) / 2^30, limit / 2^30
end

"""Verdict and c126 peaks (GiB) from the memory test or the probe, or `nothing` if missing."""
function verdict_of(path)
    isfile(path) || return nothing
    t = TOML.parsefile(path)
    ws, commit = path == MEMTEST ?
        (t["c126_predicted_working_set_GiB"], t["c126_predicted_commit_GiB"]) :
        (t["peak_working_set_GiB"], t["peak_commit_GiB"])
    (; verdict=t["verdict"], ws, commit)
end

"""Physical-RAM rule of the driver (KEEP_TOTAL_GiB) and the commit headroom for `need`."""
function memory_gate(label, need, keep_total)
    total = Sys.total_memory() / 2^30
    note(@sprintf("MEMORY %s: working set %.2f GiB leaves %.2f of %.2f GiB physical \
                  (required %.1f)", label, need.ws, total - need.ws, total, keep_total))
    total - need.ws >= keep_total || return false
    headroom, limit = commit_headroom()
    note(@sprintf("MEMORY Windows commit headroom %.2f GiB (limit %.2f); %s needs %.2f + %.0f",
                  headroom, limit, label, need.commit, COMMIT_RESERVE_GiB))
    headroom >= need.commit + COMMIT_RESERVE_GiB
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

"""Run job `id` into its job log, polling its peak working set and commit and the free RAM."""
function run_polled(id, m, opts)
    cmd = julia_cmd(m, "b5/run_b5.jl", id, opts...)
    log = joinpath(JOBLOGS, "$id.log")
    mkpath(dirname(log))
    peak_ws, peak_commit, min_free = 0.0, 0.0, Inf
    t0 = time()
    proc = open(log, "a") do io
        println(io, "\n#### ", now(), "  ", cmdline(cmd))
        flush(io)
        p = run(pipeline(ignorestatus(cmd); stdout=io, stderr=io); wait=false)
        # Not "START $id": b5_watch.ps1 would then wait for a DONE or FAILED line, which the
        # probe (like driver.jl's) does not write.
        say("PROBE_PID $id pid=$(getpid(p)), log $log")
        while process_running(p)
            v = peaks(getpid(p))
            if !isnothing(v)
                peak_ws, peak_commit = max(peak_ws, v[1]), max(peak_commit, v[2])
            end
            min_free = min(min_free, Sys.free_memory() / 2^30)
            sleep(20)
        end
        wait(p)
        p
    end
    (; exitcode=proc.exitcode, peak_ws, peak_commit, min_free, elapsed=time() - t0)
end

function probe_stage(keep_total)
    m = merge(machine(), Dict("heap_size_hint" => HEAP))
    if accepted(TWIN)
        note("PROBE $TWIN already accepted")
        return 0
    end
    test = verdict_of(MEMTEST)
    if isnothing(test)
        note("PROBE DEFER: no memory test result ", MEMTEST)
        return 2
    end
    note(@sprintf("MEMTEST verdict %s; c126 predicted %.1f GiB working set, %.1f GiB commit",
                  test.verdict, test.ws, test.commit))
    if test.verdict != "GO" && !ACCEPT_NOGO
        note("PROBE DEFER: the memory test is not GO (-AcceptNoGo starts anyway)")
        return 2
    end
    ready = memory_gate("c126 as predicted by the memory test", test, keep_total)
    if DRY
        println(cmdline(julia_cmd(m, "b5/run_b5.jl", TWIN, probe_opts()...)))
        println("WOULD WRITE ", PROBE, "; data/b5/checkpoint_$TWIN.jld2 is kept for the run")
        return ready ? 0 : 2
    end
    ready || (say("PROBE DEFER: memory gates not met"); return 2)
    stay_awake!()
    headroom_start, _ = commit_headroom()
    say("PROBE $TWIN: $PROBE_STEPS SCF steps, ", join(probe_opts(), " "), " heap=$HEAP")
    r = run_polled(TWIN, m, probe_opts())

    text = lastrun(joinpath(JOBLOGS, "$TWIN.log"))
    num(l, key) = parse(Float64, match(Regex("$key=([-0-9.eE+]+)"), l)[1])
    rss = [parse(Float64, split(l)[2]) for l in text if startswith(l, "RSS_GiB")]
    wall = [parse(Float64, split(l)[2]) for l in text if startswith(l, "STEP_WALL_S")]
    kb = [l for l in text if startswith(l, "KBLOCK_")]
    ws = maximum(vcat(r.peak_ws, rss, [num(l, "maxrss_GiB") for l in kb]))
    later = length(wall) >= 2 ? maximum(wall[2:end]) : NaN
    done = length(wall) >= PROBE_STEPS
    trimmed = r.min_free < 1.0
    ok = ws <= PROBE_LIMIT_GiB && later <= PROBE_STEP_LIMIT_S &&
         r.peak_commit <= headroom_start - COMMIT_RESERVE_GiB
    verdict = !done ? "INCOMPLETE (fewer than $PROBE_STEPS steps; see the job log)" :
              ok && !trimmed ? "GO" :
              ok ? "UNDECIDED (working set may have been trimmed: free RAM fell below 1 GiB)" :
              "NO-GO"
    result = Dict(
        "id" => TWIN, "date" => string(now()), "options" => probe_opts(),
        "heap_size_hint" => HEAP, "threads" => m["threads"], "affinity" => m["affinity"],
        "exit_code" => r.exitcode, "elapsed_s" => round(r.elapsed), "steps_s" => wall,
        "peak_working_set_GiB" => ws, "peak_commit_GiB" => r.peak_commit,
        "min_free_GiB" => r.min_free, "working_set_maybe_trimmed" => trimmed,
        "commit_headroom_at_start_GiB" => headroom_start, "kblock_lines" => kb,
        "limit_working_set_GiB" => PROBE_LIMIT_GiB, "limit_step_s" => PROBE_STEP_LIMIT_S,
        "memtest_verdict" => test.verdict, "verdict" => verdict)
    open(PROBE * ".new", "w") do io
        TOML.print(io, result)
    end
    Base.Filesystem.rename(PROBE * ".new", PROBE)
    say(@sprintf("PROBE %s: %d steps, peak working set %.2f GiB (limit %.0f), commit %.2f GiB, \
                 slowest later step %.0f s (limit %.0f), min free %.1f GiB: %s",
                 TWIN, length(wall), ws, PROBE_LIMIT_GiB, r.peak_commit, later,
                 PROBE_STEP_LIMIT_S, r.min_free, verdict))
    verdict == "GO" ? 0 : 1
end

"""Refuse a twin that lacks a passing strict AFM verification (as b5b_afm.jl)."""
function check_saved_twin(id)
    accepted(id) || return
    path = joinpath(RES, "verification_$id.toml")
    report = isfile(path) ? TOML.parsefile(path) : Dict()
    released = get(report, "id", "") == id &&
               get(report, "ordinary_scf_converged", false) &&
               get(report, "ordinary_iterations", 0) == 1 &&
               get(report, "raw_release_pass", false) &&
               get(report, "first_raw_density", Inf) <= 1e-7 &&
               get(report, "first_raw_Hubbard", Inf) <= 1e-7 &&
               get(report, "Hubbard_change", Inf) < 1e-7
    joint = get(report, "joint_density_tolerance", Inf) <= 1e-8 &&
            get(report, "joint_Hubbard_tolerance", Inf) <= 1e-9
    released && joint ||
        error("Existing result $id lacks a passing strict AFM verification. " *
              "Its files were retained.")
end

"""
`true` if the Zn seed has the SHA-256 that converge_fsm.jl logged (`SEED_SHA256`). A checkpoint
of the Zn job replaces `warm=` (`CHECKPOINT_RESUME` in common_b2r.jl); the note then names it.
"""
function seed_ok()
    path = joinpath(PROJECT, ZN_SEED)
    if !isfile(path)
        note("RUN DEFER: missing seed ", path)
        return false
    end
    digest = bytes2hex(open(sha256, path))  # streamed in blocks, not read whole
    if digest != ZN_SEED_SHA256
        note("RUN DEFER: seed ", path, " has SHA-256 ", digest, ", expected ", ZN_SEED_SHA256)
        return false
    end
    checkpoint = joinpath(PROJECT, "data", "b5", "checkpoint_$ZN.jld2")
    note("SEED $ZN <- $ZN_SEED SHA-256 ok",
         isfile(checkpoint) ? "; the job continues from its checkpoint $checkpoint" : "")
    true
end

function run_stage(keep_total)
    m = merge(machine(), Dict("heap_size_hint" => HEAP))
    check_saved_twin(TWIN)
    if accepted(TWIN) && accepted(ZN)
        note("RUN $TWIN and $ZN already accepted")
        return carded(ZN) || DRY ? 0 : (analyse([ZN], m) ? 0 : 1)
    end
    probe = verdict_of(PROBE)
    if isnothing(probe)
        note("RUN DEFER: no probe result ", PROBE, " (run_b5_c126.cmd -Probe first)")
        return 2
    end
    note(@sprintf("PROBE verdict %s; measured %.1f GiB working set, %.1f GiB commit",
                  probe.verdict, probe.ws, probe.commit))
    if probe.verdict != "GO" && !ACCEPT_NOGO
        note("RUN DEFER: the probe is not GO (-AcceptNoGo starts anyway)")
        return 2
    end
    accepted(ZN) || seed_ok() || return 2
    if DRY
        accepted(TWIN) || println(cmdline(julia_cmd(m, "b5/run_b5.jl", TWIN, twin_opts()...)))
        accepted(ZN) || println(cmdline(julia_cmd(m, "b5/run_b5.jl", ZN, zn_opts()...)))
        return memory_gate("c126 as measured by the probe", probe, keep_total) ? 0 : 2
    end

    stay_awake!()
    say("RUN c126: twin ", join(twin_opts(), " "), "; Zn ", join(zn_opts(), " "),
        "; heap=$HEAP")
    if !accepted(TWIN)
        if !memory_gate("c126 as measured by the probe", probe, keep_total)
            say("DEFER $TWIN: memory gates not met")
            return 2
        end
        if !run_job(TWIN, m; extra=twin_opts())
            say("SKIP $ZN (its twin failed)")
            say("RUN_END failed: $TWIN")
            return 1
        end
        check_saved_twin(TWIN)
    end
    if !accepted(ZN) && !memory_gate("c126 as measured by the probe", probe, keep_total)
        say("DEFER $ZN: memory gates not met")
        return 2
    end
    failed = String[]
    if run_job(ZN, m; extra=zn_opts())
        analyse([ZN], m) || push!(failed, "analysis $ZN")
    else
        push!(failed, ZN)
    end
    say("RUN_END failed: ", isempty(failed) ? "none" : join(failed, ", "))
    isempty(failed) ? 0 : 1
end

function main()
    keep_total = parse(Float64, get(ENV, "ECCO_B5_KEEP_TOTAL_GIB", string(KEEP_TOTAL_GiB)))
    isfinite(keep_total) && keep_total >= 0 ||
        error("KeepTotalGiB must be a nonnegative finite number")
    MODE == "probe" ? probe_stage(keep_total) : run_stage(keep_total)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
