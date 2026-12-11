# Gate 1 of ecco_zn_dilute/C126_ZN_STALL_REPORT_AND_PLAN.md (2026-12-02): mixer A/B on
# c56_zn1_kA_t003, both runs starting from its converged twin, isolated in phase b5_trials
# (data/b5_trials, results/b5_trials, logs/b5_trials; production files are not touched).
# Owner's choice of 2026-12-02: the c56 cell, capped at 12 SCF steps per run (a c56 kA step
# takes about 16 min, so the plan's 60 steps per run would take more than a day).
#   1A  trial_c56_ldos     mixing=ldos
#   1B  trial_c56_ldos_xc  mixing=ldos_xc_diag mixing_reltol=1e-2
# Both use damping 0.20, anderson_threshold 0.02, print_spin_diag and the c112 Zn limits, with
# the same machine setting as the production c56 runs (results/b5/machine.toml, no heap hint).
# Neither converges in 12 steps, so each ends with "did not converge (checkpoint kept for
# restart)" and keeps its mixed-state checkpoint, from which the run can continue exactly.
#
#   run_b5_gate1.cmd [-DryRun]
#   julia +1.13.3 --startup-file=no --project=<ecco_zn_dilute>/env_i9 b5_gate1.jl [--dry]

using Dates
using Printf

const DRY = ARGS == ["--dry"]
isempty(ARGS) || DRY || throw(ArgumentError("usage: b5_gate1.jl [--dry]"))

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const JOB = "c56_zn1_kA_t003"
const TRIAL_LOGS = joinpath(PROJECT, "logs", "b5_trials")
const GATE_LOG = joinpath(TRIAL_LOGS, "gate1.log")
const NEED_FREE_GiB = 39.0    # c56 kA production peak 34.3 GiB, plus 5 GiB
const COMMON = [
    "phase=b5_trials", "warm=data/b5/scfres_c56_twin_kA_t003.jld2",
    "damping=0.20", "anderson_threshold=0.02", "print_spin_diag=true",
    "tol=1e-6", "hubbard_tol=1e-6", "verify_tol=5e-6", "verify_hubbard_change=1e-4",
    "maxiter=12", "save_psi=false",
]
const RUNS = [
    ("trial_c56_ldos", ["mixing=ldos"]),
    ("trial_c56_ldos_xc", ["mixing=ldos_xc_diag", "mixing_reltol=1e-2"]),
]

function note(msg...)
    line = string(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), "  ", msg...)
    println(line)
    flush(stdout)
    DRY && return
    mkpath(TRIAL_LOGS)
    open(io -> println(io, line), GATE_LOG, "a")
end

function main()
    m = machine()
    note("GATE1_BEGIN job=$JOB threads=$(m["threads"]) affinity=$(m["affinity"]) ",
         "heap=", isempty(m["heap_size_hint"]) ? "none" : m["heap_size_hint"])
    DRY || stay_awake!()
    for (id, extra) in RUNS
        cmd = julia_cmd(m, "b5/run_b5.jl", JOB, vcat(COMMON, ["id=$id"], extra)...)
        if DRY
            println(cmdline(cmd))
            continue
        end
        free = Sys.free_memory() / 2^30
        if free < NEED_FREE_GiB
            note(@sprintf("GATE1_STOP before %s: free RAM %.1f GiB < %.1f GiB",
                          id, free, NEED_FREE_GiB))
            return 2
        end
        log = joinpath(TRIAL_LOGS, "$id.log")
        note(@sprintf("RUN %s free_GiB=%.1f log=%s", id, free, log))
        t0 = time()
        ok = runlogged(cmd, log)
        note(@sprintf("EXIT %s ok=%s elapsed_s=%.0f", id, ok, time() - t0))
    end
    note("GATE1_END")
    0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
