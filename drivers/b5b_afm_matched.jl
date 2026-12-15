# Review companion. Explicit model-based band factors for comparability with Table 1.
# B5b (c112, 6.25% Zn) coordinator using the AFM-projected joint solver on the Zn-free
# twins and owner-approved 1e-6 joint tolerances on the Zn cells (DEVIATIONS_i9.md).
#
#   julia +1.13.3 --startup-file=no --project=<ecco_b5>/.../env_i9 b5b_afm.jl [--dry]

using SHA

const DRY = ARGS == ["--dry"]
isempty(ARGS) || DRY || throw(ArgumentError("usage: b5b_afm.jl [--dry]"))

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const ZN_OPTS = [
    "temperature_factor_converge=1.05", "temperature_factor_compute=1.20", 
    "tol=1e-6", "hubbard_tol=1e-6",
    "verify_tol=5e-6", "verify_hubbard_change=1e-4",
]
const AFM_OPTS = [
    "temperature_factor_converge=1.05", "temperature_factor_compute=1.20", 
    "afm_translation=true", "tol=1e-8", "hubbard_tol=1e-9", "verify_maxiter=1",
    "verify_release=true", "verify_tol=1e-7", "release_limit=1e-7",
    "verify_hubbard_change=1e-7",
]
const TWIN_A = CELLS.b5_id("c112", "twin", "kA")
const TWIN_B = CELLS.b5_id("c112", "twin", "kB")
const SEED = "data/b5/seed_c112_twin_kA_t003_afm.jld2"
const SEED_SHA256 = "c073139a0170fa888de5eae9f8e84ac5694dcafaf4d2efd9523b484bffd0d64f"
const ASIDE = "data/b5/b5b_tol_20261120"
const AFM_PEAK_RSS_GiB = 54.35272216796875
const AFM_PEAK_COMMIT_GiB = 66

note(msg...) = DRY ? println(msg...) : say(msg...)

function physical_memory_ok(label, peak, keep_total)
    total = Sys.total_memory() / 2^30
    note(@sprintf("MEMORY %s peak RSS %.2f GiB leaves %.2f GiB of %.2f GiB physical \
                  (required %.2f GiB)", label, peak, total - peak, total, keep_total))
    total - peak >= keep_total
end

function zn_memory_ok(keep_total)
    probe_path = joinpath(RES, "probe_c112.toml")
    peak = isfile(probe_path) ? get(TOML.parsefile(probe_path), "peak_GiB", nothing) :
                                nothing
    if !(peak isa Real && isfinite(peak) && peak > 0)
        note("MEMORY missing ordinary c112 peak in ", probe_path)
        return false
    end
    physical_memory_ok("ordinary c112 probe", peak, keep_total)
end

function afm_memory_ok(keep_total)
    physical_memory_ok("AFM", AFM_PEAK_RSS_GiB, keep_total) || return false
    Sys.iswindows() || return true

    ps = joinpath(ENV["SystemRoot"], "System32", "WindowsPowerShell", "v1.0",
                  "powershell.exe")
    query = raw"$ErrorActionPreference='Stop'; " *
            raw"$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; " *
            raw"$m.CommitLimit; $m.CommittedBytes"
    counters = try
        parse.(Int64, split(readchomp(`$ps -NoProfile -NonInteractive -Command $query`)))
    catch err
        note("MEMORY could not read Windows commit counters: ", sprint(showerror, err))
        return false
    end
    if length(counters) != 2 || !(0 <= counters[2] <= counters[1]) || counters[1] == 0
        note("MEMORY invalid Windows commit counters: ", counters)
        return false
    end
    limit, used = counters
    available = (limit - used) / 2^30
    note(@sprintf("MEMORY Windows commit headroom %.2f GiB (limit %.2f, in use %.2f); \
                  AFM worker needs %.2f GiB",
                  available, limit / 2^30, used / 2^30, AFM_PEAK_COMMIT_GiB))
    available >= AFM_PEAK_COMMIT_GiB
end

"""Verify that an already-accepted twin passes the strict AFM release criteria."""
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
    log_path = joinpath(JOBLOGS, "$id.log")
    if released && !joint && isfile(log_path)
        for line in eachline(log_path)
            m = match(r"^JOINT_RES iteration=\d+ density=(\S+) Hubbard=(\S+)", line)
            if !isnothing(m)
                joint = parse(Float64, m[1]) <= 1e-8 && parse(Float64, m[2]) <= 1e-9
            end
        end
    end
    released && joint ||
        error("Existing result $id lacks a passing strict AFM verification. " *
              "Its files were retained.")
end

function check_seed()
    path = joinpath(PROJECT, SEED)
    isfile(path) || error("missing seed $SEED")
    digest = open(io -> bytes2hex(sha256(io)), path)
    digest == SEED_SHA256 ||
        error("seed $SEED has SHA-256 $digest, expected $SEED_SHA256")
    note("SEED $SEED SHA-256 ok")
end

function copy_record(source, destination)
    cp(source, destination * ".new"; force=true)
    Base.Filesystem.rename(destination * ".new", destination)
end

function set_aside(id)
    data = joinpath(PROJECT, "data", "b5")
    aside = joinpath(PROJECT, ASIDE)
    marker = joinpath(aside, "moved.txt")
    isfile(marker) && return

    verification = joinpath(RES, "verification_$id.toml")
    sources = [
        joinpath(data, "checkpoint_$id.jld2"),
        joinpath(data, "unverified_$id.jld2"),
        verification,
    ]
    for src in sources
        dst = joinpath(aside, basename(src))
        if isfile(src) && isfile(dst)
            same = filesize(src) == filesize(dst) && open(sha256, src) == open(sha256, dst)
            same || error("Archive conflict. Both files were kept: $src and $dst")
        end
    end
    DRY || mkpath(aside)
    for src in filter(isfile, sources)
        dst = joinpath(aside, basename(src))
        note(DRY ? "WOULD ARCHIVE " : "ARCHIVE ", src, " -> ", dst)
        DRY && continue
        if src == verification
            isfile(dst) || copy_record(src, dst)
        elseif isfile(dst)
            rm(src)
        else
            Base.Filesystem.rename(src, dst)
        end
    end
    if !DRY
        write(marker * ".new", string(now(), " archived the tolerance run\n"))
        Base.Filesystem.rename(marker * ".new", marker)
    end
end

function twin_options(id, refine; prepare=false)
    data = joinpath(PROJECT, "data", "b5")
    state_dir(n) = n == 0 ? "." : joinpath("afm_refinements", id, string(n))
    candidate(n) = joinpath(data, state_dir(n), "unverified_$id.jld2")
    receipt(n) = joinpath(data, state_dir(n), "previous_verification.toml")

    attempt = 0
    while isfile(receipt(attempt + 1))
        attempt += 1
    end
    ver = joinpath(RES, "verification_$id.toml")
    report = isfile(ver) && isfile(candidate(attempt)) ? TOML.parsefile(ver) : Dict()
    checked = get(report, "id", "") == id && haskey(report, "raw_release_pass") &&
              get(report, "afm_refinement", 0) == attempt
    failed = checked && !(report["ordinary_scf_converged"] && report["raw_release_pass"] &&
                          report["Hubbard_change"] <
                          get(report, "Hubbard_change_limit", 1e-7))
    if failed
        k_tag = id == TWIN_A ? "kA" : "kB"
        refine || error("The unrestricted check of $id failed. " *
                        "To refine its saved state, use run_b5b_afm.cmd -RefineTwin $k_tag")
        attempt += 1
        if prepare
            mkpath(dirname(receipt(attempt)))
            copy_record(ver, receipt(attempt))
            note("REFINE $id attempt $attempt from ", candidate(attempt - 1))
        end
    elseif refine && attempt == 0
        error("There is no completed failed AFM release to refine for $id.")
    end

    opts = vcat(AFM_OPTS, [id == TWIN_A ? "maxiter=20" : "maxiter=40"])
    if attempt > 0
        seed = candidate(attempt - 1)
        isfile(seed) || error("Missing failed AFM candidate $seed")
        append!(opts, ["afm_refinement=$attempt",
                       "warm=$(relpath(seed, PROJECT))", "diagtol_first=1e-10"])
    elseif id == TWIN_A
        append!(opts, ["warm=$SEED", "diagtol_first=1e-10"])
    end
    opts
end

function run_afm()
    m = machine()
    twin_machine = merge(m, Dict("heap_size_hint" => "42G"))
    pairs = [(CELLS.b5_id("c112", "twin", k), CELLS.b5_id("c112", "zn1", k))
             for k in ("kA", "kB")]
    foreach(p -> check_saved_twin(first(p)), pairs)

    refine = get(ENV, "ECCO_B5_REFINE_TWIN", "")
    refine in ("", "kA", "kB") || error("RefineTwin must be kA or kB")
    refine_id = isempty(refine) ? "" : CELLS.b5_id("c112", "twin", refine)
    keep_total = parse(Float64, get(ENV, "ECCO_B5_KEEP_TOTAL_GIB", string(KEEP_TOTAL_GiB)))
    isfinite(keep_total) && keep_total >= 0 ||
        error("KeepTotalGiB must be a nonnegative finite number")

    if !isempty(refine_id) && !accepted(refine_id)
        twin_options(refine_id, true)
    end

    if DRY
        if !accepted(TWIN_A)
            check_seed()
            set_aside(TWIN_A)
        end
        for (twin, zn) in pairs
            if !accepted(twin)
                opts = twin_options(twin, twin == refine_id)
                println(cmdline(julia_cmd(twin_machine, "b5/run_b5.jl", twin, opts...)))
            end
            if !accepted(zn)
                println(cmdline(julia_cmd(m, "b5/run_b5.jl", zn, ZN_OPTS...)))
            end
        end
        twins_ready = all(p -> accepted(first(p)), pairs) || afm_memory_ok(keep_total)
        zn_ready = all(p -> accepted(last(p)), pairs) || zn_memory_ok(keep_total)
        return twins_ready && zn_ready ? 0 : 2
    end

    stay_awake!()
    say("RUN b5b AFM twins ", join(AFM_OPTS, " "), " heap=42G; Zn ", join(ZN_OPTS, " "))
    failed = String[]
    for (k, (twin, zn)) in enumerate(pairs)
        opts = String[]
        if !accepted(twin)
            if !afm_memory_ok(keep_total)
                say("DEFER $twin: insufficient memory for the measured AFM peak")
                k == 1 && return 2
                push!(failed, "$twin (memory)")
                break
            end
            if twin == TWIN_A
                check_seed()
                set_aside(twin)
            end
            opts = twin_options(twin, twin == refine_id; prepare=true)
        end
        if !run_job(twin, twin_machine; extra=opts)
            push!(failed, twin)
            say("SKIP $zn (its twin failed)")
            if k == 1
                say("SKIP $(pairs[2][1]) and $(pairs[2][2]) " *
                    "(the set B twin starts from the set A twin)")
                break
            end
            continue
        end
        if !accepted(zn) && !zn_memory_ok(keep_total)
            push!(failed, "$zn (memory)")
        elseif run_job(zn, m; extra=ZN_OPTS)
            analyse([zn], m) || push!(failed, "analysis $zn")
        else
            push!(failed, zn)
        end
    end
    say("RUN_END failed: ", isempty(failed) ? "none" : join(failed, ", "))
    isempty(failed) ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(run_afm())
end
