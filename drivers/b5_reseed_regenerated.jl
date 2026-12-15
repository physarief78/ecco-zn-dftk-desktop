# Review companion. Explicit model-based band factors for comparability with Table 1.
# Reseeded B5 Zn-cell coordinator (`c56_zn1_k4x4x1s_t003` and `c112_zn1_kA_t003`) using
# SHA-256-verified same-supercell Zn warm starts (logs/b5/DEVIATIONS_i9.md, 2026-11-26).
#
#   julia +1.13.3 --startup-file=no --project=<ecco_b5>/.../env_i9 b5_reseed.jl [--dry]

using SHA

const DRY = ARGS == ["--dry"]
isempty(ARGS) || DRY || throw(ArgumentError("usage: b5_reseed.jl [--dry]"))

include(joinpath(@__DIR__, "..", "src", "ecco_zn_dilute", "b5", "driver.jl"))

const ZN112_OPTS = [
    "temperature_factor_converge=1.05", "temperature_factor_compute=1.20", 
    "tol=1e-6", "hubbard_tol=1e-6",
    "verify_tol=5e-6", "verify_hubbard_change=1e-4",
]
const ROW3 = CELLS.b5_id("c56", "zn1", "k4x4x1s")
const ZN_A = CELLS.b5_id("c112", "zn1", "kA")
const ZN_B = CELLS.b5_id("c112", "zn1", "kB")

const ROW3_SEED = "data/b5/seed_c56_zn1_k4x4x1s_t003_trial.jld2"
const ROW3_SEED_SHA256 = "65cd9027a4d5049544570f4eab47bf6c609dcb7ca105a46fc0a504ddbbc11d8d"
const ZN_B_RESULT = "data/b5/scfres_$ZN_B.jld2"
const ZN_B_SHA256 = "28c384b62222651afde6ece8307c121fb5d60ab87f7e080f9af68232e02567be"
const ASIDE = "data/b5/reseed_20261126"

const PLAN = [
    (; id=ROW3, seed=ROW3_SEED, sha=ROW3_SEED_SHA256,
     opts=["temperature_factor_converge=1.05", "temperature_factor_compute=1.20", "warm=$ROW3_SEED", "diagtol_first=1e-10", "maxiter=30"]),
    (; id=ZN_A, seed=ZN_B_RESULT, sha=ZN_B_SHA256,
     opts=vcat(ZN112_OPTS, ["warm=$ZN_B_RESULT"])),
]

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

function check_seed(job)
    path = joinpath(PROJECT, job.seed)
    isfile(path) || error("missing seed $(job.seed) for $(job.id)")
    digest = open(io -> bytes2hex(sha256(io)), path)
    if digest != job.sha
        job.id == ZN_A || error("unexpected c56 seed hash $digest")
        expected = lowercase(get(ENV,"ECCO_REGENERATED_KB_SHA256",""))
        digest == expected || error("kB hash differs. Check the regenerated input before opting in.")
        summary = readlines(joinpath(RES, ZN_B * ".csv"))
        length(summary) == 2 || error("one accepted kB summary required")
        s = Dict(zip(split(summary[1],','),split(summary[2],',')))
        s["id"] == ZN_B && s["cell"] == "c112" && s["mesh"] == "kB" &&
            s["zn"] == s["converged"] == "true" &&
            parse(Float64,s["U_eV"]) == 7 && parse(Float64,s["Ecut_Ha"]) == 40 &&
            parse(Float64,s["temperature_Ha"]) == 0.003 &&
            abs(parse(Float64,s["N_electrons"])-1043.4) < 1e-6 &&
            abs(parse(Float64,s["E_total_Ha"])+5422.114292898386) < 1e-5 &&
            abs(parse(Float64,s["M_muB_cell"])-1.3696319148149732) < 1e-3 ||
            error("regenerated kB summary differs from the reference branch")
        v = TOML.parsefile(joinpath(RES,"verification_" * ZN_B * ".toml"))
        v["id"] == ZN_B && v["ordinary_scf_converged"] === true &&
            0 <= v["ordinary_density_residual"] < 5e-6 && 0 <= v["Hubbard_change"] < 1e-4 ||
            error("kB verification did not pass")
        note("REGENERATED kB input SHA-256 $digest. This is a new continuation.")
    end
    note("SEED $(job.id) <- $(job.seed) SHA-256 ok")
end

function check_zn_b()
    accepted(ZN_B) || error("$ZN_B is not accepted; its state is the seed of $ZN_A")
    ver_path = joinpath(RES, "verification_$ZN_B.toml")
    v = isfile(ver_path) ? TOML.parsefile(ver_path) : Dict()
    ok = get(v, "id", "") == ZN_B &&
         get(v, "ordinary_scf_converged", false) &&
         get(v, "Hubbard_change", Inf) < 1e-4
    ok || error("$ZN_B lacks a passing verification record ($ver_path)")
end

function set_aside(id)
    data = joinpath(PROJECT, "data", "b5")
    aside = joinpath(PROJECT, ASIDE)
    marker = joinpath(aside, "moved_$id.txt")
    isfile(marker) && return

    sources = [
        joinpath(data, "checkpoint_$id.jld2"),
        joinpath(data, "unverified_$id.jld2"),
        joinpath(RES, "verification_$id.toml"),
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
        if endswith(src, ".toml")
            if !isfile(dst)
                cp(src, dst * ".new"; force=true)
                Base.Filesystem.rename(dst * ".new", dst)
            end
        elseif isfile(dst)
            rm(src)
        else
            Base.Filesystem.rename(src, dst)
        end
    end
    if !DRY
        write(marker * ".new",
              string(now(), " archived the stalled run of $id before the reseeded run\n"))
        Base.Filesystem.rename(marker * ".new", marker)
    end
end

function run_reseed()
    m = machine()
    keep_total = parse(Float64, get(ENV, "ECCO_B5_KEEP_TOTAL_GIB", string(KEEP_TOTAL_GiB)))
    isfinite(keep_total) && keep_total >= 0 ||
        error("KeepTotalGiB must be a nonnegative finite number")
    check_zn_b()

    if DRY
        for job in PLAN
            if accepted(job.id)
                println("SKIP $(job.id) (accepted)")
                continue
            end
            check_seed(job)
            set_aside(job.id)
            println(cmdline(julia_cmd(m, "b5/run_b5.jl", job.id, job.opts...)))
        end
        return accepted(ZN_A) || zn_memory_ok(keep_total) ? 0 : 2
    end

    stay_awake!()
    say("RUN b5 reseed: $ROW3 from $ROW3_SEED, then $ZN_A from $ZN_B_RESULT ",
        join(ZN112_OPTS, " "))
    failed = String[]
    for job in PLAN
        if !accepted(job.id)
            if job.id == ZN_A && !zn_memory_ok(keep_total)
                push!(failed, "$(job.id) (memory)")
                continue
            end
            check_seed(job)
            set_aside(job.id)
        end
        if run_job(job.id, m; extra=job.opts)
            analyse([job.id], m) || push!(failed, "analysis $(job.id)")
        else
            push!(failed, job.id)
        end
    end
    say("RUN_END failed: ", isempty(failed) ? "none" : join(failed, ", "))
    isempty(failed) ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(run_reseed())
end
