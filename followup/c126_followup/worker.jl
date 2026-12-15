# Single stage of the manual c126 follow-up. Only the PowerShell launcher sets this context.
length(ARGS) == 2 && ARGS[1] in ("sampling", "smearing") &&
    ARGS[2] in ("twin", "zn1", "analyse") &&
    get(ENV, "ECCO_FOLLOWUP_STAGE", "") == join(ARGS, "/") ||
    error("Use run_pair.ps1 with an explicit case and start.")
VERSION == v"1.13.3" || error("Use the campaign's Julia 1.13.3 environment.")
using TOML, Dates, SHA
const CASE = ARGS[1]
const STAGE = ARGS[2]
const IS_SAMPLE = CASE == "sampling"
const KNAME = IS_SAMPLE ? "kC" : "kA"
const SIGMA = IS_SAMPLE ? 0.003 : 0.005
const ROOT_FU = realpath(@__DIR__)
const LOCAL_PROJECT = realpath(joinpath(ROOT_FU, "workspace", "ecco_zn_dilute"))
const ORIGINAL = realpath(joinpath(ROOT_FU, "..", "ecco_b5", "02_dftk", "ecco_zn_dilute"))
const REFERENCE = joinpath(ROOT_FU, "reference")
const DATA_FU = joinpath(LOCAL_PROJECT, "data", "b5")
const RES_FU = joinpath(LOCAL_PROJECT, "results", "b5")
const REVIEW_FU = joinpath(ROOT_FU, "reports", CASE)
const B5 = joinpath(LOCAL_PROJECT, "b5")
LOCAL_PROJECT != ORIGINAL || error("isolated project required")
realpath(Base.active_project()) == realpath(joinpath(ORIGINAL, "env_i9", "Project.toml")) ||
    error("unexpected Julia environment")
include(joinpath(B5, "cells_b5.jl"))
include(joinpath(B5, "affinity.jl"))
include(joinpath(ROOT_FU, "records.jl"))

# Rank 2 in the archived table is the coordinate interchange of A. Rank 3
# changes the unordered component magnitudes and is a separate 8x8 star.
B5_KSETS["c126"]["kC"] = Dict{String,Any}(
    "label" => "(-3//8,-1//4)", "kpoints" => [[-3/8, -1/4, 0.0]], "kweights" => [1.0])
const TWIN_FU = b5_id("c126", "twin", KNAME, SIGMA)
const ZN_FU = b5_id("c126", "zn1", KNAME, SIGMA)
const REF_TWIN = b5_id("c126", "twin", "kA")
const REF_ZN = b5_id("c126", "zn1", "kA")

function followup_config(tag)
    cfg = b5_job("c126", tag, KNAME; temperature=SIGMA)
    origin_id = tag == "twin" ? REF_TWIN : REF_ZN
    src = joinpath(ORIGINAL, "data", "b5", "scfres_$origin_id.jld2")
    # cell_warm_start uses jldopen(..., "r") and extracts rho and Hubbard n only.
    # The accepted kA orbitals are deliberately not transferred across stars.
    merge!(cfg, Dict{String,Any}(
        "warm"=>relpath(src, LOCAL_PROJECT), "U"=>7, "ecut"=>40,
        "min_free_GiB"=>5.0, "gc_kblocks"=>true, "diagtol_first"=>1e-10,
        "maxiter"=>60, "stall_after"=>40, "damping"=>0.30,
        # Select the model-based AdaptiveBands route used for the 705-band reference.
        "temperature_factor_converge"=>1.05, "temperature_factor_compute"=>1.20,
        "print_spin_diag"=>true))
    if tag == "twin"
        merge!(cfg, Dict{String,Any}(
            "tol"=>1e-8, "hubbard_tol"=>1e-9, "afm_translation"=>true,
            "verify_release"=>true, "verify_maxiter"=>1, "release_limit"=>1e-7,
            "verify_tol"=>1e-7, "verify_hubbard_change"=>1e-7))
    else
        merge!(cfg, Dict{String,Any}(
            "tol"=>1e-7, "hubbard_tol"=>1e-7, "afm_translation"=>false,
            "verify_release"=>false, "verify_maxiter"=>6, "verify_tol"=>5e-6,
            "verify_hubbard_change"=>1e-4, "history"=>20, "mixing"=>"ldos",
            "mixing_reltol"=>1e-6, "mixing_maxiter"=>40))
    end
    cfg["twin_id"] == TWIN_FU && cfg["id"] in (TWIN_FU, ZN_FU) || error("ID mismatch")
    cfg["kweights"] == [1.0] && only(cfg["kpoints"]) ==
        (IS_SAMPLE ? [-3/8, -1/4, 0.0] : [-5/12, -1/4, 0.0]) || error("unexpected star")
    !haskey(cfg, "fixed_moment") && !haskey(cfg, "fermialg") || error("unrestricted Zn required")
    cfg
end

function check_baseline()
    inventory = readlines(joinpath(REFERENCE, "seed_metadata.tsv"))
    length(inventory) == 2 && Set(first(split(l, '\t')) for l in inventory) == Set([REF_TWIN, REF_ZN]) ||
        error("missing or ambiguous kA inputs")
    for line in inventory
        id, size, timestamp = split(line, '\t')
        id in (REF_TWIN, REF_ZN) || error("unexpected seed")
        seed = joinpath(ORIGINAL, "data", "b5", "scfres_$id.jld2")
        isfile(seed) && filesize(seed) == parse(Int64, size) &&
            floor(Int64, mtime(seed)) == parse(Int64, timestamp) ||
            error("production seed has changed: $id")
        for fn in ("$id.csv", "verification_$id.toml")
            read(joinpath(REFERENCE, fn)) == read(joinpath(ORIGINAL, "results", "b5", fn)) ||
                error("changed production record: $fn")
        end
        accepted_summary(REFERENCE, id, id == REF_TWIN, "kA", 0.003)
    end
    for file in ("probe_c126.toml", "memtest_c112_gc.toml")
        TOML.parsefile(joinpath(REFERENCE, file))["verdict"] == "GO" ||
            error("historical capacity record not GO")
    end
    if !IS_SAMPLE
        receipt = joinpath(ROOT_FU, "reports", "sampling", "complete.toml")
        isfile(receipt) || error("complete the sampling comparison first")
        rec = TOML.parsefile(receipt)
        rec["case"] == "sampling" && rec["zn"] == "c126_zn1_kC_t003" &&
            rec["comparison_sha256"] == file_digest(joinpath(dirname(receipt), "comparison.csv")) ||
            error("sampling receipt mismatch")
    end
end

function execute_stage()
    if STAGE in ("zn1", "analyse")
        require_local(TWIN_FU, true)
    end
    if STAGE == "analyse"
        require_local(ZN_FU, false)
        cfg = followup_config("zn1")
        parts = (; tag="zn1", mesh=KNAME, temperature=SIGMA)
        # The production analysis reads each orbital file separately and releases it.
        analyse_cells(ZN_FU, TWIN_FU, "c126", cfg["zn_sites"], parts;
                      data=DATA_FU, out=RES_FU)
        compare_pair()
        return
    end
    cfg = followup_config(STAGE)
    id = cfg["id"]
    if isfile(joinpath(RES_FU, "$id.csv"))
        require_local(id, STAGE == "twin")
        println("REUSE_VERIFIED ", id)
        return
    end
    # A failed verification is evidence, not permission to retry the same state.
    for path in (joinpath(RES_FU, "verification_$id.toml"),
                 joinpath(DATA_FU, "scfres_$id.jld2"))
        ispath(path) && error("partial result or failed verification for $id. Inspect before retry: $path")
    end
    println("SETTINGS ", cfg)
    flush(stdout)
    ECCOB2R.solve(cfg)
    require_local(id, STAGE == "twin")
end

check_baseline()
isfile(joinpath(REVIEW_FU, "complete.toml")) && error("comparison already complete")
Threads.nthreads() == 16 || error("expected 16 Julia compute threads")
pin_process!("0xFFFF")
stay_awake!()
using DFTK
realpath(pkgdir(DFTK)) == realpath(joinpath(ORIGINAL, "..", "..", "DFTK.jl-ecco")) ||
    error("unexpected DFTK checkout")
DFTK.setup_threading(; n_DFTK=16, n_blas=16, n_fft=1)
if STAGE == "analyse"
    include(joinpath(LOCAL_PROJECT, "b4", "series_analysis.jl"))
else
    include(joinpath(LOCAL_PROJECT, "b2r", "common_b2r.jl"))
end
realpath(ECCOB2R.PROJECT) == LOCAL_PROJECT || error("unsafe output root")
mkpath(RES_FU)
mkpath(REVIEW_FU)
println("FOLLOWUP_BEGIN ", now(), " ", CASE, " ", STAGE, " ", ECCOB2R.code_version())
println("INPUT_MANIFEST_SHA256 ", file_digest(joinpath(ROOT_FU, "inputs.sha256")))
flush(stdout)
execute_stage()
println("FOLLOWUP_END ", now(), " ", CASE, " ", STAGE)
