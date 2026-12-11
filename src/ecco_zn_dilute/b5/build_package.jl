# Build the self-contained B5 transfer package (`ecco_b5_i9_<date>.tar.gz`) containing the
# pinned DFTK fork, project scripts, slimmed warm starts, offline-resolved `env_i9`, and
# SHA-256 manifest.
#
#   julia --startup-file=no --project=env b5/build_package.jl [output_folder]

using Dates
using JLD2
using SHA
using TOML

const PROJECT = normpath(joinpath(@__DIR__, ".."))
const TOP = normpath(joinpath(PROJECT, "..", ".."))
const FORK = raw"E:\Projects\DFTK.jl_PART2\DFTK.jl-ecco"
const COMMIT = "17818135a2adc2cac0ba3e19b6626d8cb4cbd3fb"  # branch fractional-electrons
const TAR = Sys.iswindows() ?
    joinpath(get(ENV, "SystemRoot", raw"C:\Windows"), "System32", "tar.exe") : "tar"

function say(msg...)
    println(Dates.format(now(), "HH:MM:SS"), "  ", msg...)
    flush(stdout)
end

const CODE_FILES = [
    "b1/common.jl", "b1/coupled_solver.jl", "b1/analysis.jl",
    "b1r/common_r.jl",
    "b2r/common_b2r.jl", "b2r/run_b2r.jl", "b2r/local_analysis.jl",
    "b2r/alignment_b2r.jl", "b2r/sizing.jl", "b2r/afm_solver.jl",
    "b3/hf_vacancy.jl",
    "b4/cells_b4.jl", "b4/series_analysis.jl", "b4/sizing_b4.jl",
    "b4/test_series_analysis.jl", "b4/model_ksampling.jl",
    "b5/affinity.jl", "b5/analysis_b5.jl", "b5/bench.jl", "b5/cells_b5.jl",
    "b5/driver.jl", "b5/gates_b5.jl", "b5/kset_design.jl", "b5/run_b5.jl",
    "b5/setup_env.jl", "b5/sizing_b5.jl", "b5/test_explicit_k.jl",
    "b5/verify_package.jl", "b5/versions.jl", "b5/build_package.jl",
    "PLAN_v4.md", "EXECUTION_LOG_v4.md",
]

const RESULT_FILES = [
    "results/b1r/afm_k8x8x2_t003.csv",
    "results/b2r/card_c28_zn_k3x3x2_t003.toml",
    "results/b2r/card_c28_zn_k3x3x1_t003.toml",
    "results/b2r/checks_b2r.csv",
    "results/b2r/c28_twin_k3x3x1_t003.csv",
    "results/b2r/c28_zn_k3x3x1_t003.csv",
    "results/b2r/c28_twin_k3x3x2_t003.csv",
    "results/b2r/c28_zn_k3x3x2_t003.csv",
    "results/b3/tb_params.toml",
    "results/b4/model_ksampling.csv",
    "results/b4/series_k2x2x2s_t003.csv",
    "results/b4/card_c56_zn1_k2x2x2s_t003.toml",
    "results/b4/card_c56_zn2_k2x2x2s_t003.toml",
    "results/b4/card_c56_zn3_k2x2x2s_t003.toml",
    "results/b4/c56_twin_k2x2x2s_t003.csv",
    "results/b4/gates_k2x2x2s_t003.csv",
    "results/b5/ksets.toml",
    "results/b5/kset_candidates_c56.csv",
    "results/b5/kset_candidates_c112.csv",
    "results/b5/kset_candidates_c126.csv",
    "results/b5/kset_candidates_c28.csv",
    "results/b5/sizing.csv",
    "logs/b5/kset_design.log",
    "logs/b5/kset_design_run2.log",
    "logs/b5/kset_design_run3.log",
    "logs/b5/kset_candidates_c56_run2.csv",
]

const REFERENCE_FILES = [
    "results/b2r/sizing.csv" => "b5/reference/b2r_sizing.csv",
    "results/b4/sizing.csv" => "b5/reference/b4_sizing.csv",
]

const DATA_FULL = [
    "data/b1/pseudos/Cu.upf",
    "data/b1/pseudos/O.upf",
    "data/b1/pseudos/Eu.upf",
    "data/b2r/pseudos/Zn.upf",
    "data/b2r/scfres_c28_twin_k3x3x1_t003.jld2",
    "data/b2r/scfres_c28_zn_k3x3x1_t003.jld2",
    "data/b4/scfres_c56_twin_k2x2x2s_t003.jld2",
]

const DATA_SLIM = [
    "data/b1r/scfres_afm_k8x8x2_t003.jld2" => "data/b1r/warm_afm_k8x8x2_t003.jld2",
    "data/b2r/scfres_c28_twin_k3x3x2_t003.jld2" =>
        "data/b2r/warm_c28_twin_k3x3x2_t003.jld2",
]

const ENV_PROJECT = """
# B5 environment of the transfer package (PLAN_v4): versions pinned to env/Manifest.toml;
# DFTK points to the vendored fork copy at the package root.
[deps]
DFTK = "acf6eb54-70d9-11e9-0013-234b7a5f5337"
Dates = "ade2ca70-3891-5945-98fb-dc099432e06a"
DelimitedFiles = "8bb1440f-4735-579b-a4ab-409b98df4dab"
JLD2 = "033835bb-8acc-5ee8-8aae-3f567f8a3819"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"
PseudoPotentialData = "5751a51d-ac76-4487-a056-413ecf6fbe19"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
SHA = "ea8e919c-243c-51af-8825-aaa63cd721ce"
StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
TOML = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"
UnitfulAtomic = "a7773ee8-282e-5fa2-be4e-bd808c38a91a"

[sources]
DFTK = {path = "../../../DFTK.jl-ecco"}
"""

function _copy_rel(dest_root, rel, to=rel)
    src = joinpath(PROJECT, split(rel, '/')...)
    dst = joinpath(dest_root, split(to, '/')...)
    isfile(src) || error("missing project file $src")
    mkpath(dirname(dst))
    cp(src, dst; force=true)
end

function _extract_slim_warm(dest_root, src_rel, dst_rel)
    src = joinpath(PROJECT, split(src_rel, '/')...)
    dst = joinpath(dest_root, split(dst_rel, '/')...)
    mkpath(dirname(dst))
    state = jldopen(src, "r") do f
        (; ρ=f["ρ"], hubbard_n=f["hubbard_n"], fft_size=f["fft_size"],
         Ecut=haskey(f, "Ecut") ? f["Ecut"] : 40)
    end
    digest = open(io -> bytes2hex(sha256(io)), src)
    jldsave(dst; ρ=state.ρ, hubbard_n=state.hubbard_n, fft_size=state.fft_size,
            Ecut=state.Ecut, source=basename(src), source_sha256=digest)
    back = jldopen(f -> (f["ρ"], f["hubbard_n"], f["fft_size"]), dst, "r")
    @assert back[1] == state.ρ && back[2] == state.hubbard_n && back[3] == state.fft_size
    say("SLIM ", src_rel, " -> ", dst_rel, " (",
        round(filesize(dst) / 2^20; digits=1), " MB)")
end

function _resolve_stage_env(dest_root)
    envdir = joinpath(dest_root, "env_i9")
    mkpath(envdir)
    write(joinpath(envdir, "Project.toml"), ENV_PROJECT)
    cp(joinpath(PROJECT, "env", "Manifest.toml"), joinpath(envdir, "Manifest.toml"))

    load_path = "@" * (Sys.iswindows() ? ";" : ":") * "@stdlib"
    pkg_expr = "using Pkg; Pkg.resolve(); Pkg.status()"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$envdir -e $pkg_expr`
    resolve_cmd = addenv(
        cmd,
        "JULIA_PKG_PRECOMPILE_AUTO" => "0",
        "JULIA_PKG_OFFLINE" => "true",
        "JULIA_LOAD_PATH" => load_path,
    )
    run(resolve_cmd)

    # Normalize Windows path separators in Manifest.toml so it works cross-platform.
    manifest_path = joinpath(envdir, "Manifest.toml")
    mtext = read(manifest_path, String)
    write(manifest_path, replace(mtext,
                                 raw"path = \"..\\..\\..\\DFTK.jl-ecco\"" =>
                                 "path = \"../../../DFTK.jl-ecco\""))
    man = TOML.parsefile(manifest_path)
    dftk_entry = only(man["deps"]["DFTK"])
    dftk_entry["path"] == "../../../DFTK.jl-ecco" ||
        error("DFTK path in the manifest is $(dftk_entry["path"])")

    old = TOML.parsefile(joinpath(PROJECT, "env", "Manifest.toml"))
    changed = String[]
    for (name, entries) in man["deps"], entry in entries
        haskey(entry, "version") || continue
        prev = get(old["deps"], name, nothing)
        if isnothing(prev) || prev[1]["version"] != entry["version"]
            push!(changed, "$name $(entry["version"])")
        end
    end
    isempty(changed) ||
        error("versions differ from env/Manifest.toml: $(join(changed, ", "))")
    say("ENV env_i9 resolved: ", length(man["deps"]),
        " packages, versions match env/Manifest.toml, julia ", man["julia_version"])

    project_env = joinpath(PROJECT, "env_i9")
    mkpath(project_env)
    cp(joinpath(envdir, "Project.toml"), joinpath(project_env, "Project.toml"); force=true)
    cp(manifest_path, joinpath(project_env, "Manifest.toml"); force=true)
end

function main(args)
    outdir = isempty(args) ? raw"E:\Projects\ecco_b5_transfer" : args[1]
    stage = joinpath(outdir, "ecco_b5")
    dest = joinpath(stage, "02_dftk", "ecco_zn_dilute")
    say("BUILD begin; output ", outdir)

    head = readchomp(`git -C $FORK rev-parse HEAD`)
    head == COMMIT || error("fork HEAD is $head, expected $COMMIT")
    isempty(readchomp(`git -C $FORK status --porcelain`)) ||
        error("fork worktree has uncommitted changes")

    isdir(stage) && rm(stage; recursive=true)
    mkpath(stage)
    tarball = joinpath(outdir, "dftk_src.tar")
    run(`git -C $FORK archive --format=tar --prefix=DFTK.jl-ecco/ -o $tarball $COMMIT`)
    run(`$TAR -xf $tarball -C $stage`)
    rm(tarball)
    write(joinpath(stage, "DFTK.jl-ecco", "ECCO_COMMIT"), COMMIT * "\n")
    say("DFTK fork exported at ", COMMIT)

    mkpath(dest)
    bs_src = joinpath(TOP, "02_dftk", "benchmark_afm14", "build_structure.jl")
    bs_dst = joinpath(stage, "02_dftk", "benchmark_afm14", "build_structure.jl")
    mkpath(dirname(bs_dst))
    cp(bs_src, bs_dst)

    foreach(rel -> _copy_rel(dest, rel), CODE_FILES)
    foreach(rel -> _copy_rel(dest, rel), RESULT_FILES)
    for (src, dst) in REFERENCE_FILES
        _copy_rel(dest, src, dst)
    end
    for rel in DATA_FULL
        _copy_rel(dest, rel)
        size_mb = round(filesize(joinpath(PROJECT, split(rel, '/')...)) / 2^20; digits=1)
        say("DATA ", rel, " (", size_mb, " MB)")
    end
    for (src, dst) in DATA_SLIM
        _extract_slim_warm(dest, src, dst)
    end
    for filename in ("ecco_main.ps1", "ecco.cmd", "ecco.sh", "README_FIRST.md")
        cp(joinpath(@__DIR__, "package", filename), joinpath(stage, filename))
    end

    _resolve_stage_env(dest)
    for d in ("data/b5", "results/b5", "logs/b5/jobs")
        mkpath(joinpath(dest, split(d, '/')...))
    end

    files = String[]
    for (dir, _, fs) in walkdir(stage), f in fs
        push!(files, relpath(joinpath(dir, f), stage))
    end
    sort!(files)
    open(joinpath(stage, "SHA256SUMS.txt"), "w") do io
        for rel in files
            digest = open(f -> bytes2hex(sha256(f)), joinpath(stage, rel))
            println(io, digest, "  ", replace(rel, '\\' => '/'))
        end
    end
    total_gib = round(sum(filesize(joinpath(stage, f)) for f in files) / 2^30; digits=2)
    say("SUMS ", length(files), " files, ", total_gib, " GiB")

    archive = joinpath(outdir, "ecco_b5_i9_" * Dates.format(now(), "yyyymmdd") * ".tar.gz")
    isfile(archive) && rm(archive)
    run(`$TAR -czf $archive -C $outdir ecco_b5`)
    say("ARCHIVE ", archive, " (", round(filesize(archive) / 2^30; digits=2), " GiB)")
    digest = open(io -> bytes2hex(sha256(io)), archive)
    write(archive * ".sha256", digest * "  " * basename(archive) * "\n")
    say("ARCHIVE_SHA256 ", digest)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
