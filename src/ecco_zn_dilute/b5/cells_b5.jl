# B5 cells, Phase K explicit k-sets, and job registry (PLAN_v4), shared by `run_b5.jl`,
# `sizing_b5.jl`, `analysis_b5.jl`, `gates_b5.jl`, and `driver.jl`.
#
# Job id format: `<cell>_<tag>_<kname>_t<1000σ>[_U<eV>][_E<Ha>]` with tag in
# `{twin, zn1, zn3}`. Files live in `data/b5/` and `results/b5/`.

const B5_PROJECT = normpath(joinpath(@__DIR__, ".."))

# Explicit k-sets selected by Phase K (`b5/kset_design.jl`, `results/b5/ksets.toml`).
# All points lie at k₃ = 0, one representative per star of the cell's 4 in-plane
# symmetries (unfolded by DFTK), weighted by star size / total points.
const B5_KSETS = Dict{String,Dict{String,Any}}(
    "c56" => Dict{String,Any}(
        # Set A: shifted 6×6, n = 12 spin-resolved (model worst error 0.0101 e / 1.0 pp)
        "kA" => Dict{String,Any}(
            "label" => "(-1//12,-1//12) + (-1//12,-1//4) + (-1//4,-1//4) + " *
                       "(-5//12,-1//12) + (-5//12,-1//4) + (-5//12,-5//12)",
            "kpoints" => [
                [-1 / 12, -1 / 12, 0.0],
                [-1 / 12, -1 / 4,  0.0],
                [-1 / 4,  -1 / 4,  0.0],
                [-5 / 12, -1 / 12, 0.0],
                [-5 / 12, -1 / 4,  0.0],
                [-5 / 12, -5 / 12, 0.0],
            ],
            "kweights" => fill(1 / 6, 6),
        ),
        # Set B: 5×5, n = 12 spin-resolved (model worst error 0.0147 e / 1.51 pp)
        "kB" => Dict{String,Any}(
            "label" => "(0//1,-1//5) + (0//1,-2//5) + (-1//5,0//1) + " *
                       "(-1//5,-1//5) + (-2//5,-1//5) + (-2//5,-2//5)",
            "kpoints" => [
                [0.0,    -1 / 5, 0.0],
                [0.0,    -2 / 5, 0.0],
                [-1 / 5,  0.0,   0.0],
                [-1 / 5, -1 / 5, 0.0],
                [-2 / 5, -1 / 5, 0.0],
                [-2 / 5, -2 / 5, 0.0],
            ],
            "kweights" => [1 / 9, 1 / 9, 1 / 9, 2 / 9, 2 / 9, 2 / 9],
        ),
    ),
    "c112" => Dict{String,Any}(
        # Set A: shifted 6×6, n = 2 spin-resolved (model worst error 0.044 e / 2.58 pp)
        "kA" => Dict{String,Any}(
            "label" => "(-5//12,-5//12)",
            "kpoints" => [[-5 / 12, -5 / 12, 0.0]],
            "kweights" => [1.0],
        ),
        # Set B: shifted 8×8, n = 2 spin-resolved (model worst error 0.038 e / 4.65 pp)
        "kB" => Dict{String,Any}(
            "label" => "(-7//16,-7//16)",
            "kpoints" => [[-7 / 16, -7 / 16, 0.0]],
            "kweights" => [1.0],
        ),
    ),
    "c126" => Dict{String,Any}(
        # Set A: kept for sizing table only (not executed in B5b)
        "kA" => Dict{String,Any}(
            "label" => "(-5//12,-1//4)",
            "kpoints" => [[-5 / 12, -1 / 4, 0.0]],
            "kweights" => [1.0],
        ),
    ),
)

const B5_MESHES = Dict(
    "k3x3x1"  => ([3, 3, 1], nothing),
    "k3x3x2"  => ([3, 3, 2], nothing),
    "k6x6x2"  => ([6, 6, 2], nothing),
    "k4x4x1s" => ([4, 4, 1], [1 // 2, 1 // 2, 0]),
    "k2x2x2s" => ([2, 2, 2], [1 // 2, 1 // 2, 0]),
)

# Zn sites in host fractional coordinates (all on the spin-up Cu sublattice).
const B5_SITES = Dict(
    "zn1" => [[0.0, 0.0, 0.0]],
    "zn3" => [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
)

b5_tsuffix(temperature) = "_t" * lpad(round(Int, 1000temperature), 3, '0')

function b5_id(cell, tag, kname, temperature=0.003; U=nothing, ecut=nothing)
    u_tag = isnothing(U) ? "" : "_U$(U)"
    e_tag = isnothing(ecut) ? "" : "_E$(ecut)"
    "$(cell)_$(tag)_$(kname)$(b5_tsuffix(temperature))$(u_tag)$(e_tag)"
end

"""Construct one B5 job dictionary; Zn cells always warm-start from their own twin."""
function b5_job(cell, tag, kname; temperature=0.003, U=nothing, ecut=nothing,
                warm="host", extra...)
    id = b5_id(cell, tag, kname, temperature; U, ecut)
    twin = b5_id(cell, "twin", kname, temperature; U, ecut)
    job = Dict{String,Any}(
        "id" => id,
        "cell" => cell,
        "zn" => tag != "twin",
        "tag" => tag,
        "temperature" => temperature,
        "phase" => "b5",
        "save_psi" => true,
        "print_rss" => true,
        "print_step_time" => true,
        "min_free_GiB" => 2.0,
        "verify_tol" => 5e-8,
        "warm" => tag == "twin" ? warm : "data/b5/scfres_" * twin * ".jld2",
        "kname" => kname,
        "twin_id" => twin,
    )
    tag == "twin" || (job["zn_sites"] = B5_SITES[tag])
    if haskey(B5_MESHES, kname)
        mesh, shift = B5_MESHES[kname]
        job["kgrid"] = mesh
        isnothing(shift) || (job["kshift"] = shift)
    else
        kset = B5_KSETS[cell][kname]
        job["kpoints"] = kset["kpoints"]
        job["kweights"] = kset["kweights"]
    end
    isnothing(U) || (job["U"] = U)
    isnothing(ecut) || (job["ecut"] = ecut)
    for (key, value) in extra
        job[String(key)] = value
    end
    job
end

function b5_pair(cell, kname; twin_warm="host", kwargs...)
    [
        b5_job(cell, "twin", kname; warm=twin_warm, kwargs...),
        b5_job(cell, "zn1", kname; kwargs...),
    ]
end

const C56_WARM = "data/b4/scfres_c56_twin_k2x2x2s_t003.jld2"
const C28_WARM_331 = "data/b2r/scfres_c28_twin_k3x3x1_t003.jld2"
const C28_WARM_332 = "data/b2r/warm_c28_twin_k3x3x2_t003.jld2"

"""Full Phase B5 job list (Phase 0 regression, B5a rows 1–7, and B5b)."""
function b5_jobs()
    jobs = Dict{String,Any}[
        Dict{String,Any}(
            "id" => "regress_i9_c28_twin_k3x3x1_t003", "cell" => "c28", "zn" => false,
            "kgrid" => [3, 3, 1], "temperature" => 0.003, "save_psi" => false,
            "warm" => C28_WARM_331, "print_rss" => true, "print_step_time" => true,
            "phase" => "b5", "tag" => "twin", "kname" => "k3x3x1",
        ),
    ]
    if haskey(B5_KSETS, "c56")
        append!(jobs, b5_pair("c56", "kA"; twin_warm=C56_WARM))
        if haskey(B5_KSETS["c56"], "kB")
            append!(jobs, b5_pair("c56", "kB"; twin_warm=C56_WARM))
        end
        twin_c56_kA = "data/b5/scfres_" * b5_id("c56", "twin", "kA") * ".jld2"
        append!(jobs, b5_pair("c56", "kA"; temperature=0.005, twin_warm=twin_c56_kA))
    end
    append!(jobs, b5_pair("c56", "k4x4x1s"; twin_warm=C56_WARM))
    push!(jobs, b5_job("c56", "zn3", "k4x4x1s"))
    append!(jobs, b5_pair("c28", "k6x6x2"; twin_warm=C28_WARM_332))
    append!(jobs, b5_pair("c28", "k3x3x1"; ecut=50, twin_warm="host"))
    for U in (5, 9)
        append!(jobs, b5_pair("c28", "k3x3x1"; U, twin_warm=C28_WARM_331))
    end
    for cell in ("c112", "c126")
        haskey(B5_KSETS, cell) || continue
        twin_kA = "data/b5/scfres_" * b5_id(cell, "twin", "kA") * ".jld2"
        append!(jobs, b5_pair(cell, "kA"; twin_warm="host"))
        if haskey(B5_KSETS[cell], "kB")
            append!(jobs, b5_pair(cell, "kB"; twin_warm=twin_kA))
        end
        append!(jobs, b5_pair(cell, "kA"; temperature=0.005, twin_warm=twin_kA))
    end
    jobs
end

function b5_find(id)
    hits = filter(job -> job["id"] == id, b5_jobs())
    isempty(hits) && error("unknown B5 job id: $id (see `b5/driver.jl list`)")
    only(hits)
end

"""Ordered execution chains for B5a (full, big, small) and B5b."""
function b5_chains()
    has_c56 = haskey(B5_KSETS, "c56")
    has_B(cell) = haskey(B5_KSETS, cell) && haskey(B5_KSETS[cell], "kB")
    c56_A = has_c56 ? [("c56", "kA", 0.003, nothing, nothing)] : []
    c56_B = has_B("c56") ? [("c56", "kB", 0.003, nothing, nothing)] : []
    c56_s5 = has_c56 ? [("c56", "kA", 0.005, nothing, nothing)] : []
    c28_dense = [("c28", "k6x6x2", 0.003, nothing, nothing)]
    c56_dir = [("c56", "k4x4x1s", 0.003, nothing, nothing)]
    small = [
        ("c28", "k3x3x1", 0.003, nothing, 50),
        ("c28", "k3x3x1", 0.003, 5, nothing),
        ("c28", "k3x3x1", 0.003, 9, nothing),
    ]
    c112_A = haskey(B5_KSETS, "c112") ? [("c112", "kA", 0.003, nothing, nothing)] : []
    c112_B = has_B("c112") ? [("c112", "kB", 0.003, nothing, nothing)] : []
    c112_s5 = haskey(B5_KSETS, "c112") ? [("c112", "kA", 0.005, nothing, nothing)] : []

    Dict(
        "b5a"          => vcat(c56_A, c56_B, c28_dense, small, c56_dir, c56_s5),
        "b5a-big"      => vcat(c56_A, c56_B, c28_dense, c56_dir, c56_s5),
        "b5a-small"    => small,
        "b5b"          => vcat(c112_A, c112_B),
        "b5b-smearing" => c112_s5,
    )
end
