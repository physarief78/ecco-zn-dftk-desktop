# B4 cells, meshes, and job definitions shared by `sizing_b4.jl` and `series_analysis.jl`.
# Zn sites are host fractional coordinates: integer vectors are spin-up Cu, while the
# spin-down Cu is at `(1/2, 1/2, 0)` (= `(a, 0, 0)`).

const B4_CELL = "c56"
const B4_TAGS = ["twin", "zn1", "zn2", "zn3"]

const B4_SITES = Dict(
    "twin" => Vector{Float64}[],
    "zn1"  => [[0.0, 0.0, 0.0]],
    "zn2"  => [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
    "zn3"  => [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    # Nearest-neighbour opposite-sublattice pair
    "zn2p" => [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
)

const B4_MESHES = Dict(
    "k2x2x1"  => ([2, 2, 1], nothing),
    "k2x2x1s" => ([2, 2, 1], [1 // 2, 1 // 2, 0]),
    "k2x2x2s" => ([2, 2, 2], [1 // 2, 1 // 2, 0]),
    "k2x2x1sx" => ([2, 2, 1], [1 // 2, 0, 0]),
    "k4x4x1s" => ([4, 4, 1], [1 // 2, 1 // 2, 0]),
)

function b4_id(tag, mesh, temperature)
    "c56_$(tag)_$(mesh)_t" * lpad(round(Int, 1000temperature), 3, '0')
end

"""
    b4_job(tag, mesh, temperature=0.003; extra...)

Job dictionary for a B4 56-atom supercell run. `verify_tol = 5e-8` reflects the ordinary
DFTK SCF first-step criterion on the 56-atom joint fixed point.
"""
function b4_job(tag, mesh, temperature=0.003; extra...)
    kgrid, kshift = B4_MESHES[mesh]
    twin_path = "data/b4/scfres_" * b4_id("twin", mesh, temperature) * ".jld2"
    job = Dict{String,Any}(
        "id" => b4_id(tag, mesh, temperature),
        "cell" => B4_CELL,
        "zn" => tag != "twin",
        "kgrid" => kgrid,
        "temperature" => temperature,
        "save_psi" => true,
        "phase" => "b4",
        "print_rss" => true,
        "tag" => tag,
        "verify_tol" => 5e-8,
        "warm" => tag == "twin" ? "host" : twin_path,
    )
    tag == "twin" || (job["zn_sites"] = B4_SITES[tag])
    isnothing(kshift) || (job["kshift"] = kshift)
    for (key, value) in extra
        job[String(key)] = value
    end
    job
end

const B4_JOBS = vcat(
    [b4_job(tag, "k2x2x2s") for tag in B4_TAGS],
    [b4_job(tag, "k2x2x1s") for tag in B4_TAGS],
    [b4_job(tag, "k2x2x1sx") for tag in ("twin", "zn1")],
    [b4_job(tag, "k4x4x1s") for tag in ("twin", "zn1")],
    [b4_job("zn2p", "k2x2x2s")],
    [b4_job(tag, "k2x2x2s", 0.005) for tag in B4_TAGS],
)

"""Parse `(; tag, mesh, temperature)` from a B4 job id."""
function b4_parts(id)
    m = match(r"^c56_(twin|zn\d+p?)_(k\d+x\d+x\d+s?x?)_t(\d+)$", id)
    isnothing(m) && error("not a B4 id: $id")
    (; tag=String(m[1]), mesh=String(m[2]), temperature=parse(Int, m[3]) / 1000)
end
