# B5 sizing (no basis, no SCF): cell checks, Zn–Zn spacing, surviving symmetries,
# irreducible k-points, and predicted peak RSS:
#   peak ≈ 1.2 × [2.0 + 0.19 n (n_atoms / 14)² (Ecut / 40)^1.5] GB.
#   julia --startup-file=no --project=env_i9 b5/sizing_b5.jl

using DFTK
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))
include(joinpath(@__DIR__, "cells_b5.jl"))

const B = ECCOB2R
const ANG = ECCOB1.BOHR2ANG
const OUT = joinpath(B.PROJECT, "results", "b5")
mkpath(OUT)

"""Shortest Cartesian distance (Å) between any two Zn sites (periodic images included)."""
function zn_spacing(cell)
    isempty(cell.zn_index) && return NaN
    best = Inf
    for i in cell.zn_index, j in cell.zn_index, t in Iterators.product(-2:2, -2:2, -2:2)
        (i == j && all(iszero, t)) && continue
        δ = cell.positions[j] .+ collect(t) .- cell.positions[i]
        best = min(best, norm(cell.lattice * δ))
    end
    best * ANG
end

"""Predicted peak RSS (GB) for `n` spin-resolved k-points."""
peak_GB(n, n_atoms, ecut) = 1.2 * (2.0 + 0.19 * n * (n_atoms / 14)^2 * (ecut / 40)^1.5)

function sizing_rows()
    header = "id,cell,tag,kname,temperature_Ha,U_eV,Ecut_Ha,atoms,N,zn_percent," *
             "M_seed,zn_spacing_A,fft,nsym_model,nsym_used,nk_irreducible," *
             "nk_spin_resolved,peak_GB"
    rows = [header]
    fft_cache = Dict{Tuple{String,Int},Any}()
    for job in b5_jobs()
        cell = B.build_cell(job["cell"]; zn=job["zn"],
                            zn_sites=get(job, "zn_sites", nothing))
        model = B.cell_model(cell; temperature=job["temperature"], U=B.job_U(job))
        ecut = B.job_ecut(job)
        fft_size = get!(() -> B.twin_fft_size(job["cell"]; ecut),
                        fft_cache, (job["cell"], ecut))
        kgrid = B.kgrid_of(job)
        kgrid isa AbstractVector && (kgrid = MonkhorstPack(kgrid))
        symmetries = DFTK.symmetries_preserving_kgrid(
            DFTK.symmetries_preserving_rgrid(model.symmetries, fft_size), kgrid)
        nk = length(DFTK.irreducible_kcoords(kgrid, symmetries).kcoords)
        n_atoms = length(cell.species)
        n_cu = count(in((:Cu, :Zn)), cell.species)
        push!(rows, join([
            job["id"], job["cell"], job["tag"], job["kname"], job["temperature"],
            B.job_U(job), ecut, n_atoms, model.n_electrons,
            100 * length(cell.zn_index) / n_cu, sum(cell.moments),
            round(zn_spacing(cell); digits=3), join(fft_size, 'x'),
            length(model.symmetries), length(symmetries), nk, 2nk,
            round(peak_GB(2nk, n_atoms, ecut); digits=1),
        ], ','))
        println(last(rows))
        flush(stdout)
    end
    rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    rows = sizing_rows()
    write(joinpath(OUT, "sizing.csv"), join(rows, '\n') * '\n')
    println("B5_SIZING_DONE ", joinpath(OUT, "sizing.csv"))
end
