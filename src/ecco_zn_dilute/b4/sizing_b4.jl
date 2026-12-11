# B4 sizing (no basis, no SCF): cell checks, Zn–Zn spacing, surviving symmetries,
# irreducible k-points, and low/high RAM estimates fitted to accepted B2-R runs.
#   julia --startup-file=no --project=env b4/sizing_b4.jl

using DFTK
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))
include(joinpath(@__DIR__, "cells_b4.jl"))

const B = ECCOB2R
const ANG = ECCOB1.BOHR2ANG
const OUT = joinpath(B.PROJECT, "results", "b4")
mkpath(OUT)

"""Shortest Cartesian distance (Å) between any two Zn atoms (periodic images included)."""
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

function main()
    fft_size = B.twin_fft_size(B4_CELL)
    header = "cell,tag,zn_percent,mesh,kshift,atoms,N,M_seed,n_zn,zn_spacing_A,fft," *
             "nsym_model,nsym_used,nk_full,nk_irreducible,nk_spin_resolved," *
             "ram_low_GB,ram_high_GB"
    rows = [header]

    for tag in [B4_TAGS; "zn2p"]
        sites = tag == "twin" ? nothing : B4_SITES[tag]
        cell = B.build_cell(B4_CELL; zn=(tag != "twin"), zn_sites=sites)
        model = B.cell_model(cell)
        n_atoms = length(cell.species)
        n_cu = count(in((:Cu, :Zn)), cell.species)
        scale = (n_atoms / 14)^2

        for name in ("k2x2x1", "k2x2x1s", "k2x2x2s", "k2x2x1sx", "k4x4x1s")
            mesh, shift = B4_MESHES[name]
            kgrid = isnothing(shift) ? MonkhorstPack(mesh) :
                                       MonkhorstPack(mesh; kshift=shift)
            symmetries = DFTK.symmetries_preserving_kgrid(
                DFTK.symmetries_preserving_rgrid(model.symmetries, fft_size), kgrid)
            nk = length(DFTK.irreducible_kcoords(kgrid, symmetries).kcoords)
            shift_str = isnothing(shift) ? "0 0 0" : join(string.(shift), ' ')
            spacing_str = isempty(cell.zn_index) ? "" : round(zn_spacing(cell); digits=3)
            push!(rows, join([
                B4_CELL, tag, 100 * length(cell.zn_index) / n_cu, name, shift_str,
                n_atoms, model.n_electrons, sum(cell.moments), length(cell.zn_index),
                spacing_str, join(fft_size, 'x'), length(model.symmetries),
                length(symmetries), prod(mesh), nk, 2nk,
                round(3.2 + 0.134 * 2nk * scale; digits=1),
                round(2.0 + 0.19 * 2nk * scale; digits=1),
            ], ','))
            println(last(rows))
            flush(stdout)
        end
    end

    write(joinpath(OUT, "sizing.csv"), join(rows, '\n') * '\n')
    println("B4_SIZING_DONE")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
