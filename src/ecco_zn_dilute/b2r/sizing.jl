# B2-R sizing (no basis, no SCF): cell geometry checks, surviving symmetries,
# irreducible k-points, and RAM estimate `3 + 0.13 n_k (n_atoms / 14)²` GB.
#   julia --project=env b2r/sizing.jl

using DFTK
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "common_b2r.jl"))

const B = ECCOB2R
const ANG = ECCOB1.BOHR2ANG

function nearest_distance_ang(cell, iatom, species)
    best = Inf
    for j in findall(==(species), cell.species), t in Iterators.product(-1:1, -1:1, -1:1)
        δ = cell.positions[j] .+ collect(t) .- cell.positions[iatom]
        best = min(best, norm(cell.lattice * δ))
    end
    best * ANG
end

function main()
    header = "cell,zn,mesh,atoms,N,M_seed,d_site0_O2_A,d_Eu_O1_A,fft," *
             "nsym_model,nsym_used,nk_irreducible,nk_spin_resolved,ram_estimate_GB"
    rows = [header]
    specs = (
        ("c28", [2, 2, 2]), ("c28", [3, 3, 2]), ("c28", [4, 4, 2]), ("c28", [6, 6, 2]),
        ("c56", [1, 1, 1]), ("c56", [1, 1, 2]), ("c56", [2, 2, 1]), ("c56", [2, 2, 2]),
    )
    for (name, mesh) in specs, zn in (false, true)
        cell = B.build_cell(name; zn)
        model = B.cell_model(cell)
        kgrid = MonkhorstPack(mesh)
        denominators = [denominator(rationalize(s.w[i]; tol=DFTK.SYMMETRY_TOLERANCE))
                        for s in model.symmetries for i = 1:3]
        fft_size = DFTK.compute_fft_size(model, B.R.ECUT, kgrid; supersampling=2,
                                         factors=intersect((2, 3, 4, 6), denominators))
        symmetries = DFTK.symmetries_preserving_kgrid(
            DFTK.symmetries_preserving_rgrid(model.symmetries, fft_size), kgrid)
        nk = length(DFTK.irreducible_kcoords(kgrid, symmetries).kcoords)
        n_atoms = length(cell.species)
        ram_gb = 3 + 0.13 * 2nk * (n_atoms / 14)^2
        re_atom = findfirst(==(:RE), cell.species)
        push!(rows, join([name, zn, join(mesh, 'x'), n_atoms, model.n_electrons,
                          sum(cell.moments),
                          round(nearest_distance_ang(cell, 1, :O2); digits=4),
                          round(nearest_distance_ang(cell, re_atom, :O1); digits=4),
                          join(fft_size, 'x'), length(model.symmetries),
                          length(symmetries), nk, 2nk, round(ram_gb; digits=1)], ','))
        println(last(rows))
        flush(stdout)
    end
    write(joinpath(B.RESULTS, "sizing.csv"), join(rows, '\n') * '\n')
    println("B2R_SIZING_DONE")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
