# Electrostatic potential alignment of a Zn-substituted supercell to its Zn-free twin.
#
# DFTK zeroes the G = 0 component of both the local pseudopotential and the Hartree
# potential (non-Coulomb G = 0 terms Σ α/Ω enter only the energy via `PspCorrection`).
# This script reads the relative electrostatic offset from atomic spheres in the remote
# RE₂O₂ layer (RE and O1), where sphere charges change by ≤ 0.002 e, and compares against
# the analytical G = 0 shift `-(α_Zn - α_Cu) / Ω`.
#
#   julia --threads=6 --project=env b2r/alignment_b2r.jl <zn_id> [<zn_id> ...]

include(joinpath(@__DIR__, "local_analysis.jl"))

function _aligned_potentials(cell, temperature, result)
    pot = cell_potentials(cell, temperature, result.ρ, result.hubbard_n,
                          result.basis.fft_size)
    total_spin_avg = dropdims(mean(pot.total; dims=4); dims=4)
    (; electrostatic=pot.electrostatic, total=total_spin_avg, pot.model)
end

function align(zn_id)
    twin_id = replace(zn_id, "_zn_" => "_twin_")
    m = match(r"(c\d+)_zn_k\d+x\d+x\d+_t(\d+)$", zn_id)
    temperature = parse(Int, m[2]) / 1000
    cells = (; twin=B.build_cell(m[1]; zn=false), zn=B.build_cell(m[1]; zn=true))
    potentials = map((; twin=twin_id, zn=zn_id), cells) do id, cell
        result = load_scfres(joinpath(B.DATA, "scfres_" * id * ".jld2");
                             skip_hamiltonian=true)
        _aligned_potentials(cell, temperature, result)
    end

    lattice = cells.zn.lattice
    positions = cells.zn.positions
    species = cells.twin.species
    L = SMatrix{3,3}(lattice)
    distances = [norm(displacement(L, pos, positions[1])) * ANG for pos in positions]
    avg_eV(field, iatom) =
        sphere_average(lattice, positions[iatom], RADII[species[iatom]], field) * HA2EV

    rows = ["atom,species_twin,species_zn,distance_A," *
            "Ves_twin_eV,Ves_zn_eV,dVes_eV,Vtot_twin_eV,Vtot_zn_eV,dVtot_eV"]
    Δv_es = zeros(length(positions))
    Δv_tot = zeros(length(positions))
    for iatom in eachindex(positions)
        es = map(v -> avg_eV(v.electrostatic, iatom), potentials)
        tot = map(v -> avg_eV(v.total, iatom), potentials)
        Δv_es[iatom] = es.zn - es.twin
        Δv_tot[iatom] = tot.zn - tot.twin
        push!(rows, join([iatom, species[iatom], cells.zn.species[iatom],
                          distances[iatom], es.twin, es.zn, Δv_es[iatom],
                          tot.twin, tot.zn, Δv_tot[iatom]], ','))
    end
    write(joinpath(B.RESULTS, "alignment_" * zn_id * ".csv"), join(rows, '\n') * '\n')

    println("ALIGNMENT ", zn_id, ": sphere averages, Zn cell − twin (eV)")
    shells = sort(unique(zip(species, round.(distances; digits=2))); by=last)
    for (sp, d) in shells
        members = findall(i -> species[i] == sp && round(distances[i]; digits=2) == d,
                          eachindex(distances))
        @printf("  %-3s %5.2f Å (%d): ΔV_es %+.4f, ΔV_total %+.4f\n",
                sp, d, length(members), mean(Δv_es[members]), mean(Δv_tot[members]))
    end

    layer = findall(in((:RE, :O1)), species)
    α_corr(model) = DFTK.eval_psp_energy_correction(Float64, model.atoms[1])
    g0_shift = -(α_corr(potentials.zn.model) - α_corr(potentials.twin.model)) /
               potentials.zn.model.unit_cell_volume * HA2EV
    @printf("  RE2O2 layer (%d atoms): ΔV_es %+.4f (atoms %+.4f … %+.4f), \
            ΔV_total %+.4f\n",
            length(layer), mean(Δv_es[layer]), extrema(Δv_es[layer])...,
            mean(Δv_tot[layer]))
    @printf("  −(α_Zn − α_Cu)/Ω = %+.4f\n", g0_shift)
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    for id in ARGS
        align(id)
    end
    println("ALIGNMENT_DONE")
end
