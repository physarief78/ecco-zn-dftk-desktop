# Local real-space and orbital-projection analysis of a Zn-substituted supercell
# relative to its Zn-free twin at identical settings.
#
#   julia --threads=6 --project=env b2r/local_analysis.jl <zn_id> [<zn_id> ...]
#
# Shared helpers (`displacement`, `sphere_integrals`, `sphere_average`, `d_levels`,
# `electrostatic_potential`, `local_potential`) are also included by
# `b2r/alignment_b2r.jl` and `b4/series_analysis.jl`.

using DFTK
using JLD2
using LinearAlgebra
using Printf
using StaticArrays
using Statistics
using TOML

include(joinpath(@__DIR__, "common_b2r.jl"))

const B = ECCOB2R
const B1 = ECCOB1
const ANG = B1.BOHR2ANG  # Å per Bohr (exact CODATA via UnitfulAtomic)
const HA2EV = B1.HA2EV

# Non-overlapping atomic sphere radii (Å) at Cu–O2 = 1.954 Å and Eu–O1 = 2.295 Å.
const RADII = Dict(:Cu => 1.10, :Zn => 1.10, :RE => 1.40, :O1 => 0.80, :O2 => 0.80)

"""Extract cell name and smearing temperature from a B2-R id like `c28_zn_k3x3x2_t003`."""
function id_parts(id)
    m = match(r"(c\d+)_(?:zn|twin)_k\d+x\d+x\d+_t(\d+)$", id)
    (; name=m[1], temperature=parse(Int, m[2]) / 1000)
end

"""
    displacement(L::SMatrix{3,3}, p, p0)

Minimum-image Cartesian displacement (Bohr) from fractional position `p0` to `p`.
Wrapping each fractional component into `[-1/2, 1/2)` gives the nearest image for all
atomic spheres used here (`R ≤ 1.4 Å`, well below `c / 4 ≈ 3.0 Å`).
"""
@inline function displacement(L::SMatrix{3,3,Float64}, p, p0)
    δ = SVector{3,Float64}(p) - SVector{3,Float64}(p0)
    L * (δ - round.(δ))
end

@inline _wrap_frac(δ::Float64) = δ - round(δ)

"""
Exact periodic index range covering all 1D grid indices `i ∈ 1:n` whose wrapped fractional
displacement from `c` satisfies `|_wrap_frac((i - 1)/n - c)| ≤ Δ` without duplicates.
"""
@inline function _sphere_axis_range(c::Float64, Δ::Float64, n::Int)
    pad = Δ + 1e-12
    2 * pad >= 1.0 && return 0:(n - 1)
    lo = floor(Int, (c - pad) * n)
    hi = ceil(Int, (c + pad) * n)
    (hi - lo + 1 >= n) && return 0:(n - 1)
    lo:hi
end

@inline function _inv_lattice_row_norms(L::SMatrix{3,3,Float64})
    Linv = inv(L)
    (norm(SVector{3,Float64}(Linv[1, 1], Linv[1, 2], Linv[1, 3])),
     norm(SVector{3,Float64}(Linv[2, 1], Linv[2, 2], Linv[2, 3])),
     norm(SVector{3,Float64}(Linv[3, 1], Linv[3, 2], Linv[3, 3])))
end

"""Integrate total charge and collinear spin density inside each atom's sphere."""
function sphere_integrals(lattice, positions, species, ρ)
    @assert size(ρ, 4) == 2 "sphere_integrals requires collinear spin (size(ρ, 4) == 2)"
    n1, n2, n3 = size(ρ)[1:3]
    inv_n1, inv_n2, inv_n3 = 1.0 / n1, 1.0 / n2, 1.0 / n3
    L = SMatrix{3,3,Float64}(lattice)
    col1, col2, col3 = L[:, 1], L[:, 2], L[:, 3]
    rn1, rn2, rn3 = _inv_lattice_row_norms(L)
    dvol = abs(det(L)) / (n1 * n2 * n3)
    out = Vector{@NamedTuple{charge::Float64, moment::Float64}}(undef, length(positions))

    Threads.@threads for iatom in eachindex(positions)
        R_bohr = RADII[species[iatom]] / ANG
        R² = R_bohr^2
        c = SVector{3,Float64}(positions[iatom])
        c1, c2, c3 = c[1], c[2], c[3]
        r1 = _sphere_axis_range(c1, R_bohr * rn1, n1)
        r2 = _sphere_axis_range(c2, R_bohr * rn2, n2)
        r3 = _sphere_axis_range(c3, R_bohr * rn3, n3)
        charge = 0.0
        spin_moment = 0.0
        @inbounds for mk in r3
            k = mod(mk, n3) + 1
            d3 = col3 * _wrap_frac((k - 1) * inv_n3 - c3)
            for mj in r2
                j = mod(mj, n2) + 1
                d23 = d3 + col2 * _wrap_frac((j - 1) * inv_n2 - c2)
                for mi in r1
                    i = mod(mi, n1) + 1
                    d = d23 + col1 * _wrap_frac((i - 1) * inv_n1 - c1)
                    if dot(d, d) < R²
                        ρ_up = ρ[i, j, k, 1]
                        ρ_dn = ρ[i, j, k, 2]
                        charge += ρ_up + ρ_dn
                        spin_moment += ρ_up - ρ_dn
                    end
                end
            end
        end
        out[iatom] = (; charge=charge * dvol, moment=spin_moment * dvol)
    end
    out
end

"""Average a 3D real-space scalar field in the sphere of radius `R` (Å) around `p`."""
function sphere_average(lattice, p, R, field::AbstractArray{<:Real,3})
    n1, n2, n3 = size(field)
    inv_n1, inv_n2, inv_n3 = 1.0 / n1, 1.0 / n2, 1.0 / n3
    L = SMatrix{3,3,Float64}(lattice)
    col1, col2, col3 = L[:, 1], L[:, 2], L[:, 3]
    rn1, rn2, rn3 = _inv_lattice_row_norms(L)
    c = SVector{3,Float64}(p)
    c1, c2, c3 = c[1], c[2], c[3]
    R_bohr = R / ANG
    R² = R_bohr^2
    r1 = _sphere_axis_range(c1, R_bohr * rn1, n1)
    r2 = _sphere_axis_range(c2, R_bohr * rn2, n2)
    r3 = _sphere_axis_range(c3, R_bohr * rn3, n3)
    acc = 0.0
    n_pts = 0
    @inbounds for mk in r3
        k = mod(mk, n3) + 1
        d3 = col3 * _wrap_frac((k - 1) * inv_n3 - c3)
        for mj in r2
            j = mod(mj, n2) + 1
            d23 = d3 + col2 * _wrap_frac((j - 1) * inv_n2 - c2)
            for mi in r1
                i = mod(mi, n1) + 1
                d = d23 + col1 * _wrap_frac((i - 1) * inv_n1 - c1)
                if dot(d, d) < R²
                    acc += field[i, j, k]
                    n_pts += 1
                end
            end
        end
    end
    acc / n_pts
end

"""Average a 4D spin-resolved field in the sphere of radius `R` (Å) around `p`."""
function sphere_average(lattice, p, R, field::AbstractArray{<:Real,4})
    n1, n2, n3, n_spin = size(field)
    inv_n1, inv_n2, inv_n3 = 1.0 / n1, 1.0 / n2, 1.0 / n3
    L = SMatrix{3,3,Float64}(lattice)
    col1, col2, col3 = L[:, 1], L[:, 2], L[:, 3]
    rn1, rn2, rn3 = _inv_lattice_row_norms(L)
    c = SVector{3,Float64}(p)
    c1, c2, c3 = c[1], c[2], c[3]
    R_bohr = R / ANG
    R² = R_bohr^2
    r1 = _sphere_axis_range(c1, R_bohr * rn1, n1)
    r2 = _sphere_axis_range(c2, R_bohr * rn2, n2)
    r3 = _sphere_axis_range(c3, R_bohr * rn3, n3)
    acc = zeros(Float64, n_spin)
    n_pts = 0
    @inbounds for mk in r3
        k = mod(mk, n3) + 1
        d3 = col3 * _wrap_frac((k - 1) * inv_n3 - c3)
        for mj in r2
            j = mod(mj, n2) + 1
            d23 = d3 + col2 * _wrap_frac((j - 1) * inv_n2 - c2)
            for mi in r1
                i = mod(mi, n1) + 1
                d = d23 + col1 * _wrap_frac((i - 1) * inv_n1 - c1)
                if dot(d, d) < R²
                    for σ = 1:n_spin
                        acc[σ] += field[i, j, k, σ]
                    end
                    n_pts += 1
                end
            end
        end
    end
    acc ./ n_pts
end

"""
    d_levels(result, atoms)

Compute occupied `3d` orbital moments (count, energy centre, and RMS width in eV relative
to `εF`) for each atom index in `atoms`, for both the full `l = 2` shell and `d(x²−y²)`
(`m = 2`), per spin channel, using one shared set of Löwdin atomic-orbital projections.
"""
function d_levels(result, atoms)
    projections, labels = DFTK.atomic_orbital_projections(result.basis, result.ψ)
    basis = result.basis
    εF = result.εF
    map(atoms) do iatom
        sel_d = findall(l -> l.iatom == iatom && l.l == 2, labels)
        sel_x2y2 = findall(l -> l.iatom == iatom && l.l == 2 && l.m == 2, labels)
        out = Dict{String,Any}()
        for (tag, sel) in (("d", sel_d), ("dx2y2", sel_x2y2)), spin = 1:2
            w_sum = 0.0
            we_sum = 0.0
            we2_sum = 0.0
            for ik in DFTK.krange_spin(basis, spin)
                kw = basis.kweights[ik]
                occ = result.occupation[ik]
                eig = result.eigenvalues[ik]
                proj = projections[ik]
                @inbounds for ib in eachindex(occ, eig)
                    p_ib = 0.0
                    for ip in sel
                        p_ib += proj[ib, ip]
                    end
                    w = kw * occ[ib] * p_ib
                    ε = (eig[ib] - εF) * HA2EV
                    w_sum += w
                    we_sum += w * ε
                    we2_sum += w * ε * ε
                end
            end
            centre = we_sum / w_sum
            out["$(tag)_spin$(spin)_count"] = w_sum
            out["$(tag)_spin$(spin)_centre_eV"] = centre
            out["$(tag)_spin$(spin)_width_eV"] = sqrt(max(we2_sum / w_sum - centre^2, 0.0))
        end
        out
    end
end

d_level(result; iatom=1) = only(d_levels(result, [iatom]))

function _electrostatic_potential(basis, ρ)
    find_term(T) = only(filter(term -> term isa T, basis.terms))
    v_loc = find_term(DFTK.TermAtomicLocal).potential_values
    v_hartree = DFTK.ene_ops(find_term(DFTK.TermHartree), basis, nothing, nothing;
                             ρ).ops[1].potential
    v_loc .+ v_hartree
end

"""Electrostatic (`V_loc + V_H`) and total local (`V_loc + V_H + V_xc`) potentials (Ha)."""
function cell_potentials(cell, temperature, ρ, hubbard_n, fft_size)
    model = B.cell_model(cell; temperature)
    basis = PlaneWaveBasis(model; Ecut=B.R.ECUT, kgrid=[1, 1, 1], fft_size)
    electrostatic = _electrostatic_potential(basis, ρ)
    ham = energy_hamiltonian(basis, nothing, nothing; ρ, hubbard_n).ham
    v_total = DFTK.total_local_potential(ham)
    (; electrostatic, total=v_total, model)
end

"""Electrostatic potential `V_loc + V_H` (Ha) reusing `result.basis`."""
electrostatic_potential(result) = _electrostatic_potential(result.basis, result.ρ)
electrostatic_potential(cell, temperature, result) = electrostatic_potential(result)

"""Total local potential `V_loc + V_H + V_xc` (Ha) reusing `result.basis`."""
function local_potential(result)
    ham = energy_hamiltonian(result.basis, nothing, nothing;
                             ρ=result.ρ, hubbard_n=result.hubbard_n).ham
    DFTK.total_local_potential(ham)
end

function local_potential(cell, temperature, ρ, hubbard_n, fft_size)
    cell_potentials(cell, temperature, ρ, hubbard_n, fft_size).total
end

function _write_spin_plane_map_slices(path, lattice, m_twin_slice, m_zn_slice, fft_size)
    per_A3 = 1 / ANG^3
    L = SMatrix{3,3,Float64}(lattice)
    inv_n1, inv_n2 = 1.0 / fft_size[1], 1.0 / fft_size[2]
    open(path, "w") do io
        println(io, "f1,f2,x_A,y_A,m_twin_muB_A3,m_zn_muB_A3,dm_muB_A3")
        @inbounds for j = 1:fft_size[2], i = 1:fft_size[1]
            f1 = (i - 1) * inv_n1
            f2 = (j - 1) * inv_n2
            r = L * SVector(f1, f2, 0.0) * ANG
            mt = m_twin_slice[i, j] * per_A3
            mz = m_zn_slice[i, j] * per_A3
            println(io, f1, ',', f2, ',', r[1], ',', r[2], ',',
                    mt, ',', mz, ',', mz - mt)
        end
    end
end

function _write_spin_plane_map(path, lattice, ρ_twin, ρ_zn, fft_size)
    _write_spin_plane_map_slices(path, lattice,
                                 @view(spin_density(ρ_twin)[:, :, 1]),
                                 @view(spin_density(ρ_zn)[:, :, 1]), fft_size)
end

function _write_b2r_local_csv(path, lattice, positions, cells, distances, sph, hubbard_fn)
    open(path, "w") do io
        println(io, "atom,species_twin,species_zn,x_A,y_A,z_A,distance_A," *
                    "q_twin,q_zn,dq,m_twin,m_zn,dm,hubbard_m_twin,hubbard_m_zn")
        for iatom in eachindex(positions)
            r = lattice * positions[iatom] .* ANG
            st, sz = sph.twin[iatom], sph.zn[iatom]
            println(io, join((iatom, cells.twin.species[iatom], cells.zn.species[iatom],
                              r..., distances[iatom], st.charge, sz.charge,
                              sz.charge - st.charge, st.moment, sz.moment,
                              sz.moment - st.moment, hubbard_fn(:twin, iatom),
                              hubbard_fn(:zn, iatom)), ','))
        end
    end
end

function _summarize_cu_shells(cu_sites_zn, distances, sph, hubbard_fn)
    shells = sort(unique(round.(distances[cu_sites_zn]; digits=2)))
    shell_rows = Dict{String,Any}()
    for (idx, d) in enumerate(shells)
        members = [i for i in cu_sites_zn if round(distances[i]; digits=2) == d]
        twin_abs = mean(abs(hubbard_fn(:twin, i)) for i in members)
        zn_abs = mean(abs(hubbard_fn(:zn, i)) for i in members)
        shell_rows["shell$idx"] = Dict(
            "distance_A" => d,
            "n_Cu" => length(members),
            "abs_moment_twin_muB" => twin_abs,
            "abs_moment_zn_muB" => zn_abs,
            "change_muB" => zn_abs - twin_abs,
            "dq_sphere_e" => mean(sph.zn[i].charge - sph.twin[i].charge for i in members),
        )
    end
    (; shells, shell_rows)
end

function _print_b2r_card(zn_id, M, sph, dl, card, shells, shell_rows)
    @printf("CARD %s: net M(Zn cell) = %.4f μB; Zn sphere m = %.4f μB, \
            q = %.3f e (Cu in twin %.3f e); ",
            zn_id, M.zn, sph.zn[1].moment, sph.zn[1].charge, sph.twin[1].charge)
    @printf("Zn 3d occupied centre %.2f / %.2f eV (spin 1/2), count %.3f / %.3f; \
            Cu 3d (twin) centre %.2f / %.2f eV; ",
            dl.zn["d_spin1_centre_eV"], dl.zn["d_spin2_centre_eV"],
            dl.zn["d_spin1_count"], dl.zn["d_spin2_count"],
            dl.twin["d_spin1_centre_eV"], dl.twin["d_spin2_centre_eV"])
    @printf("site V − εF change %.3f eV\n",
            card["site_local_potential_minus_EF_eV"]["difference"])
    for (idx, d) in enumerate(shells)
        row = shell_rows["shell$idx"]
        @printf("  shell %d (%.2f Å, %d Cu): |m| %.4f -> %.4f μB (%+.4f), Δq %+.4f e\n",
                idx, d, row["n_Cu"], row["abs_moment_twin_muB"],
                row["abs_moment_zn_muB"], row["change_muB"], row["dq_sphere_e"])
    end
    flush(stdout)
end

function analyse(zn_id)
    twin_id = replace(zn_id, "_zn_" => "_twin_")
    parts = id_parts(zn_id)
    cells = (; twin=B.build_cell(parts.name; zn=false),
             zn=B.build_cell(parts.name; zn=true))
    lattice, positions = cells.zn.lattice, cells.zn.positions

    # Load twin first, extract observables, release before loading Zn to halve peak RAM.
    res_twin = load_scfres(joinpath(B.DATA, "scfres_" * twin_id * ".jld2");
                           skip_hamiltonian=true)
    fft_size = res_twin.basis.fft_size
    sph_twin = sphere_integrals(lattice, positions, cells.twin.species, res_twin.ρ)
    hub_twin = B1.copper_moments(res_twin)
    m_plane_twin = spin_density(res_twin.ρ)[:, :, 1]
    dl_twin = d_level(res_twin)
    v_site_twin = sphere_average(lattice, positions[1], RADII[:Cu], local_potential(res_twin))
    M_twin = sum(spin_density(res_twin.ρ)) * res_twin.basis.dvol
    M_abs_twin = sum(abs, spin_density(res_twin.ρ)) * res_twin.basis.dvol
    E_twin = res_twin.energies.total
    εF_twin = res_twin.εF
    res_twin = nothing
    GC.gc()

    res_zn = load_scfres(joinpath(B.DATA, "scfres_" * zn_id * ".jld2");
                         skip_hamiltonian=true)
    @assert res_zn.basis.fft_size == fft_size
    sph_zn = sphere_integrals(lattice, positions, cells.zn.species, res_zn.ρ)
    hub_zn = B1.copper_moments(res_zn)
    m_plane_zn = spin_density(res_zn.ρ)[:, :, 1]
    dl_zn = d_level(res_zn)
    v_site_zn = sphere_average(lattice, positions[1], RADII[:Cu], local_potential(res_zn))
    M_zn = sum(spin_density(res_zn.ρ)) * res_zn.basis.dvol
    M_abs_zn = sum(abs, spin_density(res_zn.ρ)) * res_zn.basis.dvol
    E_zn = res_zn.energies.total
    εF_zn = res_zn.εF
    res_zn = nothing

    sph = (; twin=sph_twin, zn=sph_zn)
    hub = (; twin=hub_twin, zn=hub_zn)
    dl = (; twin=dl_twin, zn=dl_zn)
    M = (; twin=M_twin, zn=M_zn)
    M_abs = (; twin=M_abs_twin, zn=M_abs_zn)
    cu_sites = (; twin=findall(==(:Cu), cells.twin.species),
                zn=findall(==(:Cu), cells.zn.species))
    function hubbard_moment(key, iatom)
        idx = findfirst(==(iatom), getfield(cu_sites, key))
        isnothing(idx) ? NaN : getfield(hub, key)[idx].moment
    end

    L = SMatrix{3,3,Float64}(lattice)
    distances = [norm(displacement(L, positions[i], positions[1])) * ANG
                 for i in eachindex(positions)]
    _write_b2r_local_csv(joinpath(B.RESULTS, "local_" * zn_id * ".csv"),
                         lattice, positions, cells, distances, sph, hubbard_moment)
    _write_spin_plane_map_slices(joinpath(B.RESULTS, "dmap_" * zn_id * ".csv"),
                                 lattice, m_plane_twin, m_plane_zn, fft_size)

    (; shells, shell_rows) = _summarize_cu_shells(cu_sites.zn, distances, sph,
                                                  hubbard_moment)
    o2_first = filter(i -> distances[i] < 2.0, findall(==(:O2), cells.zn.species))

    card = Dict{String,Any}(
        "zn_id" => zn_id, "twin_id" => twin_id,
        "E_zn_Ha" => E_zn, "E_twin_Ha" => E_twin,
        "EF_zn_eV_minus_EF_twin_eV" => (εF_zn - εF_twin) * HA2EV,
        "net_moment_zn_cell_muB" => M.zn, "net_moment_twin_cell_muB" => M.twin,
        "abs_moment_zn_cell_muB" => M_abs.zn, "abs_moment_twin_cell_muB" => M_abs.twin,
        "site_sphere_moment_zn_muB" => sph.zn[1].moment,
        "site_sphere_moment_twin_muB" => sph.twin[1].moment,
        "site_sphere_charge_zn_e" => sph.zn[1].charge,
        "site_sphere_charge_twin_e" => sph.twin[1].charge,
        "first_shell_O2_dq_e" => mean(sph.zn[i].charge - sph.twin[i].charge
                                      for i in o2_first),
        "first_shell_O2_count" => length(o2_first),
        "site_local_potential_minus_EF_eV" => Dict(
            "zn" => (mean(v_site_zn) - εF_zn) * HA2EV,
            "twin" => (mean(v_site_twin) - εF_twin) * HA2EV,
            "difference" => ((mean(v_site_zn) - εF_zn) -
                             (mean(v_site_twin) - εF_twin)) * HA2EV,
        ),
        "site_d_level" => Dict("zn" => dl.zn, "twin" => dl.twin),
        "Cu_shells" => shell_rows,
        "lattice_vectors_A" => [collect(lattice[:, i] .* ANG) for i = 1:3],
        "sphere_radii_A" => Dict(String(k) => v for (k, v) in RADII),
    )
    open(io -> TOML.print(io, card), joinpath(B.RESULTS, "card_" * zn_id * ".toml"), "w")
    _print_b2r_card(zn_id, M, sph, dl, card, shells, shell_rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    for id in ARGS
        analyse(id)
    end
    println("LOCAL_ANALYSIS_DONE")
end
