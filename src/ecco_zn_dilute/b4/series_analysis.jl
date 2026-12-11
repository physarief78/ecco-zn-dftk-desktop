# Multi-Zn supercell analysis (B4 & B5): compare one Zn cell against its Zn-free twin at
# identical FFT grid and k-sampling.
#
#   julia --startup-file=no --threads=6 --project=env b4/series_analysis.jl <zn_id> [...]
#   julia --startup-file=no --project=env b4/series_analysis.jl table <mesh> <t_tag>

using DelimitedFiles

include(joinpath(@__DIR__, "..", "b2r", "local_analysis.jl"))
include(joinpath(@__DIR__, "cells_b4.jl"))

const DATA4 = joinpath(B.PROJECT, "data", "b4")
const RES4 = joinpath(B.PROJECT, "results", "b4")
mkpath(RES4)

"""Number of atoms in `others` (including periodic images) at distance `d ± 0.05 Å`."""
function neighbours(cell, iatom, others, d)
    L = cell.lattice
    count(Iterators.product(others, -2:2, -2:2, -1:1)) do (j, t1, t2, t3)
        r = norm(L * (cell.positions[j] .+ [t1, t2, t3] .- cell.positions[iatom])) * ANG
        abs(r - d) < 0.05
    end
end

"""Spin-count-weighted occupied 3d band centre (eV relative to `εF`)."""
function d_centre(d)
    (d["d_spin1_centre_eV"] * d["d_spin1_count"] +
     d["d_spin2_centre_eV"] * d["d_spin2_count"]) /
        (d["d_spin1_count"] + d["d_spin2_count"])
end

"""Per-spin electron count, HOMO, and LUMO (eV from `εF`) across the SCF k-points."""
function spin_channels(result)
    basis = result.basis
    map(1:2) do spin
        n_elec = 0.0
        homo = -Inf
        lumo = Inf
        for ik in DFTK.krange_spin(basis, spin)
            occ = result.occupation[ik]
            ε = (result.eigenvalues[ik] .- result.εF) .* HA2EV
            n_elec += basis.kweights[ik] * sum(occ)
            max_occ = maximum(occ)
            for (f, e) in zip(occ, ε)
                if f > max_occ / 2
                    homo = max(homo, e)
                else
                    lumo = min(lumo, e)
                end
            end
        end
        (; electrons=n_elec, homo_eV=homo, lumo_eV=lumo)
    end
end

function _classify_atoms(cells, zn_atoms)
    a_ang = cells.zn.a * ANG
    sp_twin = cells.twin.species
    sp_zn = cells.zn.species
    map(eachindex(cells.zn.positions)) do iatom
        if sp_twin[iatom] == :Cu
            sub = cells.twin.moments[iatom] > 0 ? "up" : "dn"
            if sp_zn[iatom] == :Zn
                return "Zn"
            end
            n_nn = neighbours(cells.zn, iatom, zn_atoms, a_ang)
            n_nnn = neighbours(cells.zn, iatom, zn_atoms, sqrt(2) * a_ang)
            n_3rd = neighbours(cells.zn, iatom, zn_atoms, 2a_ang)
            return @sprintf("Cu_%s_nn%d_nnn%d_3rd%d", sub, n_nn, n_nnn, n_3rd)
        elseif sp_twin[iatom] == :O2
            return @sprintf("O2_zn%d", neighbours(cells.zn, iatom, zn_atoms, a_ang / 2))
        else
            return String(sp_twin[iatom])
        end
    end
end

function _write_local_csv(path, lattice, positions, sp, labels, sph, hubbard_fn)
    rows = ["atom,species_twin,species_zn,class,x_A,y_A,z_A," *
            "q_twin,q_zn,dq,m_twin,m_zn,dm,hubbard_m_twin,hubbard_m_zn"]
    for iatom in eachindex(positions)
        r = lattice * positions[iatom] .* ANG
        st, sz = sph.twin[iatom], sph.zn[iatom]
        push!(rows, join([
            iatom, sp.twin[iatom], sp.zn[iatom], labels[iatom], r...,
            st.charge, sz.charge, sz.charge - st.charge,
            st.moment, sz.moment, sz.moment - st.moment,
            hubbard_fn(:twin, iatom), hubbard_fn(:zn, iatom),
        ], ','))
    end
    write(path, join(rows, '\n') * '\n')
end

function _summarize_classes(labels, sph, hubbard_fn)
    classes = Dict{String,Any}()
    class_names = sort(unique(filter(l -> startswith(l, "Cu_") || startswith(l, "O2_"),
                                     labels)))
    for name in class_names
        members = findall(==(name), labels)
        entry = Dict{String,Any}(
            "n_atoms" => length(members),
            "sphere_moment_twin_muB" => mean(sph.twin[i].moment for i in members),
            "sphere_moment_zn_muB" => mean(sph.zn[i].moment for i in members),
            "abs_sphere_moment_change_muB" => mean(
                abs(sph.zn[i].moment) - abs(sph.twin[i].moment) for i in members),
            "dq_sphere_e" => mean(sph.zn[i].charge - sph.twin[i].charge for i in members),
        )
        if startswith(name, "Cu_")
            entry["abs_moment_twin_muB"] = mean(abs(hubbard_fn(:twin, i)) for i in members)
            entry["abs_moment_zn_muB"] = mean(abs(hubbard_fn(:zn, i)) for i in members)
            entry["change_muB"] = entry["abs_moment_zn_muB"] - entry["abs_moment_twin_muB"]
        end
        classes[name] = entry
    end
    classes
end

function _summarize_zn_and_cu_levels(lattice, positions, sp, sph, zn_atoms, cu_sites,
                                     labels, dall_zn, dall_twin, Δv_layer, ef)
    d_zn = dall_zn[1:length(zn_atoms)]
    d_twin_sub = [dall_twin[i] for i in zn_atoms]
    d_cu_zn = dall_zn[length(zn_atoms) + 1:end]
    offset = mean(Δv_layer)

    zn_sites = map(enumerate(zn_atoms)) do (k, iatom)
        zn_lvl = d_centre(d_zn[k]) + ef.zn
        cu_lvl = d_centre(d_twin_sub[k]) + ef.twin
        Dict{String,Any}(
            "atom" => iatom,
            "position_A" => collect(lattice * positions[iatom] .* ANG),
            "sphere_moment_muB" => sph.zn[iatom].moment,
            "sphere_moment_twin_Cu_muB" => sph.twin[iatom].moment,
            "dq_sphere_e" => sph.zn[iatom].charge - sph.twin[iatom].charge,
            "d_count" => d_zn[k]["d_spin1_count"] + d_zn[k]["d_spin2_count"],
            "dx2y2_count" => d_zn[k]["dx2y2_spin1_count"] + d_zn[k]["dx2y2_spin2_count"],
            "dx2y2_count_twin_Cu" => d_twin_sub[k]["dx2y2_spin1_count"] +
                                     d_twin_sub[k]["dx2y2_spin2_count"],
            "d_centre_from_EF_eV" => d_centre(d_zn[k]),
            "d_width_eV" => (d_zn[k]["d_spin1_width_eV"] +
                             d_zn[k]["d_spin2_width_eV"]) / 2,
            "level_eV" => zn_lvl,
            "level_twin_Cu_eV" => cu_lvl,
            "Zn_minus_Cu_level_eV" => zn_lvl - cu_lvl,
            "Zn_minus_Cu_level_aligned_eV" => zn_lvl - cu_lvl - offset,
            "d_levels" => d_zn[k],
            "d_levels_twin_Cu" => d_twin_sub[k],
        )
    end

    cu_levels = Dict{String,Any}()
    for cls in sort(unique(labels[cu_sites.zn]))
        members = [k for (k, iatom) in enumerate(cu_sites.zn) if labels[iatom] == cls]
        cu_levels[cls] = mean(d_centre(d_cu_zn[k]) for k in members) + ef.zn - offset
    end
    cu_twin_level = mean(d_centre(dall_twin[i]) for i in cu_sites.twin) + ef.twin

    (; zn_sites, cu_levels, cu_twin_level, offset, Δv_layer, ef)
end

function _print_card_summary(id, card, ch_zn, zn_sites, classes, offset, Δv_layer)
    @printf("CARD %s (%d Zn, %.1f%%): M = %.4f μB (%.4f per Zn), ∫|m| %.4f (twin %.4f); \
            E_F − E_F(twin) = %+.3f eV (aligned %+.3f)\n",
            id, card["n_Zn"], card["zn_percent"], card["net_moment_zn_cell_muB"],
            card["net_moment_per_Zn_muB"], card["abs_moment_zn_cell_muB"],
            card["abs_moment_twin_cell_muB"], card["EF_zn_minus_EF_twin_eV"],
            card["EF_zn_minus_EF_twin_aligned_eV"])
    for (σ, ch) in enumerate(ch_zn)
        @printf("  spin %d: %.4f e, highest occupied %+.3f eV, lowest empty %+.3f eV\n",
                σ, ch.electrons, ch.homo_eV, ch.lumo_eV)
    end
    for z in zn_sites
        @printf("  Zn atom %d: m = %+.4f μB, Δq = %+.3f e, 3d count %.3f, \
                d(x²−y²) %.3f (Cu in twin %.3f), level − Cu level (aligned) %+.3f eV\n",
                z["atom"], z["sphere_moment_muB"], z["dq_sphere_e"], z["d_count"],
                z["dx2y2_count"], z["dx2y2_count_twin_Cu"],
                z["Zn_minus_Cu_level_aligned_eV"])
    end
    for cls in sort(collect(keys(classes)))
        entry = classes[cls]
        if haskey(entry, "change_muB")
            @printf("  %-22s (%d): |m| %.4f -> %.4f μB (%+.4f), Δq %+.4f e\n",
                    cls, entry["n_atoms"], entry["abs_moment_twin_muB"],
                    entry["abs_moment_zn_muB"], entry["change_muB"], entry["dq_sphere_e"])
        else
            @printf("  %-22s (%d): sphere m %+.4f -> %+.4f μB, Δq %+.4f e\n",
                    cls, entry["n_atoms"], entry["sphere_moment_twin_muB"],
                    entry["sphere_moment_zn_muB"], entry["dq_sphere_e"])
        end
    end
    @printf("  RE2O2-layer potential offset %+.4f eV (atoms %+.4f … %+.4f)\n",
            offset, extrema(Δv_layer)...)
    flush(stdout)
end

"""Extract all single-cell analysis quantities so `res` can be freed immediately."""
function _extract_cell_analysis(res, lattice, positions, species, cu_atoms, d_atoms,
                                layer_atoms, layer_species)
    sph = sphere_integrals(lattice, positions, species, res.ρ)
    hub = B1.copper_moments(res)
    m_plane = spin_density(res.ρ)[:, :, 1]
    dl_map = Dict(zip(d_atoms, d_levels(res, d_atoms)))
    es = electrostatic_potential(res)
    v_layer = [sphere_average(lattice, positions[i], RADII[sp_i], es)
               for (i, sp_i) in zip(layer_atoms, layer_species)]
    m_net = sum(spin_density(res.ρ)) * res.basis.dvol
    m_abs = sum(abs, spin_density(res.ρ)) * res.basis.dvol
    ch = spin_channels(res)
    (; res.basis.fft_size, sph, hub, m_plane, dl_map, v_layer, m_net, m_abs, ch,
     E=res.energies.total, εF=res.εF)
end

"""Analyse Zn cell `id` against `twin_id` for any supercell and Zn site list."""
function analyse_cells(id, twin_id, cellname, sites, parts; data, out)
    cells = (; twin=B.build_cell(cellname; zn=false),
             zn=B.build_cell(cellname; zn=true, zn_sites=sites))
    lattice, positions = cells.zn.lattice, cells.zn.positions
    sp = (; twin=cells.twin.species, zn=cells.zn.species)
    zn_atoms = cells.zn.zn_index
    cu_sites = map(s -> findall(==(:Cu), s), sp)
    layer = findall(in((:RE, :O1)), sp.twin)
    layer_species = sp.twin[layer]

    # Load one scfres at a time and release it immediately to halve peak memory.
    res_twin = load_scfres(joinpath(data, "scfres_" * twin_id * ".jld2");
                           skip_hamiltonian=true)
    twin_obs = _extract_cell_analysis(res_twin, lattice, positions, sp.twin,
                                      cu_sites.twin, cu_sites.twin, layer, layer_species)
    res_twin = nothing
    GC.gc()

    res_zn = load_scfres(joinpath(data, "scfres_" * id * ".jld2"); skip_hamiltonian=true)
    d_atoms_zn = vcat(zn_atoms, cu_sites.zn)
    zn_obs = _extract_cell_analysis(res_zn, lattice, positions, sp.zn,
                                    cu_sites.zn, d_atoms_zn, layer, layer_species)
    res_zn = nothing
    @assert zn_obs.fft_size == twin_obs.fft_size

    sph = (; twin=twin_obs.sph, zn=zn_obs.sph)
    hub = (; twin=twin_obs.hub, zn=zn_obs.hub)
    function hubbard_moment(key, iatom)
        idx = findfirst(==(iatom), getfield(cu_sites, key))
        isnothing(idx) ? NaN : getfield(hub, key)[idx].moment
    end

    labels = _classify_atoms(cells, zn_atoms)
    _write_local_csv(joinpath(out, "local_" * id * ".csv"),
                     lattice, positions, sp, labels, sph, hubbard_moment)
    _write_spin_plane_map_slices(joinpath(out, "dmap_" * id * ".csv"),
                                 lattice, twin_obs.m_plane, zn_obs.m_plane, zn_obs.fft_size)

    classes = _summarize_classes(labels, sph, hubbard_moment)
    dall_zn = [zn_obs.dl_map[i] for i in d_atoms_zn]
    Δv_layer = [(v_zn - v_twin) * HA2EV
                for (v_zn, v_twin) in zip(zn_obs.v_layer, twin_obs.v_layer)]
    ef = (; twin=twin_obs.εF * HA2EV, zn=zn_obs.εF * HA2EV)
    lvls = _summarize_zn_and_cu_levels(lattice, positions, sp, sph, zn_atoms, cu_sites,
                                       labels, dall_zn, twin_obs.dl_map, Δv_layer, ef)
    M = (; twin=twin_obs.m_net, zn=zn_obs.m_net)
    M_abs = (; twin=twin_obs.m_abs, zn=zn_obs.m_abs)
    channels = (; twin=twin_obs.ch, zn=zn_obs.ch)
    format_ch(ch_list) = [Dict("electrons" => c.electrons,
                               "highest_occupied_eV" => c.homo_eV,
                               "lowest_empty_eV" => c.lumo_eV)
                          for c in ch_list]

    n_cu = length(cu_sites.twin)
    card = Dict{String,Any}(
        "id" => id, "twin_id" => twin_id, "tag" => parts.tag, "mesh" => parts.mesh,
        "n_Zn" => length(zn_atoms), "zn_percent" => 100 * length(zn_atoms) / n_cu,
        "E_zn_Ha" => zn_obs.E, "E_twin_Ha" => twin_obs.E,
        "EF_zn_eV" => lvls.ef.zn, "EF_twin_eV" => lvls.ef.twin,
        "EF_zn_minus_EF_twin_eV" => lvls.ef.zn - lvls.ef.twin,
        "EF_zn_minus_EF_twin_aligned_eV" => lvls.ef.zn - lvls.ef.twin - lvls.offset,
        "potential_alignment_eV" => lvls.offset,
        "potential_alignment_min_max_eV" => collect(extrema(lvls.Δv_layer)),
        "net_moment_zn_cell_muB" => M.zn, "net_moment_twin_cell_muB" => M.twin,
        "net_moment_per_Zn_muB" => M.zn / length(zn_atoms),
        "abs_moment_zn_cell_muB" => M_abs.zn, "abs_moment_twin_cell_muB" => M_abs.twin,
        "spin_channels_zn" => format_ch(channels.zn),
        "spin_channels_twin" => format_ch(channels.twin),
        "Zn_sites" => lvls.zn_sites, "classes" => classes,
        "Cu_3d_level_aligned_eV" => lvls.cu_levels,
        "Cu_3d_level_twin_eV" => lvls.cu_twin_level,
        "lattice_vectors_A" => [collect(lattice[:, i] .* ANG) for i = 1:3],
        "sphere_radii_A" => Dict(String(k) => v for (k, v) in RADII),
    )

    card_path = joinpath(out, "card_" * id * ".toml")
    open(io -> TOML.print(io, card), card_path * ".new", "w")
    Base.Filesystem.rename(card_path * ".new", card_path)
    _print_card_summary(id, card, channels.zn, lvls.zn_sites, classes,
                        lvls.offset, lvls.Δv_layer)
end

function analyse_series(id)
    parts = b4_parts(id)
    parts.tag == "twin" && error("give a Zn cell id; the twin is found from it")
    analyse_cells(id, b4_id("twin", parts.mesh, parts.temperature), B4_CELL,
                  B4_SITES[parts.tag], parts; data=DATA4, out=RES4)
end

"""Assemble series summary and linear-additivity CSVs for one B4 mesh and smearing."""
function table(mesh, t_tag)
    temperature = parse(Int, t_tag[2:end]) / 1000
    cards = Dict(tag => begin
                     p = joinpath(RES4, "card_" * b4_id(tag, mesh, temperature) * ".toml")
                     isfile(p) ? TOML.parsefile(p) : nothing
                 end
                 for tag in ("zn1", "zn2", "zn3"))
    tags = [tag for tag in ("zn1", "zn2", "zn3") if !isnothing(cards[tag])]
    isempty(tags) && error("no cards for mesh $mesh, $t_tag")

    zmean(c, key) = mean(z[key] for z in c["Zn_sites"])
    dn(c) = only(k for k in keys(c["classes"]) if startswith(k, "Cu_dn"))
    ups(c) = [k for k in keys(c["classes"]) if startswith(k, "Cu_up")]
    upmean(c, key) = isempty(ups(c)) ? NaN :
        sum(c["classes"][k][key] * c["classes"][k]["n_atoms"] for k in ups(c)) /
        sum(c["classes"][k]["n_atoms"] for k in ups(c))
    o2(c, n, key) = (k = "O2_zn$n"; haskey(c["classes"], k) ? c["classes"][k][key] : NaN)

    quantities = [
        ("Zn_percent", c -> c["zn_percent"]),
        ("Zn_per_cell", c -> c["n_Zn"]),
        ("net_moment_cell_muB", c -> c["net_moment_zn_cell_muB"]),
        ("net_moment_per_Zn_muB", c -> c["net_moment_per_Zn_muB"]),
        ("abs_moment_cell_muB", c -> c["abs_moment_zn_cell_muB"]),
        ("abs_moment_twin_cell_muB", c -> c["abs_moment_twin_cell_muB"]),
        ("electrons_spin_up", c -> c["spin_channels_zn"][1]["electrons"]),
        ("electrons_spin_down", c -> c["spin_channels_zn"][2]["electrons"]),
        ("spin_up_highest_occupied_eV",
         c -> c["spin_channels_zn"][1]["highest_occupied_eV"]),
        ("spin_up_lowest_empty_eV", c -> c["spin_channels_zn"][1]["lowest_empty_eV"]),
        ("spin_down_highest_occupied_eV",
         c -> c["spin_channels_zn"][2]["highest_occupied_eV"]),
        ("spin_down_lowest_empty_eV", c -> c["spin_channels_zn"][2]["lowest_empty_eV"]),
        ("EF_minus_EF_twin_eV", c -> c["EF_zn_minus_EF_twin_eV"]),
        ("EF_minus_EF_twin_aligned_eV", c -> c["EF_zn_minus_EF_twin_aligned_eV"]),
        ("potential_alignment_eV", c -> c["potential_alignment_eV"]),
        ("Zn_sphere_moment_muB", c -> zmean(c, "sphere_moment_muB")),
        ("Zn_dq_sphere_e", c -> zmean(c, "dq_sphere_e")),
        ("Zn_3d_count", c -> zmean(c, "d_count")),
        ("Zn_dx2y2_count", c -> zmean(c, "dx2y2_count")),
        ("Cu_dx2y2_count_twin", c -> zmean(c, "dx2y2_count_twin_Cu")),
        ("Zn_3d_centre_from_EF_eV", c -> zmean(c, "d_centre_from_EF_eV")),
        ("Zn_minus_Cu_3d_level_eV", c -> zmean(c, "Zn_minus_Cu_level_eV")),
        ("Zn_minus_Cu_3d_level_aligned_eV",
         c -> zmean(c, "Zn_minus_Cu_level_aligned_eV")),
        ("Zn_neighbours_of_spin_down_Cu",
         c -> parse(Int, match(r"nn(\d+)", dn(c))[1])),
        ("spin_down_Cu_moment_twin_muB",
         c -> c["classes"][dn(c)]["abs_moment_twin_muB"]),
        ("spin_down_Cu_moment_muB", c -> c["classes"][dn(c)]["abs_moment_zn_muB"]),
        ("spin_down_Cu_moment_change_muB", c -> c["classes"][dn(c)]["change_muB"]),
        ("spin_down_Cu_dq_e", c -> c["classes"][dn(c)]["dq_sphere_e"]),
        ("spin_up_Cu_left",
         c -> isempty(ups(c)) ? 0 : sum(c["classes"][k]["n_atoms"] for k in ups(c))),
        ("spin_up_Cu_moment_muB", c -> upmean(c, "abs_moment_zn_muB")),
        ("spin_up_Cu_moment_change_muB", c -> upmean(c, "change_muB")),
        ("spin_up_Cu_dq_e", c -> upmean(c, "dq_sphere_e")),
        ("O2_next_to_1_Zn_moment_muB", c -> o2(c, 1, "sphere_moment_zn_muB")),
        ("O2_next_to_1_Zn_dq_e", c -> o2(c, 1, "dq_sphere_e")),
        ("O2_far_moment_muB", c -> o2(c, 0, "sphere_moment_zn_muB")),
        ("O2_far_dq_e", c -> o2(c, 0, "dq_sphere_e")),
        ("E_zn_minus_E_twin_Ha", c -> c["E_zn_Ha"] - c["E_twin_Ha"]),
    ]

    rows = [join(["quantity"; tags], ',')]
    for (name, fn) in quantities
        push!(rows, join([name; [string(fn(cards[tag])) for tag in tags]], ','))
    end
    write(joinpath(RES4, "series_$(mesh)_$(t_tag).csv"), join(rows, '\n') * '\n')
    foreach(println, rows)

    n_nn = [parse(Int, match(r"nn(\d+)", dn(cards[tag]))[1]) for tag in tags]
    Δm = [cards[tag]["classes"][dn(cards[tag])]["change_muB"] for tag in tags]
    Δq = [cards[tag]["classes"][dn(cards[tag])]["dq_sphere_e"] for tag in tags]
    m_slope = dot(n_nn, Δm) / dot(n_nn, n_nn)
    q_slope = dot(n_nn, Δq) / dot(n_nn, n_nn)

    add_rows = ["tag,n_Zn_neighbours,change_muB,change_per_neighbour_muB," *
                "line_through_origin_muB,deviation_muB," *
                "dq_e,dq_per_neighbour_e,dq_line_e,dq_deviation_e"]
    for (tag, ni, dmi, dqi) in zip(tags, n_nn, Δm, Δq)
        push!(add_rows, join([
            tag, ni, dmi, dmi / ni, m_slope * ni, dmi - m_slope * ni,
            dqi, dqi / ni, q_slope * ni, dqi - q_slope * ni,
        ], ','))
    end
    write(joinpath(RES4, "additivity_$(mesh)_$(t_tag).csv"), join(add_rows, '\n') * '\n')
    println("ADDITIVITY slope ", m_slope, " μB per Zn neighbour")
    foreach(println, add_rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && ARGS[1] == "table"
        table(ARGS[2], ARGS[3])
        println("SERIES_TABLE_DONE")
    else
        foreach(analyse_series, ARGS)
        println("SERIES_ANALYSIS_DONE")
    end
end
