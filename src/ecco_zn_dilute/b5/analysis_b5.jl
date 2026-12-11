# B5 analysis (PLAN_v4): compare a finished B5 Zn cell against its twin and assemble the
# Phase M1 finite-size summary table `results/b5/finite_size.csv`.
#
#   julia --startup-file=no --threads=<n> --project=env_i9 b5/analysis_b5.jl <zn_id> [...]
#   julia --startup-file=no --project=env_i9 b5/analysis_b5.jl table

include(joinpath(@__DIR__, "..", "b4", "series_analysis.jl"))
include(joinpath(@__DIR__, "cells_b5.jl"))

const DATA5 = joinpath(B.PROJECT, "data", "b5")
const RES5 = joinpath(B.PROJECT, "results", "b5")
mkpath(RES5)

function analyse_b5(id)
    job = b5_find(id)
    job["zn"] || error("give a Zn cell id; the twin is found from it")
    parts = (; tag=job["tag"], mesh=job["kname"], temperature=job["temperature"])
    analyse_cells(id, job["twin_id"], job["cell"], job["zn_sites"], parts;
                  data=DATA5, out=RES5)
end

"""Doped electrons in the spin-up and spin-down channels inferred from the net moment."""
function doped_split(card, n_cu)
    total = B.DOPING_PER_FU * n_cu
    up = (total + card["net_moment_zn_cell_muB"] + card["n_Zn"]) / 2
    (; up, dn=total - up)
end

ncu_of(card) = round(Int, 100 * card["n_Zn"] / card["zn_percent"])

"""Ordered `(quantity, value)` rows of the finite-size table for one analysis card."""
function card_quantities(card)
    n_cu = ncu_of(card)
    zn_sites = card["Zn_sites"]
    zmean(key) = mean(z[key] for z in zn_sites)
    classes = card["classes"]
    nn = [k for k in keys(classes)
          if startswith(k, "Cu_dn_nn") && !startswith(k, "Cu_dn_nn0")]
    far_dn = [k for k in keys(classes) if startswith(k, "Cu_dn_nn0")]
    up = [k for k in keys(classes) if startswith(k, "Cu_up")]
    function class_avg(class_keys, quantity)
        isempty(class_keys) && return NaN
        num = sum(classes[k][quantity] * classes[k]["n_atoms"] for k in class_keys)
        den = sum(classes[k]["n_atoms"] for k in class_keys)
        num / den
    end
    split = doped_split(card, n_cu)

    [
        ("Zn_percent", card["zn_percent"]),
        ("Cu_sites", n_cu),
        ("Zn_per_cell", card["n_Zn"]),
        ("doped_electrons_spin_up", split.up),
        ("doped_electrons_spin_down", split.dn),
        ("net_moment_cell_muB", card["net_moment_zn_cell_muB"]),
        ("net_moment_per_Zn_muB", card["net_moment_per_Zn_muB"]),
        ("abs_moment_cell_muB", card["abs_moment_zn_cell_muB"]),
        ("abs_moment_twin_cell_muB", card["abs_moment_twin_cell_muB"]),
        ("Zn_sphere_moment_muB", zmean("sphere_moment_muB")),
        ("Zn_dq_sphere_e", zmean("dq_sphere_e")),
        ("Zn_3d_count", zmean("d_count")),
        ("Zn_dx2y2_count", zmean("dx2y2_count")),
        ("Zn_minus_Cu_3d_level_aligned_eV", zmean("Zn_minus_Cu_level_aligned_eV")),
        ("Cu_next_to_Zn_moment_twin_muB", class_avg(nn, "abs_moment_twin_muB")),
        ("Cu_next_to_Zn_moment_muB", class_avg(nn, "abs_moment_zn_muB")),
        ("Cu_next_to_Zn_change_muB", class_avg(nn, "change_muB")),
        ("Cu_next_to_Zn_dq_e", class_avg(nn, "dq_sphere_e")),
        ("Cu_dn_far_change_muB", class_avg(far_dn, "change_muB")),
        ("Cu_up_change_muB", class_avg(up, "change_muB")),
        ("Cu_up_moment_muB", class_avg(up, "abs_moment_zn_muB")),
        ("EF_minus_EF_twin_aligned_eV", card["EF_zn_minus_EF_twin_aligned_eV"]),
        ("spin_up_lowest_empty_eV", card["spin_channels_zn"][1]["lowest_empty_eV"]),
        ("spin_down_highest_occupied_eV",
         card["spin_channels_zn"][2]["highest_occupied_eV"]),
    ]
end

"""Gather all B5 cards plus accepted B4 25% / 37.5% cards into `finite_size.csv`."""
function table()
    cards = Pair{String,Any}[]
    for filename in sort(readdir(RES5))
        if startswith(filename, "card_") && endswith(filename, ".toml")
            push!(cards, filename[6:end - 5] => TOML.parsefile(joinpath(RES5, filename)))
        end
    end
    b4_refs = (
        ("B4 c56_zn2_k2x2x2s_t003",
         joinpath(B.PROJECT, "results", "b4", "card_c56_zn2_k2x2x2s_t003.toml")),
        ("B4 c56_zn3_k2x2x2s_t003",
         joinpath(B.PROJECT, "results", "b4", "card_c56_zn3_k2x2x2s_t003.toml")),
    )
    for (label, path) in b4_refs
        isfile(path) && push!(cards, label => TOML.parsefile(path))
    end
    isempty(cards) && error("no cards in $RES5")

    columns = [first(entry) for entry in cards]
    quantities = [card_quantities(last(entry)) for entry in cards]
    rows = [join(["quantity"; columns], ',')]
    for idx in eachindex(quantities[1])
        name = quantities[1][idx][1]
        push!(rows, join([name; [string(q[idx][2]) for q in quantities]], ','))
    end
    out = joinpath(RES5, "finite_size.csv")
    write(out, join(rows, '\n') * '\n')
    foreach(println, rows)
    println("FINITE_SIZE_TABLE ", out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && ARGS[1] == "table"
        table()
    else
        foreach(analyse_b5, ARGS)
        println("B5_ANALYSIS_DONE")
    end
end
