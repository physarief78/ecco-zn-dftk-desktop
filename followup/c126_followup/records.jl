# Data-quality checks use the same limits as the c126 accepted case.
file_digest(f) = bytes2hex(open(sha256, f))

function accepted_summary(folder, id, twin, star, width)
    lines = readlines(joinpath(folder, id * ".csv"))
    length(lines) == 2 || error("expected one summary record for $id")
    keys_csv, vals_csv = split.(lines, ',')
    length(keys_csv) == length(vals_csv) || error("partial summary for $id")
    row = Dict(zip(keys_csv, vals_csv))
    val(k) = parse(Float64, row[k])
    row["id"] == id && row["cell"] == "c126" && row["zn"] == string(!twin) &&
        row["mesh"] == star && val("temperature_Ha") == width &&
        row["converged"] == "true" && val("Ecut_Ha") == 40 && val("U_eV") == 7 &&
        val("nk_spin_resolved") == 2 && row["fft"] == "192x192x75" && val("nbands") == 705 &&
        abs(val("N_electrons") - (twin ? 1172.7 : 1173.7)) < 1e-7 &&
        isfinite(val("E_total_Ha")) && isfinite(val("M_muB_cell")) ||
        error("wrong settings or invalid summary: $id")
    v = TOML.parsefile(joinpath(folder, "verification_" * id * ".toml"))
    tol, delta, cap = twin ? (1e-7, 1e-7, 1) : (5e-6, 1e-4, 6)
    v["id"] == id && v["ordinary_scf_converged"] === true &&
        v["ordinary_tolerance"] == tol && v["ordinary_max_iterations"] == cap &&
        1 <= v["ordinary_iterations"] <= cap &&
        0 <= v["ordinary_density_residual"] < tol &&
        0 <= v["Hubbard_change"] < delta &&
        isapprox(v["ordinary_density_residual"], val("residual"); rtol=1e-9, atol=1e-15) ||
        error("verification did not pass for $id")
    if twin
        v["raw_release_pass"] === true && v["release_started_with_orbitals"] === true &&
            v["joint_density_tolerance"] == 1e-8 && v["joint_Hubbard_tolerance"] == 1e-9 &&
            0 <= v["first_raw_density"] <= 1e-7 && 0 <= v["first_raw_Hubbard"] <= 1e-7 ||
            error("AFM release failed: $id")
    end
    row
end

function require_local(id, twin)
    f = joinpath(DATA_FU, "scfres_$id.jld2")
    isfile(f) && filesize(f) > 0 || error("missing accepted state: $id")
    accepted_summary(RES_FU, id, twin, KNAME, SIGMA)
end

function read_pair(folder, twin, zn, star, width)
    t = accepted_summary(folder, twin, true, star, width)
    z = accepted_summary(folder, zn, false, star, width)
    card = TOML.parsefile(joinpath(folder, "card_$zn.toml"))
    card["id"] == zn && card["twin_id"] == twin && card["mesh"] == star &&
        card["n_Zn"] == 1 && only(card["Zn_sites"])["atom"] == 1 &&
        isapprox(card["zn_percent"], 100/18; atol=1e-8) ||
        error("mismatched Zn card for $zn")
    for (tag, row) in (("zn", z), ("twin", t))
        abs(card["E_" * tag * "_Ha"] - parse(Float64, row["E_total_Ha"])) < 1e-7 &&
            abs(card["net_moment_" * tag * "_cell_muB"] - parse(Float64, row["M_muB_cell"])) < 1e-7 ||
            error("analysis disagrees with accepted summary for $tag")
    end
    card
end

function compare_pair()
    a = read_pair(REFERENCE, REF_TWIN, REF_ZN, "kA", 0.003)
    b = read_pair(RES_FU, TWIN_FU, ZN_FU, KNAME, SIGMA)
    a["lattice_vectors_A"] == b["lattice_vectors_A"] && a["sphere_radii_A"] == b["sphere_radii_A"] ||
        error("geometry or sphere definitions changed")
    classes(card) = sort([k for k in keys(card["classes"]) if startswith(k, "Cu_")])
    cu = classes(a)
    cu == classes(b) && sum(a["classes"][k]["n_atoms"] for k in cu) == 17 &&
        any(startswith(k, "Cu_dn_nn1") for k in cu) || error("missing Cu classes")
    rows = String["quantity,units,reference_kA_t003,$ZN_FU,signed_difference,absolute_difference,tolerance,status"]
    failed = String[]
    function add(name, units, getter, limit=nothing)
        x, y = getter(a), getter(b)
        all(isfinite, (x, y)) || error("non-finite $name")
        status = isnothing(limit) ? "report" : (abs(y-x) <= limit ? "pass" : "FAIL")
        status == "FAIL" && push!(failed, name)
        push!(rows, join((name, units, x, y, y-x, abs(y-x), something(limit, ""), status), ','))
    end
    site(key) = c -> only(c["Zn_sites"])[key]
    add("Zn_excess_charge", "e", site("dq_sphere_e"), 0.02)
    add("Zn_minus_Cu_aligned", "eV", site("Zn_minus_Cu_level_aligned_eV"), 0.05)
    add("Zn_3d_count", "e", site("d_count"))
    add("Zn_sphere_moment", "muB", site("sphere_moment_muB"))
    add("M_per_Zn", "muB", c -> c["net_moment_per_Zn_muB"], 0.05)
    add("doped_spin_up", "e", c -> (0.15 * 18 + c["net_moment_zn_cell_muB"] + 1)/2, 0.02)
    add("doped_spin_down", "e", c -> (0.15 * 18 - c["net_moment_zn_cell_muB"] - 1)/2)
    add("spin_down_upper_occupied", "eV", c -> c["spin_channels_zn"][2]["highest_occupied_eV"])
    add("spin_down_lower_empty", "eV", c -> c["spin_channels_zn"][2]["lowest_empty_eV"])
    for k in cu
        a["classes"][k]["n_atoms"] == b["classes"][k]["n_atoms"] || error("class size changed: $k")
        add(k * "_abs_moment", "muB", c -> c["classes"][k]["abs_moment_zn_muB"], 0.01)
        add(k * "_change_from_twin", "muB", c -> c["classes"][k]["change_muB"])
    end
    twin_m(c) = sum(c["classes"][k]["abs_moment_twin_muB"] * c["classes"][k]["n_atoms"] for k in cu)/17
    add("twin_mean_abs_Cu", "muB", twin_m, 0.01)
    for name in ("local_$ZN_FU.csv", "dmap_$ZN_FU.csv")
        f = joinpath(RES_FU, name)
        isfile(f) && filesize(f) > 0 || error("missing analysis product: $name")
    end
    dest = joinpath(REVIEW_FU, "comparison.csv")
    write(dest * ".new", join(rows, '\n') * "\n")
    Base.Filesystem.rename(dest * ".new", dest)
    receipt = Dict("case"=>CASE, "reference"=>REF_ZN, "zn"=>ZN_FU, "twin"=>TWIN_FU,
        "completed"=>string(now()), "comparison_sha256"=>file_digest(dest),
        "sensitivity_pass"=>isempty(failed), "failed_quantities"=>failed,
        "scope"=>"Two-point sensitivity only. No dense-grid or ground-state conclusion.")
    out = joinpath(REVIEW_FU, "complete.toml")
    open(io -> TOML.print(io, receipt), out * ".new", "w")
    Base.Filesystem.rename(out * ".new", out)
    foreach(println, rows)
    println("Comparison complete. Failed sensitivity checks: ", failed)
end
