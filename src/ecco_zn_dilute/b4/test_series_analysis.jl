# Regression test of `b4/series_analysis.jl` against the accepted B2-R `c28 3×3×1` card.
#   julia --startup-file=no --threads=6 --project=env b4/test_series_analysis.jl

include(joinpath(@__DIR__, "series_analysis.jl"))

function run_test()
    test_out = joinpath(RES4, "code_test")
    mkpath(test_out)
    zn_id = "c28_zn_k3x3x1_t003"
    twin_id = "c28_twin_k3x3x1_t003"
    parts = (; tag="zn1", mesh="k3x3x1", temperature=0.003)

    analyse_cells(zn_id, twin_id, "c28", [[0.0, 0.0, 0.0]], parts;
                  data=joinpath(B.PROJECT, "data", "b2r"), out=test_out)

    new_card = TOML.parsefile(joinpath(test_out, "card_" * zn_id * ".toml"))
    old_card = TOML.parsefile(joinpath(B.PROJECT, "results", "b2r",
                                       "card_" * zn_id * ".toml"))
    zn_site = only(new_card["Zn_sites"])
    nn_class = only(k for k in keys(new_card["classes"]) if startswith(k, "Cu_dn"))

    comparisons = [
        ("net moment of the Zn cell (μB)",
         new_card["net_moment_zn_cell_muB"], old_card["net_moment_zn_cell_muB"]),
        ("∫|m| of the Zn cell (μB)",
         new_card["abs_moment_zn_cell_muB"], old_card["abs_moment_zn_cell_muB"]),
        ("Zn sphere moment (μB)",
         zn_site["sphere_moment_muB"], old_card["site_sphere_moment_zn_muB"]),
        ("Zn sphere charge change (e)", zn_site["dq_sphere_e"],
         old_card["site_sphere_charge_zn_e"] - old_card["site_sphere_charge_twin_e"]),
        ("shell-1 Cu |m| change (μB)",
         new_card["classes"][nn_class]["change_muB"],
         old_card["Cu_shells"]["shell1"]["change_muB"]),
        ("shell-1 Cu Δq (e)",
         new_card["classes"][nn_class]["dq_sphere_e"],
         old_card["Cu_shells"]["shell1"]["dq_sphere_e"]),
        ("Zn d(x²−y²) count", zn_site["dx2y2_count"],
         old_card["site_d_level"]["zn"]["dx2y2_spin1_count"] +
         old_card["site_d_level"]["zn"]["dx2y2_spin2_count"]),
        ("Zn 3d centre, spin 1 (eV)",
         zn_site["d_levels"]["d_spin1_centre_eV"],
         old_card["site_d_level"]["zn"]["d_spin1_centre_eV"]),
        ("E_F − E_F(twin) (eV)",
         new_card["EF_zn_minus_EF_twin_eV"], old_card["EF_zn_eV_minus_EF_twin_eV"]),
    ]

    worst = 0.0
    for (label, new_val, old_val) in comparisons
        worst = max(worst, abs(new_val - old_val))
        @printf("%-34s new %+.8f  accepted %+.8f  difference %+.2e\n",
                label, new_val, old_val, new_val - old_val)
    end
    @printf("%-34s new %+.6f  accepted %+.6f\n",
            "aligned Zn − Cu 3d level (eV)",
            zn_site["Zn_minus_Cu_level_aligned_eV"], -0.938950039718598)
    println("class of the Cu next to the Zn: ", nn_class)
    println(worst < 1e-6 ? "SERIES_ANALYSIS_TEST_PASS" :
                           "SERIES_ANALYSIS_TEST_DIFFERS worst=$worst")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_test()
end
