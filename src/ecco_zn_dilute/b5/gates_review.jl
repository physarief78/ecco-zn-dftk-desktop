# Automated gate verification for Phase B5 (G0, G1, B5a, B5b) from saved files only.
#   Companion version. Reads archive-root inputs, writes only review/gates_replayed.csv.

using DelimitedFiles
using Printf
using Statistics
using TOML

include(joinpath(@__DIR__, "cells_b5.jl"))

const P5 = normpath(joinpath(@__DIR__, "..", "..", ".."))
const RES = joinpath(P5, "results", "b5")
const JOBLOGS = joinpath(P5, "logs", "b5", "jobs")
const DOPING = 0.15  # electrons per formula unit (= per Cu)
const TOL_A = (; split=0.02, M=0.05, cu=0.01, level=0.05, dq=0.02)
const TOL_HALF = map(x -> x / 2, TOL_A)

function _test!(rows, gate, item, quantity, value, reference, tolerance; note="")
    ok = abs(value - reference) <= tolerance
    push!(rows, (gate, item, quantity, value, reference, tolerance,
                 value - reference, ok ? "pass" : "FAIL", note))
    ok
end

function _report!(rows, gate, item, quantity, value, reference; note="")
    push!(rows, (gate, item, quantity, value, reference, NaN,
                 value - reference, "report", note))
end

function _missing!(rows, gate, item, what)
    push!(rows, (gate, item, what, NaN, NaN, NaN, NaN, "missing", ""))
end

function _flag!(rows, gate, item, quantity, ok::Bool; note="")
    push!(rows, (gate, item, quantity, Float64(ok), 1.0, 0.0,
                 Float64(ok) - 1, ok ? "pass" : "FAIL", note))
end

function _load_card(id)
    path = joinpath(RES, "card_$id.toml")
    isfile(path) ? TOML.parsefile(path) : nothing
end

function _summary_row(id)
    path = joinpath(RES, "$id.csv")
    isfile(path) || return nothing
    data, header = readdlm(path, ','; header=true)
    Dict(String(h) => data[1, i] for (i, h) in enumerate(vec(header)))
end

"""Return the last `(density_res, hubbard_res)` printed in `id`'s job log, or `nothing`."""
function _joint_residual(id)
    log_path = joinpath(JOBLOGS, "$id.log")
    isfile(log_path) || return nothing
    out = nothing
    for line in eachline(log_path)
        m = match(r"JOINT_RES iteration=\d+ density=(\S+) Hubbard=(\S+)", line)
        isnothing(m) || (out = (parse(Float64, m[1]), parse(Float64, m[2])))
    end
    out
end

_ncu(card) = round(Int, 100 * card["n_Zn"] / card["zn_percent"])
_doped_up(card) = (DOPING * _ncu(card) + card["net_moment_zn_cell_muB"] + card["n_Zn"]) / 2
_zmean(card, key) = mean(z[key] for z in card["Zn_sites"])
_cu_classes(card) = sort([k for k in keys(card["classes"]) if startswith(k, "Cu_")])

function _twin_cu_moment(card)
    keys_cu = _cu_classes(card)
    num = sum(card["classes"][k]["abs_moment_twin_muB"] * card["classes"][k]["n_atoms"]
              for k in keys_cu)
    den = sum(card["classes"][k]["n_atoms"] for k in keys_cu)
    num / den
end

function _compare_cards!(rows, gate, item, card_a, card_b, tol; note="")
    _test!(rows, gate, item, "doped electrons, spin up (e)",
           _doped_up(card_a), _doped_up(card_b), tol.split; note)
    _test!(rows, gate, item, "net moment per Zn (μB)",
           card_a["net_moment_per_Zn_muB"], card_b["net_moment_per_Zn_muB"], tol.M)
    for cls in _cu_classes(card_a)
        haskey(card_b["classes"], cls) || continue
        _test!(rows, gate, item, "|m| $cls (μB)",
               card_a["classes"][cls]["abs_moment_zn_muB"],
               card_b["classes"][cls]["abs_moment_zn_muB"], tol.cu)
    end
    _test!(rows, gate, item, "aligned Zn − Cu 3d level (eV)",
           _zmean(card_a, "Zn_minus_Cu_level_aligned_eV"),
           _zmean(card_b, "Zn_minus_Cu_level_aligned_eV"), tol.level)
    _test!(rows, gate, item, "Δq(Zn sphere) (e)",
           _zmean(card_a, "dq_sphere_e"), _zmean(card_b, "dq_sphere_e"), tol.dq)
    _test!(rows, gate, item, "twin |m(Cu)| (μB)",
           _twin_cu_moment(card_a), _twin_cu_moment(card_b), tol.cu)
end

function _check_g0!(rows)
    path = joinpath(RES, "phase0.toml")
    if !isfile(path)
        _missing!(rows, "G0", "this machine", "results/b5/phase0.toml")
        return
    end
    ph = TOML.parsefile(path)
    meta_keys = ("date", "host", "cpu", "logical_cpus", "ram_GB")
    for (k, v) in sort(collect(ph); by=first)
        k in meta_keys && continue
        ok = v === true || (v isa Dict && get(v, "pass", false) === true)
        note = v isa Dict ? join(["$a=$b" for (a, b) in v if a != "pass"], "; ") : ""
        _flag!(rows, "G0", ph["host"], k, ok; note)
    end
end

function _check_g1!(rows)
    for job in b5_jobs()
        id = job["id"]
        isnothing(_summary_row(id)) && continue
        ver_path = joinpath(RES, "verification_$id.toml")
        if !isfile(ver_path)
            _missing!(rows, "G1", id, "verification file")
            continue
        end
        jr = _joint_residual(id)
        v = TOML.parsefile(ver_path)
        isnothing(jr) || _test!(rows, "G1", id, "joint density residual", jr[1], 0.0, 1e-8)
        isnothing(jr) || _test!(rows, "G1", id, "joint Hubbard residual", jr[2], 0.0, 1e-8)
        note = @sprintf("Δρ %.2e < %.0e after %d step(s)",
                        v["ordinary_density_residual"], v["ordinary_tolerance"],
                        v["ordinary_iterations"])
        _flag!(rows, "G1", id, "ordinary verification converged",
               v["ordinary_scf_converged"]; note)
        _test!(rows, "G1", id, "Hubbard change in verification",
               v["Hubbard_change"], 0.0, 1e-7)
    end
end

function _check_b5a_k_convergence!(rows, ksets)
    card_A = _load_card(b5_id("c56", "zn1", "kA"))
    card_B = _load_card(b5_id("c56", "zn1", "kB"))
    if isnothing(card_A) || isnothing(card_B)
        _missing!(rows, "B5a", "12.5 % kA vs kB", "card(s)")
    else
        _compare_cards!(rows, "B5a", "12.5 % kA vs kB", card_A, card_B, TOL_A;
                        note="sets share no k-point")
    end

    card_4 = _load_card(b5_id("c56", "zn1", "k4x4x1s"))
    has_model4 = haskey(ksets, "c56") && haskey(ksets["c56"], "meshes") &&
                 haskey(ksets["c56"]["meshes"], "shifted 4x4")
    if !isnothing(card_4) && has_model4
        model4 = ksets["c56"]["meshes"]["shifted 4x4"]["doped_up"]
        for (tag, ref_card) in (("kA", card_A), ("kB", card_B))
            isnothing(ref_card) && continue
            set_key = tag[2:2]
            haskey(ksets["c56"], set_key) || continue
            dft_shift = _doped_up(card_4) - _doped_up(ref_card)
            model_shift = model4 - ksets["c56"][set_key]["model"]["doped_up"]
            small = abs(dft_shift) <= TOL_A.split && abs(model_shift) <= TOL_A.split
            same_dir = sign(dft_shift) == sign(model_shift) &&
                       1 / 3 <= dft_shift / model_shift <= 3
            _flag!(rows, "B5a", "12.5 % 4x4x1s − $tag",
                   "split change as the model predicts", small || same_dir;
                   note=@sprintf("DFT %+.4f e, model %+.4f e", dft_shift, model_shift))
        end
    else
        _missing!(rows, "B5a", "12.5 % shifted 4x4x1", "card or model prediction")
    end

    card_s5 = _load_card(b5_id("c56", "zn1", "kA", 0.005))
    if isnothing(card_s5) || isnothing(card_A)
        _missing!(rows, "B5a", "12.5 % σ 0.005 vs 0.003", "card(s)")
    else
        _compare_cards!(rows, "B5a", "12.5 % σ 0.005 vs 0.003 (kA)",
                        card_s5, card_A, TOL_HALF; note="half the B5a tolerances")
    end
end

function _check_b5a_sensitivity!(rows)
    card_25 = _load_card(b5_id("c28", "zn1", "k6x6x2"))
    old_card_path = joinpath(P5, "results", "b2r", "card_c28_zn_k3x3x2_t003.toml")
    checks_path = joinpath(P5, "results", "b2r", "checks_b2r.csv")
    if !isnothing(card_25) && isfile(old_card_path) && isfile(checks_path)
        old = TOML.parsefile(old_card_path)
        chk, hdr = readdlm(checks_path, ','; header=true)
        row_lvl = findfirst(==("Zn_minus_Cu_3d_level_aligned_eV"), chk[:, 1])
        col_lvl = findfirst(==("k3x3x2_t003"), vec(hdr))
        old_level = Float64(chk[row_lvl, col_lvl])
        dn = only(k for k in _cu_classes(card_25) if startswith(k, "Cu_dn"))
        item = "25 % 6x6x2 vs B2-R 3x3x2"
        _test!(rows, "B5a", item, "shell-1 Cu |m| (μB)",
               card_25["classes"][dn]["abs_moment_zn_muB"],
               old["Cu_shells"]["shell1"]["abs_moment_zn_muB"], 0.02)
        _test!(rows, "B5a", item, "Zn sphere moment (μB)",
               _zmean(card_25, "sphere_moment_muB"),
               old["site_sphere_moment_zn_muB"], 0.01)
        _test!(rows, "B5a", item, "aligned Zn − Cu 3d level (eV)",
               _zmean(card_25, "Zn_minus_Cu_level_aligned_eV"), old_level, 0.1)
        _test!(rows, "B5a", item, "Δq(Zn sphere) (e)", _zmean(card_25, "dq_sphere_e"),
               old["site_sphere_charge_zn_e"] - old["site_sphere_charge_twin_e"], 0.02)
        _test!(rows, "B5a", item, "Δq(shell-1 Cu) (e)",
               card_25["classes"][dn]["dq_sphere_e"],
               old["Cu_shells"]["shell1"]["dq_sphere_e"], 0.02)
        _report!(rows, "B5a", item, "shell-1 Cu |m| change (μB)",
                 card_25["classes"][dn]["change_muB"],
                 old["Cu_shells"]["shell1"]["change_muB"])
        _report!(rows, "B5a", item, "net moment per Zn (μB)",
                 card_25["net_moment_per_Zn_muB"], old["net_moment_zn_cell_muB"])
    else
        _missing!(rows, "B5a", "25 % 6x6x2", "card, or the B2-R card and checks")
    end

    ref331_path = joinpath(P5, "results", "b4", "code_test",
                           "card_c28_zn_k3x3x1_t003.toml")
    ref331 = isfile(ref331_path) ? TOML.parsefile(ref331_path) : nothing
    card_E = _load_card(b5_id("c28", "zn1", "k3x3x1"; ecut=50))
    if isnothing(card_E) || isnothing(ref331)
        _missing!(rows, "B5a", "25 % Ecut 50 vs 40", "card(s)")
    else
        _compare_cards!(rows, "B5a", "25 % Ecut 50 vs 40 Ha (3x3x1)",
                        card_E, ref331, TOL_A)
    end

    for U in (5, 9)
        card_U = _load_card(b5_id("c28", "zn1", "k3x3x1"; U))
        if isnothing(card_U) || isnothing(ref331)
            _missing!(rows, "B5a", "25 % U = $U eV", "card(s)")
            continue
        end
        item = "25 % U = $U vs 7 eV (3x3x1)"
        _report!(rows, "B5a", item, "net moment per Zn (μB)",
                 card_U["net_moment_per_Zn_muB"], ref331["net_moment_per_Zn_muB"])
        for cls in _cu_classes(card_U)
            haskey(ref331["classes"], cls) || continue
            _report!(rows, "B5a", item, "|m| $cls (μB)",
                     card_U["classes"][cls]["abs_moment_zn_muB"],
                     ref331["classes"][cls]["abs_moment_zn_muB"])
            _report!(rows, "B5a", item, "|m| change $cls (μB)",
                     card_U["classes"][cls]["change_muB"],
                     ref331["classes"][cls]["change_muB"])
        end
        _report!(rows, "B5a", item, "aligned Zn − Cu 3d level (eV)",
                 _zmean(card_U, "Zn_minus_Cu_level_aligned_eV"),
                 _zmean(ref331, "Zn_minus_Cu_level_aligned_eV"))
        _report!(rows, "B5a", item, "Δq(Zn sphere) (e)",
                 _zmean(card_U, "dq_sphere_e"), _zmean(ref331, "dq_sphere_e"))
        _report!(rows, "B5a", item, "Zn d(x²−y²) count",
                 _zmean(card_U, "dx2y2_count"), _zmean(ref331, "dx2y2_count"))
    end
end

function _check_b5a!(rows, ksets)
    _check_b5a_k_convergence!(rows, ksets)
    _check_b5a_sensitivity!(rows)
end

function _check_b5b!(rows, ksets)
    host_path = joinpath(P5, "results", "b1r", "afm_k8x8x2_t003.csv")
    host_m = if isfile(host_path)
        data, hdr = readdlm(host_path, ','; header=true)
        Float64(data[1, findfirst(==("Cu1_m_muB"), vec(hdr))])
    else
        0.34572873549712213
    end

    for cell in ("c112", "c126")
        card_A = _load_card(b5_id(cell, "zn1", "kA"))
        isnothing(card_A) && continue
        card_B = _load_card(b5_id(cell, "zn1", "kB"))
        card_s5 = _load_card(b5_id(cell, "zn1", "kA", 0.005))

        _test!(rows, "B5b", "$cell twin (kA)", "twin |m(Cu)| against the host (μB)",
               _twin_cu_moment(card_A), host_m, 0.005)
        if !isnothing(card_B)
            _compare_cards!(rows, "B5b", "$cell kA vs kB", card_A, card_B, TOL_A)
        elseif !isnothing(card_s5)
            _compare_cards!(rows, "B5b", "$cell σ 0.005 vs 0.003 (kA), one k-set",
                            card_s5, card_A, TOL_A)
        else
            _missing!(rows, "B5b", cell, "a second k-set or the σ = 0.005 Ha run")
        end
        if haskey(ksets, cell) && haskey(ksets[cell], "A")
            err = ksets[cell]["A"]["error_worst"]
            note = @sprintf("moments %.2f pp, twin %.2f %%; Gate K %s",
                            err["moment_pp"], err["twin_pct"], ksets[cell]["A"]["gate_K"])
            _report!(rows, "B5b", "$cell kA model k-error",
                     "worst split error (e), model", err["split_e"], 0.0; note)
        end
    end
end

function main()
    rows = Any[]
    ksets_path = joinpath(RES, "ksets.toml")
    ksets = isfile(ksets_path) ? TOML.parsefile(ksets_path) : Dict{String,Any}()

    _check_g0!(rows)
    _check_g1!(rows)
    _check_b5a!(rows, ksets)
    _check_b5b!(rows, ksets)

    expected = Dict("pass"=>124, "FAIL"=>18, "report"=>20, "missing"=>1)
    observed = Dict(k=>count(r->r[8]==k, rows) for k in keys(expected))
    @show observed
    observed == expected && length(rows) == 163 || error("audit differs from the publication")
    out = joinpath(P5, "review", "gates_replayed.csv")
    ispath(out) && error("refusing to overwrite $out")
    open(out, "w") do io
        println(io, "gate,item,quantity,value,reference,tolerance,difference,status,note")
        for r in rows
            println(io, join([r[1], "\"$(r[2])\"", "\"$(r[3])\"",
                              r[4], r[5], r[6], r[7], r[8], "\"$(r[9])\""], ','))
        end
    end
    for r in rows
        @printf("%-4s %-34s %-40s %+.6g (ref %+.6g, tol %.3g) %-7s %s\n",
                r[1], r[2], r[3], r[4], r[5], r[6], r[8], r[9])
    end
    n_tests = count(r -> r[8] in ("pass", "FAIL"), rows)
    n_fail = count(r -> r[8] == "FAIL", rows)
    println("GATES_B5_DONE ", out, "  tests ", n_tests, ", failed ", n_fail)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || error("no arguments expected")
    main()
end
