using Random

# Read scalar observables without rebuilding atomic projectors or loading orbitals.
# Saved Model and sampling metadata still support cross-run pairing assertions.
function load_observables(id)
    JLD2.jldopen(joinpath(DATA, "scfres_" * id * ".jld2"), "r") do file
        basis = (; model=file["model"], Ecut=file["Ecut"], fft_size=file["fft_size"],
                 kgrid=file["kgrid"], dvol=file["dvol"])
        (; basis, ρ=file["ρ"], hubbard_n=file["hubbard_n"],
         energies=(; total=file["energies"]["total"]),
         converged=file["converged"], history_Δρ=file["history_Δρ"], εF=file["εF"])
    end
end

function interpolate_periodic(array, fraction)
    dims = size(array)
    coord = mod.(fraction, 1.0) .* collect(dims)
    origin = floor.(Int, coord)
    weight = coord - origin
    value = 0.0
    for dx = 0:1, dy = 0:1, dz = 0:1
        factor = (dx == 0 ? 1 - weight[1] : weight[1]) *
                 (dy == 0 ? 1 - weight[2] : weight[2]) *
                 (dz == 0 ? 1 - weight[3] : weight[3])
        ix = mod(origin[1] + dx, dims[1]) + 1
        iy = mod(origin[2] + dy, dims[2]) + 1
        iz = mod(origin[3] + dz, dims[3]) + 1
        value += factor * array[ix, iy, iz]
    end
    value
end

function spin_plane(result, id)
    lattice = result.basis.model.lattice
    a = norm(lattice[:, 1]) / sqrt(2)
    axis = collect(range(-0.5a, 1.5a; length=161))
    density = result.basis.model.spin_polarization == :none ?
        zeros(result.basis.fft_size) : spin_density(result.ρ)
    rows = [(x * BOHR2ANG, y * BOHR2ANG,
             interpolate_periodic(density, lattice \ [x, y, 0.0]))
            for x in axis, y in axis]
    write_csv(joinpath(RESULTS, "spin_plane_" * id * ".csv"),
              ["x_A", "y_A", "spin_density_muB_bohr3"], vec(rows))
end

function grid_energy_check(config)
    rows = Any[]
    for id in config["source_ids"]
        result = load_scfres(joinpath(DATA, "scfres_" * id * ".jld2");
                             skip_hamiltonian=true)
        @assert result.converged
        grid = Tuple(get(config, "fft_size", [64, 64, 80]))

        # Preserve the original effective symmetries so this measures only real-space
        # quadrature differences rather than a changed k-point reduction.
        model = Model(result.basis.model; symmetries=result.basis.symmetries)
        basis = PlaneWaveBasis(
            model; Ecut=result.basis.Ecut, kgrid=result.basis.kgrid, fft_size=grid,
            symmetries_respect_rgrid=true, variational=result.basis.variational,
            use_symmetries_for_kpoint_reduction=
                result.basis.use_symmetries_for_kpoint_reduction,
        )
        @assert basis.kweights == result.basis.kweights
        @assert [(k.spin, k.coordinate) for k in basis.kpoints] ==
                [(k.spin, k.coordinate) for k in result.basis.kpoints]

        ψ = DFTK.transfer_blochwave(result.ψ, result.basis, basis)
        ρ = compute_density(basis, ψ, result.occupation)
        E_grid = DFTK.energy_hamiltonian(basis, ψ, result.occupation;
                                         ρ, hubbard_n=result.hubbard_n,
                                         eigenvalues=result.eigenvalues,
                                         εF=result.εF).energies.total
        ΔE = E_grid - result.energies.total
        ΔE_meV_fu = ΔE * HA2EV * 1000 / N_FORMULA
        push!(rows, (id, join(result.basis.fft_size, 'x'), join(grid, 'x'),
                     result.energies.total, E_grid, ΔE, ΔE_meV_fu,
                     sum(total_density(ρ)) * basis.dvol))
        println("GRID_CHECK id=$id energy_change_Ha=$ΔE")
        flush(stdout)
    end
    write_csv(joinpath(RESULTS, "grid_energy_check.csv"),
              ["id", "original_fft", "common_fft", "SCF_energy_Ha",
               "common_grid_energy_Ha", "energy_change_Ha",
               "energy_change_meV_fu", "N_density"],
              rows)
    # Gate: 10% of the 5 meV/f.u. target before launching finite-field jobs.
    maximum(abs(row[7]) for row in rows) < 0.5 ||
        error("Common FFT-grid shift exceeds 0.5 meV/f.u.; inspect before field jobs")
end

function _refine_spectrum(result, id, n_bands, buffer, maxiter)
    Random.seed!(1234)
    println("SPECTRUM_START id=$id bands=$n_bands buffer=$buffer maxiter=$maxiter")
    flush(stdout)
    full = DFTK.diagonalize_all_kblocks(lobpcg_hyper, result.ham, n_bands + buffer;
                                        ψguess=result.ψ, tol=1e-7,
                                        n_conv_check=n_bands, maxiter)
    diagnostics = [(ik, result.basis.kpoints[ik].spin,
                    maximum(full.residual_norms[ik][1:n_bands]),
                    maximum(full.residual_norms[ik]), full.n_iter[ik])
                   for ik in eachindex(full.λ)]
    write_csv(joinpath(RESULTS, "spectrum_residuals_" * id * ".csv"),
              ["k_index", "spin", "max_required_band_residual_Ha",
               "max_including_buffer_residual_Ha", "iterations"],
              diagnostics)
    println("SPECTRUM_REFINEMENT converged=$(full.converged) max_required_residual=",
            maximum(row[3] for row in diagnostics))
    flush(stdout)

    eig = DFTK.select_eigenpairs_all_kblocks(full, 1:n_bands)
    full = nothing
    GC.gc()
    if !eig.converged
        save_bands(joinpath(DATA, "attempt_bands_" * id * ".jld2"),
                   (; basis=result.basis, ψ=eig.X, eigenvalues=eig.λ); save_ψ=true)
        error("Spectrum did not converge for $id; diagnostics and orbitals saved")
    end
    @assert maximum(maximum, eig.residual_norms) < 1e-7
    eig
end

function spectral_analysis(config)
    id = config["source_id"]
    result = load_scfres(joinpath(DATA, "scfres_" * id * ".jld2"))
    @assert result.converged

    n_bands = maximum(length, result.eigenvalues)
    buffer = get(config, "buffer_bands", 8)
    maxiter = get(config, "spectrum_maxiter", 300)
    eig = _refine_spectrum(result, id, n_bands, buffer, maxiter)

    εF = DFTK.compute_occupation(result.basis, eig.λ; tol_n_elec=1e-10).εF
    highest = minimum(last, eig.λ)
    # Stay six Gaussian widths below the top stored band at every k-point.
    upper_eV = min(4.0, (highest - εF - 6 * result.basis.model.temperature) * HA2EV)
    upper_eV > 1.0 || error("Too few empty bands to plot $id")
    axis_eV = sort!(unique([collect(range(-10.0, upper_eV; length=801)); 0.0]))
    energies = εF .+ axis_eV ./ HA2EV

    pdos = compute_pdos(energies, result.basis, eig.X, eig.λ)
    groups = ["Cu1_3d", "Cu2_3d", "O1_2p", "O2_2p", "Eu_valence"]
    selectors = [
        label -> label.iatom == 1 && label.l == 2,
        label -> label.iatom == 2 && label.l == 2,
        label -> 7 <= label.iatom <= 10 && label.l == 1,
        label -> 11 <= label.iatom <= 14 && label.l == 1,
        label -> 3 <= label.iatom <= 6,
    ]
    curves = [DFTK.sum_pdos(pdos, [selector]) for selector in selectors]
    totals = [compute_dos(energy, result.basis, eig.λ) for energy in energies]

    header = ["E_minus_own_EF_eV"]
    for label in ["total"; groups]
        append!(header, [label * "_up", label * "_down"])
    end
    factor = HA2EV * N_FORMULA
    rows = Any[]
    for idx in eachindex(energies)
        values = Float64[axis_eV[idx]]
        arrays = Any[reshape(totals[idx], 1, :)]
        append!(arrays, [curves[g][idx:idx, :] for g in eachindex(groups)])
        for curve in arrays
            if result.basis.model.n_spin_components == 1
                append!(values, [curve[1] / (2factor), curve[1] / (2factor)])
            else
                append!(values, [curve[1, 1] / factor, curve[1, 2] / factor])
            end
        end
        push!(rows, values)
    end
    write_csv(joinpath(RESULTS, "pdos_" * id * ".csv"), header, rows)
    write_csv(joinpath(RESULTS, "pdos_EF_" * id * ".csv"), header,
              [rows[findfirst(iszero, axis_eV)]])
    save_bands(joinpath(DATA, "bands_" * id * ".jld2"),
               (; basis=result.basis, ψ=eig.X, eigenvalues=eig.λ, εF); save_ψ=true)
    open(joinpath(RESULTS, "spectrum_" * id * ".toml"), "w") do io
        TOML.print(io, Dict(
            "id" => id,
            "fermi_refined_Ha" => εF,
            "fermi_shift_from_scf_Ha" => εF - result.εF,
            "bands" => n_bands,
            "buffer_bands" => buffer,
            "eigensolver_maxiter" => maxiter,
            "max_eigen_residual_Ha" => maximum(maximum, eig.residual_norms),
            "upper_plot_eV" => upper_eV,
            "DOS_Ha_cell" => sum(compute_dos(εF, result.basis, eig.λ)),
            "energy_reference" => "each run's own Fermi level",
        ))
    end
    spin_plane(result, id)
    println("SPECTRUM_FINISH id=$id upper_eV=$upper_eV")
    flush(stdout)
    nothing
end

function frozen_susceptibility(result)
    basis = result.basis
    eigenvalues = result.eigenvalues
    if basis.model.spin_polarization == :none
        old = basis
        model = Model(old.model; spin_polarization=:collinear,
                      magnetic_moments=zeros(14))
        basis = PlaneWaveBasis(model, old.Ecut, old.fft_size, old.variational,
                               old.kgrid, old.symmetries_respect_rgrid,
                               old.use_symmetries_for_kpoint_reduction,
                               old.comm_kpts, old.architecture)
        @assert length(basis.kpoints) == 2length(old.kpoints)
        eigenvalues = [eigenvalues; deepcopy(eigenvalues)]
    end
    dos = compute_dos(result.εF, basis, eigenvalues)
    analytic = 4prod(dos) / sum(dos)

    function magnetization(b)
        shifted = [eigenvalues[ik] .+ (kpt.spin == 1 ? -b : b)
                   for (ik, kpt) in enumerate(basis.kpoints)]
        occ = DFTK.compute_occupation(basis, shifted; tol_n_elec=1e-10).occupation
        counts = [sum(basis.kweights[ik] * sum(occ[ik])
                      for ik in DFTK.krange_spin(basis, σ))
                  for σ = 1:2]
        counts[1] - counts[2]
    end
    step = 1e-6
    fd = (magnetization(step) - magnetization(-step)) / (2step)
    (; up_dos=dos[1], down_dos=dos[2], analytic, fd,
     relative_error=abs(fd - analytic) / max(abs(analytic), 1e-10))
end

function validate_nm_control(config)
    source = load_observables(config["source_id"])
    control = load_observables(config["control_id"])
    @assert source.converged && control.converged
    @assert source.basis.model.spin_polarization == :none
    @assert control.basis.model.spin_polarization == :collinear
    ΔE = control.energies.total - source.energies.total
    Δρ = norm(total_density(control.ρ) - total_density(source.ρ)) * sqrt(source.basis.dvol)
    net_moment = moment(control)
    passed = abs(ΔE) < 1e-7 && Δρ < 1e-6 && abs(net_moment) < 1e-8
    write_csv(joinpath(RESULTS, "nm_collinear_control.csv"),
              ["source_id", "control_id", "energy_difference_Ha",
               "density_difference", "M_muB_cell", "passed"],
              [(config["source_id"], config["control_id"], ΔE, Δρ, net_moment, passed)])
    passed || error("NM collinear zero-field control does not reproduce the NM solution")
    println("NM_CONTROL_PASSED ", ΔE, " ", Δρ)
    flush(stdout)
end

function compare_branch_check(config)
    reference = load_observables(config["source_id"])
    probe = load_observables(config["probe_id"])
    @assert reference.converged && probe.converged
    @assert reference.basis.model.n_electrons == probe.basis.model.n_electrons ==
            N_ELECTRONS
    @assert reference.basis.model.lattice == probe.basis.model.lattice
    @assert reference.basis.kgrid == probe.basis.kgrid
    @assert reference.basis.model.temperature == probe.basis.model.temperature
    @assert reference.basis.fft_size == probe.basis.fft_size

    ΔE = probe.energies.total - reference.energies.total
    Δρ = norm(probe.ρ - reference.ρ) * sqrt(reference.basis.dvol)
    cu0 = copper_moments(reference)
    cu = copper_moments(probe)
    moment_change = maximum(abs(cu[i].moment - cu0[i].moment) for i = 1:2)
    net_moment = moment(probe)
    near_ref = abs(ΔE) < 1e-7 && Δρ < 1e-6 && abs(net_moment) < 1e-5 &&
               moment_change < 1e-5
    write_csv(joinpath(RESULTS, "branch_check.csv"),
              ["reference_id", "probe_id", "energy_difference_Ha",
               "energy_difference_meV_fu", "density_L2_difference", "M_muB_cell",
               "Cu1_m_muB", "Cu2_m_muB", "maximum_Cu_moment_change",
               "near_AFM_reference"],
              [(config["source_id"], config["probe_id"], ΔE, ΔE * HA2EV * 1000 / N_FORMULA,
                Δρ, net_moment, cu[1].moment, cu[2].moment, moment_change, near_ref)])
    println("BRANCH_CHECK near_reference=$near_ref deltaE_Ha=$ΔE M=$net_moment")
    flush(stdout)
end

function response_analysis(config)
    state = config["state"]
    prefix = config["prefix"]
    zero_res = load_scfres(joinpath(DATA, "scfres_" * config["zero_id"] * ".jld2");
                           skip_hamiltonian=true)
    @assert zero_res.converged

    function record(res, b)
        cu = copper_moments(res)
        (b, moment(res), res.energies.total, last(res.history_Δρ),
         cu[1].moment, cu[2].moment, res.εF, sum(total_density(res.ρ)) * res.basis.dvol)
    end
    records = [record(zero_res, 0.0)]
    slopes = Any[]
    steps = get(config, "steps", [5e-4, 1e-3])
    pauli = frozen_susceptibility(zero_res)
    @assert isfinite(pauli.analytic) && isfinite(pauli.fd)
    pauli.relative_error < 1e-3 ||
        error("Frozen-band finite-difference/unit check failed")

    for step in steps
        tag = @sprintf("%.0f", step * 1e6)
        plus = load_observables(prefix * "_p" * tag)
        minus = load_observables(prefix * "_m" * tag)
        @assert plus.converged && minus.converged
        @assert plus.basis.model.n_electrons == minus.basis.model.n_electrons ==
                zero_res.basis.model.n_electrons == N_ELECTRONS
        @assert plus.basis.model.lattice == minus.basis.model.lattice ==
                zero_res.basis.model.lattice
        @assert plus.basis.kgrid == minus.basis.kgrid == zero_res.basis.kgrid
        @assert plus.basis.fft_size == minus.basis.fft_size == zero_res.basis.fft_size
        @assert plus.basis.Ecut == minus.basis.Ecut == zero_res.basis.Ecut
        @assert plus.basis.model.temperature == minus.basis.model.temperature ==
                zero_res.basis.model.temperature

        m_plus, m_minus, m_zero = moment(plus), moment(minus), moment(zero_res)
        slope = (m_plus - m_minus) / (2step * N_FORMULA)
        even = (m_plus + m_minus - 2m_zero) / (2step * N_FORMULA)
        chi_T = slope * BHA_PER_T
        E_plus = plus.energies.total - zero_res.energies.total
        E_minus = minus.energies.total - zero_res.energies.total
        energy_slope = -(E_plus + E_minus) / (step^2 * N_FORMULA)
        ratio = iszero(pauli.analytic) ? NaN : slope / (pauli.analytic / N_FORMULA)
        push!(slopes, (state, step, slope, chi_T, chi_T * MOLAR_FACTOR, even,
                       pauli.analytic / N_FORMULA, pauli.up_dos, pauli.down_dos,
                       pauli.fd, pauli.relative_error, energy_slope,
                       energy_slope * BHA_PER_T, slope >= 0, ratio))
        push!(records, record(plus, step))
        push!(records, record(minus, -step))
    end

    out_prefix = get(config, "output_prefix", prefix)
    write_csv(joinpath(RESULTS, "susceptibility_" * out_prefix * ".csv"),
              ["state", "step_Ha", "chi_muB_Ha_fu", "chi_muB_T_fu", "chi_emu_mol_Oe",
               "even_response_muB_Ha_fu", "frozen_chi_muB_Ha_fu", "DOS_up_Ha_cell",
               "DOS_down_Ha_cell", "frozen_FD_muB_Ha_cell", "frozen_FD_relative_error",
               "energy_curvature_chi_muB_Ha_fu", "energy_curvature_chi_muB_T_fu",
               "nonnegative_response", "selfconsistent_over_frozen"],
              slopes)
    write_csv(joinpath(RESULTS, "field_moments_" * out_prefix * ".csv"),
              ["b_Ha", "M_muB_cell", "E_total_Ha", "residual", "Cu1_m_muB",
               "Cu2_m_muB", "EF_Ha", "N_density"],
              records)
    println("RESPONSE_FINISH ", prefix, " slopes=", slopes)
    flush(stdout)
    nothing
end
