module ECCOB1

using Dates
using DFTK
using JLD2
using LinearAlgebra
using Printf
using PseudoPotentialData
using SHA
using Statistics
using TOML
using Unitful
using UnitfulAtomic

const PROJECT = normpath(joinpath(@__DIR__, ".."))
const BENCHMARK = normpath(joinpath(PROJECT, "..", "benchmark_afm14"))
const DATA = joinpath(PROJECT, "data", "b1")
const RESULTS = joinpath(PROJECT, "results", "b1")
const LOGS = joinpath(PROJECT, "logs", "b1")

const N_ELECTRONS = 130.3
const N_FORMULA = 2
const HA2EV = ustrip(u"eV", auconvert(u"eV", 1.0))
const BOHR2ANG = ustrip(u"Å", auconvert(u"Å", 1.0))
const BHA_PER_T = 0.5 * austrip(1u"T")
const MOLAR_FACTOR = 6.02214076e23 * 9.2740100783e-21 / 1e4
const MOMENTS_AFM = [1.0, -1.0, zeros(12)...]
const FAMILY = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")

include(joinpath(BENCHMARK, "build_structure.jl"))
include(joinpath(@__DIR__, "coupled_solver.jl"))

function write_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ','))
        for row in rows
            println(io, join(row, ','))
        end
    end
end

function prepare_pseudos()
    out_dir = joinpath(DATA, "pseudos")
    mkpath(out_dir)
    paths = Dict("Eu" => joinpath(BENCHMARK, "pseudos_3plus", "Eu.upf"),
                 "Cu" => FAMILY[:Cu], "O" => FAMILY[:O])
    rows = Any[]
    for element in ("Eu", "Cu", "O")
        source = paths[element]
        destination = joinpath(out_dir, element * ".upf")
        isfile(destination) || cp(source, destination)
        digest = bytes2hex(sha256(read(source)))
        @assert bytes2hex(sha256(read(destination))) == digest
        push!(rows, (element, destination, digest))
    end
    write_csv(joinpath(RESULTS, "pseudopotentials.csv"),
              ["element", "path", "sha256"], rows)
end

function host_model(state, temperature, b=0.0; collinear_control=false, U=7)
    structure = build_structure()
    Cu = ElementPsp(:Cu, load_psp(joinpath(DATA, "pseudos", "Cu.upf")))
    O = ElementPsp(:O, load_psp(joinpath(DATA, "pseudos", "O.upf")))
    Eu = ElementPsp(:Eu, load_psp(joinpath(DATA, "pseudos", "Eu.upf")))
    elements = Dict(:Cu => Cu, :RE => Eu, :O1 => O, :O2 => O)
    atoms = [elements[sp] for sp in structure.species]
    @assert [DFTK.n_elec_valence(el) for el in (Eu, Cu, O)] == [11, 19, 6]
    @assert DFTK.n_electrons_from_atoms(atoms) == 130
    @assert length(atoms) == 14

    terms = Any[Hubbard(OrbitalManifold(Cu, "3D") => U * u"eV")]
    if b != 0 || collinear_control
        push!(terms, MagneticField((0.0, 0.0, b)))
    end
    collinear = state == "afm" || b != 0 || collinear_control
    moments = state == "afm" ? MOMENTS_AFM : zeros(14)

    model_DFT(structure.lattice, atoms, structure.positions;
              functionals=PBE(), extra_terms=terms, n_electrons=N_ELECTRONS,
              disable_electrostatics_check=true, temperature,
              smearing=Smearing.Gaussian(),
              spin_polarization=collinear ? :collinear : :none,
              magnetic_moments=collinear ? moments : Float64[])
end

function preflight()
    mkpath(DATA)
    mkpath(RESULTS)
    mkpath(LOGS)
    prepare_pseudos()
    structure = build_structure()
    @assert abs(det(structure.lattice)) ≈ structure.a^2 * structure.c
    for state in ("afm", "nm")
        model = host_model(state, 0.003)
        @assert model.n_electrons === N_ELECTRONS
        @assert model.lattice == structure.lattice
    end
    rows = [(i, structure.species[i], structure.positions[i]...,
             (structure.lattice * structure.positions[i] * BOHR2ANG)...)
            for i in eachindex(structure.species)]
    write_csv(joinpath(RESULTS, "structure.csv"),
              ["atom", "label", "f1", "f2", "f3", "x_A", "y_A", "z_A"], rows)
    println("PREFLIGHT_OK atoms=14 formula_units=2 electrons=130.3 Ecut=40 U_Cu_eV=7")
    println("DFTK_SOURCE=", pkgdir(DFTK))
    println("b_Ha_per_T=", BHA_PER_T, " molar_factor=", MOLAR_FACTOR)
    flush(stdout)
end

function moment(result)
    result.basis.model.spin_polarization == :none && return 0.0
    sum(spin_density(result.ρ)) * result.basis.dvol
end

function copper_moments(result)
    occupations = result.hubbard_n[1]
    map(1:size(occupations, 2)) do iatom
        up = real(tr(occupations[1, iatom, iatom]))
        down = size(occupations, 1) == 1 ? up : real(tr(occupations[2, iatom, iatom]))
        (; up, down, moment=up - down, charge=up + down)
    end
end

function _adapt_spin_density(ρ, target_spin::Int)
    source_spin = size(ρ, 4)
    if source_spin == 1 && target_spin == 2
        return repeat(ρ ./ 2; outer=(1, 1, 1, 2))
    elseif source_spin == 2 && target_spin == 1
        return reshape(total_density(ρ), size(ρ)[1:3]..., 1)
    end
    copy(ρ)
end

function _adapt_spin_hubbard(hubbard_n, source_spin::Int, target_spin::Int)
    if source_spin == 1 && target_spin == 2
        return [deepcopy(repeat(manifold; outer=(2, 1, 1))) for manifold in hubbard_n]
    elseif source_spin == 2 && target_spin == 1
        return map(hubbard_n) do manifold
            n_atoms = size(manifold, 2)
            averaged = [(manifold[1, i, j] + manifold[2, i, j]) / 2
                        for i = 1:n_atoms, j = 1:n_atoms]
            reshape(averaged, 1, n_atoms, n_atoms)
        end
    end
    deepcopy(hubbard_n)
end

function _same_kpoint_sampling(path, basis)
    JLD2.jldopen(path, "r") do file
        source_model = file["model"]
        source_model.lattice == basis.model.lattice &&
            source_model.positions == basis.model.positions &&
            source_model.n_spin_components == basis.model.n_spin_components &&
            file["fft_size"] == basis.fft_size &&
            file["Ecut"] == basis.Ecut &&
            file["variational"] == basis.variational &&
            file["kcoords"] == DFTK.irreducible_kcoords_global(basis) &&
            file["kweights"] == DFTK.irreducible_kweights_global(basis)
    end
end

function warm_start(basis, path)
    isempty(path) && return (;)
    # When smearing or Zeeman field changes at identical k/FFT sampling, loading directly
    # into the target basis avoids rebuilding atomic projectors a second time.
    same_sampling = _same_kpoint_sampling(path, basis)
    old = same_sampling ? load_scfres(path, basis; skip_hamiltonian=true, strict=true) :
                          load_scfres(path; skip_hamiltonian=true)
    println("WARM_START same_sampling=$same_sampling source=$path")
    flush(stdout)
    @assert old.basis.model.lattice == basis.model.lattice

    target_spin = basis.model.n_spin_components
    source_spin = old.basis.model.n_spin_components
    ρ = _adapt_spin_density(old.ρ, target_spin)
    if old.basis.fft_size != basis.fft_size
        ρ = DFTK.transfer_density(ρ, old.basis, basis)
    end
    ρ .*= N_ELECTRONS / (sum(total_density(ρ)) * basis.dvol)
    hubbard_n = _adapt_spin_hubbard(old.hubbard_n, source_spin, target_spin)

    # Density/Hubbard-only checkpoints remain valid warm starts without saved orbitals.
    if isnothing(old.ψ)
        println("WARM_START density_Hubbard_only=true")
        flush(stdout)
        return (; ρ, hubbard_n)
    end

    # Map each target k-point to its nearest source k-point as an orbital guess.
    indices = map(basis.kpoints) do kpt
        spin = source_spin == 1 ? 1 : kpt.spin
        candidates = collect(DFTK.krange_spin(old.basis, spin))
        distance(ik) = norm(old.basis.kpoints[ik].coordinate - kpt.coordinate)
        candidates[argmin(distance.(candidates))]
    end
    ψ = same_sampling ? old.ψ : map(enumerate(basis.kpoints)) do (ik, kpt)
        idx = indices[ik]
        DFTK.interpolate_kpoint(old.ψ[idx], old.basis, old.basis.kpoints[idx],
                                basis, kpt, Val(1))
    end
    eigenvalues = [copy(old.eigenvalues[idx]) for idx in indices]
    occupation = DFTK.compute_occupation(basis, eigenvalues; tol_n_elec=1e-10).occupation
    (; ρ, ψ, hubbard_n, occupation, eigenvalues)
end

function uniform_spin_seed(basis, warm, seed)
    @assert basis.model.n_spin_components == 2
    ρ = copy(warm.ρ)
    current = sum(spin_density(ρ)) * basis.dvol
    change = seed - current
    ρ_tot = total_density(ρ)
    ρ[:, :, :, 1] .+= (change / (2N_ELECTRONS)) .* ρ_tot
    ρ[:, :, :, 2] .-= (change / (2N_ELECTRONS)) .* ρ_tot

    occupations = deepcopy(warm.hubbard_n)
    manifold = occupations[1]
    # Transfer minority-spin charge from Cu1 down to Cu2 up along the lowest-occupation
    # 3d eigenvector, which carries the doped minority band in the AFM guess.
    for (spin, iatom, sign) in ((2, 1, -1), (1, 2, 1))
        eig = eigen!(Hermitian(copy(manifold[spin, iatom, iatom])))
        vec_min = eig.vectors[:, argmin(eig.values)]
        manifold[spin, iatom, iatom] .+= (sign * change / 2) .* (vec_min * vec_min')
    end
    println("INITIAL_UNIFORM_SPIN_SEED M_muB_cell=$seed")
    merge(warm, (; ρ, hubbard_n=occupations))
end

scf_header() = [
    "id", "state", "role", "spin_mode", "k", "temperature_Ha", "b_Ha",
    "converged", "E_total_Ha", "E_without_entropy_Ha", "E_Hubbard_Ha", "EF_Ha",
    "DOS_Ha_cell", "DOS_eV_fu", "N_density", "N_occupation", "M_muB_cell",
    "M_muB_fu", "M_absolute_cell", "Cu1_m_muB", "Cu2_m_muB", "Cu1_d_count",
    "Cu2_d_count", "residual", "iterations", "elapsed_s", "nk_spin_resolved",
    "nsym", "nbands_converged", "nbands_computed", "maxrss_GiB", "warm_path",
    "M_occupation_muB_cell", "M_density_minus_occupation",
]

function _occupation_moment(result)
    basis = result.basis
    basis.model.spin_polarization == :none && return 0.0
    counts = [sum(basis.kweights[ik] * sum(result.occupation[ik])
                  for ik in DFTK.krange_spin(basis, σ))
              for σ = 1:2]
    counts[1] - counts[2]
end

function save_summary(result, config, elapsed)
    basis = result.basis
    density_count = sum(total_density(result.ρ)) * basis.dvol
    occupation_count = DFTK.weighted_ksum(basis, sum.(result.occupation))
    dos = sum(compute_dos(result))
    net_moment = moment(result)
    occ_moment = _occupation_moment(result)
    abs_moment = basis.model.spin_polarization == :none ? 0.0 :
        sum(abs, spin_density(result.ρ)) * basis.dvol
    cu = copper_moments(result)

    row = [
        config["id"], config["state"], get(config, "role", "convergence"),
        basis.model.spin_polarization, config["k"], config["temperature"],
        get(config, "b", 0.0), result.converged, result.energies.total,
        result.energies.total - result.energies.Entropy, result.energies.Hubbard,
        result.εF, dos, dos / (HA2EV * N_FORMULA), density_count, occupation_count,
        net_moment, net_moment / N_FORMULA, abs_moment, cu[1].moment, cu[2].moment,
        cu[1].charge, cu[2].charge, last(result.history_Δρ), result.n_iter,
        elapsed, length(basis.kpoints), length(basis.model.symmetries),
        result.n_bands_converge, maximum(length, result.eigenvalues),
        Sys.maxrss() / 2.0^30, get(config, "warm_path", ""),
        occ_moment, net_moment - occ_moment,
    ]
    write_csv(joinpath(RESULTS, config["id"] * ".csv"), scf_header(), [row])
    @assert abs(density_count - N_ELECTRONS) < 1e-8
    @assert abs(occupation_count - N_ELECTRONS) < 1e-8
    @assert abs(net_moment - occ_moment) < 1e-8
    println("RESULT id=$(config["id"]) E=$(result.energies.total) M=$net_moment ",
            "Cu_m=$(cu[1].moment),$(cu[2].moment) DOS=$dos ",
            "residual=$(last(result.history_Δρ)) time_s=$elapsed")
    flush(stdout)
end

function _build_diagtolalg(config, eigen_floor)
    if get(config, "tight_diagonalization", false)
        return AdaptiveDiagtol(; diagtol_first=1e-10, diagtol_max=1e-8,
                               ratio_ρdiff=5e-4, diagtol_min=eigen_floor)
    end
    AdaptiveDiagtol(; diagtol_first=1e-5, diagtol_max=1e-4,
                    ratio_ρdiff=5e-4, diagtol_min=eigen_floor)
end

function _build_scf_solver(config, state, tol, is_field)
    coupled = get(config, "coupled_hubbard", true)
    coupled || return ScfAndersonDensitySolver()
    default_n_tol = is_field ? 1e-10 : 1e-9
    n_tol = min(tol, get(config, "Hubbard_tolerance", default_n_tol))
    history = get(config, "anderson_history", 10)
    preserve_afm = get(config, "preserve_afm_symmetry",
                       state == "afm" && get(config, "b", 0.0) == 0.0 &&
                           get(config, "role", "convergence") == "convergence")
    if preserve_afm
        return AFMSymmetryCoupledSolver(n_tol, history)
    end
    CoupledHubbardSolver(; tolerance=n_tol, history)
end

function _verify_standard_scf(basis, result, config, tol, eigen_floor, bands,
                              callback, solver, path, start_time)
    id = config["id"]
    println("VERIFY_STANDARD_SCF ", id)
    flush(stdout)
    verify_damping = get(config, "verification_damping", get(config, "damping", 0.3))
    verify_diagtol = AdaptiveDiagtol(; diagtol_first=min(1e-10, eigen_floor),
                                     diagtol_max=1e-8, ratio_ρdiff=5e-4,
                                     diagtol_min=eigen_floor)
    verified = self_consistent_field(basis; tol,
                                     maxiter=get(config, "verification_maxiter", 6),
                                     seed=1234, damping=verify_damping,
                                     ρ=result.ρ, ψ=result.ψ, occupation=result.occupation,
                                     eigenvalues=result.eigenvalues,
                                     hubbard_n=result.hubbard_n, nbandsalg=bands,
                                     callback, diagtolalg=verify_diagtol)
    Δn = norm(pack_hubbard(verified.hubbard_n) - pack_hubbard(result.hubbard_n))
    println("VERIFY_RESULT converged=$(verified.converged) Hubbard_change=$Δn")
    open(joinpath(RESULTS, "verification_" * id * ".toml"), "w") do io
        TOML.print(io, Dict(
            "id" => id,
            "ordinary_scf_converged" => verified.converged,
            "ordinary_density_residual" => last(verified.history_Δρ),
            "ordinary_iterations" => verified.n_iter,
            "Hubbard_change" => Δn,
            "ordinary_damping" => verify_damping,
            "eigen_tolerance_floor_Ha" => eigen_floor,
            "coupled_Hubbard_tolerance" => solver.tolerance,
        ))
    end
    if !verified.converged || Δn >= 1e-7
        failed = merge(result, (; converged=false))
        save_scfres(path, failed; save_ψ=true)
        save_summary(failed, config, time() - start_time)
    end
    verified.converged || error("Ordinary DFTK SCF could not verify $id")
    Δn < 1e-7 || error("Hubbard fixed point changed during verification")
    merge(verified, (; n_iter=result.n_iter + verified.n_iter,
                     n_matvec=result.n_matvec + verified.n_matvec,
                     history_Δρ=[result.history_Δρ; verified.history_Δρ],
                     history_Etot=[result.history_Etot; verified.history_Etot]))
end

function solve(config)
    id = config["id"]
    state = config["state"]
    tol = get(config, "tol", 1e-8)
    model = host_model(state, config["temperature"], get(config, "b", 0.0);
                       collinear_control=get(config, "collinear_control", false))
    basis = PlaneWaveBasis(model; Ecut=40, kgrid=fill(config["k"], 3))
    path = joinpath(DATA, "scfres_" * id * ".jld2")

    if isfile(path)
        result = load_scfres(path, basis; skip_hamiltonian=true)
        if result.converged && last(result.history_Δρ) < tol
            println("REUSE ", id)
            save_summary(result, config, get(config, "previous_elapsed_s", 0.0))
            return nothing
        end
    end

    warm = warm_start(basis, get(config, "warm_path", ""))
    GC.gc()  # Release source basis/orbitals before entering SCF on larger meshes.
    if isempty(warm)
        moments = state == "afm" ? MOMENTS_AFM : zeros(14)
        warm = (; ρ=guess_density(basis, moments))
    end
    if haskey(config, "initial_uniform_spin_seed")
        warm = uniform_spin_seed(basis, warm, config["initial_uniform_spin_seed"])
    end

    println("START id=$id state=$state k=$(config["k"]) ",
            "temperature=$(config["temperature"]) b=$(get(config, "b", 0.0)) ",
            "spin=$(model.spin_polarization) nk=$(length(basis.kpoints)) ",
            "nsym=$(length(model.symmetries)) fft=$(basis.fft_size)")
    flush(stdout)

    checkpoint = joinpath(DATA, "checkpoint_" * id * ".jld2")
    default_callback = ScfDefaultCallback()
    callback = info -> (default_callback(info); flush(stdout); info)

    is_field = get(config, "role", "convergence") == "field"
    eigen_floor = get(config, "eigen_tolerance_floor", is_field ? 1e-11 : 1e-10)
    diagtolalg = _build_diagtolalg(config, eigen_floor)
    kwargs = kwargs_scf_checkpoints(basis; filename=checkpoint, callback, diagtolalg,
                                    save_ψ=get(config, "save_checkpoint_wavefunctions",
                                               true),
                                    warm...)
    println("DIAGONALIZATION_SETTINGS ", kwargs.diagtolalg)
    flush(stdout)

    bands = AdaptiveBands(model; occupation_threshold=1e-12)
    coupled = get(config, "coupled_hubbard", true)
    solver = _build_scf_solver(config, state, tol, is_field)
    println("SCF_SOLVER ", solver)
    flush(stdout)

    start_time = time()
    result = self_consistent_field(basis; tol, maxiter=get(config, "maxiter", 100),
                                   seed=1234, damping=get(config, "damping", 0.3),
                                   nbandsalg=bands, solver, kwargs...)
    warm = (;)
    kwargs = (;)
    GC.gc()

    if result.converged && coupled
        result = _verify_standard_scf(basis, result, config, tol, eigen_floor, bands,
                                      callback, solver, path, start_time)
    end

    elapsed = time() - start_time
    GC.gc()
    save_scfres(path, result; save_ψ=true)
    save_summary(result, config, elapsed)
    result.converged || error("SCF $id did not converge; saved result and checkpoint")
    println("FINISH id=$id maxrss_GiB=$(Sys.maxrss() / 2.0^30) ", now())
    flush(stdout)
    nothing
end

function resource_check(config)
    GC.gc()
    rows = Any[]
    for mesh in config["meshes"]
        free_before = Sys.free_memory() / 2.0^30
        model = host_model("afm", 0.003)
        basis = PlaneWaveBasis(model; Ecut=40, kgrid=fill(mesh, 3))
        n_pw = length.(getproperty.(basis.kpoints, :G_vectors))
        ψ_bytes = sum(n_pw) * 80 * sizeof(ComplexF64)
        push!(rows, (mesh, length(basis.kpoints), minimum(n_pw), maximum(n_pw),
                     ψ_bytes / 2.0^30, Base.summarysize(basis) / 2.0^30,
                     free_before, Sys.free_memory() / 2.0^30,
                     Sys.total_memory() / 2.0^30, Sys.maxrss() / 2.0^30, getpid()))
        println("RESOURCE_CHECK k=$mesh nk=$(length(basis.kpoints)) ",
                "psi_GiB=$(ψ_bytes / 2.0^30) ",
                "free_GiB=$(Sys.free_memory() / 2.0^30)")
        flush(stdout)
        basis = nothing
        GC.gc()
    end
    write_csv(joinpath(RESULTS, "resource_check.csv"),
              ["k", "spin_resolved_kpoints", "minimum_plane_waves", "maximum_plane_waves",
               "one_80band_wavefunction_set_GiB", "basis_payload_GiB", "free_before_GiB",
               "free_after_basis_GiB", "physical_RAM_GiB", "worker_peak_RSS_GiB",
               "worker_pid"],
              rows)
end

include(joinpath(@__DIR__, "analysis.jl"))

function run_job(config)
    snapshots = joinpath(LOGS, "script_snapshots")
    mkpath(snapshots)
    for name in ("common.jl", "coupled_solver.jl", "analysis.jl")
        bytes = read(joinpath(@__DIR__, name))
        digest = bytes2hex(sha256(bytes))
        destination = joinpath(snapshots, digest * "_" * name)
        isfile(destination) || write(destination, bytes)
    end

    kind = get(config, "kind", "scf")
    try
        if kind == "scf"
            solve(config)
        elseif kind == "preflight"
            preflight()
        elseif kind == "spectrum"
            spectral_analysis(config)
        elseif kind == "response"
            response_analysis(config)
        elseif kind == "nm_control"
            validate_nm_control(config)
        elseif kind == "grid_check"
            grid_energy_check(config)
        elseif kind == "branch_validation"
            compare_branch_check(config)
        elseif kind == "resource_check"
            resource_check(config)
        else
            error("Unknown B1 job kind: $kind")
        end
    catch
        write(joinpath(@__DIR__, "jobs", "shutdown"),
              "Stopped after failed B1 job $(config["id"]); " *
              "inspect its log before resuming.\n")
        rethrow()
    end
end

end # module ECCOB1
