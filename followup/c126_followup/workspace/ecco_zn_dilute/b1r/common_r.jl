# B1-R: converged doped AFM host with anisotropic k-meshes and file-based warm starts.
# Reuses the B1 model, solvers, and acceptance rules (`b1/common.jl`, module `ECCOB1`).

include(joinpath(@__DIR__, "..", "b1", "common.jl"))

module ECCOB1R

using Dates
using DFTK
using JLD2
using LinearAlgebra
using Printf
using TOML
import Main.ECCOB1

const B1 = ECCOB1
const PROJECT = B1.PROJECT
const DATA = joinpath(PROJECT, "data", "b1r")
const RESULTS = joinpath(PROJECT, "results", "b1r")
const LOGS = joinpath(PROJECT, "logs", "b1r")
const N_ELECTRONS = B1.N_ELECTRONS
const ECUT = 40
const U_REF = 7

mkpath(DATA)
mkpath(RESULTS)
mkpath(LOGS)

meshlabel(kgrid) = join(kgrid, 'x')

"""
    id_settings(id)

Extract optional `_U<eV>` (Hubbard U on Cu 3d) and `_E<Ha>` (cutoff) suffixes from a job
id, defaulting to `U = 7` eV and `Ecut = 40` Ha.
"""
function id_settings(id)
    match_u = match(r"_U(\d+)(?:_|$)", id)
    match_e = match(r"_E(\d+)(?:_|$)", id)
    U = isnothing(match_u) ? U_REF : parse(Int, match_u[1])
    Ecut = isnothing(match_e) ? ECUT : parse(Int, match_e[1])
    (; U, Ecut)
end

function host_model(id, state, temperature, b=0.0; kwargs...)
    B1.host_model(state, temperature, b; U=id_settings(id).U, kwargs...)
end

"""Read `(; ρ, hubbard_n, fft_size, Ecut)` from a slim warm extract or saved `scfres`."""
function read_warm(path)
    jldopen(path, "r") do file
        # Legacy extracts predate the Ecut check and were all run at 40 Ha.
        Ecut = haskey(file, "Ecut") ? file["Ecut"] : ECUT
        (; ρ=file["ρ"], hubbard_n=file["hubbard_n"],
         fft_size=Tuple(file["fft_size"]), Ecut)
    end
end

function warm_start(basis, path)
    warm = read_warm(path)
    source_spin = size(warm.ρ, 4)
    target_spin = basis.model.n_spin_components
    ρ = B1._adapt_spin_density(warm.ρ, target_spin)
    hubbard_n = B1._adapt_spin_hubbard(warm.hubbard_n, source_spin, target_spin)

    if warm.fft_size != basis.fft_size
        # A Γ-only helper basis on the source FFT grid suffices to transfer ρ.
        helper = PlaneWaveBasis(basis.model; Ecut=warm.Ecut, kgrid=[1, 1, 1],
                                fft_size=warm.fft_size)
        ρ = DFTK.transfer_density(ρ, helper, basis)
        helper = nothing
        GC.gc()
    end
    ρ .*= N_ELECTRONS / (sum(total_density(ρ)) * basis.dvol)
    println("WARM_START source=$path source_fft=$(warm.fft_size) ",
            "target_fft=$(basis.fft_size) source_Ecut=$(warm.Ecut) ",
            "target_Ecut=$(basis.Ecut) spin $source_spin->$target_spin")
    flush(stdout)
    (; ρ, hubbard_n)
end

const HEADER = [
    "id", "state", "role", "spin_mode", "mesh", "temperature_Ha", "b_Ha",
    "converged", "E_total_Ha", "E_without_entropy_Ha", "EF_Ha", "DOS_Ha_cell",
    "DOS_eV_fu", "N_density", "N_occupation", "M_muB_cell", "M_absolute_cell",
    "Cu1_m_muB", "Cu2_m_muB", "residual", "iterations", "elapsed_s",
    "nk_spin_resolved", "nsym", "fft", "nbands", "maxrss_GiB", "warm_path",
    "U_eV", "Ecut_Ha",
]

function save_summary(result, config, elapsed)
    basis = result.basis
    n_dens = sum(total_density(result.ρ)) * basis.dvol
    n_occ = DFTK.weighted_ksum(basis, sum.(result.occupation))
    dos = sum(compute_dos(result))
    net_moment = B1.moment(result)
    abs_moment = basis.model.spin_polarization == :none ? 0.0 :
        sum(abs, spin_density(result.ρ)) * basis.dvol
    cu = B1.copper_moments(result)

    row = [
        config["id"], config["state"], get(config, "role", "convergence"),
        basis.model.spin_polarization, meshlabel(config["kgrid"]), config["temperature"],
        get(config, "b", 0.0), result.converged, result.energies.total,
        result.energies.total - result.energies.Entropy, result.εF, dos,
        dos / (B1.HA2EV * B1.N_FORMULA), n_dens, n_occ, net_moment, abs_moment,
        cu[1].moment, cu[2].moment, last(result.history_Δρ), result.n_iter, elapsed,
        length(basis.kpoints), length(basis.symmetries), join(basis.fft_size, 'x'),
        maximum(length, result.eigenvalues), Sys.maxrss() / 2.0^30,
        get(config, "warm_path", ""), id_settings(config["id"]).U, basis.Ecut,
    ]
    B1.write_csv(joinpath(RESULTS, config["id"] * ".csv"), HEADER, [row])
    @assert abs(n_dens - N_ELECTRONS) < 1e-8
    @assert abs(n_occ - N_ELECTRONS) < 1e-8
    @printf("RESULT id=%s E=%.12f M=%.3e Cu=%.9f/%.9f DOS_eV_fu=%.6f EF=%.9f \
            residual=%.3e time_s=%.0f maxrss=%.1f\n",
            config["id"], result.energies.total, net_moment, cu[1].moment, cu[2].moment,
            dos / (B1.HA2EV * B1.N_FORMULA), result.εF, last(result.history_Δρ),
            elapsed, Sys.maxrss() / 2.0^30)
    flush(stdout)
end

"""Converged and verified zero-field or finite-field SCF under B1 acceptance rules."""
function solve(config)
    id = config["id"]
    state = config["state"]
    tol = get(config, "tol", 1e-8)
    b = get(config, "b", 0.0)
    path = joinpath(DATA, "scfres_" * id * ".jld2")
    if isfile(path) && isfile(joinpath(RESULTS, id * ".csv"))
        println("SKIP_ACCEPTED id=$id")
        flush(stdout)
        return nothing
    end

    settings = id_settings(id)
    model = host_model(id, state, config["temperature"], b;
                       collinear_control=get(config, "collinear_control", false))
    basis = PlaneWaveBasis(model; Ecut=settings.Ecut, kgrid=config["kgrid"])
    println("START id=$id state=$state mesh=$(meshlabel(config["kgrid"])) b=$b ",
            "U=$(settings.U) eV Ecut=$(settings.Ecut) Ha ",
            "spin=$(model.spin_polarization) nk=$(length(basis.kpoints)) ",
            "nsym=$(length(basis.symmetries)) fft=$(basis.fft_size) ", now())
    flush(stdout)

    warm = warm_start(basis, joinpath(PROJECT, config["warm_path"]))
    GC.gc()

    checkpoint = joinpath(DATA, "checkpoint_" * id * ".jld2")
    default_callback = ScfDefaultCallback()
    callback = info -> (default_callback(info); flush(stdout); info)

    is_field = get(config, "role", "convergence") == "field"
    eigen_floor = is_field ? 1e-11 : 1e-10
    diagtolalg = AdaptiveDiagtol(; diagtol_first=1e-5, diagtol_max=1e-4,
                                 ratio_ρdiff=5e-4, diagtol_min=eigen_floor)
    kwargs = kwargs_scf_checkpoints(basis; filename=checkpoint, callback, diagtolalg,
                                    save_ψ=false, warm...)
    bands = AdaptiveBands(model; occupation_threshold=1e-12)
    hubbard_tol = min(tol, is_field ? 1e-10 : 1e-9)
    solver = if state == "afm" && b == 0.0 && !is_field
        B1.AFMSymmetryCoupledSolver(hubbard_tol, 10)
    else
        B1.CoupledHubbardSolver(; tolerance=hubbard_tol, history=10)
    end
    println("SCF_SOLVER ", solver)
    flush(stdout)

    start_time = time()
    result = self_consistent_field(basis; tol, maxiter=get(config, "maxiter", 100),
                                   seed=1234, damping=get(config, "damping", 0.3),
                                   nbandsalg=bands, solver, kwargs...)
    warm = (;)
    kwargs = (;)
    GC.gc()
    result.converged ||
        error("SCF $id did not converge (checkpoint kept for restart)")

    println("VERIFY_STANDARD_SCF ", id)
    flush(stdout)
    verify_diagtol = AdaptiveDiagtol(; diagtol_first=min(1e-10, eigen_floor),
                                     diagtol_max=1e-8, ratio_ρdiff=5e-4,
                                     diagtol_min=eigen_floor)
    verified = self_consistent_field(basis; tol, maxiter=6, seed=1234,
                                     damping=get(config, "verification_damping", 0.3),
                                     ρ=result.ρ, ψ=result.ψ, occupation=result.occupation,
                                     eigenvalues=result.eigenvalues,
                                     hubbard_n=result.hubbard_n, nbandsalg=bands,
                                     callback, diagtolalg=verify_diagtol)
    Δn = norm(B1.pack_hubbard(verified.hubbard_n) - B1.pack_hubbard(result.hubbard_n))
    open(joinpath(RESULTS, "verification_" * id * ".toml"), "w") do io
        TOML.print(io, Dict(
            "id" => id,
            "ordinary_scf_converged" => verified.converged,
            "ordinary_density_residual" => last(verified.history_Δρ),
            "ordinary_iterations" => verified.n_iter,
            "Hubbard_change" => Δn,
        ))
    end
    println("VERIFY_RESULT converged=$(verified.converged) Hubbard_change=$Δn")
    flush(stdout)
    verified.converged || error("Ordinary DFTK SCF could not verify $id")
    Δn < 1e-7 || error("Hubbard fixed point changed during verification of $id")

    elapsed = time() - start_time
    save_scfres(path, verified; save_ψ=get(config, "save_psi", false))
    save_summary(verified, config, elapsed)
    isfile(checkpoint) && rm(checkpoint)
    println("FINISH id=$id maxrss_GiB=$(Sys.maxrss() / 2.0^30) ", now())
    flush(stdout)
    nothing
end

end # module ECCOB1R
