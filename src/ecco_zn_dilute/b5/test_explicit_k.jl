# PLAN_v4 verification: confirm that `ExplicitKpoints` reproduces the identical
# `MonkhorstPack` basis, symmetries, energy, and one ordinary SCF step.
#   julia --startup-file=no --threads=<n> --project=env_i9 b5/test_explicit_k.jl [c28|c56]

using Dates
using DFTK
using LinearAlgebra
using Printf
using TOML

include(joinpath(@__DIR__, "affinity.jl"))
include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))

const B = ECCOB2R

function _evaluate_kgrid(model, kgrid, fft_size, src_path)
    basis = PlaneWaveBasis(model; Ecut=B.R.ECUT, kgrid, fft_size)
    state = load_scfres(src_path, basis; skip_hamiltonian=true)
    E_state = DFTK.energy(basis, state.ψ, state.occupation;
                          ρ=state.ρ, hubbard_n=state.hubbard_n,
                          eigenvalues=state.eigenvalues, εF=state.εF).energies.total
    diagtolalg = AdaptiveDiagtol(; diagtol_first=1e-10, diagtol_max=1e-8,
                                 ratio_ρdiff=5e-4, diagtol_min=1e-10)
    step = self_consistent_field(
        basis; tol=1e-14, maxiter=1, seed=1234, damping=0.3,
        ρ=state.ρ, ψ=state.ψ, occupation=state.occupation,
        eigenvalues=state.eigenvalues, hubbard_n=state.hubbard_n,
        nbandsalg=AdaptiveBands(model; occupation_threshold=1e-12), diagtolalg,
    )
    out = (;
        kcoords=[collect(k) for k in basis.kcoords_global],
        kweights=collect(basis.kweights_global),
        nsym=length(basis.symmetries),
        syms=Set([(round.(Int, s.W), round.(s.w; digits=10)) for s in basis.symmetries]),
        fft=basis.fft_size,
        npw=[length(G_vectors(basis, kpt)) for kpt in basis.kpoints],
        nk=length(basis.kpoints),
        E_stored=state.energies.total,
        E_state,
        E_step=step.energies.total,
    )
    basis = nothing
    state = nothing
    step = nothing
    GC.gc()
    out
end

function main(args)
    n_threads = parse(Int, get(ENV, "ECCO_THREADS", string(Threads.nthreads())))
    n_fft = parse(Int, get(ENV, "ECCO_FFT_THREADS", "1"))
    pin_process!(get(ENV, "ECCO_AFFINITY", ""))
    DFTK.setup_threading(; n_DFTK=n_threads, n_blas=n_threads, n_fft)

    which = isempty(args) ? "c28" : args[1]
    spec = if which == "c28"
        (; cell="c28",
         src=joinpath(B.PROJECT, "data", "b2r", "scfres_c28_twin_k3x3x1_t003.jld2"),
         kgrid=MonkhorstPack([3, 3, 1]))
    else
        (; cell="c56",
         src=joinpath(B.PROJECT, "data", "b4", "scfres_c56_twin_k2x2x2s_t003.jld2"),
         kgrid=MonkhorstPack([2, 2, 2]; kshift=[1 // 2, 1 // 2, 0]))
    end

    cell = B.build_cell(spec.cell; zn=false)
    model = B.cell_model(cell)
    fft_size = B.twin_fft_size(spec.cell)
    println("EXPLICIT_K_TEST ", now(), " cell=", spec.cell, " source=", spec.src)
    flush(stdout)

    mp = _evaluate_kgrid(model, spec.kgrid, fft_size, spec.src)
    explicit_cfg = Dict{String,Any}("kpoints" => mp.kcoords, "kweights" => mp.kweights)
    ex = _evaluate_kgrid(model, B.kgrid_of(explicit_cfg), fft_size, spec.src)

    checks = [
        ("k-points", maximum(norm.(mp.kcoords .- ex.kcoords)), 0.0),
        ("k-weights", maximum(abs.(mp.kweights .- ex.kweights)), 0.0),
        ("symmetry count", abs(mp.nsym - ex.nsym), 0),
        ("symmetry operations", mp.syms == ex.syms ? 0 : 1, 0),
        ("FFT grid", mp.fft == ex.fft ? 0 : 1, 0),
        ("plane waves per k-point", maximum(abs.(mp.npw .- ex.npw)), 0),
        ("energy of the stored state (Ha)", abs(mp.E_state - ex.E_state), 1e-10),
        ("energy after one SCF step (Ha)", abs(mp.E_step - ex.E_step), 1e-9),
    ]
    all_pass = true
    for (name, value, tol) in checks
        pass = value <= tol
        all_pass &= pass
        @printf("%-34s difference %.3e (tolerance %.0e) %s\n",
                name, value, tol, pass ? "pass" : "FAIL")
    end
    @printf("stored energy %.12f; state energy on the mesh basis %.12f \
            (difference %.2e); after one step %.12f\n",
            mp.E_stored, mp.E_state, mp.E_state - mp.E_stored, mp.E_step)
    @printf("k-points %d spin-resolved, symmetries %d, FFT %s\n",
            mp.nk, mp.nsym, join(mp.fft, 'x'))

    out_dir = joinpath(B.PROJECT, "results", "b5")
    mkpath(out_dir)
    out_path = joinpath(out_dir, "test_explicit_k_$(spec.cell).toml")
    open(out_path, "w") do io
        TOML.print(io, Dict(
            "cell" => spec.cell,
            "source" => basename(spec.src),
            "date" => string(now()),
            "pass" => all_pass,
            "checks" => Dict(
                name => Dict("difference" => Float64(val), "tolerance" => Float64(tol))
                for (name, val, tol) in checks
            ),
            "E_stored_Ha" => mp.E_stored,
            "E_state_mesh_Ha" => mp.E_state,
            "E_state_explicit_Ha" => ex.E_state,
            "E_step_mesh_Ha" => mp.E_step,
            "E_step_explicit_Ha" => ex.E_step,
            "code" => B.code_version(),
        ))
    end
    println(all_pass ? "EXPLICIT_K_TEST_PASS" : "EXPLICIT_K_TEST_FAIL")
    all_pass || exit(1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
