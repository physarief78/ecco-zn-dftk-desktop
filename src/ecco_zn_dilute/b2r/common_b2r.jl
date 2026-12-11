# Supercell Zn-substitution framework (B2-R / B4 / B5): PBE + U(Cu 3d) supercells of
# the doped AFM T'-Eu₂CuO₄ host, each paired with a Zn-free twin at identical settings.
# Twins warm-start from the converged host density mapped onto the supercell FFT grid;
# Zn cells warm-start from their converged twin.

include(joinpath(@__DIR__, "..", "b1r", "common_r.jl"))

module ECCOB2R

using Dates
using DFTK
using JLD2
using LinearAlgebra
using Printf
using SHA
using TOML
using Unitful
using UnitfulAtomic
import Main.ECCOB1
import Main.ECCOB1R

const B1 = ECCOB1
const R = ECCOB1R

const PROJECT = B1.PROJECT
const DATA = joinpath(PROJECT, "data", "b2r")
const RESULTS = joinpath(PROJECT, "results", "b2r")
const LOGS = joinpath(PROJECT, "logs", "b2r")

# Converged B1-R host; transfer packages omit the 1.9 GB full state and carry the slim
# density + Hubbard extract `warm_afm_k8x8x2_t003.jld2`.
const HOST = let full = joinpath(PROJECT, "data", "b1r", "scfres_afm_k8x8x2_t003.jld2")
    isfile(full) ? full : joinpath(PROJECT, "data", "b1r", "warm_afm_k8x8x2_t003.jld2")
end
const DOPING_PER_FU = 0.15

mkpath(DATA)
mkpath(RESULTS)
mkpath(LOGS)

# Supercell integer matrices on the 14-atom host lattice (columns are new lattice vectors
# in host units, where A₁ = (a, a, 0), A₂ = (-a, a, 0), A₃ = (a/2, a/2, c/2)).
const SUPERCELLS = Dict(
    "c28"  => [1 1 0; -1 1 0; 0 0 1],   # (2a, 0, 0), (0, 2a, 0), A₃: 4 Cu
    "c56"  => [2 0 0;  0 2 0; 0 0 1],   # (2a, 2a, 0), (-2a, 2a, 0), A₃: 8 Cu
    "c112" => [2 2 0; -2 2 0; 0 0 1],   # (4a, 0, 0), (0, 4a, 0), A₃: 16 Cu
    "c126" => [3 0 0;  0 3 0; 0 0 1],   # (3a, 3a, 0), (-3a, 3a, 0), A₃: 18 Cu
)

function zn_pseudo()
    path = joinpath(DATA, "pseudos", "Zn.upf")
    if !isfile(path)
        mkpath(dirname(path))
        cp(B1.FAMILY[:Zn], path)  # PseudoDojo nc-sr-04 PBE standard, matching Cu and O
    end
    path
end

_is_integer_vec(v; tol=1e-6) = all(x -> abs(x - round(x)) < tol, v)

"""
    build_cell(name; zn::Bool, zn_sites=nothing)

Tile the 14-atom host cell by `SUPERCELLS[name]`. Atom order places the origin Cu/Zn
first, remaining Cu next, then RE, O1, O2, preserving the twin atom ordering for every
Zn-substituted cell. `zn_sites` lists host fractional coordinates to replace with Zn
(defaulting to `[0, 0, 0]` when `zn == true`).
"""
function build_cell(name; zn::Bool, zn_sites=nothing)
    host = B1.build_structure()
    M = SUPERCELLS[name]
    n_cells = round(Int, abs(det(M)))
    lattice = host.lattice * M
    M_inv = inv(Float64.(M))

    species = Symbol[]
    positions = Vector{Float64}[]
    for (sp, pos) in zip(host.species, host.positions), i = -2:2, j = -2:2, k = -2:2
        r_super = M_inv * (pos .+ [i, j, k])
        r_super .-= floor.(r_super .+ 1e-8)
        r_super[abs.(r_super) .< 1e-8] .= 0.0
        is_dup = any(eachindex(positions)) do q
            species[q] == sp && _is_integer_vec(positions[q] .- r_super)
        end
        if !is_dup
            push!(species, sp)
            push!(positions, r_super)
        end
    end
    @assert length(species) == 14 * n_cells "unexpected atom count $(length(species))"

    order = reduce(vcat, findall(==(sp), species) for sp in (:Cu, :RE, :O1, :O2))
    species = species[order]
    positions = positions[order]
    origin = findfirst(p -> norm(p) < 1e-8, positions)
    @assert species[origin] == :Cu
    perm = [origin; setdiff(1:length(species), origin)]
    species = species[perm]
    positions = positions[perm]

    # Assign collinear AFM sublattice (+1 on Cu1-equivalent, -1 on Cu2-equivalent).
    cu2_host = host.positions[2]
    moments = map(zip(species, positions)) do (sp, pos)
        sp == :Cu || return 0.0
        r_host = host.lattice \ (lattice * pos)
        if _is_integer_vec(r_host)
            return 1.0
        end
        @assert _is_integer_vec(r_host .- cu2_host)
        return -1.0
    end
    @assert sum(moments) == 0 && count(==(1.0), moments) == n_cells

    sites = isnothing(zn_sites) ? (zn ? [[0, 0, 0]] : Vector{Int}[]) : zn_sites
    @assert zn == !isempty(sites)
    zn_index = map(sites) do host_coord
        r_super = M_inv * Float64.(host_coord)
        only(findall(eachindex(positions)) do q
            species[q] == :Cu && _is_integer_vec(positions[q] .- r_super)
        end)
    end
    @assert allunique(zn_index)

    cu_twin = findall(==(:Cu), species)
    for idx in zn_index
        species[idx] = :Zn
        moments[idx] = 0.0
    end
    keep_cu = findall(idx -> species[idx] == :Cu, cu_twin)

    (; name, zn, lattice, species, positions, moments, M, n_fu=2 * n_cells,
     a=host.a, c=host.c, zn_index, keep_cu)
end

"""PBE+U model of a supercell with +0.15 e per formula unit (compensating background)."""
function cell_model(cell; U=7, temperature=0.003)
    load_b1(el) = load_psp(joinpath(B1.DATA, "pseudos", el * ".upf"))
    Cu = ElementPsp(:Cu, load_b1("Cu"))
    O = ElementPsp(:O, load_b1("O"))
    Eu = ElementPsp(:Eu, load_b1("Eu"))
    Zn = ElementPsp(:Zn, load_psp(zn_pseudo()))
    elements = Dict(:Cu => Cu, :Zn => Zn, :RE => Eu, :O1 => O, :O2 => O)
    atoms = [elements[sp] for sp in cell.species]
    @assert DFTK.n_elec_valence(Zn) == DFTK.n_elec_valence(Cu) + 1 == 20

    n_electrons = DFTK.n_electrons_from_atoms(atoms) + DOPING_PER_FU * cell.n_fu
    model_DFT(cell.lattice, atoms, cell.positions;
              functionals=PBE(),
              extra_terms=[Hubbard(OrbitalManifold(Cu, "3D") => U * u"eV")],
              n_electrons, disable_electrostatics_check=true,
              temperature, smearing=Smearing.Gaussian(),
              spin_polarization=:collinear, magnetic_moments=cell.moments)
end

"""
    twin_fft_size(name; temperature=0.003, ecut=R.ECUT)

FFT grid DFTK chooses for the Zn-free twin (half-cell translations enforce even sizes).
Both the twin and its Zn-substituted cell share this grid for point-by-point comparisons.
"""
function twin_fft_size(name; temperature=0.003, ecut=R.ECUT)
    model = cell_model(build_cell(name; zn=false); temperature)
    denominators = [denominator(rationalize(sym.w[i]; tol=DFTK.SYMMETRY_TOLERANCE))
                    for sym in model.symmetries for i = 1:3]
    DFTK.compute_fft_size(model, ecut; supersampling=2,
                          factors=intersect((2, 3, 4, 6), denominators))
end

"""
    tile_density(ρ_host, M, fft_out)

Map a host density onto a supercell FFT grid in reciprocal space. Every host Fourier wave
vector `G_host` maps exactly to `G_super = Mᵀ G_host` up to frequencies truncated by the
target FFT cube `fft_out`.
"""
function tile_density(ρ_host, M, fft_out)
    n_in = size(ρ_host)[1:3]
    n_spin = size(ρ_host, 4)
    G_host_cube = DFTK.G_vectors(n_in)
    M_T = Mat3{Int}(transpose(M))
    inv_n_in = inv(Float64(prod(n_in)))
    n_out = Float64(prod(fft_out))
    ρ_super_fourier = zeros(ComplexF64, fft_out..., n_spin)
    coeffs = Array{ComplexF64}(undef, n_in...)
    p_fwd = DFTK.FFTW.plan_fft!(coeffs)
    dropped = 0.0

    for σ = 1:n_spin
        @views coeffs .= ρ_host[:, :, :, σ]
        p_fwd * coeffs
        @inbounds @simd for k in eachindex(coeffs)
            coeffs[k] *= inv_n_in
        end
        @inbounds for idx in CartesianIndices(coeffs)
            G_super = M_T * G_host_cube[idx]
            target = DFTK.index_G_vectors(fft_out, G_super)
            if isnothing(target)
                c_abs = abs(coeffs[idx])
                if c_abs > dropped
                    dropped = c_abs
                end
            else
                ρ_super_fourier[target, σ] += coeffs[idx]
            end
        end
    end

    DFTK.FFTW.ifft!(ρ_super_fourier, 1:3)
    ρ = Array{Float64}(undef, fft_out..., n_spin)
    @inbounds @simd for k in eachindex(ρ, ρ_super_fourier)
        ρ[k] = real(ρ_super_fourier[k]) * n_out
    end
    (; ρ, dropped)
end

"""Warm-start a Zn-free twin from the converged host density and Hubbard blocks."""
function host_warm_start(basis, cell; host=HOST)
    @assert !cell.zn
    warm = R.read_warm(host)
    tiled = tile_density(warm.ρ, cell.M, basis.fft_size)
    ρ = tiled.ρ .* (basis.model.n_electrons / (sum(total_density(tiled.ρ)) * basis.dvol))

    n_host = only(warm.hubbard_n)
    cu_sites = findall(==(:Cu), cell.species)
    n_super = similar(n_host, size(n_host, 1), length(cu_sites), length(cu_sites))
    for j in eachindex(cu_sites), i in eachindex(cu_sites), σ in axes(n_super, 1)
        source_cu = cell.moments[cu_sites[i]] > 0 ? 1 : 2
        n_super[σ, i, j] = i == j ? copy(n_host[σ, source_cu, source_cu]) :
                                    zero(n_host[σ, 1, 1])
    end
    println("WARM_START host=$host fft $(warm.fft_size) -> $(basis.fft_size), ",
            "largest dropped Fourier component $(tiled.dropped), min ρ $(minimum(ρ))")
    flush(stdout)
    (; ρ, hubbard_n=[n_super])
end

"""Warm-start a supercell from a converged state on the same lattice and FFT grid."""
function cell_warm_start(basis, cell, path)
    warm = R.read_warm(path)
    @assert warm.fft_size == basis.fft_size
    ρ = warm.ρ .* (basis.model.n_electrons / (sum(total_density(warm.ρ)) * basis.dvol))
    occupations = only(warm.hubbard_n)
    n_cu = count(==(:Cu), cell.species)
    if size(occupations, 2) == n_cu + length(cell.zn_index) && cell.zn
        occupations = occupations[:, cell.keep_cu, cell.keep_cu]
    end
    @assert size(occupations, 2) == n_cu
    println("WARM_START cell_state=$path N -> $(basis.model.n_electrons)")
    flush(stdout)
    (; ρ, hubbard_n=[occupations])
end

const HEADER = [
    "id", "cell", "zn", "mesh", "temperature_Ha", "converged", "N_electrons",
    "E_total_Ha", "E_without_entropy_Ha", "EF_Ha", "M_muB_cell", "M_absolute_cell",
    "residual", "iterations", "elapsed_s", "nk_spin_resolved", "nsym", "fft",
    "nbands", "maxrss_GiB", "warm_path", "U_eV", "Ecut_Ha",
]

job_U(config) = get(config, "U", 7)
job_ecut(config) = get(config, "ecut", R.ECUT)

function folders(config)
    phase = get(config, "phase", "b2r")
    data = joinpath(PROJECT, "data", phase)
    results = joinpath(PROJECT, "results", phase)
    mkpath(data)
    mkpath(results)
    (; data, results)
end

function meshlabel(config)
    haskey(config, "kname") && return config["kname"]
    R.meshlabel(config["kgrid"]) * (haskey(config, "kshift") ? "s" : "")
end

"""Build DFTK k-point grid from job config (Monkhorst–Pack or `ExplicitKpoints`)."""
function kgrid_of(config)
    if haskey(config, "kpoints")
        kcoords = [Float64.(collect(k)) for k in config["kpoints"]]
        kweights = Float64.(collect(config["kweights"]))
        @assert length(kcoords) == length(kweights) && all(k -> length(k) == 3, kcoords)
        @assert abs(sum(kweights) - 1) < 1e-12 "k-weights sum to $(sum(kweights))"
        return ExplicitKpoints(kcoords, kweights)
    end
    haskey(config, "kshift") ? MonkhorstPack(config["kgrid"]; kshift=config["kshift"]) :
                               config["kgrid"]
end

"""Loaded DFTK source directory and pinned git commit (or `ECCO_COMMIT` stamp)."""
function code_version()
    dir = pkgdir(DFTK)
    stamp = joinpath(dir, "ECCO_COMMIT")
    commit = if isfile(stamp)
        strip(read(stamp, String))
    else
        try
            readchomp(`git -C $dir rev-parse --short HEAD`)
        catch
            "unknown"
        end
    end
    "$dir@$commit"
end

function save_summary(result, config, elapsed, iterations)
    basis = result.basis
    n_dens = sum(total_density(result.ρ)) * basis.dvol
    net_moment = sum(spin_density(result.ρ)) * basis.dvol
    abs_moment = sum(abs, spin_density(result.ρ)) * basis.dvol
    row = [
        config["id"], config["cell"], config["zn"], meshlabel(config),
        config["temperature"], result.converged, basis.model.n_electrons,
        result.energies.total, result.energies.total - result.energies.Entropy,
        result.εF, net_moment, abs_moment, last(result.history_Δρ), iterations, elapsed,
        length(basis.kpoints), length(basis.symmetries), join(basis.fft_size, 'x'),
        maximum(length, result.eigenvalues), Sys.maxrss() / 2.0^30, config["warm"],
        job_U(config), basis.Ecut,
    ]
    @assert abs(n_dens - basis.model.n_electrons) < 1e-8
    summary = joinpath(folders(config).results, config["id"] * ".csv")
    B1.write_csv(summary * ".new", HEADER, [row])
    Base.Filesystem.rename(summary * ".new", summary)
    @printf("RESULT id=%s E=%.12f M=%.6f |M|=%.4f EF=%.9f residual=%.3e \
            time_s=%.0f maxrss=%.1f\n",
            config["id"], result.energies.total, net_moment, abs_moment, result.εF,
            last(result.history_Δρ), elapsed, Sys.maxrss() / 2.0^30)
    flush(stdout)
end

"""Abort an SCF if `Δρ` has not improved by 2× over the last `window` iterations."""
function stall_guard(info, tol; window=25, after=40)
    history = info.history_Δρ
    (get(info, :stage, :iterate) == :iterate && length(history) ≥ after) || return
    earlier = minimum(history[1:end - window])
    recent = minimum(history[end - window + 1:end])
    if recent > max(earlier / 2, 100tol)
        error(@sprintf("SCF stalled: best Δρ %.2e in the last %d iterations, \
                       %.2e before (checkpoint kept)", recent, window, earlier))
    end
end

"""Stop the SCF (keeping the checkpoint) when free RAM drops below `min_free` GiB."""
function memory_guard(min_free)
    min_free > 0 || return
    free_gib = Sys.free_memory() / 2.0^30
    if free_gib < min_free
        error(@sprintf("free RAM %.1f GiB below the floor of %.1f GiB: \
                       stopped, checkpoint kept", free_gib, min_free))
    end
end

include("afm_solver.jl")

function _resolve_joint_dir(config, cell, data_dir)
    refinement = get(config, "afm_refinement", 0)
    refinement isa Int && refinement >= 0 ||
        error("afm_refinement must be a nonnegative integer")
    if refinement > 0
        valid = get(config, "afm_translation", false) &&
                get(config, "verify_release", false) && !cell.zn
        valid || error("Only AFM twins with unrestricted verification can refine a " *
                       "failed release.")
    end
    joint_dir = refinement == 0 ? data_dir :
        joinpath(data_dir, "afm_refinements", config["id"], string(refinement))
    (; refinement, joint_dir)
end

"""
    _charge_spin_residuals(ρ_out, ρ_in, dvol)

Compute continuous `L²` norms of total-charge (`Δρ_↑ + Δρ_↓`) and spin (`Δρ_↑ - Δρ_↓`)
residuals in a single zero-allocation pass.
"""
function _charge_spin_residuals(ρ_out::AbstractArray{T,4},
                                ρ_in::AbstractArray{T,4},
                                dvol::Real) where {T <: Real}
    @assert size(ρ_out) == size(ρ_in) && size(ρ_out, 4) == 2
    n_grid = size(ρ_out, 1) * size(ρ_out, 2) * size(ρ_out, 3)
    acc_charge = zero(Float64)
    acc_spin = zero(Float64)
    @inbounds @simd for k = 1:n_grid
        du = Float64(ρ_out[k] - ρ_in[k])
        dd = Float64(ρ_out[k + n_grid] - ρ_in[k + n_grid])
        acc_charge += abs2(du + dd)
        acc_spin += abs2(du - dd)
    end
    scale = sqrt(Float64(dvol))
    (; charge=sqrt(acc_charge) * scale, spin=sqrt(acc_spin) * scale)
end

"""
    _update_max_cu_change!(prev_moments, hubbard_n)

Update `prev_moments` in place with current Cu Hubbard moments (`n_↑ - n_↓`) and return
the maximum absolute site change since the previous call (`NaN` on the first call).
"""
function _update_max_cu_change!(prev_moments::Vector{Float64}, hubbard_n)
    occupations = only(hubbard_n)
    n_spin = size(occupations, 1)
    n_cu = size(occupations, 2)
    is_first = isempty(prev_moments)
    if is_first
        resize!(prev_moments, n_cu)
    end
    max_diff = is_first ? NaN : 0.0
    @inbounds for j = 1:n_cu
        up = real(tr(occupations[1, j, j]))
        down = n_spin == 1 ? up : real(tr(occupations[2, j, j]))
        moment = up - down
        if !is_first
            diff = abs(moment - prev_moments[j])
            if diff > max_diff
                max_diff = diff
            end
        end
        prev_moments[j] = moment
    end
    max_diff
end

"""Build the DFTK density preconditioner (`LdosMixing` or `LdosXcDiagonalMixing`)."""
function _mixing(config)
    name = String(get(config, "mixing", "ldos"))
    kwargs = Pair{Symbol,Any}[]
    if haskey(config, "mixing_reltol")
        reltol = Float64(config["mixing_reltol"])
        reltol > 0 || throw(ArgumentError("mixing_reltol must be positive."))
        push!(kwargs, :reltol => reltol)
    end
    if haskey(config, "mixing_temperature")
        temp = Float64(config["mixing_temperature"])
        temp > 0 || throw(ArgumentError("mixing_temperature must be positive."))
        push!(kwargs, :temperature => temp)
    end
    if haskey(config, "mixing_maxiter")
        maxiter = Int(config["mixing_maxiter"])
        maxiter > 0 || throw(ArgumentError("mixing_maxiter must be positive."))
        push!(kwargs, :maxiter => maxiter)
    end
    if name == "ldos"
        return DFTK.LdosMixing(; kwargs...)
    elseif name == "ldos_xc_diag"
        return DFTK.LdosXcDiagonalMixing(; kwargs...)
    end
    throw(ArgumentError(
        "Unknown mixing '$name'; expected \"ldos\" or \"ldos_xc_diag\"."
    ))
end

"""
    FixedSpinMoment(moment)

Collinear fixed-spin-moment Fermi algorithm fixing `N_↑ = (N + M)/2` and `N_↓ = (N - M)/2`
via independent spin-channel Fermi levels `(εF_↑, εF_↓)`, stored in `last_εF_spin[]`.
"""
struct FixedSpinMoment{T <: Real} <: DFTK.AbstractFermiAlgorithm
    moment::T
    last_εF_spin::Base.RefValue{NTuple{2,T}}
end
function FixedSpinMoment(moment::Real)
    m = float(moment)
    isfinite(m) || throw(ArgumentError("FixedSpinMoment requires a finite moment."))
    FixedSpinMoment(m, Ref((oftype(m, NaN), oftype(m, NaN))))
end
Base.show(io::IO, alg::FixedSpinMoment) = print(io, "FixedSpinMoment(", alg.moment, ")")

function _spin_excess_electrons(basis::DFTK.AbstractBasis{T}, eigenvalues::AbstractVector,
                                σ::Int, εF::Real, target_n::T;
                                smearing, temperature) where {T <: Real}
    filled_occ = DFTK.filled_occupation(basis.model)
    inv_T = iszero(temperature) ? T(Inf) : inv(T(temperature))
    acc = zero(T)
    for ik in DFTK.krange_spin(basis, σ)
        wk = basis.kweights[ik]
        εk = eigenvalues[ik]
        s = zero(T)
        @inbounds @simd for n in eachindex(εk)
            s += filled_occ * DFTK.Smearing.occupation(smearing, (εk[n] - εF) * inv_T)
        end
        acc += wk * s
    end
    DFTK.mpi_sum(acc, basis.comm_kpts) - target_n
end

function _spin_channel_fermi_level(basis::DFTK.AbstractBasis{T},
                                   eigenvalues::AbstractVector, σ::Int, target_n::T;
                                   smearing, temperature, tol_n_elec,
                                   εF_ref=nothing) where {T <: Real}
    krange = DFTK.krange_spin(basis, σ)
    filled_occ = DFTK.filled_occupation(basis.model)
    max_n = filled_occ * DFTK.mpi_sum(
        sum(basis.kweights[ik] * length(eigenvalues[ik]) for ik in krange; init=zero(T)),
        basis.comm_kpts,
    )
    max_n >= target_n - tol_n_elec ||
        error("Not enough bands in spin channel $σ to hold $target_n electrons.")
    excess(ε) = _spin_excess_electrons(basis, eigenvalues, σ, ε, target_n;
                                       smearing, temperature)

    if !isnothing(εF_ref) && abs(excess(εF_ref)) <= tol_n_elec / 10
        return T(εF_ref)
    end

    n_fill = clamp(round(Int, target_n / filled_occ), 1, minimum(length, eigenvalues))
    homo = DFTK.mpi_max(maximum(eigenvalues[ik][n_fill] for ik in krange; init=typemin(T)),
                        basis.comm_kpts)
    lumo = DFTK.mpi_min(
        minimum(minimum(@view(eigenvalues[ik][n_fill + 1:end]); init=typemax(T))
                for ik in krange; init=typemax(T)),
        basis.comm_kpts,
    )
    ε_guess = lumo == typemax(T) ? homo + one(T) : (homo + lumo) / 2
    abs(excess(ε_guess)) <= tol_n_elec / 10 && return T(ε_guess)

    min_ε = DFTK.mpi_min(minimum(minimum(eigenvalues[ik]); init=typemax(T))
                         for ik in krange; init=typemax(T)) - one(T)
    max_ε = DFTK.mpi_max(maximum(maximum(eigenvalues[ik]); init=typemin(T))
                         for ik in krange; init=typemin(T)) + one(T)
    while excess(min_ε) >= 0
        min_ε -= T(10)
    end
    while excess(max_ε) <= 0
        max_ε += T(10)
    end
    εF = DFTK.Roots.find_zero(excess, (min_ε, max_ε), DFTK.Roots.Bisection(); atol=eps(T))
    @assert abs(excess(εF)) <= tol_n_elec
    T(εF)
end

function DFTK.compute_occupation(basis::DFTK.AbstractBasis{T}, eigenvalues::AbstractVector,
                                 alg::FixedSpinMoment;
                                 tol_n_elec=DFTK.default_occupation_threshold(T),
                                 temperature=basis.model.temperature,
                                 smearing=basis.model.smearing) where {T}
    basis.model.spin_polarization == :collinear ||
        throw(ArgumentError("FixedSpinMoment requires collinear spin polarization."))
    isnothing(basis.model.εF) ||
        throw(ArgumentError("FixedSpinMoment cannot be combined with a fixed model εF."))
    temperature > 0 ||
        throw(ArgumentError("FixedSpinMoment requires positive smearing temperature."))
    if !all(all(diff(εk) .>= -eps(T)) for εk in eigenvalues)
        error("Eigenvalues should be monotonically increasing.")
    end

    n_tot = T(basis.model.n_electrons)
    m_target = T(alg.moment)
    n_up = (n_tot + m_target) / 2
    n_dn = (n_tot - m_target) / 2
    (n_up >= 0 && n_dn >= 0) ||
        throw(ArgumentError("Moment $(alg.moment) exceeds total electrons $n_tot."))

    frac_up = abs(n_up - round(n_up))
    frac_dn = abs(n_dn - round(n_dn))
    if frac_up >= frac_dn
        εF_up = _spin_channel_fermi_level(basis, eigenvalues, 1, n_up;
                                          smearing, temperature, tol_n_elec)
        εF_dn = _spin_channel_fermi_level(basis, eigenvalues, 2, n_dn;
                                          smearing, temperature, tol_n_elec, εF_ref=εF_up)
    else
        εF_dn = _spin_channel_fermi_level(basis, eigenvalues, 2, n_dn;
                                          smearing, temperature, tol_n_elec)
        εF_up = _spin_channel_fermi_level(basis, eigenvalues, 1, n_up;
                                          smearing, temperature, tol_n_elec, εF_ref=εF_dn)
    end
    alg.last_εF_spin[] = (εF_up, εF_dn)

    filled_occ = DFTK.filled_occupation(basis.model)
    inv_T = inv(T(temperature))
    occupation = map(enumerate(eigenvalues)) do (ik, εk)
        εF_k = basis.kpoints[ik].spin == 1 ? εF_up : εF_dn
        occ = filled_occ .* DFTK.Smearing.occupation.(smearing, (εk .- εF_k) .* inv_T)
        DFTK.to_device(basis.architecture, occ)
    end
    (; occupation, εF=(εF_up + εF_dn) / 2)
end

"""Exact two-Fermi-level free energy, entropy, and `dF/dM` for a `FixedSpinMoment` state."""
function fsm_thermodynamics(basis::DFTK.AbstractBasis{T}, energies, eigenvalues,
                            εF_up::Real, εF_down::Real) where {T}
    temperature = basis.model.temperature
    smearing = basis.model.smearing
    filled_occ = DFTK.filled_occupation(basis.model)
    ent_fsm = zero(T)
    if !iszero(temperature)
        inv_T = inv(T(temperature))
        for (ik, εk) in enumerate(eigenvalues)
            εF_k = basis.kpoints[ik].spin == 1 ? T(εF_up) : T(εF_down)
            wk = basis.kweights[ik]
            s = zero(T)
            @inbounds @simd for n in eachindex(εk)
                s += DFTK.Smearing.entropy(smearing, (εk[n] - εF_k) * inv_T)
            end
            ent_fsm -= T(temperature) * wk * filled_occ * s
        end
        ent_fsm = DFTK.mpi_sum(ent_fsm, basis.comm_kpts)
    end
    e_no_ent = energies.total - energies.Entropy
    f_exact = e_no_ent + ent_fsm
    deF = Float64(εF_up - εF_down)
    (; E_no_entropy=e_no_ent, Entropy_FSM=ent_fsm, F_exact=f_exact,
     E0_extrap=(e_no_ent + f_exact) / 2, εF_up=Float64(εF_up),
     εF_down=Float64(εF_down), ΔεF=deF, dFdM=deF / 2)
end

"""Atomically save the mixed next `(ρ, hubbard_n)` iterate to a JLD2 checkpoint."""
function _save_mixed_checkpoint(filename::AbstractString, info, ρ_mixed,
                                hubbard_n_mixed)
    root, ext = splitext(filename)
    tmp = root * ".tmp" * ext
    checkpoint_info = merge(info, (; ρ=ρ_mixed, hubbard_n=hubbard_n_mixed))
    extra = Dict{String,Any}("checkpoint_state" => "mixed")
    save_scfres(tmp, checkpoint_info; save_ψ=false, extra_data=extra)
    Base.Filesystem.rename(tmp, filename)
    nothing
end

function _build_b2r_callback(config, tol; run_guards::Bool=true, fermialg=nothing)
    default_callback = ScfDefaultCallback()
    print_rss = get(config, "print_rss", false)
    print_step_time = get(config, "print_step_time", false)
    print_spin_diag = get(config, "print_spin_diag", false)
    min_free = get(config, "min_free_GiB", 0.0)
    stall_after = Int(get(config, "stall_after", 40))
    stall_after > 0 || throw(ArgumentError("stall_after must be positive."))
    last_step = Ref(time())
    prev_cu = Float64[]

    function callback(info)
        default_callback(info)
        print_rss && @printf("RSS_GiB %.2f\n", Sys.maxrss() / 2.0^30)
        if print_step_time
            @printf("STEP_WALL_S %.1f FREE_GiB %.1f\n",
                    time() - last_step[], Sys.free_memory() / 2.0^30)
            last_step[] = time()
        end
        if print_spin_diag && get(info, :stage, :iterate) == :iterate &&
           size(info.ρ, 4) == 2
            cs = _charge_spin_residuals(info.ρ, info.ρin, info.basis.dvol)
            max_dcu = _update_max_cu_change!(prev_cu, info.hubbard_n)
            @printf("SPIN_DIAG iteration=%d charge=%.6e spin=%.6e max_dCu=%.6e\n",
                    info.n_iter, cs.charge, cs.spin, max_dcu)
        end
        if fermialg isa FixedSpinMoment && get(info, :stage, :iterate) == :iterate
            εF_up, εF_dn = fermialg.last_εF_spin[]
            @printf("FSM_DIAG iteration=%d M=%.6f eF_up=%.9f eF_down=%.9f deF=%+.6e\n",
                    info.n_iter, fermialg.moment, εF_up, εF_dn, εF_up - εF_dn)
        end
        flush(stdout)
        if run_guards
            stall_guard(info, tol; after=stall_after)
            memory_guard(min_free)
        end
        info
    end
end

function _build_post_step_callback(checkpoint::AbstractString, config, tol)
    min_free = get(config, "min_free_GiB", 0.0)
    stall_after = Int(get(config, "stall_after", 40))
    stall_after > 0 || throw(ArgumentError("stall_after must be positive."))

    function post_step(info, ρ_mixed, hubbard_n_mixed)
        _save_mixed_checkpoint(checkpoint, info, ρ_mixed, hubbard_n_mixed)
        stall_guard(info, tol; after=stall_after)
        memory_guard(min_free)
        nothing
    end
end

"""
Eigensolver for the SCF calls of `solve`: DFTK's `lobpcg_hyper`. With the config key
`gc_kblocks = true` (default false), the same solver also runs a full garbage collection
after every k-block. Then one spin block's work arrays are freed before DFTK builds the
next block's starting guess, which is where the c112 first-step memory peak sits. It also
logs the memory around each block (`KBLOCK_START` / `KBLOCK_END`). The numbers are
unchanged; only the timing of the garbage collections differs.
"""
function _eigensolver(config)
    get(config, "gc_kblocks", false) || return lobpcg_hyper
    block = Ref(0)
    function lobpcg_hyper_gc(A, X0; kwargs...)
        block[] += 1
        @printf("KBLOCK_START block=%d free_GiB=%.1f maxrss_GiB=%.2f\n", block[],
                Sys.free_memory() / 2.0^30, Sys.maxrss() / 2.0^30)
        flush(stdout)
        res = lobpcg_hyper(A, X0; kwargs...)
        gc_s = @elapsed GC.gc(true)
        @printf("KBLOCK_END block=%d iterations=%d free_GiB=%.1f maxrss_GiB=%.2f \
                gc_s=%.1f\n",
                block[], res.n_iter, Sys.free_memory() / 2.0^30,
                Sys.maxrss() / 2.0^30, gc_s)
        flush(stdout)
        res
    end
end

function _run_or_resume_joint_scf(basis, cell, config, bands, tol, checkpoint, unverified)
    id = config["id"]
    if isfile(unverified)
        result = load_scfres(unverified, basis; skip_hamiltonian=true)
        start_time = time() - result.runtime_ns / 1e9
        println("RESUME_UNVERIFIED id=$id joint_iterations=$(result.n_iter) ",
                "residual=$(last(result.history_Δρ))")
        flush(stdout)
        return (; result, start_time)
    end

    warm = config["warm"] == "host" ? host_warm_start(basis, cell) :
        cell_warm_start(basis, cell, joinpath(PROJECT, config["warm"]))
    if isfile(checkpoint)
        println("CHECKPOINT_RESUME ", checkpoint,
                " (its density and Hubbard occupations replace the warm start)")
        flush(stdout)
    end
    GC.gc()

    diagtolalg = AdaptiveDiagtol(; diagtol_first=get(config, "diagtol_first", 1e-5),
                                 diagtol_max=1e-4, ratio_ρdiff=5e-4, diagtol_min=1e-10)
    has_fsm = haskey(config, "fixed_moment") && !isnothing(config["fixed_moment"])
    if has_fsm && get(config, "afm_translation", false)
        throw(ArgumentError("fixed_moment cannot be combined with afm_translation."))
    end
    fermialg = has_fsm ? FixedSpinMoment(Float64(config["fixed_moment"])) :
                         DFTK.default_fermialg(basis.model)
    iter_callback = _build_b2r_callback(config, tol; run_guards=false, fermialg)
    loaded = kwargs_scf_checkpoints(basis; filename=checkpoint, callback=identity,
                                    diagtolalg, save_ψ=false, warm...)
    kwargs = merge(loaded, (; callback=iter_callback))

    hubbard_tol = get(config, "hubbard_tol", min(tol, 1e-9))
    history = Int(get(config, "history", 10))
    anderson_threshold = Float64(get(config, "anderson_threshold", Inf))
    post_step_callback = _build_post_step_callback(checkpoint, config, tol)
    solver = B1.CoupledHubbardSolver(; tolerance=hubbard_tol, history, anderson_threshold,
                                     post_step_callback)
    if get(config, "afm_translation", false)
        solver = SupercellAFMSolver(solver, spin_translation(cell, basis))
    end
    mixing = _mixing(config)
    println("MIXING ", mixing)
    has_fsm && println("FERMIALG ", fermialg)
    flush(stdout)

    start_time = time()
    result = self_consistent_field(basis; tol, maxiter=get(config, "maxiter", 150),
                                   seed=1234, damping=get(config, "damping", 0.3),
                                   mixing, fermialg, nbandsalg=bands, solver,
                                   eigensolver=_eigensolver(config), kwargs...)
    warm = (;)
    kwargs = (;)
    GC.gc()
    result.converged || error("SCF $id did not converge (checkpoint kept for restart)")
    save_scfres(unverified, result; save_ψ=get(config, "save_psi", false))
    (; result, start_time)
end

function _populate_release_report!(release, config, result, verified, tol,
                                   refinement, change_limit, release_limit)
    release["afm_refinement"] = refinement
    release["joint_density_tolerance"] = tol
    release["joint_Hubbard_tolerance"] = get(config, "hubbard_tol", min(tol, 1e-9))
    release["Hubbard_change_limit"] = change_limit
    release["release_started_with_orbitals"] = !isnothing(result.ψ)
    joint_moments = [m.moment for m in B1.copper_moments(result)]
    released_moments = [m.moment for m in B1.copper_moments(verified)]
    release["joint_Cu_moments_muB"] = joint_moments
    release["released_Cu_moments_muB"] = released_moments
    release["max_site_change_muB"] = maximum(abs, released_moments - joint_moments)
    if haskey(config, "seed_Cu_moments_muB")
        seed_moments = config["seed_Cu_moments_muB"]
        release["seed_Cu_moments_muB"] = seed_moments
        release["max_site_change_from_seed_muB"] =
            maximum(abs, released_moments - seed_moments)
    end
    release["release_limit"] = release_limit
    release["raw_release_pass"] = release["first_raw_density"] <= release_limit &&
                                  release["first_raw_Hubbard"] <= release_limit
end

function _verify_joint_result(basis, result, config, bands, callback, tol,
                              refinement, results_dir, unverified)
    id = config["id"]
    verify_tol = get(config, "verify_tol", tol)
    verify_maxiter = get(config, "verify_maxiter", 6)
    is_release_check = get(config, "verify_release", false)
    release_limit = get(config, "release_limit", 1e-8)
    release = Dict{String,Any}()
    verify_callback = is_release_check ? release_callback(callback, result, release) :
                                         callback

    println("VERIFY_STANDARD_SCF ", id, " tol=", verify_tol, " maxiter=", verify_maxiter)
    flush(stdout)
    verify_diagtol = AdaptiveDiagtol(; diagtol_first=1e-10, diagtol_max=1e-8,
                                     ratio_ρdiff=5e-4, diagtol_min=1e-10)
    verified = self_consistent_field(basis; tol=verify_tol, maxiter=verify_maxiter,
                                     seed=1234, damping=0.3,
                                     ρ=result.ρ, ψ=result.ψ, occupation=result.occupation,
                                     eigenvalues=result.eigenvalues,
                                     hubbard_n=result.hubbard_n, nbandsalg=bands,
                                     callback=verify_callback, diagtolalg=verify_diagtol,
                                     eigensolver=_eigensolver(config))
    Δn = norm(B1.pack_hubbard(verified.hubbard_n) - B1.pack_hubbard(result.hubbard_n))
    change_limit = get(config, "verify_hubbard_change", 1e-7)

    if is_release_check
        _populate_release_report!(release, config, result, verified, tol,
                                  refinement, change_limit, release_limit)
    end

    verification_path = joinpath(results_dir, "verification_" * id * ".toml")
    open(verification_path * ".new", "w") do io
        TOML.print(io, Dict(
            "id" => id,
            "ordinary_scf_converged" => verified.converged,
            "ordinary_density_residual" => last(verified.history_Δρ),
            "ordinary_tolerance" => verify_tol,
            "ordinary_max_iterations" => verify_maxiter,
            "ordinary_iterations" => verified.n_iter,
            "Hubbard_change" => Δn,
            release...,
        ))
    end
    Base.Filesystem.rename(verification_path * ".new", verification_path)
    println("VERIFY_RESULT converged=$(verified.converged) Hubbard_change=$Δn")
    flush(stdout)

    verified.converged ||
        error("Ordinary DFTK SCF could not verify $id (joint result in $unverified)")
    if is_release_check && !release["raw_release_pass"]
        error("The first unrestricted update exceeded $release_limit. " *
              "See verification_$id.toml.")
    end
    Δn < change_limit ||
        error("Hubbard fixed point changed during verification of $id " *
              "(joint result in $unverified)")
    verified
end

"""
    _adaptive_bands(model, config; fixed_moment=nothing)

Right-size `AdaptiveBands` buffer bands for large insulating/small-gap supercells,
avoiding linear 20% empty-band blowup while honoring explicit config overrides and
fixed-spin-moment channel imbalance.
"""
function _adaptive_bands(model, config; fixed_moment=nothing)
    if haskey(config, "temperature_factor_converge") ||
       haskey(config, "temperature_factor_compute")
        kwargs = Pair{Symbol,Any}[:occupation_threshold => 1e-12]
        haskey(config, "temperature_factor_converge") &&
            push!(kwargs, :temperature_factor_converge => Float64(config["temperature_factor_converge"]))
        haskey(config, "temperature_factor_compute") &&
            push!(kwargs, :temperature_factor_compute => Float64(config["temperature_factor_compute"]))
        return AdaptiveBands(model; kwargs...)
    end
    n_spin = model.n_spin_components
    min_n_bands = ceil(Int, model.n_electrons / (n_spin * DFTK.filled_occupation(model)))
    m_val = isnothing(fixed_moment) ? get(config, "fixed_moment", nothing) : fixed_moment
    m_shift = isnothing(m_val) ? 0 : ceil(Int, abs(Float64(m_val)) / 2)
    extra_conv = Int(get(config, "n_bands_extra_converge",
                         max(6, ceil(Int, 0.015 * min_n_bands))))
    extra_comp = Int(get(config, "n_bands_extra_compute",
                         max(8, ceil(Int, 0.02 * min_n_bands))))
    n_bands_converge = min_n_bands + m_shift + extra_conv
    n_bands_compute = n_bands_converge + max(3, extra_comp)
    AdaptiveBands(; n_bands_converge, n_bands_compute, occupation_threshold=1e-12)
end

"""
    solve(config)

Run joint density + Hubbard SCF to `tol` followed by independent ordinary-SCF verification
on one supercell job, persisting checkpoints, verification TOML, summary CSV, and `scfres`.
"""
function solve(config)
    id = config["id"]
    (; data, results) = folders(config)
    path = joinpath(data, "scfres_" * id * ".jld2")
    if isfile(path) && isfile(joinpath(results, id * ".csv"))
        println("SKIP_ACCEPTED id=$id")
        flush(stdout)
        return nothing
    end

    cell = build_cell(config["cell"]; zn=config["zn"],
                      zn_sites=get(config, "zn_sites", nothing))
    model = cell_model(cell; temperature=config["temperature"], U=job_U(config))
    ecut = job_ecut(config)
    fft_size = twin_fft_size(cell.name; temperature=config["temperature"], ecut)
    basis = PlaneWaveBasis(model; Ecut=ecut, kgrid=kgrid_of(config), fft_size)

    println("START id=$id cell=$(cell.name) zn=$(cell.zn) mesh=$(meshlabel(config)) ",
            "N=$(model.n_electrons) nk=$(length(basis.kpoints)) ",
            "nsym=$(length(basis.symmetries)) fft=$(basis.fft_size) ", now())
    flush(stdout)
    println("CODE ", code_version(), " julia=", VERSION, " zn_atoms=", cell.zn_index)
    flush(stdout)
    if haskey(config, "U") || haskey(config, "ecut") || haskey(config, "kpoints")
        println("SETTINGS U_eV=$(job_U(config)) Ecut_Ha=$ecut kpoints=",
                [round.(k; digits=6) for k in basis.kcoords_global], " kweights=",
                round.(basis.kweights_global; digits=8))
        flush(stdout)
    end

    (; refinement, joint_dir) = _resolve_joint_dir(config, cell, data)
    checkpoint = joinpath(joint_dir, "checkpoint_" * id * ".jld2")
    unverified = joinpath(joint_dir, "unverified_" * id * ".jld2")
    tol = get(config, "tol", 1e-8)
    callback = _build_b2r_callback(config, tol)
    bands = _adaptive_bands(model, config)

    (; result, start_time) = _run_or_resume_joint_scf(basis, cell, config, bands,
                                                      tol, checkpoint, unverified)
    verified = _verify_joint_result(basis, result, config, bands, callback, tol,
                                    refinement, results, unverified)

    elapsed = time() - start_time
    save_scfres(path, verified; save_ψ=get(config, "save_psi", false))
    save_summary(verified, config, elapsed, result.n_iter)
    isfile(checkpoint) && rm(checkpoint)
    rm(unverified)
    println("FINISH id=$id maxrss_GiB=$(Sys.maxrss() / 2.0^30) ", now())
    flush(stdout)
    nothing
end

end # module ECCOB2R
