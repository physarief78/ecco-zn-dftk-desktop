# In-plane k-sampling study of the B4 8-Cu supercell (D1–D3 = zn1–zn3) in the one-band
# mean-field model of `b3/hf_vacancy.jl` with Gaussian smearing matching DFT.
#   julia --startup-file=no --threads=6 --project=env b4/model_ksampling.jl

using DFTK
using LinearAlgebra
using Printf
using TOML
using Unitful
using UnitfulAtomic

include(joinpath(@__DIR__, "..", "b3", "hf_vacancy.jl"))

# 8-Cu cell in units of a: A₁ = (2, 2), A₂ = (-2, 2); reciprocal basis B₁, B₂ (1/a).
const B1 = 2π .* (1 / 4, 1 / 4)
const B2 = 2π .* (-1 / 4, 1 / 4)
const HA2EV = ustrip(u"eV", auconvert(u"eV", 1.0))
const SIGMA = 0.003 * HA2EV

"""Canonical representative of lattice site `(x, y)` inside the 8-Cu cell."""
function rep(x, y)
    n1 = fld(x + y, 4)
    n2 = fld(y - x, 4)
    (x - 2n1 + 2n2, y - 2n1 - 2n2)
end

const CELL = unique(rep(x, y) for x = 0:3 for y = 0:3)
@assert length(CELL) == 8

const TWIN = Tuple{Int,Int}[]
const CASES = [
    ("D1", [(0, 0)]),
    ("D2", [(0, 0), (0, 2)]),
    ("D3", [(0, 0), (0, 2), (1, 1)]),
]

"""Bloch hopping Hamiltonian of the 8-Cu cell on active sites `S` at wavevector `K`."""
function hamiltonian8(S, K)
    site_index = Dict(s => i for (i, s) in enumerate(S))
    H = zeros(ComplexF64, length(S), length(S))
    for (i, (x, y)) in enumerate(S), ((dx, dy), hopping) in HOPS
        j = get(site_index, rep(x + dx, y + dy), 0)
        j == 0 && continue
        H[i, j] += hopping * cis(K[1] * dx + K[2] * dy)
    end
    H
end

function mesh(n1, n2; shift=(0.0, 0.0))
    [((i + shift[1]) / n1, (j + shift[2]) / n2) for i = 0:(n1 - 1) for j = 0:(n2 - 1)]
end

star(k1, k2) = [(k1, k2), (-k1, k2), (k1, -k2), (-k1, -k2)]

function wrap(x)
    y = mod(x + 0.5, 1.0) - 0.5
    abs(y + 0.5) < 1e-9 ? 0.5 : y
end

function irreducible(points)
    length(unique(round.((abs(wrap(k1)), abs(wrap(k2))); digits=6)
                  for (k1, k2) in points))
end

"""Occupation `f(ε)` and entropic term `-T s(ε)` using DFTK's Gaussian smearing."""
function gauss_smearing(σ)
    sm = Smearing.Gaussian()
    inv_σ = inv(Float64(σ))
    f(ε::Float64) = begin
        x = ε * inv_σ
        x > 7.0 && return 0.0
        x < -7.0 && return 1.0
        Smearing.occupation(sm, x)
    end
    (; f, ts=ε -> -σ * Smearing.entropy(sm, ε * inv_σ))
end

"""Occupation `f(ε)` and entropic term `-T s(ε)` using DFTK's Fermi–Dirac smearing."""
function fermi_dirac_smearing(T)
    sm = Smearing.FermiDirac()
    inv_T = inv(Float64(T))
    f(ε::Float64) = begin
        x = ε * inv_T
        x > 40.0 && return 0.0
        x < -40.0 && return 1.0
        Smearing.occupation(sm, x)
    end
    (; f, ts=ε -> -T * Smearing.entropy(sm, ε * inv_T))
end

"""Mean-field SCF on reduced k-points of the 8-Cu cell."""
function scf8(vac, points, sm; start=nothing, mix=0.3, tol=1e-9, maxiter=40000)
    S = [s for s in CELL if s ∉ vac]
    n_sites = length(S)
    n_electrons = n_sites + X * length(CELL)
    n_k = length(points)
    inv_nk = inv(Float64(n_k))
    weights = fill(inv_nk, n_k)
    H0 = [hamiltonian8(S, k1 .* B1 .+ k2 .* B2) for (k1, k2) in points]
    sublattice = [iseven(x + y) ? 1.0 : -1.0 for (x, y) in S]
    n = if isnothing(start)
        [fill(n_electrons / (2n_sites), n_sites) .+ s_sign * 0.3 .* sublattice
         for s_sign in (1, -1)]
    else
        deepcopy(start)
    end
    n_new = [zeros(n_sites) for _ = 1:2]
    E = Array{Float64,3}(undef, n_sites, n_k, 2)
    eigenvectors = [[Matrix{ComplexF64}(undef, n_sites, n_sites) for _ = 1:n_k]
                    for _ = 1:2]
    use_threads = Threads.nthreads() > 1 && 2n_k * n_sites^3 >= _INNER_THREAD_WORK
    n_ws = use_threads ? Threads.maxthreadid() : 1
    workspaces = [ZheevWorkspace(n_sites) for _ = 1:n_ws]
    occ_fn = sm.f

    μ = 0.0
    converged = false
    old_blas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        for _ = 1:maxiter
            if use_threads
                Threads.@threads for job = 1:(2n_k)
                    σ = (job - 1) ÷ n_k + 1
                    ik = (job - 1) % n_k + 1
                    V_k = eigenvectors[σ][ik]
                    copyto!(V_k, H0[ik])
                    n_opp = n[3 - σ]
                    @inbounds for i = 1:n_sites
                        V_k[i, i] += U * n_opp[i]
                    end
                    zheev_inplace!(workspaces[Threads.threadid()], V_k, @view E[:, ik, σ])
                end
            else
                ws = workspaces[1]
                for σ = 1:2
                    n_opp = n[3 - σ]
                    for ik = 1:n_k
                        V_k = eigenvectors[σ][ik]
                        copyto!(V_k, H0[ik])
                        @inbounds for i = 1:n_sites
                            V_k[i, i] += U * n_opp[i]
                        end
                        zheev_inplace!(ws, V_k, @view E[:, ik, σ])
                    end
                end
            end
            μ = _bisect_mu(E, weights, n_electrons, occ_fn, μ)

            for σ = 1:2
                fill!(n_new[σ], 0.0)
                for ik = 1:n_k
                    _accumulate_site_density!(n_new[σ], eigenvectors[σ][ik],
                                               @view(E[:, ik, σ]), μ, inv_nk, occ_fn)
                end
            end
            change = _mix_spin_densities!(n, n_new, Float64(mix))
            if change < tol
                converged = true
                break
            end
        end
    finally
        BLAS.set_num_threads(old_blas)
    end

    band_energy = 0.0
    @inbounds for σ = 1:2, ik = 1:n_k, a = 1:n_sites
        ε = E[a, ik, σ]
        band_energy += occ_fn(ε - μ) * ε + sm.ts(ε - μ)
    end
    band_energy *= inv_nk
    eigenvalues = [[E[:, ik, σ] for ik = 1:n_k] for σ = 1:2]
    (; S, n_up=n[1], n_dn=n[2], μ, E=eigenvalues,
     N_up=sum(n[1]), N_dn=sum(n[2]), converged,
     free_energy=band_energy - U * dot(n[1], n[2]))
end

moment(result, i) = result.n_up[i] - result.n_dn[i]

"""Mean `|m|` relative to twin for spin-down (next to Zn) and spin-up Cu sublattices."""
function ratios(result, twin)
    twin_idx = Dict(s => i for (i, s) in enumerate(twin.S))
    map((false, true)) do is_up
        members = [i for (i, s) in enumerate(result.S) if iseven(s[1] + s[2]) == is_up]
        sum(abs(moment(result, i)) for i in members) /
            sum(abs(moment(twin, twin_idx[result.S[i]])) for i in members)
    end
end

function report_mesh!(rows, label, smearing_label, points, sm;
                      cases=CASES, starts=Dict(), record=true)
    n_irr = irreducible(points)
    twin = scf8(TWIN, points, sm)
    @printf("%-30s %-16s k = %3d (%2d irreducible)  twin: |m| = %.4f, \
            N↑ − N↓ = %+.1e%s\n",
            label, smearing_label, length(points), n_irr, abs(moment(twin, 1)),
            twin.N_up - twin.N_dn, twin.converged ? "" : "  NOT CONVERGED")
    if record
        push!(rows, join([
            label, smearing_label, length(points), n_irr, "twin",
            0.6 + (twin.N_up - twin.N_dn) / 2, 0.6 - (twin.N_up - twin.N_dn) / 2,
            "", 0.0, 0.0, 0.0, twin.free_energy, twin.converged,
        ], ','))
    end

    out = Dict{String,Any}("twin" => twin)
    for (name, vac) in cases
        res = scf8(vac, points, sm; start=get(starts, name, nothing))
        dn, up = ratios(res, twin)
        vals = (res.N_up - (4 - length(vac)), res.N_dn - 4,
                (res.N_up - res.N_dn) / length(vac),
                100 * (dn - 1), 100 * (up - 1), res.μ - twin.μ)
        @printf("   %s  doped ↑ / ↓ = %.4f / %.4f   M per Zn = %+.4f   \
                next to Zn %+6.1f%%   Zn sublattice %+6.1f%%   μ shift %+.3f eV%s\n",
                name, vals..., res.converged ? "" : "  NOT CONVERGED")
        if record
            push!(rows, join([label, smearing_label, length(points), n_irr, name,
                              vals..., res.free_energy, res.converged], ','))
        end
        out[name] = res
    end
    if length(cases) == 3
        F(name) = out[name].free_energy
        @printf("   F(D2) + F(twin) − 2F(D1) = %+.1f meV;  \
                F(D3) + 2F(twin) − 3F(D1) = %+.1f meV\n",
                1000 * (F("D2") + F("twin") - 2F("D1")),
                1000 * (F("D3") + 2F("twin") - 3F("D1")))
    end
    flush(stdout)
    out
end

function print_levels(result, sm; window=0.7)
    for σ = 1:2
        print("      spin ", σ == 1 ? "↑" : "↓", ":")
        for ε in unique(v -> round(v; digits=6), result.E[σ][1])
            if abs(ε - result.μ) < window
                @printf("  %+.3f (f = %.3f)", ε - result.μ, sm.f(ε - result.μ))
            end
        end
        println()
    end
end

function main()
    header = "mesh,smearing,k_points,k_irreducible,case,doped_up,doped_dn,M_per_Zn," *
             "next_to_Zn_percent,Zn_sublattice_percent,mu_shift_eV,free_energy_eV,converged"
    rows = [header]
    g = gauss_smearing(SIGMA)
    gname = @sprintf("Gauss %.4f eV", SIGMA)
    half = (0.5, 0.5)
    production = mesh(2, 2; shift=half)
    d1_only = CASES[1:1]

    println("== reference: dense mesh with Fermi smearing (0.01 eV) ==")
    report_mesh!(rows, "24x24", "Fermi 0.01 eV", mesh(24, 24), fermi_dirac_smearing(0.01))

    println("\n== DFT smearing on dense meshes ==")
    ref = report_mesh!(rows, "24x24", gname, mesh(24, 24), g)
    for n in (4, 6, 8, 12)
        report_mesh!(rows, "shifted $(n)x$(n)", gname, mesh(n, n; shift=half), g)
    end

    println("\n== B4 production mesh ==")
    prod_res = report_mesh!(rows, "production (shifted 2x2)", gname, production, g)
    println("   levels of D1 near μ (eV):")
    print_levels(prod_res["D1"], g)
    println("   levels of the twin near μ (eV):")
    print_levels(prod_res["twin"], g)
    report_mesh!(rows, "production, dense start", gname, production, g; record=false,
                 starts=Dict(n => [ref[n].n_up, ref[n].n_dn] for (n, _) in CASES))
    report_mesh!(rows, "24x24, production start", gname, mesh(24, 24), g; record=false,
                 starts=Dict(n => [prod_res[n].n_up, prod_res[n].n_dn] for (n, _) in CASES))

    println("\n== candidate meshes for DFT k-check of zn1 ==")
    stars_diag = vcat(star(1 / 8, 1 / 8), star(3 / 8, 3 / 8))
    stars_off = vcat(star(1 / 8, 3 / 8), star(3 / 8, 1 / 8))
    candidates = [
        ("2x2 shifted (1/2, 0)", mesh(2, 2; shift=(0.5, 0.0)), CASES),
        ("2x2 shifted (0, 1/2)", mesh(2, 2; shift=(0.0, 0.5)), d1_only),
        ("4x2 shifted (1/2, 1/2)", mesh(4, 2; shift=half), CASES),
        ("2x4 shifted (1/2, 1/2)", mesh(2, 4; shift=half), d1_only),
        ("4x1 shifted (1/2, 0)", mesh(4, 1; shift=(0.5, 0.0)), d1_only),
        ("4x1 shifted (1/2, 1/2)", mesh(4, 1; shift=half), d1_only),
        ("1x4 shifted (0, 1/2)", mesh(1, 4; shift=(0.0, 0.5)), d1_only),
        ("1x4 shifted (1/2, 1/2)", mesh(1, 4; shift=half), d1_only),
        ("stars (1/8,1/8) + (3/8,3/8)", stars_diag, CASES),
        ("stars (1/8,3/8) + (3/8,1/8)", stars_off, d1_only),
        ("2x2 unshifted", mesh(2, 2), d1_only),
        ("6x2 shifted (1/2, 1/2)", mesh(6, 2; shift=half), d1_only),
    ]
    for (label, pts, cases) in candidates
        report_mesh!(rows, label, gname, pts, g; cases)
    end

    println("\n== larger smearing on the production mesh ==")
    for σ_ha in (0.005, 0.010)
        σ_ev = σ_ha * HA2EV
        report_mesh!(rows, "production (shifted 2x2)", @sprintf("Gauss %.4f eV", σ_ev),
                     production, gauss_smearing(σ_ev))
    end

    out = joinpath(PROJECT, "results", "b4", "model_ksampling.csv")
    write(out, join(rows, '\n') * '\n')
    println("MODEL_KSAMPLING_DONE ", out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
