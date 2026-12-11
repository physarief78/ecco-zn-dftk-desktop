# Real-space unrestricted Hartree–Fock of the one-band cuprate Hubbard model with Zn
# modelled as a site vacancy (`results/b3/tb_params.toml`, `U = 2Δ/m`).
#
# Periodic `L × L` supercells (Zn at origin on the spin-up sublattice):
#   L = 2   25% Zn (matches B2-R `c28` half-metal)
#   L = 12  0.69% Zn (dilute limit near 0.75% sample)
#
#   julia --threads=6 --project=env b3/hf_vacancy.jl

using LinearAlgebra
using LinearAlgebra: BLAS, BlasInt
using Printf
using TOML

const PROJECT = normpath(joinpath(@__DIR__, ".."))
const RES = joinpath(PROJECT, "results", "b3")
const P = TOML.parsefile(joinpath(RES, "tb_params.toml"))
const U = Float64(P["U_eV"])
const HOPS = Tuple{Tuple{Int,Int},Float64}[
    ((1, 0), -Float64(P["t_eV"])),   ((-1, 0), -Float64(P["t_eV"])),
    ((0, 1), -Float64(P["t_eV"])),   ((0, -1), -Float64(P["t_eV"])),
    ((1, 1), -Float64(P["tp_eV"])),  ((1, -1), -Float64(P["tp_eV"])),
    ((-1, 1), -Float64(P["tp_eV"])), ((-1, -1), -Float64(P["tp_eV"])),
    ((2, 0), -Float64(P["tpp_eV"])), ((-2, 0), -Float64(P["tpp_eV"])),
    ((0, 2), -Float64(P["tpp_eV"])), ((0, -2), -Float64(P["tpp_eV"])),
]
const X = 0.15    # Ce electron doping per formula unit
const TEL = 0.01  # electronic temperature (eV)

vacancies(zn::Bool) = zn ? [(0, 0)] : Tuple{Int,Int}[]
vacancies(list) = list

"""Active Cu sites of an `L × L` supercell after removing `vacancies(zn)`."""
function sites(L, zn)
    removed = vacancies(zn)
    [(x, y) for y = 0:(L - 1) for x = 0:(L - 1) if (x, y) ∉ removed]
end

"""Bloch hopping Hamiltonian `H₀(K)` on active sites `S` at supercell wavevector `K`."""
function hamiltonian(L, S, K)
    site_index = Dict(s => i for (i, s) in enumerate(S))
    H = zeros(ComplexF64, length(S), length(S))
    for (i, (x, y)) in enumerate(S), ((dx, dy), hopping) in HOPS
        j = get(site_index, (mod(x + dx, L), mod(y + dy, L)), 0)
        j == 0 && continue  # vacancy site (no hopping onto Zn)
        H[i, j] += hopping * cis(K[1] * dx + K[2] * dy)
    end
    H
end

@inline function fermi(ε::Float64)
    x = ε / TEL
    x > 40.0 && return 0.0
    x < -40.0 && return 1.0
    1.0 / (exp(x) + 1.0)
end

const _INNER_THREAD_WORK = 200_000

"""Reusable zero-allocation LAPACK `zheev_` workspace for `n × n` Hermitian matrices."""
struct ZheevWorkspace
    n::Int
    work::Vector{ComplexF64}
    rwork::Vector{Float64}
    lwork::BlasInt
    info::Ref{BlasInt}
end

function ZheevWorkspace(n::Int)
    A = Matrix{ComplexF64}(undef, n, n)
    w = Vector{Float64}(undef, n)
    work_q = Vector{ComplexF64}(undef, 1)
    rwork = Vector{Float64}(undef, max(1, 3n - 2))
    info = Ref{BlasInt}(0)
    nb = BlasInt(n)
    lwork_q = BlasInt(-1)
    ccall((BLAS.@blasfunc(zheev_), LinearAlgebra.LAPACK.liblapack), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ptr{ComplexF64}, Ref{BlasInt},
           Ptr{Float64}, Ptr{ComplexF64}, Ref{BlasInt}, Ptr{Float64}, Ptr{BlasInt},
           Clong, Clong),
          'V', 'U', nb, A, nb, w, work_q, lwork_q, rwork, info, 1, 1)
    lwork = BlasInt(max(1, Int(real(work_q[1]))))
    ZheevWorkspace(n, Vector{ComplexF64}(undef, lwork), rwork, lwork, info)
end

"""In-place Hermitian eigensolve `A` (overwritten by eigenvectors), eigenvalues in `w`."""
@inline function zheev_inplace!(ws::ZheevWorkspace, A::Matrix{ComplexF64},
                                w::AbstractVector{Float64})
    nb = BlasInt(ws.n)
    ccall((BLAS.@blasfunc(zheev_), LinearAlgebra.LAPACK.liblapack), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ptr{ComplexF64}, Ref{BlasInt},
           Ptr{Float64}, Ptr{ComplexF64}, Ref{BlasInt}, Ptr{Float64}, Ptr{BlasInt},
           Clong, Clong),
          'V', 'U', nb, A, nb, w, ws.work, ws.lwork, ws.rwork, ws.info, 1, 1)
    ws.info[] == 0 || throw(LinearAlgebra.LAPACKException(ws.info[]))
    nothing
end

function _bisect_chemical_potential(electrons_at, n_electrons; lo=-10.0, hi=10.0)
    for _ = 1:80
        mid = 0.5 * (lo + hi)
        if electrons_at(mid) < n_electrons
            lo = mid
        else
            hi = mid
        end
        (hi - lo) <= 1e-13 * max(1.0, abs(mid)) && break
    end
    0.5 * (lo + hi)
end

@inline function _count_electrons(E::Array{Float64,3}, w::AbstractVector{Float64},
                                  μ::Float64, occ_fn)
    n_sites, n_k = size(E, 1), size(E, 2)
    total = 0.0
    @inbounds for σ = 1:2, ik = 1:n_k
        s_k = 0.0
        for a = 1:n_sites
            s_k += occ_fn(E[a, ik, σ] - μ)
        end
        total = muladd(w[ik], s_k, total)
    end
    total
end

"""
Widen a failed warm bracket to the eigenvalue range of `E` (cold path, called only when
the `μ_hint ± 0.5` bracket misses). A fixed fallback window loses electrons silently when
the bands lie outside it (three-band model: μ ≈ +5 eV, upper bands above +10 eV).
"""
@noinline function _widen_mu_bracket(E::Array{Float64,3}, w::AbstractVector{Float64},
                                     n_electrons::Float64, occ_fn, lo::Float64, hi::Float64)
    e_min, e_max = extrema(E)
    pad = max(1.0, e_max - e_min)
    if _count_electrons(E, w, lo, occ_fn) >= n_electrons
        lo = min(lo, e_min) - pad
        step = pad
        for _ = 1:60
            _count_electrons(E, w, lo, occ_fn) < n_electrons && break
            lo -= step
            step *= 2
        end
        _count_electrons(E, w, lo, occ_fn) < n_electrons ||
            error("_bisect_mu: no lower bracket for N = $n_electrons")
    end
    if _count_electrons(E, w, hi, occ_fn) <= n_electrons
        hi = max(hi, e_max) + pad
        step = pad
        for _ = 1:60
            _count_electrons(E, w, hi, occ_fn) > n_electrons && break
            hi += step
            step *= 2
        end
        _count_electrons(E, w, hi, occ_fn) > n_electrons ||
            error("_bisect_mu: N = $n_electrons is not below the band capacity")
    end
    lo, hi
end

"""Zero-allocation warm-bracketed bisection for `μ` on contiguous `E[a, ik, σ]`."""
function _bisect_mu(E::Array{Float64,3}, w::AbstractVector{Float64},
                    n_electrons::Float64, occ_fn, μ_hint::Float64=0.0)
    lo = μ_hint - 0.5
    hi = μ_hint + 0.5
    if _count_electrons(E, w, lo, occ_fn) >= n_electrons ||
       _count_electrons(E, w, hi, occ_fn) <= n_electrons
        lo, hi = _widen_mu_bracket(E, w, n_electrons, occ_fn, lo, hi)
    end
    for _ = 1:80
        mid = 0.5 * (lo + hi)
        if _count_electrons(E, w, mid, occ_fn) < n_electrons
            lo = mid
        else
            hi = mid
        end
        (hi - lo) <= 1e-13 * max(1.0, abs(mid)) && break
    end
    0.5 * (lo + hi)
end

"""Accumulate weighted site densities `n_out[i] += w * Σ_b f(ε_b - μ) |V_{ib}|²`."""
@inline function _accumulate_site_density!(n_out::Vector{Float64}, V::Matrix{ComplexF64},
                                           ε::AbstractVector{Float64}, μ::Float64,
                                           weight::Float64, occ_fn)
    n_sites = length(n_out)
    @inbounds for b = 1:n_sites
        occ_b = weight * occ_fn(ε[b] - μ)
        occ_b == 0.0 && continue
        @simd for i = 1:n_sites
            n_out[i] = muladd(occ_b, abs2(V[i, b]), n_out[i])
        end
    end
end

"""In-place linear mixing `n ← (1 - mix) n + mix n_new`, returning `max |n_new - n|`."""
@inline function _mix_spin_densities!(n::Vector{Vector{Float64}},
                                      n_new::Vector{Vector{Float64}},
                                      mix::Float64)
    change = 0.0
    one_minus_mix = 1.0 - mix
    @inbounds for σ = 1:2
        n_σ, new_σ = n[σ], n_new[σ]
        for i in eachindex(n_σ, new_σ)
            d = abs(new_σ[i] - n_σ[i])
            if d > change
                change = d
            end
            n_σ[i] = muladd(one_minus_mix, n_σ[i], mix * new_σ[i])
        end
    end
    change
end

"""Self-consistent spin densities `(n_up, n_dn)`, chemical potential `μ`, and DOS(E_F)."""
function scf(L, zn; nk=48 ÷ L, mix=0.3, tol=1e-9, maxiter=5000)
    S = sites(L, zn)
    n_sites = length(S)
    n_electrons = (L^2 - length(vacancies(zn))) + X * L^2
    kpoints = [(2π * a / (L * nk), 2π * b / (L * nk))
               for a = 0:(nk - 1) for b = 0:(nk - 1)]
    n_k = length(kpoints)
    inv_nk = inv(Float64(n_k))
    weights = fill(inv_nk, n_k)
    H0 = [hamiltonian(L, S, K) for K in kpoints]
    sublattice = [iseven(x + y) ? 1.0 : -1.0 for (x, y) in S]
    n = [fill(n_electrons / (2n_sites), n_sites) .+ σ * 0.3 .* sublattice
         for σ in (1, -1)]
    n_new = [zeros(n_sites) for _ = 1:2]
    E = Array{Float64,3}(undef, n_sites, n_k, 2)
    eigenvectors = [[Matrix{ComplexF64}(undef, n_sites, n_sites) for _ = 1:n_k]
                    for _ = 1:2]
    use_threads = Threads.nthreads() > 1 && 2n_k * n_sites^3 >= _INNER_THREAD_WORK
    n_ws = use_threads ? Threads.maxthreadid() : 1
    workspaces = [ZheevWorkspace(n_sites) for _ = 1:n_ws]

    μ = 0.0
    old_blas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        for iter = 1:maxiter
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

            μ = _bisect_mu(E, weights, n_electrons, fermi, μ)

            for σ = 1:2
                fill!(n_new[σ], 0.0)
                for ik = 1:n_k
                    _accumulate_site_density!(n_new[σ], eigenvectors[σ][ik],
                                               @view(E[:, ik, σ]), μ, inv_nk, fermi)
                end
            end
            change = _mix_spin_densities!(n, n_new, Float64(mix))
            change < tol && break
            iter == maxiter && @warn "SCF not converged" L zn change
        end
    finally
        BLAS.set_num_threads(old_blas)
    end

    dos = map(1:2) do σ
        acc = 0.0
        @inbounds for ik = 1:n_k, a = 1:n_sites
            f = fermi(E[a, ik, σ] - μ)
            acc += f * (1.0 - f)
        end
        acc / (TEL * n_k)
    end
    (; S, n_up=n[1], n_dn=n[2], μ, dos, N_up=sum(n[1]), N_dn=sum(n[2]))
end

"""Mean `|m|` and occupation `n` grouped by minimum-image distance from the origin."""
function shells(result)
    L = result.L
    dists = [round(hypot(x <= L ÷ 2 ? x : x - L, y <= L ÷ 2 ? y : y - L); digits=3)
             for (x, y) in result.S]
    Dict(d => begin
             mask = dists .== d
             n_shell = count(mask)
             (; n_sites=n_shell,
              m=sum(abs.(result.n_up .- result.n_dn)[mask]) / n_shell,
              n=sum((result.n_up .+ result.n_dn)[mask]) / n_shell)
         end
         for d in unique(dists))
end

function main()
    summary = Dict{String,Any}("U_eV" => U, "T_el_eV" => TEL, "electrons_per_fu" => 1 + X)
    b2r_path = joinpath(PROJECT, "results", "b2r", "card_c28_zn_k3x3x2_t003.toml")
    b2r_shells = TOML.parsefile(b2r_path)["Cu_shells"]

    for L in (2, 12)
        twin = merge(scf(L, false), (; L))
        zn_cell = merge(scf(L, true), (; L))
        m_host = abs(twin.n_up[1] - twin.n_dn[1])
        sh_twin, sh_zn = shells(twin), shells(zn_cell)

        entry = Dict{String,Any}(
            "Zn_per_Cu" => 1 / L^2,
            "m_host" => m_host,
            "Delta_host_eV" => U * m_host / 2,
            "M_cell" => zn_cell.N_up - zn_cell.N_dn,
            "N_up" => zn_cell.N_up,
            "N_dn" => zn_cell.N_dn,
            "dos_EF_up" => zn_cell.dos[1],
            "dos_EF_dn" => zn_cell.dos[2],
            "dos_EF_twin" => twin.dos[1] + twin.dos[2],
            "mu_shift_eV" => zn_cell.μ - twin.μ,
            "shells" => Dict(
                @sprintf("%.3f", d) => Dict(
                    "n_sites" => s.n_sites,
                    "abs_m_twin" => sh_twin[d].m,
                    "abs_m_zn" => s.m,
                    "change" => s.m - sh_twin[d].m,
                    "dn" => s.n - sh_twin[d].n,
                )
                for (d, s) in sh_zn
            ),
        )
        summary["L$L"] = entry
        @printf("L = %2d (Zn %.2f%%): host m = %.4f (Δ = %.4f eV); \
                Zn cell N↑ = %.4f, N↓ = %.4f, M = %+.4f; \
                DOS(E_F) ↑/↓ = %.4f / %.4f (twin %.4f)\n",
                L, 100 / L^2, m_host, U * m_host / 2, zn_cell.N_up, zn_cell.N_dn,
                zn_cell.N_up - zn_cell.N_dn, zn_cell.dos..., twin.dos[1] + twin.dos[2])
        sorted_dists = sort(collect(keys(sh_zn)))
        for idx = 1:min(length(sorted_dists), 8)
            d = sorted_dists[idx]
            @printf("   shell %.3f a (%2d sites): |m| %.4f → %.4f (%+.4f, ratio %.3f), \
                    Δn %+.4f\n",
                    d, sh_zn[d].n_sites, sh_twin[d].m, sh_zn[d].m,
                    sh_zn[d].m - sh_twin[d].m, sh_zn[d].m / sh_twin[d].m,
                    sh_zn[d].n - sh_twin[d].n)
        end

        if L == 12
            rows = ["x,y,m_twin,m_zn,dm,n_twin,n_zn,dn"]
            twin_index = Dict(s => i for (i, s) in enumerate(twin.S))
            for (i, site) in enumerate(zn_cell.S)
                j = twin_index[site]
                m_t, m_z = twin.n_up[j] - twin.n_dn[j], zn_cell.n_up[i] - zn_cell.n_dn[i]
                n_t, n_z = twin.n_up[j] + twin.n_dn[j], zn_cell.n_up[i] + zn_cell.n_dn[i]
                push!(rows, @sprintf("%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f",
                                     site..., m_t, m_z, m_z - m_t, n_t, n_z, n_z - n_t))
            end
            write(joinpath(RES, "hf_map_L12.csv"), join(rows, '\n') * '\n')
        end
    end

    summary["B2R_shell_ratio"] = Dict(
        k => v["abs_moment_zn_muB"] / v["abs_moment_twin_muB"] for (k, v) in b2r_shells
    )
    @printf("B2-R c28 shell ratios |m|(Zn cell)/|m|(twin): shell 1 %.3f, shell 2 %.3f; \
            M = −0.400 μB (half-metal)\n",
            summary["B2R_shell_ratio"]["shell1"], summary["B2R_shell_ratio"]["shell2"])
    open(io -> TOML.print(io, summary), joinpath(RES, "hf_summary.toml"), "w")
    println("HF_DONE")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
