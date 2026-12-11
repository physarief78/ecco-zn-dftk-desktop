# Phase K of PLAN_v4: design and validate explicit k-point sets for the B5 supercells on
# the one-band mean-field cuprate model (`b3/hf_vacancy.jl`) with DFT Gaussian smearing.
#
#   julia --startup-file=no --threads=6 --project=env b5/kset_design.jl [c56 c28 c112 c126]

using Dates
using DFTK
using LinearAlgebra
using Printf
using StaticArrays
using TOML

include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))
include(joinpath(@__DIR__, "..", "b3", "hf_vacancy.jl"))

const B = ECCOB2R
const OUT5 = joinpath(B.PROJECT, "results", "b5")
mkpath(OUT5)

const HA_EV = ECCOB1.HA2EV
const U0 = U
const X0 = X
const SIGMA0 = 0.003  # Ha

const PARAMS = [
    (; name="nominal",     U=U0,    x=X0,   σ=SIGMA0),
    (; name="U-20%",       U=0.8U0, x=X0,   σ=SIGMA0),
    (; name="U+20%",       U=1.2U0, x=X0,   σ=SIGMA0),
    (; name="x=0.12",      U=U0,    x=0.12, σ=SIGMA0),
    (; name="x=0.18",      U=U0,    x=0.18, σ=SIGMA0),
    (; name="sigma=0.005", U=U0,    x=X0,   σ=0.005),
]
const GATE_SPLIT = 0.01  # e
const GATE_PP = 1.0      # percentage points
const RAM_BUDGET_GB = 52.0

peak_GB(n_k_spin, n_atoms) = 1.2 * (2.0 + 0.19 * n_k_spin * (n_atoms / 14)^2)
function max_stars(n_atoms)
    floor(Int, (RAM_BUDGET_GB / 1.2 - 2.0) / (0.19 * (n_atoms / 14)^2) / 2)
end

const CELLS = Dict(
    "c28"  => (; atoms=28,  kmax=1,              nref=34,
               meshes=[(3, 0.0), (4, 0.0), (6, 0.0), (3, 0.5), (4, 0.5), (6, 0.5)]),
    "c56"  => (; atoms=56,  kmax=max_stars(56),  nref=24,
               meshes=[(2, 0.5), (2, 0.0), (4, 0.5), (4, 0.0), (6, 0.5)]),
    "c112" => (; atoms=112, kmax=max_stars(112), nref=18,
               meshes=[(2, 0.5), (2, 0.0), (4, 0.5)]),
    "c126" => (; atoms=126, kmax=max_stars(126), nref=16,
               meshes=[(2, 0.5), (2, 0.0), (3, 0.0)]),
)
const CANDIDATE_MESHES = [(m, s) for m in (2, 3, 4, 5, 6, 8) for s in (0.0, 0.5)]

# --------------------------------------------------------------- one-band supercell model

"""In-plane 2D supercell matching a 3D DFT cell (`L` in units of `a`, `Bk` in `1/a`)."""
struct MCell
    name::String
    L::SMatrix{2,2,Int,4}
    sites::Vector{Tuple{Int,Int}}
    index::Dict{Tuple{Int,Int},Int}
    Bk::SMatrix{2,2,Float64,4}
end

function inplane_lattice(name)
    M = B.SUPERCELLS[name]
    @assert M[3, 1] == M[3, 2] == 0 && M[1, 3] == M[2, 3] == 0 && M[3, 3] == 1
    A_host = [1 -1; 1 1]  # host A₁ = (a, a), A₂ = (-a, a)
    SMatrix{2,2,Int}(A_host * M[1:2, 1:2])
end

@inline function rep(L, x, y)
    d = L[1, 1] * L[2, 2] - L[1, 2] * L[2, 1]
    n1 = fld(L[2, 2] * x - L[1, 2] * y, d)
    n2 = fld(-L[2, 1] * x + L[1, 1] * y, d)
    (x - L[1, 1] * n1 - L[1, 2] * n2, y - L[2, 1] * n1 - L[2, 2] * n2)
end

function MCell(name)
    L = inplane_lattice(name)
    @assert det(L) > 0
    cell_sites = unique(rep(L, x, y) for x = 0:7 for y = 0:7)
    @assert length(cell_sites) == round(Int, det(L))
    site_index = Dict(s => i for (i, s) in enumerate(cell_sites))
    Bk = SMatrix{2,2,Float64}(2π .* transpose(inv(Float64.(L))))
    MCell(name, L, cell_sites, site_index, Bk)
end

function hamiltonian(cell::MCell, S, K)
    site_index = Dict(s => i for (i, s) in enumerate(S))
    H = zeros(ComplexF64, length(S), length(S))
    @inbounds for (i, (x, y)) in enumerate(S), ((dx, dy), hopping) in HOPS
        j = get(site_index, rep(cell.L, x + dx, y + dy), 0)
        j == 0 && continue
        H[i, j] += hopping * cis(K[1] * dx + K[2] * dy)
    end
    H
end

function gauss_occupation(σ_eV)
    sm = Smearing.Gaussian()
    inv_σ = inv(Float64(σ_eV))
    ε::Float64 -> begin
        x = ε * inv_σ
        x > 7.0 && return 0.0
        x < -7.0 && return 1.0
        Smearing.occupation(sm, x)
    end
end

"""Mean-field SCF on reduced in-plane k-points `ks` with weights `w`."""
function scf_model(cell::MCell, vac, ks, w; U=U0, x=X0, σ=SIGMA0,
                   start=nothing, mix=0.3, tol=1e-9, maxiter=40000)
    occ_fn = gauss_occupation(σ * HA_EV)
    S = [s for s in cell.sites if s ∉ vac]
    n_sites = length(S)
    n_electrons = n_sites + x * length(cell.sites)
    H0 = [hamiltonian(cell, S, cell.Bk * SVector{2,Float64}(k[1], k[2])) for k in ks]
    sublattice = [iseven(s[1] + s[2]) ? 1.0 : -1.0 for s in S]
    n = if isnothing(start)
        [fill(n_electrons / (2n_sites), n_sites) .+ s_sign * 0.3 .* sublattice
         for s_sign in (1, -1)]
    else
        deepcopy(start)
    end

    n_k = length(ks)
    w_vec = Float64.(w)
    E = Array{Float64,3}(undef, n_sites, n_k, 2)
    V = [[Matrix{ComplexF64}(undef, n_sites, n_sites) for _ = 1:n_k] for _ = 1:2]
    use_threads = Threads.nthreads() > 1 && 2n_k * n_sites^3 >= _INNER_THREAD_WORK
    n_ws = use_threads ? Threads.maxthreadid() : 1
    workspaces = [ZheevWorkspace(n_sites) for _ = 1:n_ws]
    n_new = [zeros(n_sites) for _ = 1:2]
    U_val = Float64(U)
    mix_val = Float64(mix)
    μ = 0.0
    converged = false
    iterations = 0

    old_blas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        for iter = 1:maxiter
            iterations = iter
            if use_threads
                Threads.@threads for job = 1:(2n_k)
                    spin = (job - 1) ÷ n_k + 1
                    ik = (job - 1) % n_k + 1
                    V_k = V[spin][ik]
                    copyto!(V_k, H0[ik])
                    n_opp = n[3 - spin]
                    @inbounds for i = 1:n_sites
                        V_k[i, i] += U_val * n_opp[i]
                    end
                    zheev_inplace!(workspaces[Threads.threadid()], V_k,
                                   @view E[:, ik, spin])
                end
            else
                ws = workspaces[1]
                for spin = 1:2
                    n_opp = n[3 - spin]
                    for ik = 1:n_k
                        V_k = V[spin][ik]
                        copyto!(V_k, H0[ik])
                        @inbounds for i = 1:n_sites
                            V_k[i, i] += U_val * n_opp[i]
                        end
                        zheev_inplace!(ws, V_k, @view E[:, ik, spin])
                    end
                end
            end

            μ = _bisect_mu(E, w_vec, n_electrons, occ_fn, μ)

            for spin = 1:2
                fill!(n_new[spin], 0.0)
                for ik = 1:n_k
                    _accumulate_site_density!(n_new[spin], V[spin][ik],
                                               @view(E[:, ik, spin]), μ, w_vec[ik], occ_fn)
                end
            end
            change = _mix_spin_densities!(n, n_new, mix_val)
            if change < tol
                converged = true
                break
            end
        end
    finally
        BLAS.set_num_threads(old_blas)
    end

    (; S, n_up=n[1], n_dn=n[2], μ, N_up=sum(n[1]), N_dn=sum(n[2]), converged, iterations)
end

site_moment(result, i) = result.n_up[i] - result.n_dn[i]

"""Doped electron split, net moment per Zn, and sublattice `|m|` changes (%)."""
function quantities(cell::MCell, vac, zn_res, twin_res)
    twin_idx = Dict(s => i for (i, s) in enumerate(twin_res.S))
    nn_sites = Set(rep(cell.L, v[1] + d[1], v[2] + d[2])
                   for v in vac for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    up = [i for (i, s) in enumerate(zn_res.S) if iseven(s[1] + s[2])]
    dn = [i for (i, s) in enumerate(zn_res.S) if isodd(s[1] + s[2])]
    near = [i for i in dn if zn_res.S[i] in nn_sites]
    far = [i for i in dn if !(zn_res.S[i] in nn_sites)]
    function pct_change(members)
        isempty(members) && return 0.0
        num = sum(abs(site_moment(zn_res, i)) for i in members)
        den = sum(abs(site_moment(twin_res, twin_idx[zn_res.S[i]])) for i in members)
        100 * (num / den - 1)
    end
    (; doped_up=zn_res.N_up - length(up), doped_dn=zn_res.N_dn - length(dn),
     M_per_Zn=(zn_res.N_up - zn_res.N_dn) / length(vac),
     next_pct=pct_change(near), far_pct=pct_change(far), dn_pct=pct_change(dn),
     up_pct=pct_change(up), twin_m=abs(site_moment(twin_res, 1)),
     mu_shift=zn_res.μ - twin_res.μ, converged=zn_res.converged && twin_res.converged)
end

function solve_set(cell::MCell, ks, w, param; vac=[(0, 0)], starts=nothing)
    twin = scf_model(cell, Tuple{Int,Int}[], ks, w; param.U, param.x, param.σ)
    zn = scf_model(cell, vac, ks, w; param.U, param.x, param.σ, start=starts)
    (; q=quantities(cell, vac, zn, twin), twin, zn)
end

function errors(q, ref)
    (; split=abs(q.doped_up - ref.doped_up),
     moment=maximum(abs.([q.next_pct - ref.next_pct,
                          q.far_pct - ref.far_pct,
                          q.up_pct - ref.up_pct])),
     twin=100 * abs(q.twin_m / ref.twin_m - 1))
end

score(err) = max(err.split / GATE_SPLIT, err.moment / GATE_PP)
passes(err) = err.split <= GATE_SPLIT && err.moment <= GATE_PP

# --------------------------------------------------------- DFT symmetry and k-point stars

function wrap_coord(x)
    y = mod(x + 0.5, 1.0) - 0.5
    abs(y + 0.5) < 1e-9 && return 0.5
    abs(y) < 1e-12 ? 0.0 : y
end
key2(k) = (round(wrap_coord(k[1]); digits=8), round(wrap_coord(k[2]); digits=8))

function dft_symmetry(name)
    fft_size = B.twin_fft_size(name)
    map((; twin=false, zn=true)) do zn
        model = B.cell_model(B.build_cell(name; zn))
        syms = DFTK.symmetries_preserving_rgrid(model.symmetries, fft_size)
        S3 = unique([round.(Int, Matrix(sym.S)) for sym in syms])
        @assert all(S -> S[1, 3] == 0 && S[2, 3] == 0, S3)
        (; nsym=length(syms), S3, S2=unique([S[1:2, 1:2] for S in S3]))
    end
end

star(S2, k) = sort(unique([key2(S * [k[1], k[2]]) for S in S2]))

function mesh_stars(S2, n, shift)
    pts = [((i + shift) / n, (j + shift) / n) for i = 0:(n - 1) for j = 0:(n - 1)]
    stars = unique([star(S2, p) for p in pts])
    @assert sum(length, stars) == length(unique(key2.(pts)))
    stars
end

meshname(n, shift) = (shift == 0 ? "" : "shifted ") * "$(n)x$(n)"

function kset(stars)
    pts = reduce(vcat, stars)
    n_pts = length(pts)
    w = fill(1 / n_pts, n_pts)
    reps = [first(s) for s in stars]
    weights = [length(s) / n_pts for s in stars]
    (; pts, w, reps, weights)
end

function setlabel(stars)
    join(["(" * join(rationalize.(first(s); tol=1e-6), ",") * ")" for s in stars], " + ")
end

"""All k-element index combinations of `1:n` in lexicographic order."""
function _combinations(n, k)
    out = Vector{Int}[]
    function recurse(start, acc)
        if length(acc) == k
            push!(out, copy(acc))
            return
        end
        for i = start:n
            push!(acc, i)
            recurse(i + 1, acc)
            pop!(acc)
        end
    end
    recurse(1, Int[])
    out
end

# -------------------------------------------------------- step 0: reproduce B4 model CSV

function reproduce_b4()
    cell = MCell("c56")
    path = joinpath(B.PROJECT, "results", "b4", "model_ksampling.csv")
    lines = readlines(path)
    header = split(lines[1], ',')
    col(name) = findfirst(==(name), header)
    function parse_fields(line)
        parts = split(line, ',')
        [join(parts[1:end - length(header) + 1], ','); parts[end - length(header) + 2:end]]
    end
    old = Dict((parse_fields(l)[col("mesh")],
                parse_fields(l)[col("smearing")],
                parse_fields(l)[col("case")]) => parse_fields(l)
               for l in lines[2:end])

    shifted(n) = [((i + 0.5) / n, (j + 0.5) / n) for i = 0:(n - 1) for j = 0:(n - 1)]
    star4(k1, k2) = [(k1, k2), (-k1, k2), (k1, -k2), (-k1, -k2)]
    tests = [
        ("24x24", [(i / 24, j / 24) for i = 0:23 for j = 0:23]),
        ("shifted 4x4", shifted(4)),
        ("production (shifted 2x2)", shifted(2)),
        ("stars (1/8,1/8) + (3/8,3/8)", vcat(star4(1 / 8, 1 / 8), star4(3 / 8, 3 / 8))),
    ]

    worst = 0.0
    for (label, ks) in tests
        w = fill(1 / length(ks), length(ks))
        twin = scf_model(cell, Tuple{Int,Int}[], ks, w)
        zn = scf_model(cell, [(0, 0)], ks, w)
        q = quantities(cell, [(0, 0)], zn, twin)
        ref = old[(label, "Gauss 0.0816 eV", "D1")]
        pairs = [
            (q.doped_up, ref[col("doped_up")]),
            (q.doped_dn, ref[col("doped_dn")]),
            (q.M_per_Zn, ref[col("M_per_Zn")]),
            (q.dn_pct, ref[col("next_to_Zn_percent")]),
            (q.up_pct, ref[col("Zn_sublattice_percent")]),
        ]
        diff = maximum(abs(a - parse(Float64, b)) for (a, b) in pairs)
        worst = max(worst, diff)
        @printf("REPRODUCE %-30s doped ↑/↓ %.6f/%.6f  M/Zn %+.6f  \
                dn %+.4f%%  up %+.4f%%  largest difference %.2e\n",
                label, q.doped_up, q.doped_dn, q.M_per_Zn, q.dn_pct, q.up_pct, diff)
    end
    # Archived B4 CSV used 7-digit Abramowitz–Stegun erfc (~7e-8 error, ~2.4e-6 pp);
    # exact DFTK `Smearing.Gaussian()` agrees with it within 5e-6 pp.
    ok = worst < 5e-6
    println(ok ? "REPRODUCE_B4_PASS" : "REPRODUCE_B4_FAIL", " worst=", worst)
    flush(stdout)
    ok
end

# -------------------------------------------------------- design stages for one supercell

function _dense_mesh(n)
    pts = [((i + 0.5) / n, (j + 0.5) / n) for i = 0:(n - 1) for j = 0:(n - 1)]
    (pts, fill(1 / n^2, n^2))
end

function _compute_references(cell, spec)
    refs = map(PARAMS) do param
        t0 = time()
        res = solve_set(cell, _dense_mesh(spec.nref)..., param)
        @printf("REF %-5s %-12s shifted %dx%d: doped ↑/↓ %.4f/%.4f  M/Zn %+.4f  \
                next %+6.2f%%  far %+6.2f%%  up %+6.2f%%  twin |m| %.4f  (%.0f s)%s\n",
                cell.name, param.name, spec.nref, spec.nref, res.q.doped_up,
                res.q.doped_dn, res.q.M_per_Zn, res.q.next_pct, res.q.far_pct,
                res.q.up_pct, res.q.twin_m, time() - t0,
                res.q.converged ? "" : " NOT CONVERGED")
        flush(stdout)
        res
    end
    n_fine = round(Int, 1.5 * spec.nref)
    fine = solve_set(cell, _dense_mesh(n_fine)..., PARAMS[1])
    eref = errors(fine.q, refs[1].q)
    @printf("REF_CHECK %s shifted %dx%d against %dx%d: split %.4f e, \
            moments %.3f pp, twin %.3f%%\n",
            cell.name, n_fine, n_fine, spec.nref, spec.nref,
            eref.split, eref.moment, eref.twin)
    (; refs, eref)
end

function _screen_nominal_candidates(cell, spec, S2, ref_nominal)
    cands = Any[]
    seen = Set{Vector{Tuple{Float64,Float64}}}()
    for (m, shift) in CANDIDATE_MESHES
        stars = mesh_stars(S2, m, shift)
        for k = 1:min(spec.kmax, length(stars))
            binomial(length(stars), k) > 10000 && break
            for combo in _combinations(length(stars), k)
                chosen = stars[combo]
                all_pts = sort(reduce(vcat, chosen))
                all_pts in seen && continue
                push!(seen, all_pts)
                push!(cands, (; mesh=meshname(m, shift), stars=chosen))
            end
        end
    end
    @printf("CANDIDATES %s: %d sets of 1-%d stars (n ≤ %d, predicted peak ≤ %.0f GB) \
            from %d meshes\n",
            cell.name, length(cands), spec.kmax, 2 * spec.kmax,
            peak_GB(2 * spec.kmax, spec.atoms), length(CANDIDATE_MESHES))
    flush(stdout)

    t0 = time()
    nominal = map(cands) do cand
        ks = kset(cand.stars)
        res = solve_set(cell, [collect(p) for p in ks.pts], ks.w, PARAMS[1])
        (; cand, ks, q=res.q, e=errors(res.q, ref_nominal.q))
    end
    @printf("NOMINAL %s done in %.0f s\n", cell.name, time() - t0)
    flush(stdout)
    nominal
end

function _evaluate_robustness(cell, spec, nominal, refs)
    n_nonconv = count(x -> !x.q.converged, nominal)
    if n_nonconv > 0
        println("NOT_CONVERGED ", cell.name, ": ", n_nonconv, " candidate sets left out")
    end
    good = sort(filter(x -> x.q.converged, nominal); by=x -> score(x.e))
    picked = good[1:min(end, 30)]
    for k = 1:spec.kmax
        append!(picked, filter(x -> length(x.cand.stars) == k, good)[1:min(end, 8)])
    end
    for (m, shift) in CANDIDATE_MESHES
        label = meshname(m, shift)
        append!(picked, filter(x -> x.cand.mesh == label, good)[1:min(end, 8)])
    end
    picked = unique(x -> sort(x.ks.pts), picked)

    robust = map(picked) do x
        per_param = map(enumerate(PARAMS)) do (ip, param)
            ip == 1 && return x.e
            res = solve_set(cell, [collect(p) for p in x.ks.pts], x.ks.w, param)
            res.q.converged ? errors(res.q, refs[ip].q) :
                              (; split=Inf, moment=Inf, twin=Inf)
        end
        worst = (; split=maximum(e.split for e in per_param),
                 moment=maximum(e.moment for e in per_param),
                 twin=maximum(e.twin for e in per_param))
        merge(x, (; worst, per_param))
    end
    rank(x) = passes(x.worst) ? (0, length(x.cand.stars), score(x.worst)) :
                                (1, 0, score(x.worst))
    sort!(robust; by=rank)
end

function _serialize_kset_entry(x, atoms)
    n_irr = length(x.ks.reps)
    Dict{String,Any}(
        "label" => setlabel(x.cand.stars),
        "from_mesh" => x.cand.mesh,
        "kpoints" => [[k[1], k[2], 0.0] for k in x.ks.reps],
        "kweights" => x.ks.weights,
        "n_irreducible" => n_irr,
        "n_spin_resolved" => 2 * n_irr,
        "predicted_peak_GB" => peak_GB(2 * n_irr, atoms),
        "inplane_points" => length(x.ks.pts),
        "model" => Dict(
            "doped_up" => x.q.doped_up, "doped_dn" => x.q.doped_dn,
            "M_per_Zn" => x.q.M_per_Zn, "next_to_Zn_pct" => x.q.next_pct,
            "far_dn_pct" => x.q.far_pct, "up_pct" => x.q.up_pct, "twin_m" => x.q.twin_m,
        ),
        "error_nominal" => Dict("split_e" => x.e.split, "moment_pp" => x.e.moment,
                                "twin_pct" => x.e.twin),
        "error_worst" => Dict("split_e" => x.worst.split, "moment_pp" => x.worst.moment,
                              "twin_pct" => x.worst.twin),
        "error_per_parameter" => Dict(
            p.name => Dict("split_e" => e.split, "moment_pp" => e.moment,
                           "twin_pct" => e.twin)
            for (p, e) in zip(PARAMS, x.per_param)
        ),
        "gate_K" => passes(x.worst) ? "pass" : "fail",
    )
end

function _write_candidates_csv(name, spec, robust)
    header = "rank,mesh,stars,n_spin_resolved,peak_GB,points,label," *
             "split_nominal_e,moment_nominal_pp,twin_nominal_pct," *
             "split_worst_e,moment_worst_pp,twin_worst_pct,passes_gate_K," *
             "doped_up,doped_dn,M_per_Zn,next_pct,far_pct,up_pct"
    open(joinpath(OUT5, "kset_candidates_$(name).csv"), "w") do io
        println(io, header)
        for (i, x) in enumerate(robust)
            n_stars = length(x.cand.stars)
            println(io, join((
                i, x.cand.mesh, n_stars, 2 * n_stars,
                round(peak_GB(2 * n_stars, spec.atoms); digits=1), length(x.ks.pts),
                "\"" * setlabel(x.cand.stars) * "\"", x.e.split, x.e.moment, x.e.twin,
                x.worst.split, x.worst.moment, x.worst.twin, passes(x.worst),
                x.q.doped_up, x.q.doped_dn, x.q.M_per_Zn,
                x.q.next_pct, x.q.far_pct, x.q.up_pct,
            ), ','))
        end
    end
end

function _select_ab_sets(name, cell, spec, robust, ref_nominal)
    best_by_size = map(1:spec.kmax) do k
        xs = filter(x -> length(x.cand.stars) == k, robust)
        isempty(xs) ? nothing : xs[argmin([score(x.worst) for x in xs])]
    end
    for (k, x) in enumerate(best_by_size)
        isnothing(x) && continue
        @printf("BEST_OF_SIZE %s %d stars (n = %2d, peak %4.1f GB): %-58s \
                worst split %.4f e, moment %.2f pp, twin %.2f%%%s\n",
                name, k, 2k, peak_GB(2k, spec.atoms), setlabel(x.cand.stars),
                x.worst.split, x.worst.moment, x.worst.twin,
                passes(x.worst) ? "  passes Gate K" : "")
    end

    # Select set A (best overall) and set B (disjoint from A and not its mirror image).
    set_A = robust[1]
    pts_A = Set(set_A.ks.pts)
    is_mirror(x) = abs(x.q.doped_up - set_A.q.doped_up) < 1e-6 &&
                   abs(x.q.next_pct - set_A.q.next_pct) < 1e-4 &&
                   abs(x.q.up_pct - set_A.q.up_pct) < 1e-4
    disjoint = filter(x -> isempty(intersect(Set(x.ks.pts), pts_A)) && !is_mirror(x),
                      robust)
    set_B = isempty(disjoint) ? nothing : disjoint[1]

    for (tag, x) in (("A", set_A), ("B", set_B))
        if isnothing(x)
            println("SET_B none: no robust candidate shares no point with A")
            continue
        end
        n_stars = length(x.cand.stars)
        @printf("SET_%s %s: %s from %s, %d stars (n = %d, peak %.1f GB), \
                worst split %.4f e, worst moment %.2f pp, twin %.2f%%, gate K %s\n",
                tag, name, setlabel(x.cand.stars), x.cand.mesh, n_stars, 2 * n_stars,
                peak_GB(2 * n_stars, spec.atoms), x.worst.split, x.worst.moment,
                x.worst.twin, passes(x.worst) ? "pass" : "FAIL")
        for (param, err) in zip(PARAMS, x.per_param)
            @printf("    %-12s split %.4f e  moment %.2f pp  twin %.2f%%\n",
                    param.name, err.split, err.moment, err.twin)
        end
        res_dense = solve_set(cell, [collect(p) for p in x.ks.pts], x.ks.w, PARAMS[1];
                              starts=[ref_nominal.zn.n_up, ref_nominal.zn.n_dn])
        @printf("START_CHECK %s set %s: dense-mesh start changes the split by %.2e e\n",
                name, tag, abs(res_dense.q.doped_up - x.q.doped_up))
    end
    (; set_A, set_B, best_by_size)
end

function _evaluate_monkhorst_pack_meshes(name, cell, spec, S2, refs)
    meshes = map(spec.meshes) do (m, shift)
        stars = mesh_stars(S2, m, shift)
        ks = kset(stars)
        results = [solve_set(cell, [collect(p) for p in ks.pts], ks.w, param)
                   for param in PARAMS]
        errs = [r.q.converged ? errors(r.q, refs[i].q) : (; split=Inf, moment=Inf, twin=Inf)
                for (i, r) in enumerate(results)]
        worst = (; split=maximum(e.split for e in errs),
                 moment=maximum(e.moment for e in errs))
        (; name=meshname(m, shift), n=m, shift, nstars=length(stars),
         q=results[1].q, e=errs[1], worst)
    end
    for x in meshes
        @printf("MESH %-5s %-12s %d stars: doped ↑/↓ %.4f/%.4f  M/Zn %+.4f  \
                next %+6.2f%%  up %+6.2f%%  error: split %.4f e, moments %.2f pp \
                (worst %.4f e, %.2f pp)\n",
                name, x.name, x.nstars, x.q.doped_up, x.q.doped_dn, x.q.M_per_Zn,
                x.q.next_pct, x.q.up_pct, x.e.split, x.e.moment,
                x.worst.split, x.worst.moment)
    end
    meshes
end

function design(name)
    spec = CELLS[name]
    cell = MCell(name)
    sym = dft_symmetry(name)
    @assert Set(sym.twin.S2) == Set(sym.zn.S2)
    S2 = sym.zn.S2
    @printf("\n==== %s: %d Cu, in-plane lattice %s; DFT symmetries twin %d, Zn %d; \
            in-plane point group %d ====\n",
            name, length(cell.sites), string(cell.L),
            sym.twin.nsym, sym.zn.nsym, length(S2))
    flush(stdout)

    (; refs, eref) = _compute_references(cell, spec)
    nominal = _screen_nominal_candidates(cell, spec, S2, refs[1])
    robust = _evaluate_robustness(cell, spec, nominal, refs)
    _write_candidates_csv(name, spec, robust)
    (; set_A, set_B, best_by_size) = _select_ab_sets(name, cell, spec, robust, refs[1])
    meshes = _evaluate_monkhorst_pack_meshes(name, cell, spec, S2, refs)

    out = Dict{String,Any}(
        "cell" => name, "n_Cu" => length(cell.sites),
        "inplane_lattice_a" => [cell.L[:, 1], cell.L[:, 2]],
        "dft_symmetries_twin" => sym.twin.nsym, "dft_symmetries_zn" => sym.zn.nsym,
        "inplane_point_group" => [vec(S') for S in S2],
        "largest_stars_searched" => spec.kmax,
        "reference" => Dict(
            "mesh" => "shifted $(spec.nref)x$(spec.nref)",
            "finer_mesh_split_e" => eref.split,
            "finer_mesh_moment_pp" => eref.moment,
            "nominal" => Dict(
                "doped_up" => refs[1].q.doped_up, "M_per_Zn" => refs[1].q.M_per_Zn,
                "next_to_Zn_pct" => refs[1].q.next_pct, "far_dn_pct" => refs[1].q.far_pct,
                "up_pct" => refs[1].q.up_pct, "twin_m" => refs[1].q.twin_m,
            ),
        ),
        "A" => _serialize_kset_entry(set_A, spec.atoms),
        "gate_K_any_set" => any(x -> passes(x.worst), robust),
        "best_of_size" => Dict(string(k) => _serialize_kset_entry(x, spec.atoms)
                               for (k, x) in enumerate(best_by_size) if !isnothing(x)),
        "meshes" => Dict(
            x.name => Dict(
                "n_irreducible_inplane" => x.nstars, "doped_up" => x.q.doped_up,
                "M_per_Zn" => x.q.M_per_Zn, "next_to_Zn_pct" => x.q.next_pct,
                "far_dn_pct" => x.q.far_pct, "up_pct" => x.q.up_pct,
                "twin_m" => x.q.twin_m, "error_split_e" => x.e.split,
                "error_moment_pp" => x.e.moment,
                "error_worst_split_e" => x.worst.split,
                "error_worst_moment_pp" => x.worst.moment,
            )
            for x in meshes
        ),
    )
    isnothing(set_B) || (out["B"] = _serialize_kset_entry(set_B, spec.atoms))
    flush(stdout)
    out
end

function main(args)
    wanted = isempty(args) ? ["c56", "c28", "c112", "c126"] : args
    println("KSET_DESIGN_BEGIN threads=", Threads.nthreads(),
            " U0=", U0, " eV, cells ", join(wanted, ","))
    ok = "c56" in wanted ? reproduce_b4() : true
    ok || error("the generalised model does not reproduce results/b4/model_ksampling.csv")

    path = joinpath(OUT5, "ksets.toml")
    book = isfile(path) ? TOML.parsefile(path) : Dict{String,Any}()
    for name in wanted
        book[name] = design(name)
        book["generated"] = string(Dates.now())
        book["gate_K"] = Dict("split_e" => GATE_SPLIT, "moment_pp" => GATE_PP)
        book["parameters"] = [
            Dict("name" => p.name, "U_eV" => p.U, "x" => p.x, "sigma_Ha" => p.σ)
            for p in PARAMS
        ]
        open(io -> TOML.print(io, book), path, "w")
    end
    println("KSET_DESIGN_DONE ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
