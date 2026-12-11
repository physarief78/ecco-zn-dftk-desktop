# In-process Fixed-Spin-Moment (FSM) root-finder for difficult collinear DFT+U Zn cells.
# Solves the smooth Kohn-Sham moment residual h(M) = M_KS(M) - M == 0 (equivalent to
# εF_↑(M*) == εF_↓(M*), dF/dM == 0, without erfc⁻¹ band-edge cliffs), keeping orbitals
# warm across M steps within single-SCF memory, verifying unconstrained stability, and
# exporting a SHA-256-stamped warm-start seed.
#
# Optional CLI keys (their defaults reproduce the 2026-12-03 run):
#   seed_M, seed_M_KS  a point (M, M_KS) evaluated earlier on the warm-start state; it is
#                      the first secant point and is not re-evaluated
#   mixing, mixing_reltol, mixing_maxiter, mixing_temperature   see `ECCOB2R._mixing`
#   history            Anderson depth of the coupled (ρ, n_Hub) solver (10)
#   diagtol_first      LOBPCG tolerance of the first two SCF steps from cold orbitals (1e-5)
#   max_points         cap on evaluated FSM points; the moment is then released from the
#                      last point (no cap)
#   free_tol, free_maxiter   tolerance and step cap of the unconstrained release
#                      (max(1e-6, 10tol_fine), 4)
#   replay             fsm_curve CSV of an interrupted run with the same keys; its points
#                      are returned in order instead of being evaluated again, and `warm`
#                      holds the state of the next point (e.g. the run's checkpoint)

using Dates
using DFTK
using JLD2
using LinearAlgebra
using Printf
using SHA

include(joinpath(@__DIR__, "affinity.jl"))
include(joinpath(@__DIR__, "..", "b2r", "common_b2r.jl"))
include(joinpath(@__DIR__, "cells_b5.jl"))

function parse_cli_value(s)
    s in ("true", "false") && return s == "true"
    vi = tryparse(Int, s)
    isnothing(vi) || return vi
    vf = tryparse(Float64, s)
    isnothing(vf) || return vf
    s
end

function build_fsm_basis(config)
    cell = ECCOB2R.build_cell(config["cell"]; zn=config["zn"],
                              zn_sites=get(config, "zn_sites", nothing))
    U_val = ECCOB2R.job_U(config)
    ecut = ECCOB2R.job_ecut(config)
    model = ECCOB2R.cell_model(cell; temperature=config["temperature"], U=U_val)
    fft_size = ECCOB2R.twin_fft_size(cell.name; temperature=config["temperature"], ecut)
    basis = PlaneWaveBasis(model; Ecut=ecut, kgrid=ECCOB2R.kgrid_of(config), fft_size)
    (; cell, model, basis)
end

"""Unconstrained moment `M_KS(M)` from a single common Fermi level on `eigenvalues`."""
function ks_free_moment(basis, eigenvalues)
    occ_res = DFTK.compute_occupation(basis, eigenvalues, DFTK.FermiBisection();
                                      tol_n_elec=1e-13)
    occ = occ_res.occupation
    n_up = DFTK.mpi_sum(
        sum(basis.kweights[ik] * sum(occ[ik]) for ik in DFTK.krange_spin(basis, 1);
            init=0.0),
        basis.comm_kpts,
    )
    n_dn = DFTK.mpi_sum(
        sum(basis.kweights[ik] * sum(occ[ik]) for ik in DFTK.krange_spin(basis, 2);
            init=0.0),
        basis.comm_kpts,
    )
    (; m_ks=n_up - n_dn, eF_common=occ_res.εF)
end

"""
Root-finder point `(M, M_KS)` evaluated in an earlier run on the warm-start state (CLI keys
`seed_M`, `seed_M_KS`). It is the first secant point and is not re-evaluated.
"""
function _seed_point(opts)
    haskey(opts, "seed_M") == haskey(opts, "seed_M_KS") ||
        throw(ArgumentError("seed_M and seed_M_KS must be given together."))
    haskey(opts, "seed_M") || return nothing
    M = Float64(opts["seed_M"])
    m_ks = Float64(opts["seed_M_KS"])
    (; M, m_ks, h=m_ks - M, deF=NaN, F=NaN, tol=Inf, d_rho=NaN)
end

"""Thrown by `eval_point!` once `max_points` FSM points have been evaluated."""
struct FSMPointCap <: Exception
    max_points::Int
end

const CURVE_HEADER = [
    "step", "M_target", "M_actual", "M_KS", "h_M_muB", "tol", "converged", "scf_iters",
    "E_no_entropy_Ha", "F_exact_Ha", "E0_extrap_Ha",
    "eF_up_Ha", "eF_down_Ha", "deF_Ha", "dFdM_Ha_per_muB",
    "d_rho", "d_hubbard", "elapsed_s", "maxrss_GiB",
]

function write_curve_csv(path, rows)
    ECCOB1.write_csv(path * ".new", CURVE_HEADER, rows)
    Base.Filesystem.rename(path * ".new", path)
end

"""
Points of an earlier `fsm_curve` CSV (CLI key `replay`) in evaluation order, as the point
`eval_point!` returns together with the CSV row. An interrupted root search then continues
along the same sequence of M values.
"""
function _replay_points(path)
    lines = filter(!isempty, strip.(readlines(path)))
    split(first(lines), ',') == CURVE_HEADER || error("Unexpected columns in $path.")
    map(lines[2:end]) do line
        row = parse.(Float64, split(line, ','))
        col(name) = row[findfirst(==(name), CURVE_HEADER)]
        point = (; M=col("M_target"), m_ks=col("M_KS"), h=col("h_M_muB"), deF=col("deF_Ha"),
                 F=col("F_exact_Ha"), tol=col("tol"), d_rho=col("d_rho"))
        (; point, row=Vector{Any}(row))
    end
end

function run_fsm_rootfinder(args)
    isempty(args) && error("usage: converge_fsm.jl <job_id> warm=<path> out_seed=<path>")
    n_threads = parse(Int, get(ENV, "ECCO_THREADS", string(Threads.nthreads())))
    n_fft = parse(Int, get(ENV, "ECCO_FFT_THREADS", "1"))
    pin_process!(get(ENV, "ECCO_AFFINITY", ""))
    DFTK.setup_threading(; n_DFTK=n_threads, n_blas=n_threads, n_fft)

    config = b5_find(args[1])
    opts = Dict{String,Any}()
    for arg in args[2:end]
        k, v = split(arg, '='; limit=2)
        opts[String(k)] = parse_cli_value(String(v))
    end

    warm_rel = String(opts["warm"])
    out_seed_rel = String(opts["out_seed"])
    tag = String(get(opts, "tag", config["id"]))
    m_init = Float64(get(opts, "m_init", -0.2964))
    dm_max = Float64(get(opts, "dm_max", 0.35))
    m_min = Float64(get(opts, "m_min", -1.70))
    m_max = Float64(get(opts, "m_max", 1.70))
    tol_coarse = Float64(get(opts, "tol_coarse", 5e-6))
    tol_fine = Float64(get(opts, "tol_fine", 1e-7))
    m_tol = Float64(get(opts, "m_tol", 1e-7))
    damping = Float64(get(opts, "damping", 0.30))
    maxiter_pt = Int(get(opts, "maxiter_pt", 60))
    gc_kblocks = Bool(get(opts, "gc_kblocks", true))
    history = Int(get(opts, "history", 10))
    diagtol_first = Float64(get(opts, "diagtol_first", 1e-5))
    max_points = Int(get(opts, "max_points", typemax(Int)))
    max_points ≥ 1 || throw(ArgumentError("max_points must be positive."))
    free_tol = Float64(get(opts, "free_tol", max(1e-6, 10tol_fine)))
    free_maxiter = Int(get(opts, "free_maxiter", 4))
    seed = _seed_point(opts)
    replay = haskey(opts, "replay") ?
        _replay_points(joinpath(ECCOB1.PROJECT, String(opts["replay"]))) : []

    for key in ("ecut", "temperature", "U")
        haskey(opts, key) && (config[key] = opts[key])
    end
    for key in ("mixing", "mixing_reltol", "mixing_maxiter", "mixing_temperature")
        haskey(opts, key) && (config[key] = opts[key])
    end
    mixing = ECCOB2R._mixing(config)  # DFTK.LdosMixing() unless overridden
    if get(opts, "gamma_only", false)
        config["kgrid"] = [1, 1, 1]
        delete!(config, "kshift")
        delete!(config, "kpoints")
        delete!(config, "kweights")
    elseif get(opts, "single_k", false)
        config["kpoints"] = [[-5 / 12, -1 / 4, 0.0]]
        config["kweights"] = [1.0]
        delete!(config, "kgrid")
        delete!(config, "kshift")
    end
    config["gc_kblocks"] = gc_kblocks
    config["print_rss"] = true
    config["print_step_time"] = true
    config["print_spin_diag"] = true
    config["stall_after"] = max(80, maxiter_pt + 10)

    println("FSM_BEGIN ", now(), " job=", config["id"], " tag=", tag,
            " threads=", n_threads, " affinity=", get(ENV, "ECCO_AFFINITY", "none"),
            " free_GiB=", round(Sys.free_memory() / 2^30; digits=1))
    println("FSM_SETTINGS mixing=", mixing, " history=", history, " damping=", damping,
            " maxiter_pt=", maxiter_pt, " tol_coarse=", tol_coarse, " tol_fine=", tol_fine,
            " m_tol=", m_tol,
            " max_points=", max_points == typemax(Int) ? "none" : max_points,
            " diagtol_first=", diagtol_first, " free_tol=", free_tol,
            " free_maxiter=", free_maxiter, " replay_points=", length(replay))
    flush(stdout)

    (; cell, model, basis) = build_fsm_basis(config)
    bands = ECCOB2R._adaptive_bands(model, config;
                                    fixed_moment=max(abs(m_min), abs(m_max), abs(m_init)))
    warm_path = joinpath(ECCOB1.PROJECT, warm_rel)
    w0 = if warm_rel == "atomic"
        (; ρ=guess_density(basis, cell.moments), hubbard_n=DFTK.guess_hubbard_n(basis))
    elseif warm_rel == "host"
        ECCOB2R.host_warm_start(basis, cell)
    else
        ECCOB2R.cell_warm_start(basis, cell, warm_path)
    end
    # Mixing does not conserve the spin moment exactly, so the checks of the warm-start
    # moment below only catch a gross mismatch (wrong file or sign).
    m_warm = sum(spin_density(w0.ρ)) * basis.dvol
    if !isnothing(seed)
        @printf("FSM_SEED M=%+.8f M_KS=%+.8f h=%+.3e warm_M=%+.8f (not re-evaluated)\n",
                seed.M, seed.m_ks, seed.h, m_warm)
        flush(stdout)
        # With `replay` the warm-start state belongs to the first evaluated point instead.
        isempty(replay) && abs(m_warm - seed.M) > 0.01 &&
            error("seed_M=$(seed.M) does not match the warm-start moment $m_warm.")
    end

    trial_data = joinpath(ECCOB1.PROJECT, "data", "b5_trials")
    trial_res = joinpath(ECCOB1.PROJECT, "results", "b5_trials")
    mkpath(trial_data)
    mkpath(trial_res)
    ckpt_path = joinpath(trial_data, "checkpoint_fsm_" * tag * ".jld2")
    curve_csv = joinpath(trial_res, "fsm_curve_" * tag * ".csv")

    state_ref = Ref{Any}((; ψ=nothing, ρ=w0.ρ, hubbard_n=w0.hubbard_n,
                          occupation=nothing, eigenvalues=nothing))
    w0 = nothing
    GC.gc(true)

    rows = Vector{Any}[]
    eval_idx = Ref(0)
    last_point = Ref{Any}(seed)

    function eval_point!(m_val::Float64, tol_pt::Float64)
        eval_idx[] < max_points || throw(FSMPointCap(max_points))
        eval_idx[] += 1
        k = eval_idx[]
        if k ≤ length(replay)
            (; point, row) = replay[k]
            abs(point.M - m_val) ≤ 1e-10 && point.tol == tol_pt ||
                error("Replayed point $k has M=$(point.M), tol=$(point.tol), but the " *
                      "search asks for M=$m_val, tol=$tol_pt.")
            @printf("FSM_REPLAY step=%d M=%+.8f M_KS=%+.8f h=%+.3e tol=%.1e\n",
                    k, point.M, point.m_ks, point.h, point.tol)
            flush(stdout)
            row[1] = k
            push!(rows, row)
            write_curve_csv(curve_csv, rows)
            last_point[] = point
            return point
        end
        if k == length(replay) + 1 && !isempty(replay)
            # The warm-start state is the interrupted state of this point.
            abs(m_warm - m_val) ≤ 0.01 ||
                error("The warm-start moment $m_warm does not match M=$m_val.")
        end
        t0 = time()
        println("\n==== FSM_POINT ", k, " M=", @sprintf("%+.8f", m_val),
                " tol=", tol_pt, " ", now(), " ====")
        flush(stdout)

        fermialg = ECCOB2R.FixedSpinMoment(m_val)
        has_psi = !isnothing(state_ref[].ψ)
        dtol_first = has_psi ? clamp(tol_pt * 5, 1e-10, 1e-5) : diagtol_first
        diagtolalg = AdaptiveDiagtol(; diagtol_first=dtol_first, diagtol_max=1e-4,
                                     ratio_ρdiff=5e-4, diagtol_min=1e-10)
        iter_cb = ECCOB2R._build_b2r_callback(config, tol_pt; run_guards=false, fermialg)
        post_cb = ECCOB2R._build_post_step_callback(ckpt_path, config, tol_pt)
        last_hub_res = Ref(NaN)
        function wrapped_post(info, ρ_m, n_m)
            n_in_p = ECCOB1.pack_hubbard(n_m)
            n_out_p = ECCOB1.pack_hubbard(info.hubbard_n)
            last_hub_res[] = norm(n_out_p - n_in_p) / damping
            post_cb(info, ρ_m, n_m)
        end
        solver = ECCOB1.CoupledHubbardSolver(; tolerance=tol_pt, history,
                                             post_step_callback=wrapped_post)

        st = state_ref[]
        state_ref[] = nothing
        res = self_consistent_field(basis; tol=tol_pt, maxiter=maxiter_pt, seed=1234,
                                    damping, mixing, fermialg,
                                    nbandsalg=bands, solver,
                                    eigensolver=ECCOB2R._eigensolver(config),
                                    callback=iter_cb, diagtolalg,
                                    ρ=st.ρ, hubbard_n=st.hubbard_n, ψ=st.ψ,
                                    occupation=st.occupation, eigenvalues=st.eigenvalues)
        st = nothing
        res.converged || error("FSM point $k (M=$m_val) did not converge in $maxiter_pt")

        eF_up, eF_dn = fermialg.last_εF_spin[]
        th = ECCOB2R.fsm_thermodynamics(basis, res.energies, res.eigenvalues, eF_up, eF_dn)
        (; m_ks) = ks_free_moment(basis, res.eigenvalues)
        m_act = sum(spin_density(res.ρ)) * basis.dvol
        h_m = m_ks - m_val
        d_rho = last(res.history_Δρ)
        d_hub = isfinite(last_hub_res[]) ? last_hub_res[] : tol_pt
        dt = time() - t0
        rss = Sys.maxrss() / 2.0^30

        pt_file = joinpath(trial_data, @sprintf("fsm_%s_pt%02d.jld2", tag, k))
        jldsave(pt_file; ρ=res.ρ, hubbard_n=res.hubbard_n,
                fft_size=collect(basis.fft_size), Ecut=basis.Ecut,
                M_target=m_val, M_actual=m_act, M_KS=m_ks, h_M=h_m,
                eF_up, eF_dn, deF=th.ΔεF, F_exact=th.F_exact)

        push!(rows, [k, m_val, m_act, m_ks, h_m, tol_pt, res.converged, res.n_iter,
                     th.E_no_entropy, th.F_exact, th.E0_extrap,
                     th.εF_up, th.εF_down, th.ΔεF, th.dFdM,
                     d_rho, d_hub, round(dt; digits=1), round(rss; digits=2)])
        write_curve_csv(curve_csv, rows)

        @printf("FSM_SUMMARY step=%d M=%+.8f M_KS=%+.8f h=%+.3e F=%.12f \
                deF=%+.3e iters=%d time_s=%.1f\n",
                k, m_act, m_ks, h_m, th.F_exact, th.ΔεF, res.n_iter, dt)
        flush(stdout)

        # Retain only orbital/density arrays and drop `res` (and `res.ham`) before GC.
        state_ref[] = (; ψ=res.ψ, ρ=res.ρ, hubbard_n=res.hubbard_n,
                       occupation=res.occupation, eigenvalues=res.eigenvalues)
        res = nothing
        GC.gc(true)
        point = (; M=m_val, m_ks, h=h_m, deF=th.ΔεF, F=th.F_exact, tol=tol_pt, d_rho)
        last_point[] = point
        point
    end

    function search_fsm_root()
        # A seed point (evaluated in an earlier run) replaces the first evaluation.
        p1 = isnothing(seed) ? eval_point!(m_init, tol_coarse) : seed
        best = p1

        if abs(p1.h) <= m_tol
            best = p1.tol <= tol_fine ? p1 : eval_point!(p1.M, tol_fine)
        else
            # Direct KS fixed-point step M_2 = M_1 + h(M_1) = M_KS(M_1) (clamped).
            dm1 = clamp(p1.h, -dm_max, dm_max)
            m2 = clamp(p1.M + dm1, m_min, m_max)
            tol_2 = abs(p1.h) <= 2e-3 ? tol_fine : tol_coarse
            p2 = eval_point!(m2, tol_2)
            best = p2

            if abs(p2.h) <= m_tol
                if p2.tol > tol_fine
                    best = eval_point!(p2.M, tol_fine)
                end
            else
                p_prev, p_curr = p1, p2
                # Expand / secant-extrapolate until bracketed (h changes sign) or converged.
                for _ = 1:6
                    (abs(p_curr.h) <= m_tol || p_prev.h * p_curr.h < 0) && break
                    denom = p_curr.h - p_prev.h
                    raw_dm = abs(denom) > 1e-12 ?
                        -p_curr.h * (p_curr.M - p_prev.M) / denom : p_curr.h
                    dm = clamp(raw_dm, -dm_max, dm_max)
                    abs(dm) < 1e-6 && (dm = sign(p_curr.h) * 1e-3)
                    m_next = clamp(p_curr.M + dm, m_min, m_max)
                    m_next == p_curr.M && break
                    tol_next = abs(p_curr.h) <= 2e-3 ? tol_fine : tol_coarse
                    p_prev = p_curr
                    p_curr = eval_point!(m_next, tol_next)
                    best = p_curr
                end

                if abs(best.h) <= m_tol
                    best.tol > tol_fine && (best = eval_point!(best.M, tol_fine))
                elseif p_prev.h * p_curr.h < 0
                    a, ha = p_prev.M, p_prev.h
                    b, hb = p_curr.M, p_curr.h
                    prev_width = abs(b - a)
                    for iter_sec = 1:8
                        lo, hi = minmax(a, b)
                        width = hi - lo
                        if width <= m_tol && best.tol <= tol_fine
                            break
                        end
                        m_sec = b - hb * (b - a) / (hb - ha)
                        pad = 0.05 * width
                        use_bisect = !(lo + pad <= m_sec <= hi - pad) ||
                                     (iter_sec > 2 && width > 0.6 * prev_width)
                        m_next = use_bisect ? (a + b) / 2 : m_sec
                        prev_width = width

                        tol_next = (min(abs(ha), abs(hb)) <= 5e-3 || width <= 1e-2) ?
                                   tol_fine : tol_coarse
                        p_next = eval_point!(m_next, tol_next)
                        best = p_next
                        if abs(p_next.h) <= m_tol
                            if p_next.tol > tol_fine
                                best = eval_point!(p_next.M, tol_fine)
                            end
                            abs(best.h) <= m_tol && break
                        end
                        if ha * p_next.h <= 0
                            b, hb = p_next.M, p_next.h
                        else
                            a, ha = p_next.M, p_next.h
                            use_bisect || (ha *= 0.5)
                        end
                    end
                    best.tol > tol_fine && (best = eval_point!(best.M, tol_fine))
                else
                    error("Failed to bracket h(M) == 0; last M=$(best.M), h=$(best.h)")
                end
            end
        end

        # If final point still has tiny residual h above m_tol after tol_fine polish, take
        # one final Newton/KS polish step at M_KS.
        if abs(best.h) > m_tol
            m_polish = clamp(best.M + best.h, m_min, m_max)
            best = eval_point!(m_polish, tol_fine)
        end
        best
    end

    # Every evaluation goes through eval_point!, which throws FSMPointCap after
    # max_points points. The moment is then released from the last evaluated point,
    # whose orbitals are the ones kept in memory.
    best = try
        search_fsm_root()
    catch err
        err isa FSMPointCap || rethrow()
        @printf("FSM_CAP max_points=%d reached; releasing from M=%+.8f h=%+.3e\n",
                err.max_points, last_point[].M, last_point[].h)
        last_point[]
    end

    # In-process unconstrained zero-field fixed-point check with FermiBisection(), from the
    # last FSM state with its orbitals. A mixed checkpoint is written after every step.
    println("\n==== FREE_CHECK at M*=", @sprintf("%+.8f", best.M),
            " h=", @sprintf("%+.3e", best.h), " ====")
    flush(stdout)
    st = state_ref[]
    state_ref[] = nothing
    free_dtol = AdaptiveDiagtol(; diagtol_first=1e-10, diagtol_max=1e-8,
                                ratio_ρdiff=5e-4, diagtol_min=1e-10)
    free_cb = ECCOB2R._build_b2r_callback(config, free_tol; run_guards=false)
    free_post = ECCOB2R._build_post_step_callback(ckpt_path, config, free_tol)
    free_solver = ECCOB1.CoupledHubbardSolver(; tolerance=free_tol, history,
                                              post_step_callback=free_post)
    free_res = self_consistent_field(basis; tol=free_tol, maxiter=free_maxiter, seed=1234,
                                     damping, mixing,
                                     nbandsalg=bands, solver=free_solver,
                                     eigensolver=ECCOB2R._eigensolver(config),
                                     callback=free_cb, diagtolalg=free_dtol,
                                     ρ=st.ρ, hubbard_n=st.hubbard_n, ψ=st.ψ,
                                     occupation=st.occupation, eigenvalues=st.eigenvalues)
    st = nothing
    m_free = sum(spin_density(free_res.ρ)) * basis.dvol
    @printf("FREE_CHECK_RESULT converged=%s iters=%d d_rho=%.3e M=%+.8f E=%.12f\n",
            string(free_res.converged), free_res.n_iter, last(free_res.history_Δρ),
            m_free, free_res.energies.total)
    flush(stdout)
    free_res.converged || error("Unconstrained zero-field check did not converge at M*")

    out_seed = joinpath(ECCOB1.PROJECT, out_seed_rel)
    mkpath(dirname(out_seed))
    tmp_seed = out_seed * ".new"
    jldsave(tmp_seed;
            ρ=free_res.ρ,
            hubbard_n=free_res.hubbard_n,
            fft_size=collect(basis.fft_size),
            Ecut=basis.Ecut,
            M_star=m_free,
            E_total=free_res.energies.total,
            eF=free_res.εF,
            fsm_h=best.h,
            fsm_deF=best.deF)
    Base.Filesystem.rename(tmp_seed, out_seed)
    isfile(ckpt_path) && rm(ckpt_path)

    digest = open(bytes2hex ∘ sha256, out_seed)
    println("SAVED_SEED ", out_seed)
    println("SEED_SHA256 ", digest)
    println("FSM_END ", now(), " maxrss_GiB=", round(Sys.maxrss() / 2^30; digits=2))
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_fsm_rootfinder(ARGS)
end
